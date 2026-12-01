pub mod context;
pub mod marlin;
pub mod nccl;

#[cfg(all(feature = "cuda", feature = "cuda13"))]
compile_error!(
    "Features `cuda` (CUDA 12.4) and `cuda13` (CUDA 13.0+) are mutually exclusive; enable only one."
);
#[cfg(all(feature = "nccl", not(any(feature = "cuda", feature = "cuda13"))))]
compile_error!(
    "Feature `nccl` requires enabling either `cuda` (CUDA 12.4) or `cuda13` (CUDA 13.0+)."
);

#[cfg(feature = "cuda-runtime")]
mod cuda_backend {
    use crate::context::{
        cuda_alloc_id, cuda_buf, cuda_ptr, CachedLtGemmPlan, CudaBuffer, CudaRuntime,
    };
    use cudarc::cublas::{result as cublas_res, sys as cublas_sys};
    use cudarc::cublaslt::{result as lt_res, sys as lt_sys};
    use cudarc::driver::{CudaEvent, DevicePtr, LaunchConfig, PushKernelArg};
    use rinfer_core::{
        ComputeBackend, Conv2dParams, DType, DeviceBuffer, DeviceId, QuantizedTensor, Result,
        RinferError, RopeConfig, RopeStyle, Shape, StepAttentionHints, StepHandle, SyncStepHandle,
        Tensor,
    };
    use std::sync::Arc;

    struct CudaStepHandle {
        event: Option<CudaEvent>,
        gen: u64,
        rt: Arc<CudaRuntime>,
    }

    impl StepHandle for CudaStepHandle {
        fn wait(mut self: Box<Self>) -> Result<()> {
            if let Some(ev) = self.event.take() {
                ev.synchronize()
                    .map_err(|e| RinferError::BackendError(format!("CUDA event sync: {e:?}")))?;
                self.rt.pool.flush_pending_upto(self.gen);
            }
            Ok(())
        }
    }

    impl Drop for CudaStepHandle {
        fn drop(&mut self) {
            if let Some(ev) = self.event.take() {
                let _ = ev.synchronize();
                self.rt.pool.flush_pending_upto(self.gen);
            }
        }
    }

    struct LtMatmulDesc(lt_sys::cublasLtMatmulDesc_t);
    impl Drop for LtMatmulDesc {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = lt_res::destroy_matmul_desc(self.0);
                }
            }
        }
    }

    struct LtLayout(lt_sys::cublasLtMatrixLayout_t);
    impl Drop for LtLayout {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = lt_res::destroy_matrix_layout(self.0);
                }
            }
        }
    }

    struct LtPref(lt_sys::cublasLtMatmulPreference_t);
    impl Drop for LtPref {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = lt_res::destroy_matmul_pref(self.0);
                }
            }
        }
    }

    #[inline]
    fn dtype_code(dt: DType) -> Result<i32> {
        match dt {
            DType::F32 => Ok(0),
            DType::F16 => Ok(1),
            DType::BF16 => Ok(2),
            DType::F8E4M3 => Ok(3),
            DType::I32 => Ok(5),
            DType::U32 => Ok(6),
            DType::I64 => Ok(7),
            DType::U8 => Ok(4),
        }
    }

    pub struct CudaBackend {
        rt: Arc<CudaRuntime>,
    }

    impl CudaBackend {
        pub fn new(device_index: usize) -> Result<Self> {
            Ok(Self {
                rt: Arc::new(CudaRuntime::new(device_index)?),
            })
        }

        pub fn stream(&self) -> Arc<cudarc::driver::CudaStream> {
            Arc::clone(&self.rt.stream)
        }

        fn try_cublaslt_fp8_w8a8(
            &self,
            a_fp8: &Tensor,
            a_scales: &Tensor,
            w_fp8: &Tensor,
            w_scale_inv: &Tensor,
            out: &mut Tensor,
        ) -> Result<bool> {
            let m = a_fp8.shape.dim(0)? as u64;
            let k = a_fp8.shape.dim(1)? as u64;
            let n = w_fp8.shape.dim(0)? as u64;
            let scalar_scales = a_scales.numel() == 1
                && w_scale_inv.numel() == 1
                && a_scales.dtype == DType::F32
                && w_scale_inv.dtype == DType::F32;

            let out_lt_dt = if scalar_scales {
                match out.dtype {
                    DType::F32 => lt_sys::cudaDataType_t::CUDA_R_32F,
                    DType::F16 => lt_sys::cudaDataType_t::CUDA_R_16F,
                    DType::BF16 => lt_sys::cudaDataType_t::CUDA_R_16BF,
                    _ => return Ok(false),
                }
            } else {
                lt_sys::cudaDataType_t::CUDA_R_32F
            };

            let scratch_f32 = if !scalar_scales {
                Some(self.alloc(Shape::new(&[m as usize, n as usize])?, DType::F32)?)
            } else {
                None
            };

            let _ = self.rt.ctx.bind_to_thread();
            let desc = LtMatmulDesc(
                lt_res::create_matmul_desc(
                    lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    lt_sys::cudaDataType_t::CUDA_R_32F,
                )
                .map_err(|e| RinferError::BackendError(format!("cublasLt desc: {e:?}")))?,
            );

            // Column-major C^T[N, M] = W[K, N]^T * A[K, M] requires TN layout for FP8 Tensor Cores
            let trans_t: i32 = 1;
            let trans_n: i32 = 0;
            let fast_accum: i8 = 1;
            let w_sc_ptr = cuda_ptr(w_scale_inv)?;
            let a_sc_ptr = cuda_ptr(a_scales)?;
            unsafe {
                let _ = lt_res::set_matmul_desc_attribute(
                    desc.0,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                    &trans_t as *const _ as *const _,
                    std::mem::size_of::<u32>(),
                );
                let _ = lt_res::set_matmul_desc_attribute(
                    desc.0,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                    &trans_n as *const _ as *const _,
                    std::mem::size_of::<u32>(),
                );
                let _ = lt_res::set_matmul_desc_attribute(
                    desc.0,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                    &fast_accum as *const _ as *const _,
                    std::mem::size_of::<i8>(),
                );
                if scalar_scales {
                    let _ = lt_res::set_matmul_desc_attribute(
                        desc.0,
                        lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                        &w_sc_ptr as *const u64 as *const _,
                        std::mem::size_of::<u64>(),
                    );
                    let _ = lt_res::set_matmul_desc_attribute(
                        desc.0,
                        lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                        &a_sc_ptr as *const u64 as *const _,
                        std::mem::size_of::<u64>(),
                    );
                }
            }

            let layout_a = LtLayout(
                lt_res::create_matrix_layout(
                    lt_sys::cudaDataType_t::CUDA_R_8F_E4M3,
                    k,
                    n,
                    k as i64,
                )
                .map_err(|e| RinferError::BackendError(format!("cublasLt layout A: {e:?}")))?,
            );
            let layout_b = LtLayout(
                lt_res::create_matrix_layout(
                    lt_sys::cudaDataType_t::CUDA_R_8F_E4M3,
                    k,
                    m,
                    k as i64,
                )
                .map_err(|e| RinferError::BackendError(format!("cublasLt layout B: {e:?}")))?,
            );
            let layout_c = LtLayout(
                lt_res::create_matrix_layout(out_lt_dt, n, m, n as i64)
                    .map_err(|e| RinferError::BackendError(format!("cublasLt layout C: {e:?}")))?,
            );

            let pref = LtPref(
                lt_res::create_matmul_pref()
                    .map_err(|e| RinferError::BackendError(format!("cublasLt pref: {e:?}")))?,
            );
            let ws_guard = self.rt.cublaslt_workspace.lock();
            let ws_size = ws_guard.len();
            unsafe {
                let _ = lt_res::set_matmul_pref_attribute(
                    pref.0,
                    lt_sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &ws_size as *const usize as *const _,
                    std::mem::size_of::<usize>(),
                );
            }

            let heuristic = unsafe {
                lt_res::get_matmul_algo_heuristic(
                    self.rt.cublaslt_handle,
                    desc.0,
                    layout_a.0,
                    layout_b.0,
                    layout_c.0,
                    layout_c.0,
                    pref.0,
                )
            };
            let Ok(heur) = heuristic else {
                return Ok(false);
            };

            let w_p = cuda_ptr(w_fp8)?;
            let a_p = cuda_ptr(a_fp8)?;
            let c_p = if let Some(ref sc) = scratch_f32 {
                cuda_ptr(sc)?
            } else {
                cuda_ptr(out)?
            };
            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            let cu_stream = self.rt.stream.cu_stream() as *mut lt_sys::CUstream_st;

            let mm_res = {
                let (ws_ptr, _ws_sync) = ws_guard.device_ptr(&self.rt.stream);
                unsafe {
                    lt_res::matmul(
                        self.rt.cublaslt_handle,
                        desc.0,
                        &alpha as *const f32 as *const _,
                        &beta as *const f32 as *const _,
                        w_p as *const _,
                        layout_a.0,
                        a_p as *const _,
                        layout_b.0,
                        c_p as *const _,
                        layout_c.0,
                        c_p as *mut _,
                        layout_c.0,
                        &heur.algo,
                        ws_ptr as *mut _,
                        ws_size,
                        cu_stream,
                    )
                }
            };
            drop(ws_guard);
            if mm_res.is_err() {
                return Ok(false);
            }

            if let Some(sc_tensor) = scratch_f32 {
                let f = self.rt.func("fp8_epilogue_scale_kernel")?;
                let c_f32_p = cuda_ptr(&sc_tensor)?;
                let out_p = cuda_ptr(out)?;
                let mu = m as u32;
                let nu = n as u32;
                let total = mu * nu;
                let a_elems = a_scales.numel() as u32;
                let w_elems = w_scale_inv.numel() as u32;
                let a_dt = dtype_code(a_scales.dtype)?;
                let w_dt = dtype_code(w_scale_inv.dtype)?;
                let o_dt = dtype_code(out.dtype)?;
                let cfg = LaunchConfig {
                    grid_dim: (total.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&c_f32_p)
                        .arg(&a_sc_ptr)
                        .arg(&w_sc_ptr)
                        .arg(&out_p)
                        .arg(&mu)
                        .arg(&nu)
                        .arg(&a_elems)
                        .arg(&w_elems)
                        .arg(&a_dt)
                        .arg(&w_dt)
                        .arg(&o_dt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda fp8_epilogue: {e:?}")))?;
            }
            Ok(true)
        }

        #[allow(clippy::too_many_arguments)]
        fn dispatch_marlin_w4a16(
            &self,
            a: &Tensor,
            qweight: &Tensor,
            scales: &Tensor,
            aux: &Tensor,
            m: u32,
            n: u32,
            k: u32,
            gs: u32,
            scheme_tag: u8,
            out: &mut Tensor,
        ) -> Result<()> {
            let sc_dtype = scales.dtype;
            let aux_dtype = aux.dtype;
            let key = crate::marlin::MarlinCacheKey {
                qweight_ptr: cuda_ptr(qweight)?,
                scales_ptr: cuda_ptr(scales)?,
                aux_ptr: cuda_ptr(aux)?,
                qweight_alloc_id: cuda_alloc_id(qweight)?,
                scales_alloc_id: cuda_alloc_id(scales)?,
                aux_alloc_id: cuda_alloc_id(aux)?,
                sc_dtype: dtype_code(sc_dtype)?,
                aux_dtype: dtype_code(aux_dtype)?,
                out_features: n as usize,
                in_features: k as usize,
                group_size: gs as usize,
                scheme_tag,
            };
            let packed = self.rt.marlin_cache.get_or_repack(
                &self.rt,
                &self.rt.pool,
                self.rt.device_id,
                key,
                dtype_code(sc_dtype)?,
                dtype_code(aux_dtype)?,
            )?;
            let split_k: u32 = if m <= 64 && k >= 2048 { 4 } else { 1 };
            let (a_p, c_p) = (cuda_ptr(a)?, cuda_ptr(out)?);
            let (adt, odt) = (dtype_code(a.dtype)?, dtype_code(out.dtype)?);
            let out_p = if split_k > 1 {
                self.rt
                    .marlin_cache
                    .splitk_workspace_ptr(&self.rt, (split_k as usize) * (m as usize) * (n as usize) * 4)?
            } else {
                c_p
            };
            let (pw_p, sf_p, of_p) = (
                packed.packed_u32.device_ptr_u64(0),
                packed.scales_f16.device_ptr_u64(0),
                packed.offsets_f16.device_ptr_u64(0),
            );
            let f = self.rt.func("quant_gemm_marlin_w4a16_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (n.div_ceil(64), m.div_ceil(32), split_k),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&a_p)
                    .arg(&pw_p)
                    .arg(&sf_p)
                    .arg(&of_p)
                    .arg(&out_p)
                    .arg(&m)
                    .arg(&n)
                    .arg(&k)
                    .arg(&gs)
                    .arg(&split_k)
                    .arg(&adt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda quant_gemm_marlin_w4a16: {e:?}")))?;

            if split_k > 1 {
                let f_red = self.rt.func("marlin_splitk_reduce_kernel")?;
                let total = m * n;
                let cfg_r = LaunchConfig {
                    grid_dim: (total.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f_red)
                        .arg(&out_p)
                        .arg(&c_p)
                        .arg(&m)
                        .arg(&n)
                        .arg(&split_k)
                        .arg(&odt)
                        .launch(cfg_r)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda marlin_splitk_reduce: {e:?}")))?;
            }
            Ok(())
        }

        fn try_cublaslt_dense_matmul(
            &self,
            a: &Tensor,
            b_t: &Tensor,
            out: &mut Tensor,
            m: usize,
            n: usize,
            k: usize,
        ) -> Result<bool> {
            let (lt_dt, dt_key) = match a.dtype {
                DType::F32 => (lt_sys::cudaDataType_t::CUDA_R_32F, 0i32),
                DType::F16 => (lt_sys::cudaDataType_t::CUDA_R_16F, 1i32),
                DType::BF16 => (lt_sys::cudaDataType_t::CUDA_R_16BF, 2i32),
                _ => return Ok(false),
            };
            self.rt
                .ctx
                .bind_to_thread()
                .map_err(|e| RinferError::BackendError(format!("cuda bind_to_thread: {e:?}")))?;

            let key = (dt_key, m, n, k);
            let ws_guard = self.rt.cublaslt_workspace.lock();
            let ws_size = ws_guard.len();
            let (desc, layout_a, layout_b, layout_c, algo) = {
                let mut cache = self.rt.lt_gemm_cache.lock();
                if let Some(plan) = cache.get(&key) {
                    (plan.desc, plan.layout_a, plan.layout_b, plan.layout_c, plan.algo)
                } else {
                    let desc_w = LtMatmulDesc(
                        lt_res::create_matmul_desc(
                            lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                            lt_sys::cudaDataType_t::CUDA_R_32F,
                        )
                        .map_err(|e| RinferError::BackendError(format!("cublasLt dense desc: {e:?}")))?,
                    );
                    let trans_t: i32 = 1;
                    let trans_n: i32 = 0;
                    let sm_cnt: i32 = self.rt.num_sms as i32;
                    unsafe {
                        let _ = lt_res::set_matmul_desc_attribute(
                            desc_w.0,
                            lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                            &trans_t as *const _ as *const _,
                            std::mem::size_of::<u32>(),
                        );
                        let _ = lt_res::set_matmul_desc_attribute(
                            desc_w.0,
                            lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                            &trans_n as *const _ as *const _,
                            std::mem::size_of::<u32>(),
                        );
                        let _ = lt_res::set_matmul_desc_attribute(
                            desc_w.0,
                            lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET,
                            &sm_cnt as *const _ as *const _,
                            std::mem::size_of::<i32>(),
                        );
                    }
                    let la_w = LtLayout(
                        lt_res::create_matrix_layout(lt_dt, k as u64, n as u64, k as i64)
                            .map_err(|e| RinferError::BackendError(format!("cublasLt layout A: {e:?}")))?,
                    );
                    let lb_w = LtLayout(
                        lt_res::create_matrix_layout(lt_dt, k as u64, m as u64, k as i64)
                            .map_err(|e| RinferError::BackendError(format!("cublasLt layout B: {e:?}")))?,
                    );
                    let lc_w = LtLayout(
                        lt_res::create_matrix_layout(lt_dt, n as u64, m as u64, n as i64)
                            .map_err(|e| RinferError::BackendError(format!("cublasLt layout C: {e:?}")))?,
                    );
                    let pref = LtPref(
                        lt_res::create_matmul_pref()
                            .map_err(|e| RinferError::BackendError(format!("cublasLt pref: {e:?}")))?,
                    );
                    unsafe {
                        let _ = lt_res::set_matmul_pref_attribute(
                            pref.0,
                            lt_sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                            &ws_size as *const usize as *const _,
                            std::mem::size_of::<usize>(),
                        );
                    }
                    let Ok(heur) = (unsafe {
                        lt_res::get_matmul_algo_heuristic(
                            self.rt.cublaslt_handle,
                            desc_w.0,
                            la_w.0,
                            lb_w.0,
                            lc_w.0,
                            lc_w.0,
                            pref.0,
                        )
                    }) else {
                        return Ok(false);
                    };
                    let plan = CachedLtGemmPlan {
                        desc: desc_w.0,
                        layout_a: la_w.0,
                        layout_b: lb_w.0,
                        layout_c: lc_w.0,
                        algo: heur.algo,
                    };
                    std::mem::forget(desc_w);
                    std::mem::forget(la_w);
                    std::mem::forget(lb_w);
                    std::mem::forget(lc_w);
                    cache.insert(key, plan);
                    let p = cache.get(&key).unwrap();
                    (p.desc, p.layout_a, p.layout_b, p.layout_c, p.algo)
                }
            };

            let a_p = cuda_ptr(a)?;
            let b_p = cuda_ptr(b_t)?;
            let c_p = cuda_ptr(out)?;
            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            let cu_stream = self.rt.stream.cu_stream() as *mut lt_sys::CUstream_st;
            let (ws_ptr, _ws_sync) = ws_guard.device_ptr(&self.rt.stream);
            let res = unsafe {
                lt_res::matmul(
                    self.rt.cublaslt_handle,
                    desc,
                    &alpha as *const f32 as *const _,
                    &beta as *const f32 as *const _,
                    b_p as *const _,
                    layout_a,
                    a_p as *const _,
                    layout_b,
                    c_p as *const _,
                    layout_c,
                    c_p as *mut _,
                    layout_c,
                    &algo,
                    ws_ptr as *mut _,
                    ws_size,
                    cu_stream,
                )
            };
            Ok(res.is_ok())
        }

        #[cfg(feature = "cuda13")]
        #[allow(clippy::too_many_arguments)]
        fn try_cublaslt_fp8_b128(
            &self,
            a_fp8_ptr: u64,
            a_scales_t_ptr: u64,
            w_fp8: &Tensor,
            w_scale_inv: &Tensor,
            out: &mut Tensor,
            m: usize,
            n: usize,
            k: usize,
        ) -> Result<bool> {
            use std::sync::atomic::Ordering;
            if !self.rt.lt_fp8_b128_supported.load(Ordering::Relaxed)
                || m < 16
                || (k & 511) != 0
                || (n & 127) != 0
                || w_scale_inv.dtype != DType::F32
            {
                return Ok(false);
            }
            let (out_lt_dt, out_key) = match out.dtype {
                DType::F32 => (lt_sys::cudaDataType_t::CUDA_R_32F, 0i32),
                DType::F16 => (lt_sys::cudaDataType_t::CUDA_R_16F, 1i32),
                DType::BF16 => (lt_sys::cudaDataType_t::CUDA_R_16BF, 2i32),
                _ => return Ok(false),
            };
            self.rt
                .ctx
                .bind_to_thread()
                .map_err(|e| RinferError::BackendError(format!("cuda bind_to_thread: {e:?}")))?;

            let w_p = cuda_ptr(w_fp8)?;
            let w_sc_ptr = cuda_ptr(w_scale_inv)?;
            let c_p = cuda_ptr(out)?;
            let key = (out_key, m, n, k);
            let ws_guard = self.rt.cublaslt_workspace.lock();
            let ws_size = ws_guard.len();
            let (desc, layout_a, layout_b, layout_c, algo) = {
                let mut cache = self.rt.lt_fp8_b128_cache.lock();
                if let Some(plan) = cache.get(&key) {
                    (plan.desc, plan.layout_a, plan.layout_b, plan.layout_c, plan.algo)
                } else {
                    let desc_w = LtMatmulDesc(
                        lt_res::create_matmul_desc(
                            lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                            lt_sys::cudaDataType_t::CUDA_R_32F,
                        )
                        .map_err(|e| RinferError::BackendError(format!("cublasLt fp8_b128 desc: {e:?}")))?,
                    );
                    let trans_t: i32 = 1;
                    let trans_n: i32 = 0;
                    let fast_accum: i8 = 1;
                    let sm_cnt: i32 = self.rt.num_sms as i32;
                    let a_sc_mode = lt_sys::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F;
                    let b_sc_mode = lt_sys::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F;
                    let set_ok = unsafe {
                        let _ = lt_res::set_matmul_desc_attribute(
                            desc_w.0,
                            lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                            &trans_t as *const _ as *const _,
                            std::mem::size_of::<u32>(),
                        );
                        let _ = lt_res::set_matmul_desc_attribute(
                            desc_w.0,
                            lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                            &trans_n as *const _ as *const _,
                            std::mem::size_of::<u32>(),
                        );
                        let _ = lt_res::set_matmul_desc_attribute(
                            desc_w.0,
                            lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                            &fast_accum as *const _ as *const _,
                            std::mem::size_of::<i8>(),
                        );
                        let _ = lt_res::set_matmul_desc_attribute(
                            desc_w.0,
                            lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET,
                            &sm_cnt as *const _ as *const _,
                            std::mem::size_of::<i32>(),
                        );
                        let r_a = lt_res::set_matmul_desc_attribute(
                            desc_w.0,
                            lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                            &a_sc_mode as *const _ as *const _,
                            std::mem::size_of::<lt_sys::cublasLtMatmulMatrixScale_t>(),
                        );
                        let r_b = lt_res::set_matmul_desc_attribute(
                            desc_w.0,
                            lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                            &b_sc_mode as *const _ as *const _,
                            std::mem::size_of::<lt_sys::cublasLtMatmulMatrixScale_t>(),
                        );
                        let _ = lt_res::set_matmul_desc_attribute(
                            desc_w.0,
                            lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                            &w_sc_ptr as *const u64 as *const _,
                            std::mem::size_of::<u64>(),
                        );
                        let _ = lt_res::set_matmul_desc_attribute(
                            desc_w.0,
                            lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                            &a_scales_t_ptr as *const u64 as *const _,
                            std::mem::size_of::<u64>(),
                        );
                        r_a.is_ok() && r_b.is_ok()
                    };
                    if !set_ok {
                        self.rt.lt_fp8_b128_supported.store(false, Ordering::Relaxed);
                        return Ok(false);
                    }
                    let la_w = LtLayout(
                        lt_res::create_matrix_layout(
                            lt_sys::cudaDataType_t::CUDA_R_8F_E4M3,
                            k as u64,
                            n as u64,
                            k as i64,
                        )
                        .map_err(|e| RinferError::BackendError(format!("cublasLt fp8_b128 layout A: {e:?}")))?,
                    );
                    let lb_w = LtLayout(
                        lt_res::create_matrix_layout(
                            lt_sys::cudaDataType_t::CUDA_R_8F_E4M3,
                            k as u64,
                            m as u64,
                            k as i64,
                        )
                        .map_err(|e| RinferError::BackendError(format!("cublasLt fp8_b128 layout B: {e:?}")))?,
                    );
                    let lc_w = LtLayout(
                        lt_res::create_matrix_layout(out_lt_dt, n as u64, m as u64, n as i64)
                            .map_err(|e| RinferError::BackendError(format!("cublasLt fp8_b128 layout C: {e:?}")))?,
                    );
                    let pref = LtPref(
                        lt_res::create_matmul_pref()
                            .map_err(|e| RinferError::BackendError(format!("cublasLt fp8_b128 pref: {e:?}")))?,
                    );
                    unsafe {
                        let _ = lt_res::set_matmul_pref_attribute(
                            pref.0,
                            lt_sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                            &ws_size as *const usize as *const _,
                            std::mem::size_of::<usize>(),
                        );
                    }
                    let Ok(heur) = (unsafe {
                        lt_res::get_matmul_algo_heuristic(
                            self.rt.cublaslt_handle,
                            desc_w.0,
                            la_w.0,
                            lb_w.0,
                            lc_w.0,
                            lc_w.0,
                            pref.0,
                        )
                    }) else {
                        self.rt.lt_fp8_b128_supported.store(false, Ordering::Relaxed);
                        return Ok(false);
                    };
                    let plan = CachedLtGemmPlan {
                        desc: desc_w.0,
                        layout_a: la_w.0,
                        layout_b: lb_w.0,
                        layout_c: lc_w.0,
                        algo: heur.algo,
                    };
                    std::mem::forget(desc_w);
                    std::mem::forget(la_w);
                    std::mem::forget(lb_w);
                    std::mem::forget(lc_w);
                    cache.insert(key, plan);
                    let p = cache.get(&key).unwrap();
                    (p.desc, p.layout_a, p.layout_b, p.layout_c, p.algo)
                }
            };

            unsafe {
                let _ = lt_res::set_matmul_desc_attribute(
                    desc,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                    &w_sc_ptr as *const u64 as *const _,
                    std::mem::size_of::<u64>(),
                );
                let _ = lt_res::set_matmul_desc_attribute(
                    desc,
                    lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                    &a_scales_t_ptr as *const u64 as *const _,
                    std::mem::size_of::<u64>(),
                );
            }
            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            let cu_stream = self.rt.stream.cu_stream() as *mut lt_sys::CUstream_st;
            let (ws_ptr, _ws_sync) = ws_guard.device_ptr(&self.rt.stream);
            let res = unsafe {
                lt_res::matmul(
                    self.rt.cublaslt_handle,
                    desc,
                    &alpha as *const f32 as *const _,
                    &beta as *const f32 as *const _,
                    w_p as *const _,
                    layout_a,
                    a_fp8_ptr as *const _,
                    layout_b,
                    c_p as *const _,
                    layout_c,
                    c_p as *mut _,
                    layout_c,
                    &algo,
                    ws_ptr as *mut _,
                    ws_size,
                    cu_stream,
                )
            };
            Ok(res.is_ok())
        }

        #[cfg(not(feature = "cuda13"))]
        #[allow(clippy::too_many_arguments)]
        fn try_cublaslt_fp8_b128(
            &self,
            _a_fp8_ptr: u64,
            _a_scales_t_ptr: u64,
            _w_fp8: &Tensor,
            _w_scale_inv: &Tensor,
            _out: &mut Tensor,
            _m: usize,
            _n: usize,
            _k: usize,
        ) -> Result<bool> {
            Ok(false)
        }
    }

    impl ComputeBackend for CudaBackend {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn device_id(&self) -> DeviceId {
            self.rt.device_id
        }

        fn name(&self) -> &'static str {
            "cuda (cublas + custom nvrtc kernels)"
        }

        fn total_memory_bytes(&self) -> usize {
            self.rt.ctx.total_mem().unwrap_or(0)
        }

        fn free_memory_bytes(&self) -> usize {
            self.rt.ctx.mem_get_info().map(|(f, _)| f).unwrap_or(0)
        }

        fn begin_step(&self) -> Result<()> {
            self.rt.begin_step()
        }

        fn end_step_and_sync(&self) -> Result<()> {
            self.rt.end_step_and_sync()
        }

        fn supports_async_steps(&self) -> bool {
            true
        }

        fn commit_step_async(&self) -> Result<Box<dyn StepHandle>> {
            match self.rt.commit_step_async()? {
                Some((ev, gen)) => Ok(Box::new(CudaStepHandle {
                    event: Some(ev),
                    gen,
                    rt: Arc::clone(&self.rt),
                })),
                None => Ok(Box::new(SyncStepHandle)),
            }
        }

        fn set_step_attention_hints(&self, hints: StepAttentionHints) {
            *self.rt.step_attn_hints.lock() = hints;
        }

        fn alloc(&self, shape: Shape, dtype: DType) -> Result<Tensor> {
            let len_bytes = shape.numel() * dtype.size_bytes();
            let buf = CudaBuffer::alloc(
                Arc::clone(&self.rt.stream),
                self.rt.device_id,
                len_bytes.max(4),
                Arc::clone(&self.rt.pool),
            )?;
            Tensor::from_buffer(DeviceBuffer::new(buf), shape, dtype)
        }

        fn alloc_zeros(&self, shape: Shape, dtype: DType) -> Result<Tensor> {
            let t = self.alloc(shape, dtype)?;
            let len = t.size_bytes();
            if len == 0 {
                return Ok(t);
            }
            let cb = t
                .buffer
                .downcast_ref::<CudaBuffer>()
                .ok_or_else(|| RinferError::BackendError("expected CudaBuffer".into()))?;
            let ptr = cb.device_ptr_u64(t.byte_offset);
            let mut view = unsafe { self.rt.stream.upgrade_device_ptr::<u8>(ptr, len) };
            let res = self.rt.stream.memset_zeros(&mut view);
            view.leak();
            res.map_err(|e| RinferError::BackendError(format!("cuda memset_zeros: {e:?}")))?;
            Ok(t)
        }

        fn from_host_bytes(&self, bytes: &[u8], shape: Shape, dtype: DType) -> Result<Tensor> {
            let expected = shape.numel() * dtype.size_bytes();
            if bytes.len() != expected {
                return Err(RinferError::ShapeMismatch(
                    "from_host_bytes length mismatch".into(),
                ));
            }
            let t = self.alloc(shape, dtype)?;
            if expected == 0 {
                return Ok(t);
            }
            let ptr = cuda_ptr(&t)?;
            let mut view = unsafe { self.rt.stream.upgrade_device_ptr::<u8>(ptr, expected) };
            let res = self.rt.stream.memcpy_htod(bytes, &mut view);
            view.leak();
            res.map_err(|e| RinferError::BackendError(format!("cuda memcpy_htod: {e:?}")))?;
            Ok(t)
        }

        fn copy_to_host(&self, tensor: &Tensor) -> Result<Vec<u8>> {
            let len = tensor.size_bytes();
            if len == 0 {
                return Ok(Vec::new());
            }
            let ptr = cuda_ptr(tensor)?;
            let view = unsafe {
                self.rt
                    .stream
                    .upgrade_device_ptr::<u8>(ptr, len)
            };
            let res = self.rt.stream.clone_dtoh(&view);
            view.leak();
            res.map_err(|e| RinferError::BackendError(format!("cuda clone_dtoh: {e:?}")))
        }

        fn copy_to_host_unsynced(&self, tensor: &Tensor) -> Result<Vec<u8>> {
            let len = tensor.size_bytes();
            if len == 0 {
                return Ok(Vec::new());
            }
            let ptr = cuda_ptr(tensor)?;
            let view = unsafe {
                self.rt
                    .d2h_stream
                    .upgrade_device_ptr::<u8>(ptr, len)
            };
            let res = self.rt.d2h_stream.clone_dtoh(&view);
            view.leak();
            res.map_err(|e| RinferError::BackendError(format!("cuda d2h_stream clone_dtoh: {e:?}")))
        }

        fn copy_tensor(&self, src: &Tensor, dst: &mut Tensor) -> Result<()> {
            let len = src.size_bytes();
            if len == 0 {
                return Ok(());
            }
            let s_ptr = cuda_ptr(src)?;
            let d_ptr = cuda_ptr(dst)?;
            let s_view = unsafe { self.rt.stream.upgrade_device_ptr::<u8>(s_ptr, len) };
            let mut d_view = unsafe { self.rt.stream.upgrade_device_ptr::<u8>(d_ptr, len) };
            let res = self.rt.stream.memcpy_dtod(&s_view, &mut d_view);
            s_view.leak();
            d_view.leak();
            res.map_err(|e| RinferError::BackendError(format!("cuda memcpy_dtod: {e:?}")))
        }

        fn embedding_gather(&self, table: &Tensor, token_ids: &Tensor, out: &mut Tensor) -> Result<()> {
            let num_tokens = token_ids.numel() as u32;
            let hidden = table.shape.dim(1)? as u32;
            if num_tokens == 0 {
                return Ok(());
            }
            let func = self.rt.func("embedding_gather_kernel")?;
            let tbl_p = cuda_ptr(table)?;
            let ids_p = cuda_ptr(token_ids)?;
            let out_p = cuda_ptr(out)?;
            let tbl_dt = dtype_code(table.dtype)?;
            let ids_dt = dtype_code(token_ids.dtype)?;
            let out_dt = dtype_code(out.dtype)?;
            let cfg = LaunchConfig {
                grid_dim: (hidden.div_ceil(16), num_tokens.div_ceil(16), 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&func)
                    .arg(&tbl_p)
                    .arg(&ids_p)
                    .arg(&out_p)
                    .arg(&num_tokens)
                    .arg(&hidden)
                    .arg(&tbl_dt)
                    .arg(&ids_dt)
                    .arg(&out_dt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("embedding_gather: {e:?}")))?;
            Ok(())
        }

        fn quant_embedding_gather(
            &self,
            table: &QuantizedTensor,
            token_ids: &Tensor,
            out: &mut Tensor,
        ) -> Result<()> {
            let num_tokens = token_ids.numel() as u32;
            let (_vocab, hidden_us) = table.dims();
            let hidden = hidden_us as u32;
            if num_tokens == 0 || hidden == 0 {
                return Ok(());
            }
            if let QuantizedTensor::AffineInt4 {
                qweight,
                scales,
                biases,
                group_size,
                ..
            } = table
            {
                let gs = *group_size as u32;
                let ng = hidden / gs;
                let qw_p = cuda_ptr(qweight)?;
                let sc_p = cuda_ptr(scales)?;
                let bi_p = cuda_ptr(biases)?;
                let ids_p = cuda_ptr(token_ids)?;
                let out_p = cuda_ptr(out)?;
                let ids_dt = dtype_code(token_ids.dtype)?;
                let sc_dt = dtype_code(scales.dtype)?;
                let bi_dt = dtype_code(biases.dtype)?;
                let out_dt = dtype_code(out.dtype)?;
                let f = self.rt.func("quant_embedding_gather_affine4")?;
                let cfg = LaunchConfig {
                    grid_dim: (ng, num_tokens, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&qw_p)
                        .arg(&sc_p)
                        .arg(&bi_p)
                        .arg(&ids_p)
                        .arg(&out_p)
                        .arg(&num_tokens)
                        .arg(&hidden)
                        .arg(&gs)
                        .arg(&ids_dt)
                        .arg(&sc_dt)
                        .arg(&bi_dt)
                        .arg(&out_dt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda quant_embedding_gather_affine4: {e:?}")))?;
                return Ok(());
            }
            let (kname, data_buf, block_sz) = match table {
                QuantizedTensor::GgufQ4_0 { data, .. } => ("quant_embedding_gather_q4_0", data, 32u32),
                QuantizedTensor::GgufQ4K { data, .. } => ("quant_embedding_gather_q4_k", data, 256u32),
                QuantizedTensor::GgufQ6K { data, .. } => ("quant_embedding_gather_q6_k", data, 256u32),
                QuantizedTensor::GgufQ8_0 { data, .. } => ("quant_embedding_gather_q8_0", data, 32u32),
                other => {
                    return Err(RinferError::Unsupported(format!(
                        "CUDA quant_embedding_gather unsupported for {:?}",
                        other.scheme()
                    )));
                }
            };
            let cb = data_buf
                .downcast_ref::<CudaBuffer>()
                .ok_or_else(|| RinferError::BackendError("expected CudaBuffer".into()))?;
            let tbl_p = cb.device_ptr_u64(0);
            let ids_p = cuda_ptr(token_ids)?;
            let out_p = cuda_ptr(out)?;
            let ids_dt = dtype_code(token_ids.dtype)?;
            let out_dt = dtype_code(out.dtype)?;
            let f = self.rt.func(kname)?;
            let cfg = LaunchConfig {
                grid_dim: (hidden / block_sz, num_tokens, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&tbl_p)
                    .arg(&ids_p)
                    .arg(&out_p)
                    .arg(&num_tokens)
                    .arg(&hidden)
                    .arg(&ids_dt)
                    .arg(&out_dt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda quant_embedding_gather: {e:?}")))?;
            Ok(())
        }

        fn matmul(&self, a: &Tensor, b_t: &Tensor, out: &mut Tensor) -> Result<()> {
            let m = a.shape.dim(0)?;
            let k = a.shape.dim(1)?;
            let n = b_t.shape.dim(0)?;
            if m == 0 || n == 0 || k == 0 {
                return Ok(());
            }
            if self.rt.sm_version >= 89
                && m >= 4
                && n >= 256
                && k >= 256
                && a.dtype == b_t.dtype
                && b_t.dtype == out.dtype
                && matches!(a.dtype, DType::BF16 | DType::F16)
            {
                if self.try_cublaslt_dense_matmul(a, b_t, out, m, n, k)? {
                    return Ok(());
                }
            }
            if m <= 8 || a.dtype != b_t.dtype || a.dtype != out.dtype {
                let a_p = cuda_ptr(a)?;
                let b_p = cuda_ptr(b_t)?;
                let c_p = cuda_ptr(out)?;
                let (mu, nu, ku) = (m as u32, n as u32, k as u32);
                let (adt, bdt, odt) = (
                    dtype_code(a.dtype)?,
                    dtype_code(b_t.dtype)?,
                    dtype_code(out.dtype)?,
                );
                let vec_ok = a.dtype == b_t.dtype
                    && a.dtype == out.dtype
                    && matches!(a.dtype, DType::F16 | DType::BF16)
                    && (k & 7) == 0
                    && ((a_p | b_p) & 15) == 0;
                if a.dtype == DType::F32
                    && b_t.dtype == DType::F32
                    && m == 1
                    && (k & 3) == 0
                    && ((a_p | b_p) & 15) == 0
                {
                    let func = self.rt.func("gemv_f32_vec4_splitk")?;
                    let cfg = LaunchConfig {
                        grid_dim: (nu, 1, 1),
                        block_dim: (32, 4, 1),
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&func)
                            .arg(&a_p)
                            .arg(&b_p)
                            .arg(&c_p)
                            .arg(&mu)
                            .arg(&nu)
                            .arg(&ku)
                            .arg(&odt)
                            .launch(cfg)
                    }
                    .map_err(|e| RinferError::BackendError(format!("CUDA gemv_f32_vec4_splitk: {e:?}")))?;
                    return Ok(());
                }
                if vec_ok && m == 1 && n < (self.rt.num_sms as usize) * 2 && k >= 1024 {
                    let sk = (self.rt.num_sms * 2)
                        .div_ceil(nu.max(1))
                        .min((ku / 512).max(1))
                        .min(8);
                    if sk > 1 {
                        if let Some(ref ws) = self.rt.ensure_fp8_splitk_ws(n)? {
                            let ws_ptr = ws.0.device_ptr(&self.rt.stream).0;
                            let fz = self.rt.func("fp8_zero_f32_kernel")?;
                            unsafe {
                                self.rt
                                    .stream
                                    .launch_builder(&fz)
                                    .arg(&ws_ptr)
                                    .arg(&nu)
                                    .launch(LaunchConfig {
                                        grid_dim: (nu.div_ceil(256), 1, 1),
                                        block_dim: (256, 1, 1),
                                        shared_mem_bytes: 0,
                                    })
                            }
                            .map_err(|e| RinferError::BackendError(format!("CUDA fp8_zero_f32: {e:?}")))?;

                            let fm = self.rt.func("gemv_vec8_m1_splitk_multi")?;
                            unsafe {
                                self.rt
                                    .stream
                                    .launch_builder(&fm)
                                    .arg(&a_p)
                                    .arg(&b_p)
                                    .arg(&ws_ptr)
                                    .arg(&mu)
                                    .arg(&nu)
                                    .arg(&ku)
                                    .arg(&sk)
                                    .arg(&adt)
                                    .arg(&bdt)
                                    .launch(LaunchConfig {
                                        grid_dim: (nu, sk, 1),
                                        block_dim: (32, 4, 1),
                                        shared_mem_bytes: 0,
                                    })
                            }
                            .map_err(|e| RinferError::BackendError(format!("CUDA gemv_vec8_m1_splitk_multi: {e:?}")))?;

                            let fc = self.rt.func("fp8_cast_f32_to_out_kernel")?;
                            unsafe {
                                self.rt
                                    .stream
                                    .launch_builder(&fc)
                                    .arg(&ws_ptr)
                                    .arg(&c_p)
                                    .arg(&nu)
                                    .arg(&odt)
                                    .launch(LaunchConfig {
                                        grid_dim: (nu.div_ceil(256), 1, 1),
                                        block_dim: (256, 1, 1),
                                        shared_mem_bytes: 0,
                                    })
                            }
                            .map_err(|e| RinferError::BackendError(format!("CUDA fp8_cast_f32_to_out: {e:?}")))?;
                            return Ok(());
                        }
                    }
                }
                let (kname, cfg) = if vec_ok && m == 1 {
                    if n <= 8192 && k >= 512 {
                        (
                            "gemv_vec8_m1_splitk",
                            LaunchConfig {
                                grid_dim: (nu, 1, 1),
                                block_dim: (32, 4, 1),
                                shared_mem_bytes: 0,
                            },
                        )
                    } else {
                        (
                            "gemv_vec8_m1_r2",
                            LaunchConfig {
                                grid_dim: (nu.div_ceil(8), 1, 1),
                                block_dim: (32, 4, 1),
                                shared_mem_bytes: 0,
                            },
                        )
                    }
                } else if vec_ok && (2..=8).contains(&m) {
                    if n <= 4096 && k >= 512 {
                        (
                            "gemv_vec8_batched_splitk",
                            LaunchConfig {
                                grid_dim: (nu, 1, 1),
                                block_dim: (32, 4, 1),
                                shared_mem_bytes: 0,
                            },
                        )
                    } else {
                        (
                            "gemv_vec8_batched",
                            LaunchConfig {
                                grid_dim: (nu.div_ceil(4), 1, 1),
                                block_dim: (32, 4, 1),
                                shared_mem_bytes: 0,
                            },
                        )
                    }
                } else {
                    let is_batched = (2..=8).contains(&m);
                    (
                        if is_batched { "gemv_batched" } else { "gemv_generic" },
                        LaunchConfig {
                            grid_dim: (nu.div_ceil(4), if is_batched { 1 } else { mu }, 1),
                            block_dim: (32, 4, 1),
                            shared_mem_bytes: 0,
                        },
                    )
                };
                let func = self.rt.func(kname)?;
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&func)
                        .arg(&a_p)
                        .arg(&b_p)
                        .arg(&c_p)
                        .arg(&mu)
                        .arg(&nu)
                        .arg(&ku)
                        .arg(&adt)
                        .arg(&bdt)
                        .arg(&odt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("gemv({kname}): {e:?}")))?;
                return Ok(());
            }

            if self.try_cublaslt_dense_matmul(a, b_t, out, m, n, k)? {
                return Ok(());
            }

            // Fallback to cuBLAS Tensor Core GemmEx for prefill / M > 8
            self.rt
                .ctx
                .bind_to_thread()
                .map_err(|e| RinferError::BackendError(format!("cuda bind_to_thread: {e:?}")))?;
            let dt = match a.dtype {
                DType::F32 => cublas_sys::cudaDataType_t::CUDA_R_32F,
                DType::F16 => cublas_sys::cudaDataType_t::CUDA_R_16F,
                DType::BF16 => cublas_sys::cudaDataType_t::CUDA_R_16BF,
                _ => unreachable!(),
            };
            let a_p = cuda_ptr(a)?;
            let b_p = cuda_ptr(b_t)?;
            let c_p = cuda_ptr(out)?;
            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            // Row-major C[m,n] = A[m,k] * B[n,k]^T  <==>  Col-major C^T[n,m] = B^T[n,k] * A^T[k,m]
            unsafe {
                cublas_res::gemm_ex(
                    *self.rt.blas.handle(),
                    cublas_sys::cublasOperation_t::CUBLAS_OP_T,
                    cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                    n as i32,
                    m as i32,
                    k as i32,
                    &alpha as *const f32 as *const _,
                    b_p as *const _,
                    dt,
                    k as i32,
                    a_p as *const _,
                    dt,
                    k as i32,
                    &beta as *const f32 as *const _,
                    c_p as *mut _,
                    dt,
                    n as i32,
                    cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            }
            .map_err(|e| RinferError::BackendError(format!("cublas gemm_ex: {e:?}")))?;
            Ok(())
        }

        fn quant_matmul(&self, a: &Tensor, w: &QuantizedTensor, out: &mut Tensor) -> Result<()> {
            let m = a.shape.dim(0)? as u32;
            let k = a.shape.dim(1)? as u32;
            let (n_us, _) = w.dims();
            let n = n_us as u32;
            if m == 0 || n == 0 || k == 0 {
                return Ok(());
            }
            let cfg_generic = LaunchConfig {
                grid_dim: (n.div_ceil(4), m, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            let cfg_batched = LaunchConfig {
                grid_dim: (n.div_ceil(4), 1, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            let cfg_m1_r2 = LaunchConfig {
                grid_dim: (n.div_ceil(8), 1, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            let cfg_gemm = LaunchConfig {
                grid_dim: (n.div_ceil(32), m.div_ceil(32), 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            let a_p = cuda_ptr(a)?;
            let c_p = cuda_ptr(out)?;
            let adt = dtype_code(a.dtype)?;
            let odt = dtype_code(out.dtype)?;

            match w {
                QuantizedTensor::GgufQ4_0 { data, .. } => {
                    let cb = data
                        .downcast_ref::<CudaBuffer>()
                        .ok_or_else(|| RinferError::BackendError("expected CudaBuffer".into()))?;
                    let w_p = cb.device_ptr_u64(0);
                    let (kname, cfg) = if m == 1 && (k % 32) == 0 {
                        ("quant_matmul_q4_0_m1", cfg_m1_r2)
                    } else if m <= 8 && (k % 32) == 0 {
                        ("quant_matmul_q4_0_batched", cfg_batched)
                    } else if m > 8 && (k % 32) == 0 {
                        ("quant_gemm_q4_0", cfg_gemm)
                    } else {
                        ("quant_matmul_q4_0", cfg_generic)
                    };
                    let f = self.rt.func(kname)?;
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f)
                            .arg(&a_p)
                            .arg(&w_p)
                            .arg(&c_p)
                            .arg(&m)
                            .arg(&n)
                            .arg(&k)
                            .arg(&adt)
                            .arg(&odt)
                            .launch(cfg)
                    }
                }
                QuantizedTensor::GgufQ4K { data, .. } => {
                    let cb = data
                        .downcast_ref::<CudaBuffer>()
                        .ok_or_else(|| RinferError::BackendError("expected CudaBuffer".into()))?;
                    let w_p = cb.device_ptr_u64(0);
                    let (kname, cfg) = if m == 1 && (k % 256) == 0 {
                        ("quant_matmul_q4_k_m1", cfg_m1_r2)
                    } else if m <= 8 && (k % 256) == 0 {
                        ("quant_matmul_q4_k_batched", cfg_batched)
                    } else if m > 8 && (k % 256) == 0 {
                        ("quant_gemm_q4_k", cfg_gemm)
                    } else {
                        ("quant_matmul_q4_k", cfg_generic)
                    };
                    let f = self.rt.func(kname)?;
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f)
                            .arg(&a_p)
                            .arg(&w_p)
                            .arg(&c_p)
                            .arg(&m)
                            .arg(&n)
                            .arg(&k)
                            .arg(&adt)
                            .arg(&odt)
                            .launch(cfg)
                    }
                }
                QuantizedTensor::GgufQ6K { data, .. } => {
                    let cb = data
                        .downcast_ref::<CudaBuffer>()
                        .ok_or_else(|| RinferError::BackendError("expected CudaBuffer".into()))?;
                    let w_p = cb.device_ptr_u64(0);
                    let (kname, cfg) = if m == 1 && (k % 256) == 0 {
                        ("quant_matmul_q6_k_m1", cfg_m1_r2)
                    } else if m <= 8 && (k % 256) == 0 {
                        ("quant_matmul_q6_k_batched", cfg_batched)
                    } else if m > 8 && (k % 256) == 0 {
                        ("quant_gemm_q6_k", cfg_gemm)
                    } else {
                        ("quant_matmul_q6_k", cfg_generic)
                    };
                    let f = self.rt.func(kname)?;
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f)
                            .arg(&a_p)
                            .arg(&w_p)
                            .arg(&c_p)
                            .arg(&m)
                            .arg(&n)
                            .arg(&k)
                            .arg(&adt)
                            .arg(&odt)
                            .launch(cfg)
                    }
                }
                QuantizedTensor::GgufQ8_0 { data, .. } => {
                    let cb = data
                        .downcast_ref::<CudaBuffer>()
                        .ok_or_else(|| RinferError::BackendError("expected CudaBuffer".into()))?;
                    let w_p = cb.device_ptr_u64(0);
                    let (kname, cfg) = if m == 1 && (k % 32) == 0 {
                        ("quant_matmul_q8_0_m1", cfg_m1_r2)
                    } else if m <= 8 && (k % 32) == 0 {
                        ("quant_matmul_q8_0_batched", cfg_batched)
                    } else if m > 8 && (k % 32) == 0 {
                        ("quant_gemm_q8_0", cfg_gemm)
                    } else {
                        ("quant_matmul_q8_0", cfg_generic)
                    };
                    let f = self.rt.func(kname)?;
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f)
                            .arg(&a_p)
                            .arg(&w_p)
                            .arg(&c_p)
                            .arg(&m)
                            .arg(&n)
                            .arg(&k)
                            .arg(&adt)
                            .arg(&odt)
                            .launch(cfg)
                    }
                }
                QuantizedTensor::AwqInt4 {
                    qweight,
                    qzeros,
                    scales,
                    group_size,
                    ..
                } => {
                    let gs = *group_size as u32;
                    let qw = cuda_ptr(qweight)?;
                    let qz = cuda_ptr(qzeros)?;
                    let sc = cuda_ptr(scales)?;
                    if self.rt.sm_version >= 80
                        && !self.rt.is_capturing()
                        && m > 8
                        && (k % 64) == 0
                        && (n % 64) == 0
                        && gs >= 32
                        && (gs % 32) == 0
                        && (k % gs) == 0
                    {
                        self.dispatch_marlin_w4a16(
                            a,
                            qweight,
                            scales,
                            qzeros,
                            m,
                            n,
                            k,
                            gs,
                            0,
                            out,
                        )?;
                        return Ok(());
                    }
                    let gs_ok = gs > 0 && (k % gs) == 0 && (n % 8) == 0;
                    let (kname, cfg) = if m == 1 && gs_ok {
                        (
                            "quant_matmul_awq_m1",
                            LaunchConfig {
                                grid_dim: ((n / 8).div_ceil(16), 1, 1),
                                block_dim: (16, 8, 1),
                                shared_mem_bytes: 0,
                            },
                        )
                    } else if m <= 8 && gs_ok {
                        (
                            "quant_matmul_awq_batched",
                            LaunchConfig {
                                grid_dim: ((n / 8).div_ceil(16), 1, 1),
                                block_dim: (16, 8, 1),
                                shared_mem_bytes: 0,
                            },
                        )
                    } else if m > 8 && (n % 8) == 0 && gs > 0 {
                        ("quant_gemm_awq", cfg_gemm)
                    } else {
                        ("quant_matmul_awq", cfg_generic)
                    };
                    let f = self.rt.func(kname)?;
                    let sdt = dtype_code(scales.dtype)?;
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f)
                            .arg(&a_p)
                            .arg(&qw)
                            .arg(&qz)
                            .arg(&sc)
                            .arg(&c_p)
                            .arg(&m)
                            .arg(&n)
                            .arg(&k)
                            .arg(&gs)
                            .arg(&adt)
                            .arg(&sdt)
                            .arg(&odt)
                            .launch(cfg)
                    }
                }
                QuantizedTensor::GptqInt4 {
                    qweight,
                    qzeros,
                    scales,
                    g_idx,
                    group_size,
                    ..
                } => {
                    let qw = cuda_ptr(qweight)?;
                    let qz = cuda_ptr(qzeros)?;
                    let sc = cuda_ptr(scales)?;
                    let gs = *group_size as u32;
                    if g_idx.is_none()
                        && self.rt.sm_version >= 80
                        && !self.rt.is_capturing()
                        && m > 8
                        && (k % 64) == 0
                        && (n % 64) == 0
                        && gs >= 32
                        && (gs % 32) == 0
                        && (k % gs) == 0
                    {
                        self.dispatch_marlin_w4a16(
                            a,
                            qweight,
                            scales,
                            qzeros,
                            m,
                            n,
                            k,
                            gs,
                            1,
                            out,
                        )?;
                        return Ok(());
                    }
                    let f = self.rt.func("quant_matmul_gptq")?;
                    let gi = match g_idx {
                        Some(t) => cuda_ptr(t)?,
                        None => 0u64,
                    };
                    let has_gi = g_idx.is_some() as u32;
                    let sdt = dtype_code(scales.dtype)?;
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f)
                            .arg(&a_p)
                            .arg(&qw)
                            .arg(&qz)
                            .arg(&sc)
                            .arg(&gi)
                            .arg(&c_p)
                            .arg(&m)
                            .arg(&n)
                            .arg(&k)
                            .arg(&gs)
                            .arg(&has_gi)
                            .arg(&adt)
                            .arg(&sdt)
                            .arg(&odt)
                            .launch(cfg_generic)
                    }
                }
                QuantizedTensor::Fp8E4M3 {
                    weight,
                    scale_inv,
                    block_size,
                    ..
                } => {
                    let wp = cuda_ptr(weight)?;
                    let sp = cuda_ptr(scale_inv)?;
                    let br = block_size[0] as u32;
                    let bc = block_size[1] as u32;
                    let sdt = dtype_code(scale_inv.dtype)?;
                    let b128_ok = br == 128
                        && bc == 128
                        && (k & 127) == 0
                        && ((a_p | wp) & 15) == 0;
                    let a_ws_opt = if m >= 2 && b128_ok && self.rt.sm_version >= 89 {
                        let sc_cols = k / 128;
                        self.rt.ensure_fp8_a_ws(
                            (m as usize) * (k as usize),
                            (m as usize) * (sc_cols as usize),
                        )?
                    } else {
                        None
                    };
                    if m == 1 && b128_ok {
                        if self.rt.sm_version >= 89 && n < self.rt.num_sms * 2 && k >= 1024 {
                            let sk = (self.rt.num_sms * 2)
                                .div_ceil(n.div_ceil(2).max(1))
                                .min(k / 128)
                                .min(8);
                            if sk > 1 {
                                if let Some(ref ws) = self.rt.ensure_fp8_splitk_ws(n as usize)? {
                                    let ws_ptr = ws.0.device_ptr(&self.rt.stream).0;
                                    let fz = self.rt.func("fp8_zero_f32_kernel")?;
                                    unsafe {
                                        self.rt
                                            .stream
                                            .launch_builder(&fz)
                                            .arg(&ws_ptr)
                                            .arg(&n)
                                            .launch(LaunchConfig {
                                                grid_dim: (n.div_ceil(256), 1, 1),
                                                block_dim: (256, 1, 1),
                                                shared_mem_bytes: 0,
                                            })
                                    }
                                    .map_err(|e| RinferError::BackendError(format!("cuda fp8_zero_f32: {e:?}")))?;

                                    let fs = self.rt.func("quant_matmul_fp8_vec1_b128_splitk")?;
                                    unsafe {
                                        self.rt
                                            .stream
                                            .launch_builder(&fs)
                                            .arg(&a_p)
                                            .arg(&wp)
                                            .arg(&sp)
                                            .arg(&ws_ptr)
                                            .arg(&n)
                                            .arg(&k)
                                            .arg(&sk)
                                            .arg(&adt)
                                            .arg(&sdt)
                                            .launch(LaunchConfig {
                                                grid_dim: (n.div_ceil(2), sk, 1),
                                                block_dim: (32, 4, 1),
                                                shared_mem_bytes: 0,
                                            })
                                    }
                                    .map_err(|e| RinferError::BackendError(format!("cuda quant_matmul_fp8_vec1_b128_splitk: {e:?}")))?;

                                    let fc = self.rt.func("fp8_cast_f32_to_out_kernel")?;
                                    unsafe {
                                        self.rt
                                            .stream
                                            .launch_builder(&fc)
                                            .arg(&ws_ptr)
                                            .arg(&c_p)
                                            .arg(&n)
                                            .arg(&odt)
                                            .launch(LaunchConfig {
                                                grid_dim: (n.div_ceil(256), 1, 1),
                                                block_dim: (256, 1, 1),
                                                shared_mem_bytes: 0,
                                            })
                                    }
                                    .map_err(|e| RinferError::BackendError(format!("cuda fp8_cast_f32_to_out: {e:?}")))?;
                                    return Ok(());
                                }
                            }
                        }
                        let (kname, grid_x) = if self.rt.sm_version >= 89 && (n & 1) == 0 && n >= 4096 {
                            ("quant_matmul_fp8_vec1_b128_1w_r2", n.div_ceil(8))
                        } else if self.rt.sm_version >= 89 {
                            ("quant_matmul_fp8_vec1_b128_4w_r2", n.div_ceil(2))
                        } else if n <= 16384 {
                            ("quant_matmul_fp8_vec1_b128_4w", n)
                        } else {
                            ("quant_matmul_fp8_vec1_b128_1w", n.div_ceil(4))
                        };
                        let f = self.rt.func(kname)?;
                        let cfg = LaunchConfig {
                            grid_dim: (grid_x, 1, 1),
                            block_dim: (32, 4, 1),
                            shared_mem_bytes: 0,
                        };
                        unsafe {
                            self.rt
                                .stream
                                .launch_builder(&f)
                                .arg(&a_p)
                                .arg(&wp)
                                .arg(&sp)
                                .arg(&c_p)
                                .arg(&n)
                                .arg(&k)
                                .arg(&adt)
                                .arg(&sdt)
                                .arg(&odt)
                                .launch(cfg)
                        }
                    } else if let Some(ref a_ws) = a_ws_opt {
                        let sc_cols = k / 128;
                        let aq_ptr = a_ws.a_q.device_ptr(&self.rt.stream).0;
                        let asc_ptr = a_ws.a_scales.device_ptr(&self.rt.stream).0;
                        let try_lt_b128 = cfg!(feature = "cuda13")
                            && self.rt.lt_fp8_b128_supported.load(std::sync::atomic::Ordering::Relaxed)
                            && m >= 16
                            && (k & 511) == 0
                            && (n & 127) == 0
                            && scale_inv.dtype == DType::F32;
                        let asc_t_ptr: u64 = if try_lt_b128 {
                            a_ws.a_scales_t.device_ptr(&self.rt.stream).0
                        } else {
                            0
                        };
                        let fq = self.rt.func("quantize_a_fp8_b128_kernel")?;
                        unsafe {
                            self.rt
                                .stream
                                .launch_builder(&fq)
                                .arg(&a_p)
                                .arg(&aq_ptr)
                                .arg(&asc_ptr)
                                .arg(&asc_t_ptr)
                                .arg(&m)
                                .arg(&k)
                                .arg(&adt)
                                .launch(LaunchConfig {
                                    grid_dim: (sc_cols, m, 1),
                                    block_dim: (32, 1, 1),
                                    shared_mem_bytes: 0,
                                })
                        }
                        .map_err(|e| RinferError::BackendError(format!("cuda quantize_a_fp8_b128: {e:?}")))?;

                        if try_lt_b128
                            && self.try_cublaslt_fp8_b128(
                                aq_ptr,
                                asc_t_ptr,
                                weight,
                                scale_inv,
                                out,
                                m as usize,
                                n as usize,
                                k as usize,
                            )?
                        {
                            return Ok(());
                        }

                        let use_wgmma = self.rt.has_sm90a
                            && m >= 32
                            && std::env::var("RINFER_DISABLE_WGMMA").as_deref() != Ok("1");
                        let (kname, n_tiles, m_tiles, want_sk, block_warps) = if use_wgmma {
                            let n_tiles = n.div_ceil(64);
                            let m_tiles = m.div_ceil(64);
                            let total_tiles = n_tiles * m_tiles;
                            let sk = if total_tiles < self.rt.num_sms {
                                self.rt.num_sms.div_ceil(total_tiles.max(1)).min(4)
                            } else {
                                1
                            };
                            (
                                "quant_gemm_fp8_wgmma_sm90",
                                n_tiles,
                                m_tiles,
                                sk.min(sc_cols).max(1),
                                4u32,
                            )
                        } else if m <= 16 {
                            let n_tiles = n.div_ceil(64);
                            let target_ctas = self.rt.num_sms * 2;
                            let target_sk = if n_tiles < target_ctas {
                                target_ctas.div_ceil(n_tiles.max(1))
                            } else {
                                1
                            };
                            let sk = if target_sk > 4 {
                                8
                            } else if target_sk > 1 {
                                4
                            } else {
                                1
                            };
                            (
                                "quant_gemm_fp8_tc_sm89_small_m_splitk",
                                n_tiles,
                                1u32,
                                sk.min(sc_cols).max(1),
                                4u32,
                            )
                        } else if m >= 256 {
                            let n_tiles = n.div_ceil(128);
                            let m_tiles = m.div_ceil(128);
                            let total_tiles = n_tiles * m_tiles;
                            let target_ctas = self.rt.num_sms;
                            let target_sk = if total_tiles < target_ctas {
                                target_ctas.div_ceil(total_tiles.max(1))
                            } else {
                                1
                            };
                            let sk = if target_sk > 2 {
                                4
                            } else if target_sk > 1 {
                                2
                            } else {
                                1
                            };
                            (
                                "quant_gemm_fp8_tc_sm89_128x128",
                                n_tiles,
                                m_tiles,
                                sk.min(sc_cols).max(1),
                                8u32,
                            )
                        } else {
                            let n_tiles = n.div_ceil(64);
                            let use_bm32 = m <= 48;
                            let bm = if use_bm32 { 32u32 } else { 64u32 };
                            let mt = m.div_ceil(bm);
                            let total_tiles = n_tiles * mt;
                            let target_ctas = self.rt.num_sms;
                            let target_sk = if total_tiles < target_ctas {
                                target_ctas.div_ceil(total_tiles.max(1))
                            } else {
                                1
                            };
                            let sk = if target_sk > 2 {
                                4
                            } else if target_sk > 1 {
                                2
                            } else {
                                1
                            };
                            (
                                if use_bm32 {
                                    "quant_gemm_fp8_tc_sm89_bm32"
                                } else {
                                    "quant_gemm_fp8_tc_sm89"
                                },
                                n_tiles,
                                mt,
                                sk.min(sc_cols).max(1),
                                4u32,
                            )
                        };

                        let ws_guard = if want_sk > 1 {
                            self.rt.ensure_fp8_splitk_ws((m as usize) * (n as usize))?
                        } else {
                            None
                        };
                        let f = self.rt.func(kname)?;
                        if let Some(ref ws) = ws_guard {
                            let ws_ptr = ws.0.device_ptr(&self.rt.stream).0;
                            let total = m * n;
                            let fz = self.rt.func("fp8_zero_f32_kernel")?;
                            unsafe {
                                self.rt
                                    .stream
                                    .launch_builder(&fz)
                                    .arg(&ws_ptr)
                                    .arg(&total)
                                    .launch(LaunchConfig {
                                        grid_dim: (total.div_ceil(256), 1, 1),
                                        block_dim: (256, 1, 1),
                                        shared_mem_bytes: 0,
                                    })
                            }
                            .map_err(|e| RinferError::BackendError(format!("cuda fp8_zero_f32: {e:?}")))?;

                            unsafe {
                                self.rt
                                    .stream
                                    .launch_builder(&f)
                                    .arg(&aq_ptr)
                                    .arg(&asc_ptr)
                                    .arg(&wp)
                                    .arg(&sp)
                                    .arg(&ws_ptr)
                                    .arg(&c_p)
                                    .arg(&m)
                                    .arg(&n)
                                    .arg(&k)
                                    .arg(&want_sk)
                                    .arg(&sdt)
                                    .arg(&odt)
                                    .launch(LaunchConfig {
                                        grid_dim: (n_tiles, m_tiles, want_sk),
                                        block_dim: (32, block_warps, 1),
                                        shared_mem_bytes: 0,
                                    })
                            }
                            .map_err(|e| RinferError::BackendError(format!("cuda {kname}: {e:?}")))?;

                            let fc = self.rt.func("fp8_cast_f32_to_out_kernel")?;
                            unsafe {
                                self.rt
                                    .stream
                                    .launch_builder(&fc)
                                    .arg(&ws_ptr)
                                    .arg(&c_p)
                                    .arg(&total)
                                    .arg(&odt)
                                    .launch(LaunchConfig {
                                        grid_dim: (total.div_ceil(256), 1, 1),
                                        block_dim: (256, 1, 1),
                                        shared_mem_bytes: 0,
                                    })
                            }
                        } else {
                            let sk1: u32 = 1;
                            let ws_null: u64 = 0;
                            unsafe {
                                self.rt
                                    .stream
                                    .launch_builder(&f)
                                    .arg(&aq_ptr)
                                    .arg(&asc_ptr)
                                    .arg(&wp)
                                    .arg(&sp)
                                    .arg(&ws_null)
                                    .arg(&c_p)
                                    .arg(&m)
                                    .arg(&n)
                                    .arg(&k)
                                    .arg(&sk1)
                                    .arg(&sdt)
                                    .arg(&odt)
                                    .launch(LaunchConfig {
                                        grid_dim: (n_tiles, m_tiles, 1),
                                        block_dim: (32, block_warps, 1),
                                        shared_mem_bytes: 0,
                                    })
                            }
                        }
                    } else if (2..=8).contains(&m) && b128_ok {
                        let (kname, grid_x) = if n <= 16384 {
                            ("quant_matmul_fp8_vec_m_b128_4w", n)
                        } else {
                            ("quant_matmul_fp8_vec_m_b128_1w", n.div_ceil(4))
                        };
                        let f = self.rt.func(kname)?;
                        let cfg = LaunchConfig {
                            grid_dim: (grid_x, 1, 1),
                            block_dim: (32, 4, 1),
                            shared_mem_bytes: 0,
                        };
                        unsafe {
                            self.rt
                                .stream
                                .launch_builder(&f)
                                .arg(&a_p)
                                .arg(&wp)
                                .arg(&sp)
                                .arg(&c_p)
                                .arg(&m)
                                .arg(&n)
                                .arg(&k)
                                .arg(&adt)
                                .arg(&sdt)
                                .arg(&odt)
                                .launch(cfg)
                        }
                    } else if b128_ok && self.rt.sm_version >= 80 && m <= 16 {
                        let f = self.rt.func("quant_gemm_fp8_tc_small_m")?;
                        let cfg = LaunchConfig {
                            grid_dim: (n.div_ceil(64), 1, 1),
                            block_dim: (32, 4, 1),
                            shared_mem_bytes: 0,
                        };
                        unsafe {
                            self.rt
                                .stream
                                .launch_builder(&f)
                                .arg(&a_p)
                                .arg(&wp)
                                .arg(&sp)
                                .arg(&c_p)
                                .arg(&m)
                                .arg(&n)
                                .arg(&k)
                                .arg(&adt)
                                .arg(&sdt)
                                .arg(&odt)
                                .launch(cfg)
                        }
                    } else if b128_ok && self.rt.sm_version >= 80 {
                        let f = self.rt.func("quant_gemm_fp8_tc")?;
                        let cfg = LaunchConfig {
                            grid_dim: (n.div_ceil(64), m.div_ceil(64), 1),
                            block_dim: (32, 4, 1),
                            shared_mem_bytes: 0,
                        };
                        unsafe {
                            self.rt
                                .stream
                                .launch_builder(&f)
                                .arg(&a_p)
                                .arg(&wp)
                                .arg(&sp)
                                .arg(&c_p)
                                .arg(&m)
                                .arg(&n)
                                .arg(&k)
                                .arg(&adt)
                                .arg(&sdt)
                                .arg(&odt)
                                .launch(cfg)
                        }
                    } else {
                        let (kname, cfg) = if m == 1 {
                            (
                                "quant_matmul_fp8_vec1",
                                LaunchConfig {
                                    grid_dim: (n.div_ceil(16), 1, 1),
                                    block_dim: (32, 4, 1),
                                    shared_mem_bytes: 0,
                                },
                            )
                        } else if m <= 8 {
                            ("quant_matmul_fp8_batched", cfg_batched)
                        } else {
                            ("quant_gemm_fp8", cfg_gemm)
                        };
                        let f = self.rt.func(kname)?;
                        let se = scale_inv.numel() as u32;
                        unsafe {
                            self.rt
                                .stream
                                .launch_builder(&f)
                                .arg(&a_p)
                                .arg(&wp)
                                .arg(&sp)
                                .arg(&c_p)
                                .arg(&m)
                                .arg(&n)
                                .arg(&k)
                                .arg(&br)
                                .arg(&bc)
                                .arg(&se)
                                .arg(&adt)
                                .arg(&sdt)
                                .arg(&odt)
                                .launch(cfg)
                        }
                    }
                }
                QuantizedTensor::MxFp4 { blocks, scales, .. } => {
                    let (kname, cfg) = if m == 1 && (k % 32) == 0 {
                        ("quant_matmul_mxfp4_m1", cfg_m1_r2)
                    } else if m <= 8 && (k % 32) == 0 {
                        ("quant_matmul_mxfp4_batched", cfg_batched)
                    } else if m > 8 && (k % 32) == 0 {
                        ("quant_gemm_mxfp4", cfg_gemm)
                    } else {
                        ("quant_matmul_mxfp4", cfg_generic)
                    };
                    let f = self.rt.func(kname)?;
                    let bp = cuda_ptr(blocks)?;
                    let sp = cuda_ptr(scales)?;
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f)
                            .arg(&a_p)
                            .arg(&bp)
                            .arg(&sp)
                            .arg(&c_p)
                            .arg(&m)
                            .arg(&n)
                            .arg(&k)
                            .arg(&adt)
                            .arg(&odt)
                            .launch(cfg)
                    }
                }
                QuantizedTensor::NvFp4 {
                    qdata,
                    block_scales,
                    tensor_scale,
                    ..
                } => {
                    let (kname, cfg) = if m <= 8 && (k % 16) == 0 {
                        ("quant_matmul_nvfp4_gemv", cfg_batched)
                    } else if m > 8 && (k % 32) == 0 {
                        ("quant_gemm_nvfp4_tc", cfg_gemm)
                    } else {
                        ("quant_matmul_nvfp4", cfg_generic)
                    };
                    let f = self.rt.func(kname)?;
                    let qdp = cuda_ptr(qdata)?;
                    let scp = cuda_ptr(block_scales)?;
                    let ts = *tensor_scale;
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f)
                            .arg(&a_p)
                            .arg(&qdp)
                            .arg(&scp)
                            .arg(&c_p)
                            .arg(&m)
                            .arg(&n)
                            .arg(&k)
                            .arg(&ts)
                            .arg(&adt)
                            .arg(&odt)
                            .launch(cfg)
                    }
                }
                QuantizedTensor::AffineInt4 {
                    qweight,
                    scales,
                    biases,
                    group_size,
                    ..
                } => {
                    let gs = *group_size as u32;
                    let qp = cuda_ptr(qweight)?;
                    let sp = cuda_ptr(scales)?;
                    let bp = cuda_ptr(biases)?;
                    if self.rt.sm_version >= 80
                        && !self.rt.is_capturing()
                        && m > 8
                        && (k % 64) == 0
                        && (n % 64) == 0
                        && gs >= 32
                        && (gs % 32) == 0
                        && (k % gs) == 0
                    {
                        self.dispatch_marlin_w4a16(
                            a,
                            qweight,
                            scales,
                            biases,
                            m,
                            n,
                            k,
                            gs,
                            2,
                            out,
                        )?;
                        return Ok(());
                    }
                    let gs_ok = gs >= 32 && (gs % 32) == 0 && (k % gs) == 0;
                    let (kname, cfg) = if m == 1 && gs_ok {
                        ("quant_matmul_affine4_m1", cfg_m1_r2)
                    } else if m <= 8 && gs_ok {
                        ("quant_matmul_affine4_batched", cfg_batched)
                    } else if m > 8 && gs_ok {
                        ("quant_gemm_affine4", cfg_gemm)
                    } else {
                        ("quant_matmul_affine4", cfg_generic)
                    };
                    let f = self.rt.func(kname)?;
                    let sdt = dtype_code(scales.dtype)?;
                    let bdt = dtype_code(biases.dtype)?;
                    if m == 1 && gs_ok {
                        unsafe {
                            self.rt
                                .stream
                                .launch_builder(&f)
                                .arg(&a_p)
                                .arg(&qp)
                                .arg(&sp)
                                .arg(&bp)
                                .arg(&c_p)
                                .arg(&n)
                                .arg(&k)
                                .arg(&gs)
                                .arg(&adt)
                                .arg(&sdt)
                                .arg(&bdt)
                                .arg(&odt)
                                .launch(cfg)
                        }
                    } else {
                        unsafe {
                            self.rt
                                .stream
                                .launch_builder(&f)
                                .arg(&a_p)
                                .arg(&qp)
                                .arg(&sp)
                                .arg(&bp)
                                .arg(&c_p)
                                .arg(&m)
                                .arg(&n)
                                .arg(&k)
                                .arg(&gs)
                                .arg(&adt)
                                .arg(&sdt)
                                .arg(&bdt)
                                .arg(&odt)
                                .launch(cfg)
                        }
                    }
                }
            }
            .map_err(|e| RinferError::BackendError(format!("cuda quant_matmul: {e:?}")))?;
            Ok(())
        }

        fn rmsnorm(
            &self,
            x: &Tensor,
            weight: &Tensor,
            eps: f32,
            offset: f32,
            out: &mut Tensor,
        ) -> Result<()> {
            let hidden = x.shape.dim(x.shape.rank() - 1)? as u32;
            let rows = if hidden == 0 { 0 } else { (x.numel() / hidden as usize) as u32 };
            if rows == 0 || hidden == 0 {
                return Ok(());
            }
            let f = self.rt.func("rmsnorm_kernel")?;
            let (xp, wp, op) = (cuda_ptr(x)?, cuda_ptr(weight)?, cuda_ptr(out)?);
            let (xdt, wdt, odt) = (
                dtype_code(x.dtype)?,
                dtype_code(weight.dtype)?,
                dtype_code(out.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (rows, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&wp)
                    .arg(&op)
                    .arg(&rows)
                    .arg(&hidden)
                    .arg(&eps)
                    .arg(&offset)
                    .arg(&xdt)
                    .arg(&wdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda rmsnorm: {e:?}")))?;
            Ok(())
        }

        fn add_rmsnorm(
            &self,
            x: &mut Tensor,
            residual: &Tensor,
            weight: &Tensor,
            eps: f32,
            offset: f32,
            norm_out: &mut Tensor,
        ) -> Result<()> {
            let hidden = x.shape.dim(x.shape.rank() - 1)? as u32;
            let rows = if hidden == 0 { 0 } else { (x.numel() / hidden as usize) as u32 };
            if rows == 0 || hidden == 0 {
                return Ok(());
            }
            let f = self.rt.func("add_rmsnorm_kernel")?;
            let (xp, rp, wp, op) = (
                cuda_ptr(x)?,
                cuda_ptr(residual)?,
                cuda_ptr(weight)?,
                cuda_ptr(norm_out)?,
            );
            let (xdt, rdt, wdt, odt) = (
                dtype_code(x.dtype)?,
                dtype_code(residual.dtype)?,
                dtype_code(weight.dtype)?,
                dtype_code(norm_out.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (rows, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&rp)
                    .arg(&wp)
                    .arg(&op)
                    .arg(&rows)
                    .arg(&hidden)
                    .arg(&eps)
                    .arg(&offset)
                    .arg(&xdt)
                    .arg(&rdt)
                    .arg(&wdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda add_rmsnorm: {e:?}")))?;
            Ok(())
        }

        fn qk_norm_rope(
            &self,
            q: &mut Tensor,
            k: &mut Tensor,
            q_norm: Option<&Tensor>,
            k_norm: Option<&Tensor>,
            positions: &Tensor,
            rope: &RopeConfig,
            eps: f32,
        ) -> Result<()> {
            let t = q.shape.dim(0)? as u32;
            let hq = q.shape.dim(1)? as u32;
            let d = q.shape.dim(2)? as u32;
            let hk = k.shape.dim(1)? as u32;
            if t == 0 || d == 0 {
                return Ok(());
            }
            let rot = rope.rotary_dim as u32;
            let style = match rope.style {
                RopeStyle::NeoX => 0u32,
                RopeStyle::GptJ => 1u32,
            };
            let (
                scaling_kind,
                factor,
                low_freq_factor,
                high_freq_factor,
                orig_max_pos,
                beta_fast,
                beta_slow,
                attn_factor,
            ) = match &rope.scaling {
                rinfer_core::RopeScaling::None | rinfer_core::RopeScaling::MRope { .. } => {
                    (0u32, 1.0f32, 1.0f32, 4.0f32, 8192.0f32, 32.0f32, 1.0f32, 1.0f32)
                }
                rinfer_core::RopeScaling::Linear { factor } => {
                    (1u32, *factor, 1.0f32, 4.0f32, 8192.0f32, 32.0f32, 1.0f32, 1.0f32)
                }
                rinfer_core::RopeScaling::Llama3 {
                    factor,
                    low_freq_factor,
                    high_freq_factor,
                    original_max_position_embeddings,
                } => (
                    2u32,
                    *factor,
                    *low_freq_factor,
                    *high_freq_factor,
                    *original_max_position_embeddings as f32,
                    32.0f32,
                    1.0f32,
                    1.0f32,
                ),
                rinfer_core::RopeScaling::YaRN {
                    factor,
                    original_max_position_embeddings,
                    beta_fast,
                    beta_slow,
                    attention_factor,
                } => (
                    3u32,
                    *factor,
                    1.0f32,
                    4.0f32,
                    *original_max_position_embeddings as f32,
                    *beta_fast,
                    *beta_slow,
                    *attention_factor,
                ),
            };
            let f = self.rt.func("qk_norm_rope_kernel")?;
            let pos_p = cuda_ptr(positions)?;
            let pos_dt = dtype_code(positions.dtype)?;

            for (ten, heads, norm) in [(q, hq, q_norm), (k, hk, k_norm)] {
                if heads == 0 {
                    continue;
                }
                let xp = cuda_ptr(ten)?;
                let np = match norm {
                    Some(n) => cuda_ptr(n)?,
                    None => 0u64,
                };
                let has_norm = norm.is_some() as u32;
                let xdt = dtype_code(ten.dtype)?;
                let ndt = norm.map(|n| dtype_code(n.dtype)).transpose()?.unwrap_or(0);
                let cfg = LaunchConfig {
                    grid_dim: (heads, t, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&xp)
                        .arg(&np)
                        .arg(&pos_p)
                        .arg(&t)
                        .arg(&heads)
                        .arg(&d)
                        .arg(&rot)
                        .arg(&rope.theta)
                        .arg(&eps)
                        .arg(&style)
                        .arg(&has_norm)
                        .arg(&xdt)
                        .arg(&ndt)
                        .arg(&pos_dt)
                        .arg(&scaling_kind)
                        .arg(&factor)
                        .arg(&low_freq_factor)
                        .arg(&high_freq_factor)
                        .arg(&orig_max_pos)
                        .arg(&beta_fast)
                        .arg(&beta_slow)
                        .arg(&attn_factor)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda qk_norm_rope: {e:?}")))?;
            }
            Ok(())
        }

        fn mrope(
            &self,
            q: &mut Tensor,
            k: &mut Tensor,
            q_norm: Option<&Tensor>,
            k_norm: Option<&Tensor>,
            positions_3d: &Tensor,
            rope: &RopeConfig,
            eps: f32,
        ) -> Result<()> {
            let t = q.shape.dim(0)? as u32;
            let hq = q.shape.dim(1)? as u32;
            let d = q.shape.dim(2)? as u32;
            let hk = k.shape.dim(1)? as u32;
            if t == 0 || d == 0 {
                return Ok(());
            }
            let rot = rope.rotary_dim as u32;
            let (sec0, sec1, inter) = match rope.scaling {
                rinfer_core::RopeScaling::MRope {
                    sections,
                    interleaved,
                } => (sections[0] as u32, sections[1] as u32, interleaved as u32),
                _ => (16, 24, 0),
            };
            let f = self.rt.func("mrope_kernel")?;
            let pos_p = cuda_ptr(positions_3d)?;
            let pos_dt = dtype_code(positions_3d.dtype)?;

            for (ten, heads, norm) in [(q, hq, q_norm), (k, hk, k_norm)] {
                let xp = cuda_ptr(ten)?;
                let np = norm.map(cuda_ptr).transpose()?.unwrap_or(0);
                let has_norm = norm.is_some() as u32;
                let xdt = dtype_code(ten.dtype)?;
                let ndt = norm.map(|n| dtype_code(n.dtype)).transpose()?.unwrap_or(0);
                let cfg = LaunchConfig {
                    grid_dim: (heads, t, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&xp)
                        .arg(&np)
                        .arg(&pos_p)
                        .arg(&t)
                        .arg(&heads)
                        .arg(&d)
                        .arg(&rot)
                        .arg(&rope.theta)
                        .arg(&eps)
                        .arg(&sec0)
                        .arg(&sec1)
                        .arg(&inter)
                        .arg(&has_norm)
                        .arg(&xdt)
                        .arg(&ndt)
                        .arg(&pos_dt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda mrope: {e:?}")))?;
            }
            Ok(())
        }

        fn fused_qkv_norm_rope_cache(
            &self,
            qkv: &Tensor,
            q_norm_w: Option<&Tensor>,
            k_norm_w: Option<&Tensor>,
            positions: &Tensor,
            slot_mapping: &Tensor,
            rope_cfg: &RopeConfig,
            rms_eps: f32,
            attn_temp_tuning: Option<(f32, f32)>,
            kv_scale: Option<(f32, f32)>,
            num_q_heads: usize,
            num_kv_heads: usize,
            head_dim: usize,
            q_out: &mut Tensor,
            k_cache: &mut Tensor,
            v_cache: &mut Tensor,
        ) -> Result<()> {
            let t = qkv.shape.dim(0)? as u32;
            if t == 0 || head_dim == 0 {
                return Ok(());
            }
            let hq = num_q_heads as u32;
            let hkv = num_kv_heads as u32;
            let d = head_dim as u32;
            let rot = rope_cfg.rotary_dim as u32;
            let block_size = k_cache.shape.dim(2)? as u32;
            let style = match rope_cfg.style {
                RopeStyle::NeoX => 0u32,
                RopeStyle::GptJ => 1u32,
            };
            let (
                scaling_kind,
                factor,
                low_freq_factor,
                high_freq_factor,
                orig_max_pos,
                beta_fast,
                beta_slow,
                attn_factor,
            ) = match &rope_cfg.scaling {
                rinfer_core::RopeScaling::None | rinfer_core::RopeScaling::MRope { .. } => {
                    (0u32, 1.0f32, 1.0f32, 4.0f32, 8192.0f32, 32.0f32, 1.0f32, 1.0f32)
                }
                rinfer_core::RopeScaling::Linear { factor } => {
                    (1u32, *factor, 1.0f32, 4.0f32, 8192.0f32, 32.0f32, 1.0f32, 1.0f32)
                }
                rinfer_core::RopeScaling::Llama3 {
                    factor,
                    low_freq_factor,
                    high_freq_factor,
                    original_max_position_embeddings,
                } => (
                    2u32,
                    *factor,
                    *low_freq_factor,
                    *high_freq_factor,
                    *original_max_position_embeddings as f32,
                    32.0f32,
                    1.0f32,
                    1.0f32,
                ),
                rinfer_core::RopeScaling::YaRN {
                    factor,
                    original_max_position_embeddings,
                    beta_fast,
                    beta_slow,
                    attention_factor,
                } => (
                    3u32,
                    *factor,
                    1.0f32,
                    4.0f32,
                    *original_max_position_embeddings as f32,
                    *beta_fast,
                    *beta_slow,
                    *attention_factor,
                ),
            };
            let (temp_scale, floor_scale) = attn_temp_tuning.unwrap_or((0.0f32, 1.0f32));
            let (k_inv_scale, v_inv_scale) = kv_scale
                .map(|(ks, vs)| (1.0f32 / ks, 1.0f32 / vs))
                .unwrap_or((1.0f32, 1.0f32));
            let has_q_norm = q_norm_w.is_some() as u32;
            let has_k_norm = k_norm_w.is_some() as u32;
            let qkv_dt = dtype_code(qkv.dtype)?;
            let q_out_dt = dtype_code(q_out.dtype)?;
            let cache_dt = dtype_code(k_cache.dtype)?;
            let qn_dt = q_norm_w.map(|n| dtype_code(n.dtype)).transpose()?.unwrap_or(0);
            let kn_dt = k_norm_w.map(|n| dtype_code(n.dtype)).transpose()?.unwrap_or(0);
            let pos_dt = dtype_code(positions.dtype)?;
            let qkv_p = cuda_ptr(qkv)?;
            let qn_p = match q_norm_w {
                Some(n) => cuda_ptr(n)?,
                None => 0u64,
            };
            let kn_p = match k_norm_w {
                Some(n) => cuda_ptr(n)?,
                None => 0u64,
            };
            let pos_p = cuda_ptr(positions)?;
            let slot_p = cuda_ptr(slot_mapping)?;
            let q_out_p = cuda_ptr(q_out)?;
            let kc_p = cuda_ptr(k_cache)?;
            let vc_p = cuda_ptr(v_cache)?;
            let f = self.rt.func("fused_qkv_norm_rope_cache_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (hq + 2u32 * hkv, t, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&qkv_p)
                    .arg(&qn_p)
                    .arg(&kn_p)
                    .arg(&pos_p)
                    .arg(&slot_p)
                    .arg(&q_out_p)
                    .arg(&kc_p)
                    .arg(&vc_p)
                    .arg(&t)
                    .arg(&hq)
                    .arg(&hkv)
                    .arg(&d)
                    .arg(&rot)
                    .arg(&block_size)
                    .arg(&rope_cfg.theta)
                    .arg(&rms_eps)
                    .arg(&style)
                    .arg(&has_q_norm)
                    .arg(&has_k_norm)
                    .arg(&temp_scale)
                    .arg(&floor_scale)
                    .arg(&k_inv_scale)
                    .arg(&v_inv_scale)
                    .arg(&qkv_dt)
                    .arg(&q_out_dt)
                    .arg(&cache_dt)
                    .arg(&qn_dt)
                    .arg(&kn_dt)
                    .arg(&pos_dt)
                    .arg(&scaling_kind)
                    .arg(&factor)
                    .arg(&low_freq_factor)
                    .arg(&high_freq_factor)
                    .arg(&orig_max_pos)
                    .arg(&beta_fast)
                    .arg(&beta_slow)
                    .arg(&attn_factor)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda fused_qkv_norm_rope_cache: {e:?}")))?;
            Ok(())
        }

        fn silu_mul(&self, gate_up: &Tensor, out: &mut Tensor) -> Result<()> {
            let inter = out.shape.dim(out.shape.rank() - 1)? as u32;
            let rows = if inter == 0 { 0 } else { (out.numel() / inter as usize) as u32 };
            if rows == 0 || inter == 0 {
                return Ok(());
            }
            let (ip, op) = (cuda_ptr(gate_up)?, cuda_ptr(out)?);
            let (idt, odt) = (dtype_code(gate_up.dtype)?, dtype_code(out.dtype)?);
            if gate_up.dtype == out.dtype
                && matches!(out.dtype, DType::F16 | DType::BF16)
                && (inter & 7) == 0
                && ((ip | op) & 15) == 0
            {
                let f = self.rt.func("silu_mul_vec8_kernel")?;
                let inter8 = inter >> 3;
                let cfg = LaunchConfig {
                    grid_dim: (inter8.div_ceil(256), rows, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&ip)
                        .arg(&op)
                        .arg(&rows)
                        .arg(&inter)
                        .arg(&odt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda silu_mul_vec8: {e:?}")))?;
                return Ok(());
            }
            let f = self.rt.func("silu_mul_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (inter.div_ceil(16), rows.div_ceil(16), 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&ip)
                    .arg(&op)
                    .arg(&rows)
                    .arg(&inter)
                    .arg(&idt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda silu_mul: {e:?}")))?;
            Ok(())
        }

        fn gelu_mul(&self, gate_up: &Tensor, out: &mut Tensor) -> Result<()> {
            let inter = out.shape.dim(out.shape.rank() - 1)? as u32;
            let rows = if inter == 0 { 0 } else { (out.numel() / inter as usize) as u32 };
            if rows == 0 || inter == 0 {
                return Ok(());
            }
            let f = self.rt.func("gelu_mul_kernel")?;
            let (ip, op) = (cuda_ptr(gate_up)?, cuda_ptr(out)?);
            let (idt, odt) = (dtype_code(gate_up.dtype)?, dtype_code(out.dtype)?);
            let cfg = LaunchConfig {
                grid_dim: (inter.div_ceil(16), rows.div_ceil(16), 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&ip)
                    .arg(&op)
                    .arg(&rows)
                    .arg(&inter)
                    .arg(&idt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda gelu_mul: {e:?}")))?;
            Ok(())
        }

        fn add_inplace(&self, a: &mut Tensor, b: &Tensor) -> Result<()> {
            let n = a.numel() as u32;
            if n == 0 {
                return Ok(());
            }
            let f = self.rt.func("add_inplace_kernel")?;
            let (ap, bp) = (cuda_ptr(a)?, cuda_ptr(b)?);
            let (adt, bdt) = (dtype_code(a.dtype)?, dtype_code(b.dtype)?);
            let cfg = LaunchConfig::for_num_elems(n);
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&ap)
                    .arg(&bp)
                    .arg(&n)
                    .arg(&adt)
                    .arg(&bdt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda add_inplace: {e:?}")))?;
            Ok(())
        }

        fn add_bias_inplace(&self, a: &mut Tensor, bias: &Tensor) -> Result<()> {
            let n = a.numel() as u32;
            let cols = a.shape.dim(a.shape.rank() - 1)? as u32;
            if n == 0 || cols == 0 {
                return Ok(());
            }
            let f = self.rt.func("add_bias_inplace_kernel")?;
            let (ap, bp) = (cuda_ptr(a)?, cuda_ptr(bias)?);
            let (adt, bdt) = (dtype_code(a.dtype)?, dtype_code(bias.dtype)?);
            let cfg = LaunchConfig::for_num_elems(n);
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&ap)
                    .arg(&bp)
                    .arg(&n)
                    .arg(&cols)
                    .arg(&adt)
                    .arg(&bdt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda add_bias_inplace: {e:?}")))?;
            Ok(())
        }

        fn scale_inplace(&self, a: &mut Tensor, scale: f32) -> Result<()> {
            let n = a.numel() as u32;
            if n == 0 {
                return Ok(());
            }
            let f = self.rt.func("scale_inplace_kernel")?;
            let ap = cuda_ptr(a)?;
            let adt = dtype_code(a.dtype)?;
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&ap)
                    .arg(&n)
                    .arg(&scale)
                    .arg(&adt)
                    .launch(LaunchConfig::for_num_elems(n))
            }
            .map_err(|e| RinferError::BackendError(format!("cuda scale_inplace: {e:?}")))?;
            Ok(())
        }

        fn cast_dtype(&self, src: &Tensor, dst: &mut Tensor) -> Result<()> {
            let n = src.numel() as u32;
            if n == 0 {
                return Ok(());
            }
            let f = self.rt.func("cast_dtype_kernel")?;
            let (sp, dp) = (cuda_ptr(src)?, cuda_ptr(dst)?);
            let (sdt, ddt) = (dtype_code(src.dtype)?, dtype_code(dst.dtype)?);
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&sp)
                    .arg(&dp)
                    .arg(&n)
                    .arg(&sdt)
                    .arg(&ddt)
                    .launch(LaunchConfig::for_num_elems(n))
            }
            .map_err(|e| RinferError::BackendError(format!("cuda cast_dtype: {e:?}")))?;
            Ok(())
        }

        fn split_qkv(
            &self,
            qkv: &Tensor,
            q_dim: usize,
            k_dim: usize,
            v_dim: usize,
            q: &mut Tensor,
            k: &mut Tensor,
            v: &mut Tensor,
        ) -> Result<()> {
            let t = qkv.shape.dim(0)? as u32;
            let total = (q_dim + k_dim + v_dim) as u32;
            if t == 0 || total == 0 {
                return Ok(());
            }
            let f = self.rt.func("split_qkv_kernel")?;
            let (qkv_p, q_p, k_p, v_p) = (cuda_ptr(qkv)?, cuda_ptr(q)?, cuda_ptr(k)?, cuda_ptr(v)?);
            let (qu, ku, vu, eb) = (
                q_dim as u32,
                k_dim as u32,
                v_dim as u32,
                qkv.dtype.size_bytes() as u32,
            );
            let cfg = LaunchConfig {
                grid_dim: (total.div_ceil(256), t, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&qkv_p)
                    .arg(&q_p)
                    .arg(&k_p)
                    .arg(&v_p)
                    .arg(&t)
                    .arg(&qu)
                    .arg(&ku)
                    .arg(&vu)
                    .arg(&eb)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda split_qkv: {e:?}")))?;
            Ok(())
        }

        fn concat_last_dim(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
            let t = a.shape.dim(0)? as u32;
            let d0 = a.shape.dim(1)? as u32;
            let d1 = b.shape.dim(1)? as u32;
            let total = d0 + d1;
            if t == 0 || total == 0 {
                return Ok(());
            }
            let f = self.rt.func("concat_last_dim_kernel")?;
            let (ap, bp, op) = (cuda_ptr(a)?, cuda_ptr(b)?, cuda_ptr(out)?);
            let eb = a.dtype.size_bytes() as u32;
            let cfg = LaunchConfig {
                grid_dim: (total.div_ceil(256), t, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&ap)
                    .arg(&bp)
                    .arg(&op)
                    .arg(&t)
                    .arg(&d0)
                    .arg(&d1)
                    .arg(&eb)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda concat_last_dim: {e:?}")))?;
            Ok(())
        }

        fn select_rows(&self, src: &Tensor, indices: &Tensor, out: &mut Tensor) -> Result<()> {
            let num_out = indices.numel() as u32;
            let hidden = src.shape.dim(1)? as u32;
            if num_out == 0 || hidden == 0 {
                return Ok(());
            }
            let f = self.rt.func("select_rows_kernel")?;
            let (sp, ip, op) = (cuda_ptr(src)?, cuda_ptr(indices)?, cuda_ptr(out)?);
            let eb = src.dtype.size_bytes() as u32;
            let idt = dtype_code(indices.dtype)?;
            let cfg = LaunchConfig {
                grid_dim: (hidden.div_ceil(256), num_out, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&sp)
                    .arg(&ip)
                    .arg(&op)
                    .arg(&num_out)
                    .arg(&hidden)
                    .arg(&eb)
                    .arg(&idt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda select_rows: {e:?}")))?;
            Ok(())
        }

        fn argmax_rows(&self, logits: &Tensor, out_ids: &mut Tensor) -> Result<()> {
            let rows = logits.shape.dim(0)? as u32;
            let cols = logits.shape.dim(1)? as u32;
            if rows == 0 {
                return Ok(());
            }
            let f = self.rt.func("argmax_rows_kernel")?;
            let (lp, op) = (cuda_ptr(logits)?, cuda_ptr(out_ids)?);
            let ldt = dtype_code(logits.dtype)?;
            let cfg = LaunchConfig {
                grid_dim: (rows, 1, 1),
                block_dim: (1024, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&lp)
                    .arg(&op)
                    .arg(&rows)
                    .arg(&cols)
                    .arg(&ldt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda argmax_rows: {e:?}")))?;
            Ok(())
        }

        fn reshape_and_cache(
            &self,
            k: &Tensor,
            v: &Tensor,
            k_cache: &mut Tensor,
            v_cache: &mut Tensor,
            slot_mapping: &Tensor,
            kv_scale: Option<(f32, f32)>,
        ) -> Result<()> {
            let num_tokens = k.shape.dim(0)? as u32;
            let num_kv_heads = k.shape.dim(1)? as u32;
            let head_dim = k.shape.dim(2)? as u32;
            if num_tokens == 0 || num_kv_heads == 0 || head_dim == 0 {
                return Ok(());
            }
            let block_size = k_cache.shape.dim(2)? as u32;
            let (k_inv, v_inv) = match kv_scale {
                Some((ks, vs)) => (1.0 / ks.max(1e-8), 1.0 / vs.max(1e-8)),
                None => (1.0, 1.0),
            };
            let f = self.rt.func("reshape_and_cache")?;
            let (kp, vp, kcp, vcp, sp) = (
                cuda_ptr(k)?,
                cuda_ptr(v)?,
                cuda_ptr(k_cache)?,
                cuda_ptr(v_cache)?,
                cuda_ptr(slot_mapping)?,
            );
            let (src_dt, cache_dt) = (dtype_code(k.dtype)?, dtype_code(k_cache.dtype)?);
            let cfg = LaunchConfig {
                grid_dim: (head_dim.div_ceil(16), num_kv_heads, num_tokens),
                block_dim: (16, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&kcp)
                    .arg(&vcp)
                    .arg(&sp)
                    .arg(&num_tokens)
                    .arg(&num_kv_heads)
                    .arg(&head_dim)
                    .arg(&block_size)
                    .arg(&src_dt)
                    .arg(&cache_dt)
                    .arg(&k_inv)
                    .arg(&v_inv)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda reshape_and_cache: {e:?}")))?;
            Ok(())
        }

        fn paged_attention_decode(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            block_tables: &Tensor,
            context_lens: &Tensor,
            scale: f32,
            sliding_window: Option<usize>,
            logit_softcap: Option<f32>,
            kv_scale: Option<(f32, f32)>,
            out: &mut Tensor,
        ) -> Result<()> {
            let num_seqs = q.shape.dim(0)? as u32;
            let num_q_heads = q.shape.dim(1)? as u32;
            let head_dim = q.shape.dim(2)? as u32;
            if num_seqs == 0 || num_q_heads == 0 || head_dim == 0 {
                return Ok(());
            }
            let num_kv_heads = k_cache.shape.dim(1)? as u32;
            let block_size = k_cache.shape.dim(2)? as u32;
            let max_num_blocks = block_tables.shape.dim(1)? as u32;
            let sw = sliding_window.unwrap_or(0) as u32;
            let cap = logit_softcap.unwrap_or(0.0);
            let (ks, vs) = kv_scale.unwrap_or((1.0, 1.0));
            let capturing = self.rt.is_capturing();
            let max_ctx = if capturing {
                0usize
            } else if let Some(m) = self.rt.step_attn_hints.lock().decode_max_ctx {
                m
            } else {
                let ctx_b = self.copy_to_host(context_lens)?;
                let ctx_slice: &[i32] = bytemuck::cast_slice(&ctx_b);
                ctx_slice.iter().copied().max().unwrap_or(0).max(0) as usize
            };
            let partition_size = 512usize;

            let (qp, kcp, vcp, btp, clp, op) = (
                cuda_ptr(q)?,
                cuda_ptr(k_cache)?,
                cuda_ptr(v_cache)?,
                cuda_ptr(block_tables)?,
                cuda_ptr(context_lens)?,
                cuda_ptr(out)?,
            );
            let (qdt, kvdt, odt) = (
                dtype_code(q.dtype)?,
                dtype_code(k_cache.dtype)?,
                dtype_code(out.dtype)?,
            );

            let use_vec = matches!(k_cache.dtype, DType::F16 | DType::BF16 | DType::F8E4M3)
                && matches!(head_dim, 64 | 128 | 256);

            if use_vec {
                let total_heads = (num_seqs as usize) * (num_q_heads as usize);
                let mut num_splits: u32 = if total_heads <= 32 {
                    4
                } else if total_heads <= 64 {
                    2
                } else {
                    1
                };
                if !capturing && max_ctx > partition_size {
                    num_splits = num_splits.max((max_ctx.div_ceil(partition_size).min(8)) as u32);
                }
                let needed_out = total_heads * (num_splits as usize) * (head_dim as usize);
                let needed_meta = total_heads * (num_splits as usize);
                let fits_static = needed_out <= self.rt.attn_split_out_cap
                    && needed_meta <= self.rt.attn_split_meta_cap;

                if num_splits > 1 && fits_static {
                    let out_g = self.rt.attn_split_out.lock();
                    let max_g = self.rt.attn_split_max.lock();
                    let sum_g = self.rt.attn_split_sum.lock();
                    let (top, _) = out_g.device_ptr(&self.rt.stream);
                    let (tmp, _) = max_g.device_ptr(&self.rt.stream);
                    let (tsp, _) = sum_g.device_ptr(&self.rt.stream);
                    let part_u = 0u32;
                    let f2 = self.rt.func("paged_attention_v2_vec")?;
                    let cfg2 = LaunchConfig {
                        grid_dim: (num_q_heads, num_seqs, num_splits),
                        block_dim: (32, 4, 1),
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f2)
                            .arg(&qp)
                            .arg(&kcp)
                            .arg(&vcp)
                            .arg(&btp)
                            .arg(&clp)
                            .arg(&top)
                            .arg(&tmp)
                            .arg(&tsp)
                            .arg(&num_seqs)
                            .arg(&num_q_heads)
                            .arg(&num_kv_heads)
                            .arg(&head_dim)
                            .arg(&block_size)
                            .arg(&max_num_blocks)
                            .arg(&sw)
                            .arg(&scale)
                            .arg(&cap)
                            .arg(&ks)
                            .arg(&vs)
                            .arg(&qdt)
                            .arg(&kvdt)
                            .arg(&part_u)
                            .arg(&num_splits)
                            .launch(cfg2)
                    }
                    .map_err(|e| RinferError::BackendError(format!("cuda paged_attention_v2_vec: {e:?}")))?;

                    let f_red = self.rt.func("paged_attention_v2_reduce")?;
                    let cfg_r = LaunchConfig {
                        grid_dim: (num_q_heads, num_seqs, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f_red)
                            .arg(&top)
                            .arg(&tmp)
                            .arg(&tsp)
                            .arg(&clp)
                            .arg(&op)
                            .arg(&num_seqs)
                            .arg(&num_q_heads)
                            .arg(&head_dim)
                            .arg(&odt)
                            .arg(&part_u)
                            .arg(&num_splits)
                            .launch(cfg_r)
                    }
                    .map_err(|e| RinferError::BackendError(format!("cuda paged_attention_v2_reduce: {e:?}")))?;
                    return Ok(());
                } else if num_splits == 1 || capturing {
                    let f = self.rt.func("paged_attention_v1_vec")?;
                    let cfg = LaunchConfig {
                        grid_dim: (num_q_heads, num_seqs, 1),
                        block_dim: (32, 4, 1),
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f)
                            .arg(&qp)
                            .arg(&kcp)
                            .arg(&vcp)
                            .arg(&btp)
                            .arg(&clp)
                            .arg(&op)
                            .arg(&num_seqs)
                            .arg(&num_q_heads)
                            .arg(&num_kv_heads)
                            .arg(&head_dim)
                            .arg(&block_size)
                            .arg(&max_num_blocks)
                            .arg(&sw)
                            .arg(&scale)
                            .arg(&cap)
                            .arg(&ks)
                            .arg(&vs)
                            .arg(&qdt)
                            .arg(&kvdt)
                            .arg(&odt)
                            .launch(cfg)
                    }
                    .map_err(|e| RinferError::BackendError(format!("cuda paged_attention_v1_vec: {e:?}")))?;
                    return Ok(());
                }
            }

            if max_ctx <= partition_size || capturing {
                let kname = if use_vec {
                    "paged_attention_v1_vec"
                } else {
                    "paged_attention_v1"
                };
                let f = self.rt.func(kname)?;
                let cfg = LaunchConfig {
                    grid_dim: (num_q_heads, num_seqs, 1),
                    block_dim: if use_vec { (32, 4, 1) } else { (32, 1, 1) },
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&qp)
                        .arg(&kcp)
                        .arg(&vcp)
                        .arg(&btp)
                        .arg(&clp)
                        .arg(&op)
                        .arg(&num_seqs)
                        .arg(&num_q_heads)
                        .arg(&num_kv_heads)
                        .arg(&head_dim)
                        .arg(&block_size)
                        .arg(&max_num_blocks)
                        .arg(&sw)
                        .arg(&scale)
                        .arg(&cap)
                        .arg(&ks)
                        .arg(&vs)
                        .arg(&qdt)
                        .arg(&kvdt)
                        .arg(&odt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda paged_attention_v1: {e:?}")))?;
            } else {
                let max_parts = max_ctx.div_ceil(partition_size);
                let tmp_out = self.alloc(
                    Shape::from_dims(&[num_seqs as usize, num_q_heads as usize, max_parts, head_dim as usize]),
                    DType::F32,
                )?;
                let tmp_max = self.alloc(
                    Shape::from_dims(&[num_seqs as usize, num_q_heads as usize, max_parts]),
                    DType::F32,
                )?;
                let tmp_sum = self.alloc(
                    Shape::from_dims(&[num_seqs as usize, num_q_heads as usize, max_parts]),
                    DType::F32,
                )?;
                let (top, tmp, tsp) = (cuda_ptr(&tmp_out)?, cuda_ptr(&tmp_max)?, cuda_ptr(&tmp_sum)?);
                let part_u = partition_size as u32;
                let max_p_u = max_parts as u32;
                let kname = if use_vec {
                    "paged_attention_v2_vec"
                } else {
                    "paged_attention_v2"
                };
                let f2 = self.rt.func(kname)?;
                let cfg2 = LaunchConfig {
                    grid_dim: (num_q_heads, num_seqs, max_p_u),
                    block_dim: if use_vec { (32, 4, 1) } else { (32, 1, 1) },
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f2)
                        .arg(&qp)
                        .arg(&kcp)
                        .arg(&vcp)
                        .arg(&btp)
                        .arg(&clp)
                        .arg(&top)
                        .arg(&tmp)
                        .arg(&tsp)
                        .arg(&num_seqs)
                        .arg(&num_q_heads)
                        .arg(&num_kv_heads)
                        .arg(&head_dim)
                        .arg(&block_size)
                        .arg(&max_num_blocks)
                        .arg(&sw)
                        .arg(&scale)
                        .arg(&cap)
                        .arg(&ks)
                        .arg(&vs)
                        .arg(&qdt)
                        .arg(&kvdt)
                        .arg(&part_u)
                        .arg(&max_p_u)
                        .launch(cfg2)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda paged_attention_v2: {e:?}")))?;

                let f_red = self.rt.func("paged_attention_v2_reduce")?;
                let cfg_r = LaunchConfig {
                    grid_dim: (num_q_heads, num_seqs, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f_red)
                        .arg(&top)
                        .arg(&tmp)
                        .arg(&tsp)
                        .arg(&clp)
                        .arg(&op)
                        .arg(&num_seqs)
                        .arg(&num_q_heads)
                        .arg(&head_dim)
                        .arg(&odt)
                        .arg(&part_u)
                        .arg(&max_p_u)
                        .launch(cfg_r)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda paged_attention_v2_reduce: {e:?}")))?;
            }
            Ok(())
        }

        fn paged_attention_prefill(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            block_tables: &Tensor,
            query_start_loc: &Tensor,
            seq_lens: &Tensor,
            scale: f32,
            sliding_window: Option<usize>,
            logit_softcap: Option<f32>,
            kv_scale: Option<(f32, f32)>,
            out: &mut Tensor,
        ) -> Result<()> {
            let total_q = q.shape.dim(0)?;
            let num_q_heads = q.shape.dim(1)? as u32;
            let head_dim = q.shape.dim(2)? as u32;
            if total_q == 0 || num_q_heads == 0 || head_dim == 0 {
                return Ok(());
            }
            let num_kv_heads = k_cache.shape.dim(1)? as u32;
            let block_size = k_cache.shape.dim(2)? as u32;
            let max_num_blocks = block_tables.shape.dim(1)? as u32;

            let num_seqs = seq_lens.shape.dim(0)?;
            let q_starts_len = query_start_loc.shape.dim(0)?;
            let hint_max_q = self.rt.step_attn_hints.lock().prefill_max_q_len;
            let sw = sliding_window.unwrap_or(0) as u32;
            let cap = logit_softcap.unwrap_or(0.0);
            let (ks, vs) = kv_scale.unwrap_or((1.0, 1.0));
            let (qdt, kvdt, odt) = (
                dtype_code(q.dtype)?,
                dtype_code(k_cache.dtype)?,
                dtype_code(out.dtype)?,
            );

            if !self.rt.is_capturing()
                && total_q >= 16
                && matches!(head_dim, 64 | 128)
                && q_starts_len == num_seqs + 1
                && num_seqs > 0
            {
                let max_q_len = hint_max_q.unwrap_or(total_q) as u32;
                if max_q_len > 0 {
                    let f = self.rt.func("flash_attention_prefill_tc")?;
                    let (qp, kcp, vcp, btp, qsp, slp, op) = (
                        cuda_ptr(q)?,
                        cuda_ptr(k_cache)?,
                        cuda_ptr(v_cache)?,
                        cuda_ptr(block_tables)?,
                        cuda_ptr(query_start_loc)?,
                        cuda_ptr(seq_lens)?,
                        cuda_ptr(out)?,
                    );
                    let num_seqs_u = num_seqs as u32;
                    let cfg = LaunchConfig {
                        grid_dim: (num_q_heads, max_q_len.div_ceil(64), num_seqs_u),
                        block_dim: (32, 4, 1),
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f)
                            .arg(&qp)
                            .arg(&kcp)
                            .arg(&vcp)
                            .arg(&btp)
                            .arg(&qsp)
                            .arg(&slp)
                            .arg(&op)
                            .arg(&num_seqs_u)
                            .arg(&num_q_heads)
                            .arg(&num_kv_heads)
                            .arg(&head_dim)
                            .arg(&block_size)
                            .arg(&max_num_blocks)
                            .arg(&sw)
                            .arg(&scale)
                            .arg(&cap)
                            .arg(&ks)
                            .arg(&vs)
                            .arg(&qdt)
                            .arg(&kvdt)
                            .arg(&odt)
                            .launch(cfg)
                    }
                    .map_err(|e| RinferError::BackendError(format!("cuda flash_attention_prefill_tc: {e:?}")))?;
                    return Ok(());
                }
            }

            let meta = self.alloc(Shape::from_dims(&[total_q, 2]), DType::U32)?;
            let f_meta = self.rt.func("build_prefill_tok_seq_pos_kernel")?;
            let (qsp, slp, mp) = (
                cuda_ptr(query_start_loc)?,
                cuda_ptr(seq_lens)?,
                cuda_ptr(&meta)?,
            );
            let num_seqs_u = num_seqs as u32;
            let total_qu = total_q as u32;
            if num_seqs_u > 0 {
                let cfg_meta = LaunchConfig {
                    grid_dim: (num_seqs_u, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f_meta)
                        .arg(&qsp)
                        .arg(&slp)
                        .arg(&mp)
                        .arg(&num_seqs_u)
                        .arg(&total_qu)
                        .launch(cfg_meta)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda build_prefill_tok_seq_pos: {e:?}")))?;
            }

            let f = self.rt.func("paged_attention_prefill")?;
            let (qp, kcp, vcp, btp, op) = (
                cuda_ptr(q)?,
                cuda_ptr(k_cache)?,
                cuda_ptr(v_cache)?,
                cuda_ptr(block_tables)?,
                cuda_ptr(out)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (num_q_heads, total_qu, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&qp)
                    .arg(&kcp)
                    .arg(&vcp)
                    .arg(&btp)
                    .arg(&mp)
                    .arg(&op)
                    .arg(&total_qu)
                    .arg(&num_q_heads)
                    .arg(&num_kv_heads)
                    .arg(&head_dim)
                    .arg(&block_size)
                    .arg(&max_num_blocks)
                    .arg(&sw)
                    .arg(&scale)
                    .arg(&cap)
                    .arg(&ks)
                    .arg(&vs)
                    .arg(&qdt)
                    .arg(&kvdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda paged_attention_prefill: {e:?}")))?;
            Ok(())
        }

        fn reshape_and_cache_tq3(
            &self,
            k: &Tensor,
            v: &Tensor,
            k_cache: &mut Tensor,
            v_cache: &mut Tensor,
            slot_mapping: &Tensor,
            head_dim: usize,
        ) -> Result<()> {
            let num_tokens = k.shape.dim(0)? as u32;
            let num_kv_heads = k.shape.dim(1)? as u32;
            let block_size = k_cache.shape.dim(2)? as u32;
            if num_tokens == 0 || num_kv_heads == 0 {
                return Ok(());
            }
            if !rinfer_core::tq3_supported_head_dim(head_dim) {
                return Err(RinferError::InvalidArgument(format!(
                    "TurboQuant3 requires power-of-2 head_dim in [16, 256], got {head_dim}"
                )));
            }
            let hd = head_dim as u32;
            let k_rb = rinfer_core::tq3_k_row_bytes(head_dim) as u32;
            let v_rb = rinfer_core::tq3_v_row_bytes(head_dim) as u32;
            let src_dt = dtype_code(k.dtype)?;
            let (kp, vp, kcp, vcp, sp) = (
                cuda_ptr(k)?,
                cuda_ptr(v)?,
                cuda_ptr(k_cache)?,
                cuda_ptr(v_cache)?,
                cuda_ptr(slot_mapping)?,
            );
            let f = self.rt.func("reshape_and_cache_tq3_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (num_kv_heads, num_tokens, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&kcp)
                    .arg(&vcp)
                    .arg(&sp)
                    .arg(&num_tokens)
                    .arg(&num_kv_heads)
                    .arg(&hd)
                    .arg(&block_size)
                    .arg(&k_rb)
                    .arg(&v_rb)
                    .arg(&src_dt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda reshape_and_cache_tq3: {e:?}")))?;
            Ok(())
        }

        fn paged_attention_tq3_decode(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            block_tables: &Tensor,
            context_lens: &Tensor,
            head_dim: usize,
            scale: f32,
            sliding_window: Option<usize>,
            logit_softcap: Option<f32>,
            out: &mut Tensor,
        ) -> Result<()> {
            let num_seqs = q.shape.dim(0)? as u32;
            let num_q_heads = q.shape.dim(1)? as u32;
            let num_kv_heads = k_cache.shape.dim(1)? as u32;
            let block_size = k_cache.shape.dim(2)? as u32;
            let max_num_blocks = block_tables.shape.dim(1)? as u32;
            if num_seqs == 0 {
                return Ok(());
            }
            let hd = head_dim as u32;
            let sw = sliding_window.unwrap_or(0) as u32;
            let k_rb = rinfer_core::tq3_k_row_bytes(head_dim) as u32;
            let v_rb = rinfer_core::tq3_v_row_bytes(head_dim) as u32;
            let cap = logit_softcap.unwrap_or(0.0);
            let qdt = dtype_code(q.dtype)?;
            let odt = dtype_code(out.dtype)?;
            let (qp, kcp, vcp, btp, clp, op) = (
                cuda_ptr(q)?,
                cuda_ptr(k_cache)?,
                cuda_ptr(v_cache)?,
                cuda_ptr(block_tables)?,
                cuda_ptr(context_lens)?,
                cuda_ptr(out)?,
            );
            let f = self.rt.func("paged_attention_tq3_decode_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (num_q_heads, num_seqs, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&qp)
                    .arg(&kcp)
                    .arg(&vcp)
                    .arg(&btp)
                    .arg(&clp)
                    .arg(&op)
                    .arg(&num_seqs)
                    .arg(&num_q_heads)
                    .arg(&num_kv_heads)
                    .arg(&hd)
                    .arg(&block_size)
                    .arg(&max_num_blocks)
                    .arg(&sw)
                    .arg(&k_rb)
                    .arg(&v_rb)
                    .arg(&scale)
                    .arg(&cap)
                    .arg(&qdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda paged_attention_tq3_decode: {e:?}")))?;
            Ok(())
        }

        fn paged_attention_tq3_prefill(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            block_tables: &Tensor,
            query_start_loc: &Tensor,
            seq_lens: &Tensor,
            head_dim: usize,
            scale: f32,
            sliding_window: Option<usize>,
            logit_softcap: Option<f32>,
            out: &mut Tensor,
        ) -> Result<()> {
            let total_q = q.shape.dim(0)?;
            if total_q == 0 {
                return Ok(());
            }
            let num_seqs = seq_lens.numel() as u32;
            let total_qu = total_q as u32;
            let num_q_heads = q.shape.dim(1)? as u32;
            let num_kv_heads = k_cache.shape.dim(1)? as u32;
            let block_size = k_cache.shape.dim(2)? as u32;
            let max_num_blocks = block_tables.shape.dim(1)? as u32;
            let meta = self.alloc(Shape::from_dims(&[total_q, 2]), DType::U32)?;
            if num_seqs > 0 {
                let f_meta = self.rt.func("build_prefill_tok_seq_pos_kernel")?;
                let (qsp, slp, mp) = (
                    cuda_ptr(query_start_loc)?,
                    cuda_ptr(seq_lens)?,
                    cuda_ptr(&meta)?,
                );
                let cfg_meta = LaunchConfig {
                    grid_dim: (num_seqs, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f_meta)
                        .arg(&qsp)
                        .arg(&slp)
                        .arg(&mp)
                        .arg(&num_seqs)
                        .arg(&total_qu)
                        .launch(cfg_meta)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda tq3_prefill meta: {e:?}")))?;
            }
            let hd = head_dim as u32;
            let sw = sliding_window.unwrap_or(0) as u32;
            let k_rb = rinfer_core::tq3_k_row_bytes(head_dim) as u32;
            let v_rb = rinfer_core::tq3_v_row_bytes(head_dim) as u32;
            let cap = logit_softcap.unwrap_or(0.0);
            let qdt = dtype_code(q.dtype)?;
            let odt = dtype_code(out.dtype)?;
            let (qp, kcp, vcp, btp, mp, op) = (
                cuda_ptr(q)?,
                cuda_ptr(k_cache)?,
                cuda_ptr(v_cache)?,
                cuda_ptr(block_tables)?,
                cuda_ptr(&meta)?,
                cuda_ptr(out)?,
            );
            let f = self.rt.func("paged_attention_tq3_prefill_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (num_q_heads, total_qu, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&qp)
                    .arg(&kcp)
                    .arg(&vcp)
                    .arg(&btp)
                    .arg(&mp)
                    .arg(&op)
                    .arg(&total_qu)
                    .arg(&num_q_heads)
                    .arg(&num_kv_heads)
                    .arg(&hd)
                    .arg(&block_size)
                    .arg(&max_num_blocks)
                    .arg(&sw)
                    .arg(&k_rb)
                    .arg(&v_rb)
                    .arg(&scale)
                    .arg(&cap)
                    .arg(&qdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda paged_attention_tq3_prefill: {e:?}")))?;
            Ok(())
        }

        fn paged_attention_cascade_prefix(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            shared_block_table: &Tensor,
            prefix_len: usize,
            scale: f32,
            logit_softcap: Option<f32>,
            kv_scale: Option<(f32, f32)>,
            prefix_out: &mut Tensor,
            prefix_lse: &mut Tensor,
        ) -> Result<()> {
            let num_seqs = q.shape.dim(0)? as u32;
            let num_q_heads = q.shape.dim(1)? as u32;
            let head_dim = q.shape.dim(2)? as u32;
            if num_seqs == 0 {
                return Ok(());
            }
            let num_kv_heads = k_cache.shape.dim(1)? as u32;
            let block_size = k_cache.shape.dim(2)? as u32;
            let plen = prefix_len as u32;
            let (ks, vs) = kv_scale.unwrap_or((1.0, 1.0));
            let cap = logit_softcap.unwrap_or(0.0);
            let qdt = dtype_code(q.dtype)?;
            let kvdt = dtype_code(k_cache.dtype)?;
            let (qp, kcp, vcp, sbtp, pop, plp) = (
                cuda_ptr(q)?,
                cuda_ptr(k_cache)?,
                cuda_ptr(v_cache)?,
                cuda_ptr(shared_block_table)?,
                cuda_ptr(prefix_out)?,
                cuda_ptr(prefix_lse)?,
            );
            let f = self.rt.func("paged_attention_cascade_prefix_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (num_q_heads, num_seqs.div_ceil(8), 1),
                block_dim: (32, 8, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&qp)
                    .arg(&kcp)
                    .arg(&vcp)
                    .arg(&sbtp)
                    .arg(&pop)
                    .arg(&plp)
                    .arg(&num_seqs)
                    .arg(&num_q_heads)
                    .arg(&num_kv_heads)
                    .arg(&head_dim)
                    .arg(&block_size)
                    .arg(&plen)
                    .arg(&scale)
                    .arg(&cap)
                    .arg(&ks)
                    .arg(&vs)
                    .arg(&qdt)
                    .arg(&kvdt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda cascade_prefix: {e:?}")))?;
            Ok(())
        }

        fn paged_attention_cascade_suffix_merge(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            block_tables: &Tensor,
            context_lens: &Tensor,
            prefix_len: usize,
            prefix_out: &Tensor,
            prefix_lse: &Tensor,
            scale: f32,
            logit_softcap: Option<f32>,
            kv_scale: Option<(f32, f32)>,
            out: &mut Tensor,
        ) -> Result<()> {
            let num_seqs = q.shape.dim(0)? as u32;
            let num_q_heads = q.shape.dim(1)? as u32;
            let head_dim = q.shape.dim(2)? as u32;
            if num_seqs == 0 {
                return Ok(());
            }
            let num_kv_heads = k_cache.shape.dim(1)? as u32;
            let block_size = k_cache.shape.dim(2)? as u32;
            let max_num_blocks = block_tables.shape.dim(1)? as u32;
            let plen = prefix_len as u32;
            let (ks, vs) = kv_scale.unwrap_or((1.0, 1.0));
            let cap = logit_softcap.unwrap_or(0.0);
            let qdt = dtype_code(q.dtype)?;
            let kvdt = dtype_code(k_cache.dtype)?;
            let odt = dtype_code(out.dtype)?;
            let (qp, kcp, vcp, btp, clp, pop, plp, op) = (
                cuda_ptr(q)?,
                cuda_ptr(k_cache)?,
                cuda_ptr(v_cache)?,
                cuda_ptr(block_tables)?,
                cuda_ptr(context_lens)?,
                cuda_ptr(prefix_out)?,
                cuda_ptr(prefix_lse)?,
                cuda_ptr(out)?,
            );
            let f = self.rt.func("paged_attention_cascade_suffix_merge_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (num_q_heads, num_seqs, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&qp)
                    .arg(&kcp)
                    .arg(&vcp)
                    .arg(&btp)
                    .arg(&clp)
                    .arg(&pop)
                    .arg(&plp)
                    .arg(&op)
                    .arg(&num_seqs)
                    .arg(&num_q_heads)
                    .arg(&num_kv_heads)
                    .arg(&head_dim)
                    .arg(&block_size)
                    .arg(&max_num_blocks)
                    .arg(&plen)
                    .arg(&scale)
                    .arg(&cap)
                    .arg(&ks)
                    .arg(&vs)
                    .arg(&qdt)
                    .arg(&kvdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda cascade_suffix_merge: {e:?}")))?;
            Ok(())
        }

        fn copy_blocks(
            &self,
            k_caches: &mut [Tensor],
            v_caches: &mut [Tensor],
            block_pairs: &[(u32, u32)],
        ) -> Result<()> {
            if block_pairs.is_empty() {
                return Ok(());
            }
            let mut flat = Vec::with_capacity(block_pairs.len() * 2);
            for &(s, d) in block_pairs {
                flat.push(s);
                flat.push(d);
            }
            let pairs_t = self.from_host_bytes(
                bytemuck::cast_slice(&flat),
                Shape::from_dims(&[block_pairs.len(), 2]),
                DType::U32,
            )?;
            let pp = cuda_ptr(&pairs_t)?;
            let np = block_pairs.len() as u32;
            let f = self.rt.func("copy_blocks")?;
            let max_blk = block_pairs
                .iter()
                .flat_map(|&(s, d)| [s, d])
                .max()
                .unwrap_or(0) as usize;
            for (kc, vc) in k_caches.iter_mut().zip(v_caches.iter_mut()) {
                for ten in [kc, vc] {
                    let nb = ten.shape.dim(0)?;
                    if nb <= max_blk {
                        continue;
                    }
                    let bb = ((ten.numel() / nb) * ten.dtype.size_bytes()) as u32;
                    let bp = cuda_ptr(ten)?;
                    let cfg = LaunchConfig {
                        grid_dim: (bb.div_ceil(256), np, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f)
                            .arg(&bp)
                            .arg(&pp)
                            .arg(&np)
                            .arg(&bb)
                            .launch(cfg)
                    }
                    .map_err(|e| RinferError::BackendError(format!("cuda copy_blocks: {e:?}")))?;
                }
            }
            Ok(())
        }

        fn layer_norm(
            &self,
            x: &Tensor,
            weight: Option<&Tensor>,
            bias: Option<&Tensor>,
            eps: f32,
            out: &mut Tensor,
        ) -> Result<()> {
            let hidden = x.shape.dim(x.shape.rank() - 1)? as u32;
            let rows = if hidden == 0 { 0 } else { (x.numel() / hidden as usize) as u32 };
            if rows == 0 || hidden == 0 {
                return Ok(());
            }
            let f = self.rt.func("layer_norm_kernel")?;
            let (xp, op) = (cuda_ptr(x)?, cuda_ptr(out)?);
            let wp = weight.map(cuda_ptr).transpose()?.unwrap_or(0);
            let bp = bias.map(cuda_ptr).transpose()?.unwrap_or(0);
            let hw = weight.is_some() as u32;
            let hb = bias.is_some() as u32;
            let (xdt, wdt, bdt, odt) = (
                dtype_code(x.dtype)?,
                weight.map(|t| dtype_code(t.dtype)).transpose()?.unwrap_or(0),
                bias.map(|t| dtype_code(t.dtype)).transpose()?.unwrap_or(0),
                dtype_code(out.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (rows, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&wp)
                    .arg(&bp)
                    .arg(&op)
                    .arg(&rows)
                    .arg(&hidden)
                    .arg(&eps)
                    .arg(&hw)
                    .arg(&hb)
                    .arg(&xdt)
                    .arg(&wdt)
                    .arg(&bdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda layer_norm: {e:?}")))?;
            Ok(())
        }

        fn group_norm(
            &self,
            x: &Tensor,
            num_groups: usize,
            weight: Option<&Tensor>,
            bias: Option<&Tensor>,
            eps: f32,
            out: &mut Tensor,
        ) -> Result<()> {
            let b = x.shape.dim(0)? as u32;
            let c = x.shape.dim(1)? as u32;
            let hw = (x.shape.dim(2)? * x.shape.dim(3)?) as u32;
            let ng = num_groups as u32;
            if b == 0 || c == 0 || hw == 0 || ng == 0 {
                return Ok(());
            }
            let f = self.rt.func("group_norm_kernel")?;
            let (xp, op) = (cuda_ptr(x)?, cuda_ptr(out)?);
            let wp = weight.map(cuda_ptr).transpose()?.unwrap_or(0);
            let bp = bias.map(cuda_ptr).transpose()?.unwrap_or(0);
            let hw_flag = weight.is_some() as u32;
            let hb_flag = bias.is_some() as u32;
            let (xdt, wdt, bdt, odt) = (
                dtype_code(x.dtype)?,
                weight.map(|t| dtype_code(t.dtype)).transpose()?.unwrap_or(0),
                bias.map(|t| dtype_code(t.dtype)).transpose()?.unwrap_or(0),
                dtype_code(out.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (b * ng, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&wp)
                    .arg(&bp)
                    .arg(&op)
                    .arg(&b)
                    .arg(&c)
                    .arg(&ng)
                    .arg(&hw)
                    .arg(&eps)
                    .arg(&hw_flag)
                    .arg(&hb_flag)
                    .arg(&xdt)
                    .arg(&wdt)
                    .arg(&bdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda group_norm: {e:?}")))?;
            Ok(())
        }

        fn gelu_inplace(&self, x: &mut Tensor, approx_tanh: bool) -> Result<()> {
            let n = x.numel() as u32;
            if n == 0 {
                return Ok(());
            }
            let xp = cuda_ptr(x)?;
            let ap = approx_tanh as u32;
            let dt = dtype_code(x.dtype)?;
            let f = self.rt.func("gelu_inplace_kernel")?;
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&n)
                    .arg(&ap)
                    .arg(&dt)
                    .launch(LaunchConfig::for_num_elems(n))
            }
            .map_err(|e| RinferError::BackendError(format!("cuda gelu_inplace: {e:?}")))?;
            Ok(())
        }

        fn silu_inplace(&self, x: &mut Tensor) -> Result<()> {
            let n = x.numel() as u32;
            if n == 0 {
                return Ok(());
            }
            let xp = cuda_ptr(x)?;
            let dt = dtype_code(x.dtype)?;
            let f = self.rt.func("silu_inplace_kernel")?;
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&n)
                    .arg(&dt)
                    .launch(LaunchConfig::for_num_elems(n))
            }
            .map_err(|e| RinferError::BackendError(format!("cuda silu_inplace: {e:?}")))?;
            Ok(())
        }

        fn conv2d(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: Option<&Tensor>,
            params: Conv2dParams,
            out: &mut Tensor,
        ) -> Result<()> {
            let b = input.shape.dim(0)? as u32;
            let cin = input.shape.dim(1)? as u32;
            let h = input.shape.dim(2)? as u32;
            let w = input.shape.dim(3)? as u32;
            let cout = weight.shape.dim(0)? as u32;
            let kh = weight.shape.dim(2)? as u32;
            let kw = weight.shape.dim(3)? as u32;
            let oh = out.shape.dim(2)? as u32;
            let ow = out.shape.dim(3)? as u32;
            if b == 0 || cout == 0 || oh == 0 || ow == 0 {
                return Ok(());
            }
            let f = self.rt.func("conv2d_kernel")?;
            let (ip, wp, op) = (cuda_ptr(input)?, cuda_ptr(weight)?, cuda_ptr(out)?);
            let bp = bias.map(cuda_ptr).transpose()?.unwrap_or(0);
            let hb = bias.is_some() as u32;
            let (sh, sw) = (params.stride[0] as u32, params.stride[1] as u32);
            let (ph, pw) = (params.padding[0] as u32, params.padding[1] as u32);
            let (dh, dw) = (params.dilation[0] as u32, params.dilation[1] as u32);
            let grp = params.groups.max(1) as u32;
            let (idt, wdt, bdt, odt) = (
                dtype_code(input.dtype)?,
                dtype_code(weight.dtype)?,
                bias.map(|t| dtype_code(t.dtype)).transpose()?.unwrap_or(0),
                dtype_code(out.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (ow.div_ceil(16), oh.div_ceil(16), b * cout),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&ip)
                    .arg(&wp)
                    .arg(&bp)
                    .arg(&op)
                    .arg(&b)
                    .arg(&cin)
                    .arg(&h)
                    .arg(&w)
                    .arg(&cout)
                    .arg(&kh)
                    .arg(&kw)
                    .arg(&oh)
                    .arg(&ow)
                    .arg(&sh)
                    .arg(&sw)
                    .arg(&ph)
                    .arg(&pw)
                    .arg(&dh)
                    .arg(&dw)
                    .arg(&grp)
                    .arg(&hb)
                    .arg(&idt)
                    .arg(&wdt)
                    .arg(&bdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda conv2d: {e:?}")))?;
            Ok(())
        }

        fn upsample_nearest_2x(&self, input: &Tensor, out: &mut Tensor) -> Result<()> {
            let bc = (input.shape.dim(0)? * input.shape.dim(1)?) as u32;
            let h = input.shape.dim(2)? as u32;
            let w = input.shape.dim(3)? as u32;
            let oh = out.shape.dim(2)? as u32;
            let ow = out.shape.dim(3)? as u32;
            if bc == 0 || oh == 0 || ow == 0 {
                return Ok(());
            }
            let f = self.rt.func("upsample_nearest_2x_kernel")?;
            let (ip, op) = (cuda_ptr(input)?, cuda_ptr(out)?);
            let (idt, odt) = (dtype_code(input.dtype)?, dtype_code(out.dtype)?);
            let cfg = LaunchConfig {
                grid_dim: (ow.div_ceil(16), oh.div_ceil(16), bc),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&ip)
                    .arg(&op)
                    .arg(&bc)
                    .arg(&h)
                    .arg(&w)
                    .arg(&oh)
                    .arg(&ow)
                    .arg(&idt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda upsample: {e:?}")))?;
            Ok(())
        }

        fn full_attention(
            &self,
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            scale: f32,
            is_causal: bool,
            out: &mut Tensor,
        ) -> Result<()> {
            let b = q.shape.dim(0)? as u32;
            let sq = q.shape.dim(1)? as u32;
            let hq = q.shape.dim(2)? as u32;
            let d = q.shape.dim(3)? as u32;
            let skv = k.shape.dim(1)? as u32;
            let hkv = k.shape.dim(2)? as u32;
            if b == 0 || sq == 0 || hq == 0 || d == 0 {
                return Ok(());
            }
            let causal = is_causal as u32;
            let f = self.rt.func("full_attention")?;
            let (qp, kp, vp, op) = (cuda_ptr(q)?, cuda_ptr(k)?, cuda_ptr(v)?, cuda_ptr(out)?);
            let (qdt, kdt, vdt, odt) = (
                dtype_code(q.dtype)?,
                dtype_code(k.dtype)?,
                dtype_code(v.dtype)?,
                dtype_code(out.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (hq, sq, b),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&op)
                    .arg(&b)
                    .arg(&sq)
                    .arg(&skv)
                    .arg(&hq)
                    .arg(&hkv)
                    .arg(&d)
                    .arg(&scale)
                    .arg(&causal)
                    .arg(&qdt)
                    .arg(&kdt)
                    .arg(&vdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda full_attention: {e:?}")))?;
            Ok(())
        }

        fn ada_ln_zero(
            &self,
            x: &Tensor,
            shift: &Tensor,
            scale: &Tensor,
            eps: f32,
            out: &mut Tensor,
        ) -> Result<()> {
            let hidden = x.shape.dim(x.shape.rank() - 1)? as u32;
            let rows = if hidden == 0 { 0 } else { (x.numel() / hidden as usize) as u32 };
            if rows == 0 || hidden == 0 {
                return Ok(());
            }
            let f = self.rt.func("ada_ln_zero_kernel")?;
            let (xp, shp, scp, op) = (
                cuda_ptr(x)?,
                cuda_ptr(shift)?,
                cuda_ptr(scale)?,
                cuda_ptr(out)?,
            );
            let (xdt, shdt, scdt, odt) = (
                dtype_code(x.dtype)?,
                dtype_code(shift.dtype)?,
                dtype_code(scale.dtype)?,
                dtype_code(out.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (rows, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&shp)
                    .arg(&scp)
                    .arg(&op)
                    .arg(&rows)
                    .arg(&hidden)
                    .arg(&eps)
                    .arg(&xdt)
                    .arg(&shdt)
                    .arg(&scdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda ada_ln_zero: {e:?}")))?;
            let _ = cuda_buf;
            Ok(())
        }

        fn write_host_bytes(&self, dst: &mut Tensor, bytes: &[u8]) -> Result<()> {
            if !dst.is_contiguous() {
                return Err(RinferError::ShapeMismatch(
                    "write_host_bytes requires contiguous tensor".into(),
                ));
            }
            if bytes.len() > dst.size_bytes() {
                return Err(RinferError::ShapeMismatch(format!(
                    "write_host_bytes len {} > dst len {}",
                    bytes.len(),
                    dst.size_bytes()
                )));
            }
            if bytes.is_empty() {
                return Ok(());
            }
            let ptr = cuda_ptr(dst)?;
            let mut view = unsafe { self.rt.stream.upgrade_device_ptr::<u8>(ptr, bytes.len()) };
            let res = self.rt.stream.memcpy_htod(bytes, &mut view);
            view.leak();
            res.map_err(|e| RinferError::BackendError(format!("cuda write_host_bytes: {e:?}")))?;
            Ok(())
        }

        fn zero_fill(&self, tensor: &mut Tensor) -> Result<()> {
            let len = tensor.size_bytes();
            if len == 0 {
                return Ok(());
            }
            let ptr = cuda_ptr(tensor)?;
            let mut view = unsafe { self.rt.stream.upgrade_device_ptr::<u8>(ptr, len) };
            let res = self.rt.stream.memset_zeros(&mut view);
            view.leak();
            res.map_err(|e| RinferError::BackendError(format!("cuda zero_fill: {e:?}")))?;
            Ok(())
        }

        fn scatter_add_weighted(
            &self,
            src: &Tensor,
            indices: &Tensor,
            weights: &Tensor,
            dst: &mut Tensor,
        ) -> Result<()> {
            let num_rows = src.shape.dim(0)? as u32;
            let hidden = src.shape.dim(1)? as u32;
            let dst_rows = dst.shape.dim(0)? as u32;
            if num_rows == 0 || hidden == 0 {
                return Ok(());
            }
            let f = self.rt.func("scatter_add_weighted_kernel")?;
            let (sp, ip, wp, dp) = (
                cuda_ptr(src)?,
                cuda_ptr(indices)?,
                cuda_ptr(weights)?,
                cuda_ptr(dst)?,
            );
            let (sdt, idt, wdt, ddt) = (
                dtype_code(src.dtype)?,
                dtype_code(indices.dtype)?,
                dtype_code(weights.dtype)?,
                dtype_code(dst.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (hidden.div_ceil(256), num_rows, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&sp)
                    .arg(&ip)
                    .arg(&wp)
                    .arg(&dp)
                    .arg(&num_rows)
                    .arg(&hidden)
                    .arg(&dst_rows)
                    .arg(&sdt)
                    .arg(&idt)
                    .arg(&wdt)
                    .arg(&ddt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda scatter_add_weighted: {e:?}")))?;
            Ok(())
        }

        fn quantize_fp8_per_token(
            &self,
            x: &Tensor,
            out_fp8: &mut Tensor,
            out_scales: &mut Tensor,
        ) -> Result<()> {
            let rows = x.shape.dim(0)? as u32;
            let cols = x.shape.dim(1)? as u32;
            if rows == 0 || cols == 0 {
                return Ok(());
            }
            let f = self.rt.func("quantize_fp8_per_token_kernel")?;
            let (xp, op, sp) = (cuda_ptr(x)?, cuda_ptr(out_fp8)?, cuda_ptr(out_scales)?);
            let (xdt, sdt) = (dtype_code(x.dtype)?, dtype_code(out_scales.dtype)?);
            let cfg = LaunchConfig {
                grid_dim: (rows, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&op)
                    .arg(&sp)
                    .arg(&rows)
                    .arg(&cols)
                    .arg(&xdt)
                    .arg(&sdt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda quantize_fp8_per_token: {e:?}")))?;
            Ok(())
        }

        fn matmul_fp8_w8a8(
            &self,
            a_fp8: &Tensor,
            a_scales: &Tensor,
            w_fp8: &Tensor,
            w_scale_inv: &Tensor,
            block_size: [usize; 2],
            out: &mut Tensor,
        ) -> Result<()> {
            let m = a_fp8.shape.dim(0)? as u32;
            let k = a_fp8.shape.dim(1)? as u32;
            let n = w_fp8.shape.dim(0)? as u32;
            if m == 0 || n == 0 || k == 0 {
                return Ok(());
            }
            if self.rt.sm_version >= 89
                && m >= 16
                && block_size == [0, 0]
                && (k & 15) == 0
                && (n & 15) == 0
                && matches!(out.dtype, DType::F32 | DType::F16 | DType::BF16)
            {
                if self.try_cublaslt_fp8_w8a8(a_fp8, a_scales, w_fp8, w_scale_inv, out)? {
                    return Ok(());
                }
            }

            let (kname, cfg) = if m == 1 {
                (
                    "matmul_fp8_w8a8_vec1",
                    LaunchConfig {
                        grid_dim: (n.div_ceil(16), 1, 1),
                        block_dim: (32, 4, 1),
                        shared_mem_bytes: 0,
                    },
                )
            } else if m <= 8 {
                (
                    "matmul_fp8_w8a8_batched",
                    LaunchConfig {
                        grid_dim: (n.div_ceil(4), 1, 1),
                        block_dim: (32, 4, 1),
                        shared_mem_bytes: 0,
                    },
                )
            } else {
                (
                    "matmul_fp8_w8a8_gemm",
                    LaunchConfig {
                        grid_dim: (n.div_ceil(32), m.div_ceil(32), 1),
                        block_dim: (32, 4, 1),
                        shared_mem_bytes: 0,
                    },
                )
            };
            let f = self.rt.func(kname)?;
            let (ap, asp, wp, wsp, cp) = (
                cuda_ptr(a_fp8)?,
                cuda_ptr(a_scales)?,
                cuda_ptr(w_fp8)?,
                cuda_ptr(w_scale_inv)?,
                cuda_ptr(out)?,
            );
            let br = block_size[0] as u32;
            let bc = block_size[1] as u32;
            let ws_elems = w_scale_inv.numel() as u32;
            let (as_dt, ws_dt, out_dt) = (
                dtype_code(a_scales.dtype)?,
                dtype_code(w_scale_inv.dtype)?,
                dtype_code(out.dtype)?,
            );
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&ap)
                    .arg(&asp)
                    .arg(&wp)
                    .arg(&wsp)
                    .arg(&cp)
                    .arg(&m)
                    .arg(&n)
                    .arg(&k)
                    .arg(&br)
                    .arg(&bc)
                    .arg(&ws_elems)
                    .arg(&as_dt)
                    .arg(&ws_dt)
                    .arg(&out_dt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda matmul_fp8_w8a8: {e:?}")))?;
            Ok(())
        }

        fn supports_cuda_graphs(&self) -> bool {
            true
        }

        fn begin_graph_capture(&self) -> Result<()> {
            self.rt.begin_graph_capture()
        }

        fn end_graph_capture(&self, key: u64) -> Result<bool> {
            self.rt.end_graph_capture(key)
        }

        fn replay_graph(&self, key: u64) -> Result<bool> {
            self.rt.replay_graph(key)
        }

        fn has_captured_graph(&self, key: u64) -> bool {
            self.rt.decode_graphs.has_key(key)
        }

        fn clear_captured_graphs(&self) {
            self.rt.decode_graphs.clear();
        }

        fn batched_head_matmul(&self, a: &Tensor, w: &Tensor, out: &mut Tensor) -> Result<()> {
            let t = a.shape.dim(0)? as u32;
            let h = a.shape.dim(1)? as u32;
            let d_in = a.shape.dim(2)? as u32;
            let d_out = w.shape.dim(1)? as u32;
            if t == 0 || h == 0 || d_out == 0 {
                return Ok(());
            }
            let f = self.rt.func("batched_head_matmul_kernel")?;
            let (ap, wp, op) = (cuda_ptr(a)?, cuda_ptr(w)?, cuda_ptr(out)?);
            let (adt, wdt, odt) = (
                dtype_code(a.dtype)?,
                dtype_code(w.dtype)?,
                dtype_code(out.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (d_out.div_ceil(8), t * h, 1),
                block_dim: (32, 8, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&ap)
                    .arg(&wp)
                    .arg(&op)
                    .arg(&t)
                    .arg(&h)
                    .arg(&d_in)
                    .arg(&d_out)
                    .arg(&adt)
                    .arg(&wdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda batched_head_matmul: {e:?}")))?;
            Ok(())
        }

        fn mla_cache_latent(
            &self,
            c_kv_norm: &Tensor,
            k_pe: &Tensor,
            latent_cache: &mut Tensor,
            slot_mapping: &Tensor,
            kv_scale: Option<f32>,
        ) -> Result<()> {
            let num_tokens = c_kv_norm.shape.dim(0)? as u32;
            if num_tokens == 0 {
                return Ok(());
            }
            let r = c_kv_norm.shape.dim(1)? as u32;
            let d_rope = k_pe.shape.dim(1)? as u32;
            let block_size = latent_cache.shape.dim(2)? as u32;
            let inv_scale = 1.0f32 / kv_scale.unwrap_or(1.0);
            let f = self.rt.func("mla_cache_latent_kernel")?;
            let (cp, pp, lp, sp) = (
                cuda_ptr(c_kv_norm)?,
                cuda_ptr(k_pe)?,
                cuda_ptr(latent_cache)?,
                cuda_ptr(slot_mapping)?,
            );
            let (cdt, pdt, lcdt) = (
                dtype_code(c_kv_norm.dtype)?,
                dtype_code(k_pe.dtype)?,
                dtype_code(latent_cache.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (num_tokens, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&cp)
                    .arg(&pp)
                    .arg(&lp)
                    .arg(&sp)
                    .arg(&num_tokens)
                    .arg(&r)
                    .arg(&d_rope)
                    .arg(&block_size)
                    .arg(&inv_scale)
                    .arg(&cdt)
                    .arg(&pdt)
                    .arg(&lcdt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda mla_cache_latent: {e:?}")))?;
            Ok(())
        }

        fn mla_paged_attention(
            &self,
            q_absorbed: &Tensor,
            q_pe: &Tensor,
            latent_cache: &Tensor,
            block_tables: &Tensor,
            seq_meta_a: &Tensor,
            seq_meta_b: Option<&Tensor>,
            scale: f32,
            is_prefill: bool,
            kv_scale: Option<f32>,
            out_lat: &mut Tensor,
        ) -> Result<()> {
            let total_q = q_absorbed.shape.dim(0)? as u32;
            if total_q == 0 {
                return Ok(());
            }
            let num_heads = q_absorbed.shape.dim(1)? as u32;
            let r = q_absorbed.shape.dim(2)? as u32;
            let d_rope = q_pe.shape.dim(2)? as u32;
            let block_size = latent_cache.shape.dim(2)? as u32;
            let max_num_blocks = block_tables.shape.dim(1)? as u32;
            let num_seqs = if is_prefill {
                seq_meta_b
                    .ok_or_else(|| {
                        RinferError::InvalidArgument(
                            "mla_paged_attention prefill requires seq_lens".into(),
                        )
                    })?
                    .numel() as u32
            } else {
                total_q
            };
            let meta_b = seq_meta_b.unwrap_or(seq_meta_a);
            let is_pre_u32 = u32::from(is_prefill);
            let k_scale = kv_scale.unwrap_or(1.0);
            let f = self.rt.func("mla_paged_attention_kernel")?;
            let (qap, qpp, lcp, btp, map, mbp, op) = (
                cuda_ptr(q_absorbed)?,
                cuda_ptr(q_pe)?,
                cuda_ptr(latent_cache)?,
                cuda_ptr(block_tables)?,
                cuda_ptr(seq_meta_a)?,
                cuda_ptr(meta_b)?,
                cuda_ptr(out_lat)?,
            );
            let (qadt, qpdt, lcdt, odt) = (
                dtype_code(q_absorbed.dtype)?,
                dtype_code(q_pe.dtype)?,
                dtype_code(latent_cache.dtype)?,
                dtype_code(out_lat.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (num_heads, total_q, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&qap)
                    .arg(&qpp)
                    .arg(&lcp)
                    .arg(&btp)
                    .arg(&map)
                    .arg(&mbp)
                    .arg(&op)
                    .arg(&num_seqs)
                    .arg(&num_heads)
                    .arg(&r)
                    .arg(&d_rope)
                    .arg(&block_size)
                    .arg(&max_num_blocks)
                    .arg(&is_pre_u32)
                    .arg(&scale)
                    .arg(&k_scale)
                    .arg(&qadt)
                    .arg(&qpdt)
                    .arg(&lcdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda mla_paged_attention: {e:?}")))?;
            Ok(())
        }

        fn moe_topk_route(
            &self,
            logits: &Tensor,
            correction_bias: Option<&Tensor>,
            top_k: usize,
            is_sigmoid: bool,
            norm_topk_prob: bool,
            scaling_factor: f32,
            out_expert_ids: &mut Tensor,
            out_weights: &mut Tensor,
        ) -> Result<()> {
            let t = logits.shape.dim(0)? as u32;
            let ne = logits.shape.dim(1)? as u32;
            if t == 0 || ne == 0 {
                return Ok(());
            }
            let bias_t = correction_bias.unwrap_or(logits);
            let f = self.rt.func("moe_topk_route_kernel")?;
            let (lp, bp, idp, wp) = (
                cuda_ptr(logits)?,
                cuda_ptr(bias_t)?,
                cuda_ptr(out_expert_ids)?,
                cuda_ptr(out_weights)?,
            );
            let (tk, is_sig, nrm, hb) = (
                top_k as u32,
                u32::from(is_sigmoid),
                u32::from(norm_topk_prob),
                u32::from(correction_bias.is_some()),
            );
            let (ldt, bdt) = (dtype_code(logits.dtype)?, dtype_code(bias_t.dtype)?);
            let cfg = LaunchConfig {
                grid_dim: (t, 1, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&lp)
                    .arg(&bp)
                    .arg(&idp)
                    .arg(&wp)
                    .arg(&t)
                    .arg(&ne)
                    .arg(&tk)
                    .arg(&is_sig)
                    .arg(&nrm)
                    .arg(&hb)
                    .arg(&scaling_factor)
                    .arg(&ldt)
                    .arg(&bdt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda moe_topk_route: {e:?}")))?;
            Ok(())
        }

        fn moe_grouped_gemm(
            &self,
            x: &Tensor,
            w_experts: &Tensor,
            expert_ids: &Tensor,
            ep_start: usize,
            is_first_stage: bool,
            out: &mut Tensor,
        ) -> Result<()> {
            let t = expert_ids.shape.dim(0)? as u32;
            let top_k = expert_ids.shape.dim(1)? as u32;
            let e_local = w_experts.shape.dim(0)? as u32;
            let n = w_experts.shape.dim(1)? as u32;
            let k = w_experts.shape.dim(2)? as u32;
            let slots = t * top_k;
            if slots == 0 || n == 0 {
                return Ok(());
            }
            let f = self.rt.func("moe_grouped_gemm_kernel")?;
            let (xp, wp, ep, op) = (
                cuda_ptr(x)?,
                cuda_ptr(w_experts)?,
                cuda_ptr(expert_ids)?,
                cuda_ptr(out)?,
            );
            let (ep_s, first_u) = (ep_start as u32, u32::from(is_first_stage));
            let (xdt, wdt, odt) = (
                dtype_code(x.dtype)?,
                dtype_code(w_experts.dtype)?,
                dtype_code(out.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (n.div_ceil(8), slots, 1),
                block_dim: (32, 8, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&wp)
                    .arg(&ep)
                    .arg(&op)
                    .arg(&t)
                    .arg(&top_k)
                    .arg(&e_local)
                    .arg(&ep_s)
                    .arg(&n)
                    .arg(&k)
                    .arg(&first_u)
                    .arg(&xdt)
                    .arg(&wdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda moe_grouped_gemm: {e:?}")))?;
            Ok(())
        }

        fn silu_mul_clamped(&self, gate_up: &Tensor, limit: f32, out: &mut Tensor) -> Result<()> {
            let rows = gate_up.shape.dim(0)? as u32;
            let inter = out.shape.dim(1)? as u32;
            if rows == 0 || inter == 0 {
                return Ok(());
            }
            let f = self.rt.func("silu_mul_clamped_kernel")?;
            let (gp, op) = (cuda_ptr(gate_up)?, cuda_ptr(out)?);
            let (idt, odt) = (dtype_code(gate_up.dtype)?, dtype_code(out.dtype)?);
            let cfg = LaunchConfig {
                grid_dim: (inter.div_ceil(16), rows.div_ceil(16), 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&gp)
                    .arg(&op)
                    .arg(&rows)
                    .arg(&inter)
                    .arg(&limit)
                    .arg(&idt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda silu_mul_clamped: {e:?}")))?;
            Ok(())
        }

        fn moe_weighted_reduce(
            &self,
            expert_outs: &Tensor,
            weights: &Tensor,
            expert_ids: &Tensor,
            ep_start: usize,
            ep_end: usize,
            out: &mut Tensor,
        ) -> Result<()> {
            let t = weights.shape.dim(0)? as u32;
            let top_k = weights.shape.dim(1)? as u32;
            let hidden = out.shape.dim(1)? as u32;
            if t == 0 || hidden == 0 {
                return Ok(());
            }
            let f = self.rt.func("moe_weighted_reduce_kernel")?;
            let (sp, wp, ep, op) = (
                cuda_ptr(expert_outs)?,
                cuda_ptr(weights)?,
                cuda_ptr(expert_ids)?,
                cuda_ptr(out)?,
            );
            let (es, ee) = (ep_start as u32, ep_end as u32);
            let (sdt, odt) = (dtype_code(expert_outs.dtype)?, dtype_code(out.dtype)?);
            let cfg = LaunchConfig {
                grid_dim: (hidden.div_ceil(16), t.div_ceil(16), 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&sp)
                    .arg(&wp)
                    .arg(&ep)
                    .arg(&op)
                    .arg(&t)
                    .arg(&top_k)
                    .arg(&hidden)
                    .arg(&es)
                    .arg(&ee)
                    .arg(&sdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda moe_weighted_reduce: {e:?}")))?;
            Ok(())
        }

        fn sigmoid_gate_add(&self, src: &Tensor, gate_logits: &Tensor, dst: &mut Tensor) -> Result<()> {
            let t = src.shape.dim(0)? as u32;
            let hidden = src.shape.dim(1)? as u32;
            if t == 0 || hidden == 0 {
                return Ok(());
            }
            let f = self.rt.func("sigmoid_gate_add_kernel")?;
            let (sp, gp, dp) = (cuda_ptr(src)?, cuda_ptr(gate_logits)?, cuda_ptr(dst)?);
            let (sdt, gdt, ddt) = (
                dtype_code(src.dtype)?,
                dtype_code(gate_logits.dtype)?,
                dtype_code(dst.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (hidden.div_ceil(16), t.div_ceil(16), 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&sp)
                    .arg(&gp)
                    .arg(&dp)
                    .arg(&t)
                    .arg(&hidden)
                    .arg(&sdt)
                    .arg(&gdt)
                    .arg(&ddt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda sigmoid_gate_add: {e:?}")))?;
            Ok(())
        }

        fn mamba2_ssd_step(
            &self,
            proj: &Tensor,
            conv_w: &Tensor,
            a_log: &Tensor,
            d_skip: &Tensor,
            dt_bias: &Tensor,
            norm_w: &Tensor,
            conv_state: &mut Tensor,
            ssm_state: &mut Tensor,
            num_heads: usize,
            head_dim: usize,
            d_state: usize,
            d_conv: usize,
            n_groups: usize,
            out: &mut Tensor,
        ) -> Result<()> {
            let s = proj.shape.dim(0)? as u32;
            if s == 0 {
                return Ok(());
            }
            let in_dim = proj.shape.dim(1)? as u32;
            let d_inner = (num_heads * head_dim) as u32;
            let conv_dim = d_inner + (2 * n_groups * d_state) as u32;
            let conv_out = self.alloc(Shape::new(&[s as usize, conv_dim as usize])?, DType::F32)?;
            let fc = self.rt.func("conv1d_silu_step_kernel")?;
            let (pp, cwp, csp, cop) = (
                cuda_ptr(proj)?,
                cuda_ptr(conv_w)?,
                cuda_ptr(conv_state)?,
                cuda_ptr(&conv_out)?,
            );
            let dcu = d_conv as u32;
            let (pdt, cwdt) = (dtype_code(proj.dtype)?, dtype_code(conv_w.dtype)?);
            let cfg_c = LaunchConfig {
                grid_dim: (conv_dim.div_ceil(64), 1, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&fc)
                    .arg(&pp)
                    .arg(&cwp)
                    .arg(&csp)
                    .arg(&cop)
                    .arg(&s)
                    .arg(&in_dim)
                    .arg(&d_inner)
                    .arg(&conv_dim)
                    .arg(&dcu)
                    .arg(&pdt)
                    .arg(&cwdt)
                    .launch(cfg_c)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda conv1d_silu_step: {e:?}")))?;

            let y_tmp = self.alloc(out.shape, DType::F32)?;
            let fs = self.rt.func("mamba2_ssm_heads_kernel")?;
            let (alp, dsp, dtbp, smp, yp) = (
                cuda_ptr(a_log)?,
                cuda_ptr(d_skip)?,
                cuda_ptr(dt_bias)?,
                cuda_ptr(ssm_state)?,
                cuda_ptr(&y_tmp)?,
            );
            let (nh, hd, ds, ng) = (num_heads as u32, head_dim as u32, d_state as u32, n_groups as u32);
            let odt_f32 = dtype_code(DType::F32)?;
            let cfg_s = LaunchConfig {
                grid_dim: (nh, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&fs)
                    .arg(&pp)
                    .arg(&cop)
                    .arg(&alp)
                    .arg(&dsp)
                    .arg(&dtbp)
                    .arg(&smp)
                    .arg(&yp)
                    .arg(&s)
                    .arg(&in_dim)
                    .arg(&nh)
                    .arg(&hd)
                    .arg(&ds)
                    .arg(&ng)
                    .arg(&conv_dim)
                    .arg(&pdt)
                    .arg(&odt_f32)
                    .launch(cfg_s)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda mamba2_ssm_heads: {e:?}")))?;
            self.rmsnorm(&y_tmp, norm_w, 1e-6, 0.0, out)
        }

        fn gated_deltanet_step(
            &self,
            qkv: &Tensor,
            z: &Tensor,
            a: &Tensor,
            b_in: &Tensor,
            conv_w: &Tensor,
            a_log: &Tensor,
            dt_bias: &Tensor,
            norm_w: &Tensor,
            conv_state: &mut Tensor,
            s_state: &mut Tensor,
            num_k_heads: usize,
            num_v_heads: usize,
            k_head_dim: usize,
            v_head_dim: usize,
            conv_kernel_size: usize,
            out: &mut Tensor,
        ) -> Result<()> {
            let s = qkv.shape.dim(0)? as u32;
            if s == 0 {
                return Ok(());
            }
            let key_dim = num_k_heads * k_head_dim;
            let val_dim = num_v_heads * v_head_dim;
            let conv_dim = (2 * key_dim + val_dim) as u32;
            let conv_out = self.alloc(Shape::new(&[s as usize, conv_dim as usize])?, DType::F32)?;
            let fc = self.rt.func("conv1d_silu_step_kernel")?;
            let (qp, cwp, csp, cop) = (
                cuda_ptr(qkv)?,
                cuda_ptr(conv_w)?,
                cuda_ptr(conv_state)?,
                cuda_ptr(&conv_out)?,
            );
            let zero_u = 0u32;
            let dcu = conv_kernel_size as u32;
            let (qdt, cwdt) = (dtype_code(qkv.dtype)?, dtype_code(conv_w.dtype)?);
            let cfg_c = LaunchConfig {
                grid_dim: (conv_dim.div_ceil(64), 1, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&fc)
                    .arg(&qp)
                    .arg(&cwp)
                    .arg(&csp)
                    .arg(&cop)
                    .arg(&s)
                    .arg(&conv_dim)
                    .arg(&zero_u)
                    .arg(&conv_dim)
                    .arg(&dcu)
                    .arg(&qdt)
                    .arg(&cwdt)
                    .launch(cfg_c)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda gdn conv1d: {e:?}")))?;

            let fg = self.rt.func("gdn_recurrent_kernel")?;
            let (zp, ap, bp, alp, dtbp, nwp, ssp, op) = (
                cuda_ptr(z)?,
                cuda_ptr(a)?,
                cuda_ptr(b_in)?,
                cuda_ptr(a_log)?,
                cuda_ptr(dt_bias)?,
                cuda_ptr(norm_w)?,
                cuda_ptr(s_state)?,
                cuda_ptr(out)?,
            );
            let (nkh, nvh, khd, vhd) = (
                num_k_heads as u32,
                num_v_heads as u32,
                k_head_dim as u32,
                v_head_dim as u32,
            );
            let (zdt, adt, bdt, odt) = (
                dtype_code(z.dtype)?,
                dtype_code(a.dtype)?,
                dtype_code(b_in.dtype)?,
                dtype_code(out.dtype)?,
            );
            let cfg_g = LaunchConfig {
                grid_dim: (nvh, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&fg)
                    .arg(&cop)
                    .arg(&zp)
                    .arg(&ap)
                    .arg(&bp)
                    .arg(&alp)
                    .arg(&dtbp)
                    .arg(&nwp)
                    .arg(&ssp)
                    .arg(&op)
                    .arg(&s)
                    .arg(&nkh)
                    .arg(&nvh)
                    .arg(&khd)
                    .arg(&vhd)
                    .arg(&conv_dim)
                    .arg(&zdt)
                    .arg(&adt)
                    .arg(&bdt)
                    .arg(&odt)
                    .launch(cfg_g)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda gdn_recurrent: {e:?}")))?;
            Ok(())
        }

        fn gated_deltanet_batched(
            &self,
            qkvz: &Tensor,
            ab: &Tensor,
            conv_w: &Tensor,
            a_log: &Tensor,
            dt_bias: &Tensor,
            norm_w: &Tensor,
            conv_pool: &mut Tensor,
            s_pool: &mut Tensor,
            seq_slots: &Tensor,
            query_start_loc: Option<&Tensor>,
            num_seqs: usize,
            num_k_heads: usize,
            num_v_heads: usize,
            k_head_dim: usize,
            v_head_dim: usize,
            conv_kernel_size: usize,
            conv_out_buf: Option<&mut Tensor>,
            out: &mut Tensor,
        ) -> Result<()> {
            let t = qkvz.shape.dim(0)?;
            if t == 0 || num_seqs == 0 {
                return Ok(());
            }
            let key_dim = num_k_heads * k_head_dim;
            let val_dim = num_v_heads * v_head_dim;
            let conv_dim = (2 * key_dim + val_dim) as u32;
            let qkvz_stride = (conv_dim as usize + val_dim) as u32;
            let mut owned_conv_out = None;
            let conv_out_ref: &mut Tensor = match conv_out_buf {
                Some(b) => b,
                None => owned_conv_out.insert(self.alloc(Shape::new(&[t, conv_dim as usize])?, DType::F32)?),
            };

            let (qp, cwp, cpp, cop, ssp, qslp) = (
                cuda_ptr(qkvz)?,
                cuda_ptr(conv_w)?,
                cuda_ptr(conv_pool)?,
                cuda_ptr(conv_out_ref)?,
                cuda_ptr(seq_slots)?,
                query_start_loc.map(cuda_ptr).transpose()?.unwrap_or(0),
            );
            let nsu = num_seqs as u32;
            let dcu = conv_kernel_size as u32;
            let has_qsl = u32::from(query_start_loc.is_some());
            let (qdt, cwdt) = (dtype_code(qkvz.dtype)?, dtype_code(conv_w.dtype)?);
            if has_qsl == 0 && dcu == 4 {
                let fc = self.rt.func("gdn_conv1d_silu_decode_k4_kernel")?;
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&fc)
                        .arg(&qp)
                        .arg(&cwp)
                        .arg(&cpp)
                        .arg(&cop)
                        .arg(&ssp)
                        .arg(&nsu)
                        .arg(&conv_dim)
                        .arg(&qkvz_stride)
                        .arg(&qdt)
                        .arg(&cwdt)
                        .launch(LaunchConfig {
                            grid_dim: (conv_dim.div_ceil(256), nsu, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                }
                .map_err(|e| RinferError::BackendError(format!("cuda gdn_conv1d_decode_k4: {e:?}")))?;
            } else {
                let fc = self.rt.func("gdn_conv1d_silu_batched_kernel")?;
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&fc)
                        .arg(&qp)
                        .arg(&cwp)
                        .arg(&cpp)
                        .arg(&cop)
                        .arg(&ssp)
                        .arg(&qslp)
                        .arg(&nsu)
                        .arg(&conv_dim)
                        .arg(&qkvz_stride)
                        .arg(&dcu)
                        .arg(&has_qsl)
                        .arg(&qdt)
                        .arg(&cwdt)
                        .launch(LaunchConfig {
                            grid_dim: (conv_dim.div_ceil(256), nsu, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                }
                .map_err(|e| RinferError::BackendError(format!("cuda gdn_conv1d_batched: {e:?}")))?;
            }

            let (abp, alp, dtbp, nwp, spp, op) = (
                cuda_ptr(ab)?,
                cuda_ptr(a_log)?,
                cuda_ptr(dt_bias)?,
                cuda_ptr(norm_w)?,
                cuda_ptr(s_pool)?,
                cuda_ptr(out)?,
            );
            let (nkh, nvh, khd, vhd) = (
                num_k_heads as u32,
                num_v_heads as u32,
                k_head_dim as u32,
                v_head_dim as u32,
            );
            let (abdt, odt) = (dtype_code(ab.dtype)?, dtype_code(out.dtype)?);

            if k_head_dim == 128 && v_head_dim == 128 {
                let need_elems = t * val_dim;
                let ws_guard = self.rt.ensure_gdn_ws(need_elems)?;
                let mut launched_vtiled = false;
                if t <= u32::MAX as usize && (t as u32) <= 65535 {
                    if let Some((ref o_buf, cap)) = *ws_guard {
                        if cap >= need_elems {
                            let ofp = o_buf.device_ptr(&self.rt.stream).0;
                            let tu = t as u32;
                            if has_qsl == 0 {
                                let fv = self.rt.func("gdn_recurrent_decode_d128_vtiled_kernel")?;
                                unsafe {
                                    self.rt
                                        .stream
                                        .launch_builder(&fv)
                                        .arg(&cop)
                                        .arg(&abp)
                                        .arg(&alp)
                                        .arg(&dtbp)
                                        .arg(&spp)
                                        .arg(&ofp)
                                        .arg(&ssp)
                                        .arg(&nsu)
                                        .arg(&nkh)
                                        .arg(&nvh)
                                        .arg(&conv_dim)
                                        .arg(&abdt)
                                        .launch(LaunchConfig {
                                            grid_dim: (nvh * 4, nsu, 1),
                                            block_dim: (128, 1, 1),
                                            shared_mem_bytes: 0,
                                        })
                                }
                                .map_err(|e| {
                                    RinferError::BackendError(format!(
                                        "cuda gdn_recurrent_decode_d128_vtiled: {e:?}"
                                    ))
                                })?;
                            } else {
                                let fv = self.rt.func("gdn_recurrent_batched_d128_vtiled_kernel")?;
                                unsafe {
                                    self.rt
                                        .stream
                                        .launch_builder(&fv)
                                        .arg(&cop)
                                        .arg(&abp)
                                        .arg(&alp)
                                        .arg(&dtbp)
                                        .arg(&spp)
                                        .arg(&ofp)
                                        .arg(&ssp)
                                        .arg(&qslp)
                                        .arg(&nsu)
                                        .arg(&nkh)
                                        .arg(&nvh)
                                        .arg(&conv_dim)
                                        .arg(&has_qsl)
                                        .arg(&abdt)
                                        .launch(LaunchConfig {
                                            grid_dim: (nvh * 4, nsu, 1),
                                            block_dim: (128, 1, 1),
                                            shared_mem_bytes: 0,
                                        })
                                }
                                .map_err(|e| {
                                    RinferError::BackendError(format!(
                                        "cuda gdn_recurrent_batched_d128_vtiled: {e:?}"
                                    ))
                                })?;
                            }

                            let fn_gate = self.rt.func("gdn_rmsnorm_silu_gate_kernel")?;
                            unsafe {
                                self.rt
                                    .stream
                                    .launch_builder(&fn_gate)
                                    .arg(&ofp)
                                    .arg(&qp)
                                    .arg(&nwp)
                                    .arg(&op)
                                    .arg(&tu)
                                    .arg(&nvh)
                                    .arg(&conv_dim)
                                    .arg(&qdt)
                                    .arg(&odt)
                                    .launch(LaunchConfig {
                                        grid_dim: (nvh, tu, 1),
                                        block_dim: (128, 1, 1),
                                        shared_mem_bytes: 0,
                                    })
                            }
                            .map_err(|e| {
                                RinferError::BackendError(format!(
                                    "cuda gdn_rmsnorm_silu_gate: {e:?}"
                                ))
                            })?;
                            launched_vtiled = true;
                        }
                    }
                }
                if !launched_vtiled {
                    let fr = self.rt.func("gdn_recurrent_batched_d128_kernel")?;
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&fr)
                            .arg(&cop)
                            .arg(&qp)
                            .arg(&abp)
                            .arg(&alp)
                            .arg(&dtbp)
                            .arg(&nwp)
                            .arg(&spp)
                            .arg(&op)
                            .arg(&ssp)
                            .arg(&qslp)
                            .arg(&nsu)
                            .arg(&nkh)
                            .arg(&nvh)
                            .arg(&conv_dim)
                            .arg(&has_qsl)
                            .arg(&qdt)
                            .arg(&abdt)
                            .arg(&odt)
                            .launch(LaunchConfig {
                                grid_dim: (nvh, nsu, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                    }
                    .map_err(|e| {
                        RinferError::BackendError(format!("cuda gdn_recurrent_batched_d128: {e:?}"))
                    })?;
                }
            } else {
                let fr = self.rt.func("gdn_recurrent_batched_generic_kernel")?;
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&fr)
                        .arg(&cop)
                        .arg(&qp)
                        .arg(&abp)
                        .arg(&alp)
                        .arg(&dtbp)
                        .arg(&nwp)
                        .arg(&spp)
                        .arg(&op)
                        .arg(&ssp)
                        .arg(&qslp)
                        .arg(&nsu)
                        .arg(&nkh)
                        .arg(&nvh)
                        .arg(&khd)
                        .arg(&vhd)
                        .arg(&conv_dim)
                        .arg(&has_qsl)
                        .arg(&qdt)
                        .arg(&abdt)
                        .arg(&odt)
                        .launch(LaunchConfig {
                            grid_dim: (nvh, nsu, 1),
                            block_dim: (32, 1, 1),
                            shared_mem_bytes: 0,
                        })
                }
                .map_err(|e| RinferError::BackendError(format!("cuda gdn_recurrent_batched_generic: {e:?}")))?;
            }
            Ok(())
        }

        fn lightning_linear_attn_step(
            &self,
            qkvg: &Tensor,
            slopes: &Tensor,
            norm_w: &Tensor,
            s_state: &mut Tensor,
            num_heads: usize,
            head_dim: usize,
            out: &mut Tensor,
        ) -> Result<()> {
            let s = qkvg.shape.dim(0)? as u32;
            if s == 0 {
                return Ok(());
            }
            let f = self.rt.func("lightning_linear_attn_kernel")?;
            let (qp, slp, nwp, ssp, op) = (
                cuda_ptr(qkvg)?,
                cuda_ptr(slopes)?,
                cuda_ptr(norm_w)?,
                cuda_ptr(s_state)?,
                cuda_ptr(out)?,
            );
            let (nh, hd) = (num_heads as u32, head_dim as u32);
            let (qdt, odt) = (dtype_code(qkvg.dtype)?, dtype_code(out.dtype)?);
            let cfg = LaunchConfig {
                grid_dim: (nh, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&qp)
                    .arg(&slp)
                    .arg(&nwp)
                    .arg(&ssp)
                    .arg(&op)
                    .arg(&s)
                    .arg(&nh)
                    .arg(&hd)
                    .arg(&qdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda lightning_linear_attn: {e:?}")))?;
            Ok(())
        }

        fn apply_sampling_penalties(
            &self,
            logits: &mut Tensor,
            history_tokens: &Tensor,
            history_counts: &Tensor,
            rep_penalties: &Tensor,
            freq_penalties: &Tensor,
            pres_penalties: &Tensor,
        ) -> Result<()> {
            let b = logits.shape.dim(0)? as u32;
            let v = logits.shape.dim(1)? as u32;
            let hist_stride = history_tokens.shape.dim(1)? as u32;
            if b == 0 || v == 0 || hist_stride == 0 {
                return Ok(());
            }
            let f = self.rt.func("apply_sampling_penalties_kernel")?;
            let (lp, htp, hcp, rp, fp, pp) = (
                cuda_ptr(logits)?,
                cuda_ptr(history_tokens)?,
                cuda_ptr(history_counts)?,
                cuda_ptr(rep_penalties)?,
                cuda_ptr(freq_penalties)?,
                cuda_ptr(pres_penalties)?,
            );
            let ldt = dtype_code(logits.dtype)?;
            let cfg = LaunchConfig {
                grid_dim: (b, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&lp)
                    .arg(&htp)
                    .arg(&hcp)
                    .arg(&rp)
                    .arg(&fp)
                    .arg(&pp)
                    .arg(&b)
                    .arg(&v)
                    .arg(&hist_stride)
                    .arg(&ldt)
                    .launch(cfg)
            }
            .map_err(|e| {
                RinferError::BackendError(format!("cuda apply_sampling_penalties: {e:?}"))
            })?;
            Ok(())
        }

        fn apply_token_bitmask(&self, logits: &mut Tensor, bitmask: &Tensor) -> Result<()> {
            let b = logits.shape.dim(0)? as u32;
            let v = logits.shape.dim(1)? as u32;
            let mask_words = bitmask.shape.dim(1)? as u32;
            if b == 0 || v == 0 {
                return Ok(());
            }
            let f = self.rt.func("apply_token_bitmask_kernel")?;
            let (lp, mp) = (cuda_ptr(logits)?, cuda_ptr(bitmask)?);
            let ldt = dtype_code(logits.dtype)?;
            let cfg = LaunchConfig {
                grid_dim: (v.div_ceil(256), b, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&lp)
                    .arg(&mp)
                    .arg(&b)
                    .arg(&v)
                    .arg(&mask_words)
                    .arg(&ldt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda apply_token_bitmask: {e:?}")))?;
            Ok(())
        }

        fn sample_logits(
            &self,
            logits: &Tensor,
            temperatures: &Tensor,
            top_ks: &Tensor,
            top_ps: &Tensor,
            min_ps: &Tensor,
            seeds: &Tensor,
            out_tokens: &mut Tensor,
        ) -> Result<()> {
            let b = logits.shape.dim(0)? as u32;
            let v = logits.shape.dim(1)? as u32;
            if b == 0 || v == 0 {
                return Ok(());
            }
            let ldt = dtype_code(logits.dtype)?;
            if v >= 8192 {
                let raw_chunk = (v as usize).div_ceil(64).div_ceil(256) * 256;
                let chunk_size = raw_chunk.max(4096) as u32;
                let num_chunks = v.div_ceil(chunk_size);
                let b_us = b as usize;
                let nc_us = num_chunks as usize;

                let stats_f = self.alloc(Shape::from_dims(&[b_us * nc_us * 3]), DType::F32)?;
                let stats_u = self.alloc(Shape::from_dims(&[b_us * nc_us * 2]), DType::U32)?;
                let row_meta = self.alloc(Shape::from_dims(&[b_us * 2]), DType::U32)?;
                let cand_logits = self.alloc(Shape::from_dims(&[b_us * 2048]), DType::F32)?;
                let cand_ids = self.alloc(Shape::from_dims(&[b_us * 2048]), DType::U32)?;

                let (lp, tp, tkp, tpp, mpp, sp, op) = (
                    cuda_ptr(logits)?,
                    cuda_ptr(temperatures)?,
                    cuda_ptr(top_ks)?,
                    cuda_ptr(top_ps)?,
                    cuda_ptr(min_ps)?,
                    cuda_ptr(seeds)?,
                    cuda_ptr(out_tokens)?,
                );
                let (sfp, sup, rmp, clp, cip) = (
                    cuda_ptr(&stats_f)?,
                    cuda_ptr(&stats_u)?,
                    cuda_ptr(&row_meta)?,
                    cuda_ptr(&cand_logits)?,
                    cuda_ptr(&cand_ids)?,
                );

                let f_st = self.rt.func("sample_splitv_stats_kernel")?;
                let cfg_sv = LaunchConfig {
                    grid_dim: (num_chunks, b, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f_st)
                        .arg(&lp)
                        .arg(&tp)
                        .arg(&sfp)
                        .arg(&sup)
                        .arg(&rmp)
                        .arg(&b)
                        .arg(&v)
                        .arg(&chunk_size)
                        .arg(&num_chunks)
                        .arg(&ldt)
                        .launch(cfg_sv)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda sample_splitv_stats: {e:?}")))?;

                let f_cp = self.rt.func("sample_splitv_compact_kernel")?;
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f_cp)
                        .arg(&lp)
                        .arg(&tp)
                        .arg(&mpp)
                        .arg(&sp)
                        .arg(&sfp)
                        .arg(&sup)
                        .arg(&rmp)
                        .arg(&clp)
                        .arg(&cip)
                        .arg(&op)
                        .arg(&b)
                        .arg(&v)
                        .arg(&chunk_size)
                        .arg(&num_chunks)
                        .arg(&ldt)
                        .launch(cfg_sv)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda sample_splitv_compact: {e:?}")))?;

                let f_fn = self.rt.func("sample_splitv_finalize_kernel")?;
                let cfg_fn = LaunchConfig {
                    grid_dim: (b, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f_fn)
                        .arg(&tp)
                        .arg(&tkp)
                        .arg(&tpp)
                        .arg(&mpp)
                        .arg(&sp)
                        .arg(&sfp)
                        .arg(&sup)
                        .arg(&rmp)
                        .arg(&clp)
                        .arg(&cip)
                        .arg(&op)
                        .arg(&b)
                        .arg(&v)
                        .arg(&num_chunks)
                        .launch(cfg_fn)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda sample_splitv_finalize: {e:?}")))?;
                return Ok(());
            }

            let f = self.rt.func("sample_logits_kernel")?;
            let (lp, tp, tkp, tpp, mpp, sp, op) = (
                cuda_ptr(logits)?,
                cuda_ptr(temperatures)?,
                cuda_ptr(top_ks)?,
                cuda_ptr(top_ps)?,
                cuda_ptr(min_ps)?,
                cuda_ptr(seeds)?,
                cuda_ptr(out_tokens)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (b, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&lp)
                    .arg(&tp)
                    .arg(&tkp)
                    .arg(&tpp)
                    .arg(&mpp)
                    .arg(&sp)
                    .arg(&op)
                    .arg(&b)
                    .arg(&v)
                    .arg(&ldt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda sample_logits: {e:?}")))?;
            Ok(())
        }

        fn paged_attention_tree(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            block_tables: &Tensor,
            prefix_len: usize,
            tree_mask: &Tensor,
            scale: f32,
            sliding_window: Option<usize>,
            logit_softcap: Option<f32>,
            kv_scale: Option<(f32, f32)>,
            out: &mut Tensor,
        ) -> Result<()> {
            let n_tree = q.shape.dim(0)? as u32;
            if n_tree == 0 {
                return Ok(());
            }
            let num_q_heads = q.shape.dim(1)? as u32;
            let head_dim = q.shape.dim(2)? as u32;
            let num_kv_heads = k_cache.shape.dim(1)? as u32;
            let block_size = k_cache.shape.dim(2)? as u32;
            let mask_words = tree_mask.shape.dim(1)? as u32;
            let prefix_len_u = prefix_len as u32;
            let sw = sliding_window.unwrap_or(0) as u32;
            let cap = logit_softcap.unwrap_or(0.0);
            let (ks, vs) = kv_scale.unwrap_or((1.0, 1.0));
            let (qdt, kvdt, odt) = (
                dtype_code(q.dtype)?,
                dtype_code(k_cache.dtype)?,
                dtype_code(out.dtype)?,
            );
            let f = self.rt.func("paged_attention_tree_kernel")?;
            let (qp, kcp, vcp, btp, tmp, op) = (
                cuda_ptr(q)?,
                cuda_ptr(k_cache)?,
                cuda_ptr(v_cache)?,
                cuda_ptr(block_tables)?,
                cuda_ptr(tree_mask)?,
                cuda_ptr(out)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (num_q_heads, n_tree, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&qp)
                    .arg(&kcp)
                    .arg(&vcp)
                    .arg(&btp)
                    .arg(&tmp)
                    .arg(&op)
                    .arg(&n_tree)
                    .arg(&prefix_len_u)
                    .arg(&num_q_heads)
                    .arg(&num_kv_heads)
                    .arg(&head_dim)
                    .arg(&block_size)
                    .arg(&mask_words)
                    .arg(&sw)
                    .arg(&scale)
                    .arg(&cap)
                    .arg(&ks)
                    .arg(&vs)
                    .arg(&qdt)
                    .arg(&kvdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda paged_attention_tree: {e:?}")))?;
            Ok(())
        }

        fn compact_kv_slots(
            &self,
            k_caches: &mut [Tensor],
            v_caches: &mut [Tensor],
            src_slots: &[i32],
            dst_slots: &[i32],
        ) -> Result<()> {
            if src_slots.len() != dst_slots.len() {
                return Err(RinferError::InvalidArgument(
                    "compact_kv_slots src/dst len mismatch".into(),
                ));
            }
            let n = src_slots.len();
            if n == 0 {
                return Ok(());
            }
            let src_t = self.from_host_bytes(
                bytemuck::cast_slice(src_slots),
                Shape::from_dims(&[n]),
                DType::I32,
            )?;
            let dst_t = self.from_host_bytes(
                bytemuck::cast_slice(dst_slots),
                Shape::from_dims(&[n]),
                DType::I32,
            )?;
            let mut max_bytes = 0usize;
            for cache in k_caches.iter().chain(v_caches.iter()) {
                let hkv = cache.shape.dim(1)?;
                let hd = cache.shape.dim(3)?;
                max_bytes = max_bytes.max(n * hkv * hd * cache.dtype.size_bytes());
            }
            if max_bytes == 0 {
                return Ok(());
            }
            let staging = self.alloc(Shape::from_dims(&[max_bytes]), DType::U8)?;
            let f = self.rt.func("kv_slot_transfer_kernel")?;
            let (sp_ptr, dp_ptr, st_ptr) = (cuda_ptr(&src_t)?, cuda_ptr(&dst_t)?, cuda_ptr(&staging)?);

            let run_one = |cache: &mut Tensor| -> Result<()> {
                let num_blocks = cache.shape.dim(0)?;
                let num_kv_heads = cache.shape.dim(1)?;
                let block_size = cache.shape.dim(2)?;
                let head_dim = cache.shape.dim(3)?;
                let row_bytes = (head_dim * cache.dtype.size_bytes()) as u32;
                let max_blk = src_slots
                    .iter()
                    .chain(dst_slots.iter())
                    .filter(|&&s| s >= 0)
                    .map(|&s| (s as usize) / block_size)
                    .max()
                    .unwrap_or(0);
                if max_blk >= num_blocks {
                    return Ok(());
                }
                let cp = cuda_ptr(cache)?;
                let (nu, hkvu, bsu) = (n as u32, num_kv_heads as u32, block_size as u32);
                let cfg = LaunchConfig {
                    grid_dim: (nu, hkvu, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                for (dir, slot_ptr) in [(0u32, sp_ptr), (1u32, dp_ptr)] {
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f)
                            .arg(&cp)
                            .arg(&st_ptr)
                            .arg(&slot_ptr)
                            .arg(&nu)
                            .arg(&hkvu)
                            .arg(&bsu)
                            .arg(&row_bytes)
                            .arg(&dir)
                            .launch(cfg)
                    }
                    .map_err(|e| {
                        RinferError::BackendError(format!("cuda kv_slot_transfer: {e:?}"))
                    })?;
                }
                Ok(())
            };
            for kc in k_caches.iter_mut() {
                run_one(kc)?;
            }
            for vc in v_caches.iter_mut() {
                run_one(vc)?;
            }
            Ok(())
        }

        fn inkling2_l2_clip_scale(
            &self,
            x: &mut Tensor,
            scale: Option<&Tensor>,
            positions: Option<&Tensor>,
            threshold: f32,
            log_alpha: f32,
            log_n_floor: f32,
        ) -> Result<()> {
            let t = x.shape.dim(0)? as u32;
            let h = x.shape.dim(1)? as u32;
            let d = x.shape.dim(2)? as u32;
            if t == 0 || h == 0 || d == 0 {
                return Ok(());
            }
            let xp = cuda_ptr(x)?;
            let (scp, has_sc, sc_dt) = match scale {
                Some(s) => (cuda_ptr(s)?, 1u32, dtype_code(s.dtype)?),
                None => (xp, 0u32, 0i32),
            };
            let (pp, has_pos) = match positions {
                Some(p) => (cuda_ptr(p)?, 1u32),
                None => (xp, 0u32),
            };
            let xdt = dtype_code(x.dtype)?;
            let f = self.rt.func("inkling2_l2_clip_scale_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (h, t, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&scp)
                    .arg(&pp)
                    .arg(&t)
                    .arg(&h)
                    .arg(&d)
                    .arg(&has_sc)
                    .arg(&has_pos)
                    .arg(&threshold)
                    .arg(&log_alpha)
                    .arg(&log_n_floor)
                    .arg(&xdt)
                    .arg(&sc_dt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda inkling2_l2_clip_scale: {e:?}")))?;
            Ok(())
        }

        fn inkling2_unweighted_rmsnorm(
            &self,
            x: &Tensor,
            eps: f32,
            out: &mut Tensor,
        ) -> Result<()> {
            let rank = x.shape.rank();
            if rank == 0 {
                return Err(RinferError::ShapeMismatch("empty rank for inkling2_unweighted_rmsnorm".into()));
            }
            let cols = x.shape.dim(rank - 1)?;
            let rows = x.numel() / cols.max(1);
            if rows == 0 || cols == 0 {
                return Ok(());
            }
            let (xp, op) = (cuda_ptr(x)?, cuda_ptr(out)?);
            let (rows_u, cols_u) = (rows as u32, cols as u32);
            let (xdt, odt) = (dtype_code(x.dtype)?, dtype_code(out.dtype)?);
            let f = self.rt.func("inkling2_unweighted_rmsnorm_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (rows_u, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&op)
                    .arg(&rows_u)
                    .arg(&cols_u)
                    .arg(&eps)
                    .arg(&xdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda inkling2_unweighted_rmsnorm: {e:?}")))?;
            Ok(())
        }

        fn inkling2_sconv_static(
            &self,
            x: &Tensor,
            weight: &Tensor,
            conv_pool: &mut Tensor,
            seq_slots: &Tensor,
            query_start_loc: Option<&Tensor>,
            num_seqs: usize,
            kernel_size: usize,
            out: &mut Tensor,
        ) -> Result<()> {
            let t = x.shape.dim(0)?;
            let c = x.shape.dim(1)?;
            if num_seqs == 0 || t == 0 || c == 0 {
                return Ok(());
            }
            let (xp, wp, cp, ssp, op) = (
                cuda_ptr(x)?,
                cuda_ptr(weight)?,
                cuda_ptr(conv_pool)?,
                cuda_ptr(seq_slots)?,
                cuda_ptr(out)?,
            );
            let (nseq_u, cu, ku) = (num_seqs as u32, c as u32, kernel_size as u32);
            let (xdt, wdt, odt) = (
                dtype_code(x.dtype)?,
                dtype_code(weight.dtype)?,
                dtype_code(out.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (cu.div_ceil(256), nseq_u, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            if let Some(qsl) = query_start_loc {
                let qslp = cuda_ptr(qsl)?;
                let f = self.rt.func("inkling2_sconv_static_prefill_kernel")?;
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&xp)
                        .arg(&wp)
                        .arg(&cp)
                        .arg(&ssp)
                        .arg(&qslp)
                        .arg(&op)
                        .arg(&nseq_u)
                        .arg(&cu)
                        .arg(&ku)
                        .arg(&xdt)
                        .arg(&wdt)
                        .arg(&odt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda inkling2_sconv_static_prefill: {e:?}")))?;
            } else {
                let f = self.rt.func("inkling2_sconv_static_decode_kernel")?;
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&xp)
                        .arg(&wp)
                        .arg(&cp)
                        .arg(&ssp)
                        .arg(&op)
                        .arg(&nseq_u)
                        .arg(&cu)
                        .arg(&ku)
                        .arg(&xdt)
                        .arg(&wdt)
                        .arg(&odt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda inkling2_sconv_static_decode: {e:?}")))?;
            }
            Ok(())
        }

        fn inkling2_sconv_dynamic(
            &self,
            x: &Tensor,
            static_w: &Tensor,
            dyn_w: &Tensor,
            conv_pool: &mut Tensor,
            seq_slots: &Tensor,
            query_start_loc: Option<&Tensor>,
            num_seqs: usize,
            num_heads: usize,
            kernel_size: usize,
            out: &mut Tensor,
        ) -> Result<()> {
            let t = x.shape.dim(0)?;
            let c = x.shape.dim(1)?;
            if num_seqs == 0 || t == 0 || c == 0 {
                return Ok(());
            }
            let (xp, swp, dwp, cp, ssp, op) = (
                cuda_ptr(x)?,
                cuda_ptr(static_w)?,
                cuda_ptr(dyn_w)?,
                cuda_ptr(conv_pool)?,
                cuda_ptr(seq_slots)?,
                cuda_ptr(out)?,
            );
            let (nseq_u, cu, hu, ku) = (
                num_seqs as u32,
                c as u32,
                num_heads as u32,
                kernel_size as u32,
            );
            let (xdt, swdt, dwdt, odt) = (
                dtype_code(x.dtype)?,
                dtype_code(static_w.dtype)?,
                dtype_code(dyn_w.dtype)?,
                dtype_code(out.dtype)?,
            );
            let cfg = LaunchConfig {
                grid_dim: (cu.div_ceil(256), nseq_u, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            if let Some(qsl) = query_start_loc {
                let qslp = cuda_ptr(qsl)?;
                let f = self.rt.func("inkling2_sconv_dynamic_prefill_kernel")?;
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&xp)
                        .arg(&swp)
                        .arg(&dwp)
                        .arg(&cp)
                        .arg(&ssp)
                        .arg(&qslp)
                        .arg(&op)
                        .arg(&nseq_u)
                        .arg(&cu)
                        .arg(&hu)
                        .arg(&ku)
                        .arg(&xdt)
                        .arg(&swdt)
                        .arg(&dwdt)
                        .arg(&odt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda inkling2_sconv_dynamic_prefill: {e:?}")))?;
            } else {
                let f = self.rt.func("inkling2_sconv_dynamic_decode_kernel")?;
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&xp)
                        .arg(&swp)
                        .arg(&dwp)
                        .arg(&cp)
                        .arg(&ssp)
                        .arg(&op)
                        .arg(&nseq_u)
                        .arg(&cu)
                        .arg(&hu)
                        .arg(&ku)
                        .arg(&xdt)
                        .arg(&swdt)
                        .arg(&dwdt)
                        .arg(&odt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda inkling2_sconv_dynamic_decode: {e:?}")))?;
            }
            Ok(())
        }

        fn inkling2_attn_res_mix(
            &self,
            states: &[&Tensor],
            queries: &Tensor,
            eps: f32,
            out: &mut Tensor,
        ) -> Result<()> {
            let k = states.len();
            if k == 0 || k > 6 {
                return Err(RinferError::InvalidArgument(format!(
                    "inkling2_attn_res_mix expects 1..=6 states, got {k}"
                )));
            }
            let t = states[0].shape.dim(0)?;
            let h = states[0].shape.dim(1)?;
            let q = queries.shape.dim(0)?;
            if t == 0 || h == 0 || q == 0 {
                return Ok(());
            }
            let mut ptrs = [cuda_ptr(states[0])?; 6];
            let mut state_dts: u32 = 0;
            for (i, s) in states.iter().enumerate() {
                ptrs[i] = cuda_ptr(s)?;
                let dt = dtype_code(s.dtype)? as u32;
                state_dts |= (dt & 0xF) << (i * 4);
            }
            let (qp, op) = (cuda_ptr(queries)?, cuda_ptr(out)?);
            let (ku, qu, tu, hu) = (k as u32, q as u32, t as u32, h as u32);
            let (qdt, odt) = (dtype_code(queries.dtype)?, dtype_code(out.dtype)?);
            let f = self.rt.func("inkling2_attn_res_mix_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (tu, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&ptrs[0])
                    .arg(&ptrs[1])
                    .arg(&ptrs[2])
                    .arg(&ptrs[3])
                    .arg(&ptrs[4])
                    .arg(&ptrs[5])
                    .arg(&state_dts)
                    .arg(&ku)
                    .arg(&qp)
                    .arg(&qu)
                    .arg(&op)
                    .arg(&tu)
                    .arg(&hu)
                    .arg(&eps)
                    .arg(&qdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda inkling2_attn_res_mix: {e:?}")))?;
            Ok(())
        }

        fn inkling2_message_gate(
            &self,
            hidden: &Tensor,
            message: &Tensor,
            forget_pre: &Tensor,
            gain_pre: &Tensor,
            out: &mut Tensor,
        ) -> Result<()> {
            let n = hidden.numel();
            if n == 0 {
                return Ok(());
            }
            let (hp, mp, fp, gp, op) = (
                cuda_ptr(hidden)?,
                cuda_ptr(message)?,
                cuda_ptr(forget_pre)?,
                cuda_ptr(gain_pre)?,
                cuda_ptr(out)?,
            );
            let (hdt, mdt, fdt, gdt, odt) = (
                dtype_code(hidden.dtype)?,
                dtype_code(message.dtype)?,
                dtype_code(forget_pre.dtype)?,
                dtype_code(gain_pre.dtype)?,
                dtype_code(out.dtype)?,
            );
            let nu = n as u32;
            let f = self.rt.func("inkling2_message_gate_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (nu.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&hp)
                    .arg(&mp)
                    .arg(&fp)
                    .arg(&gp)
                    .arg(&op)
                    .arg(&nu)
                    .arg(&hdt)
                    .arg(&mdt)
                    .arg(&fdt)
                    .arg(&gdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda inkling2_message_gate: {e:?}")))?;
            Ok(())
        }

        fn inkling2_sigmoid_mul(&self, a: &Tensor, gate: &Tensor, out: &mut Tensor) -> Result<()> {
            let n = a.numel();
            if n == 0 {
                return Ok(());
            }
            let (ap, gp, op) = (cuda_ptr(a)?, cuda_ptr(gate)?, cuda_ptr(out)?);
            let (adt, gdt, odt) = (
                dtype_code(a.dtype)?,
                dtype_code(gate.dtype)?,
                dtype_code(out.dtype)?,
            );
            let nu = n as u32;
            let f = self.rt.func("inkling2_sigmoid_mul_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (nu.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&ap)
                    .arg(&gp)
                    .arg(&op)
                    .arg(&nu)
                    .arg(&adt)
                    .arg(&gdt)
                    .arg(&odt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda inkling2_sigmoid_mul: {e:?}")))?;
            Ok(())
        }

        fn inkling2_paged_attention_decode(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            block_tables: &Tensor,
            context_lens: &Tensor,
            rel_states: &Tensor,
            rel_proj_t: &Tensor,
            sinks: &Tensor,
            scale: f32,
            sliding_window: Option<usize>,
            kv_scale: Option<(f32, f32)>,
            gate: Option<&Tensor>,
            out: &mut Tensor,
        ) -> Result<()> {
            let num_seqs = q.shape.dim(0)? as u32;
            let num_q_heads = q.shape.dim(1)? as u32;
            let head_dim = q.shape.dim(2)? as u32;
            if num_seqs == 0 || num_q_heads == 0 || head_dim == 0 {
                return Ok(());
            }
            let num_kv_heads = k_cache.shape.dim(1)? as u32;
            let block_size = k_cache.shape.dim(2)? as u32;
            let max_num_blocks = block_tables.shape.dim(1)? as u32;
            let d_rel = rel_states.shape.dim(2)? as u32;
            let rel_extent = rel_proj_t.shape.dim(0)? as u32;
            let sw = sliding_window.unwrap_or(0) as u32;
            let (ks, vs) = kv_scale.unwrap_or((1.0, 1.0));
            let (qp, kcp, vcp, btp, clp, rsp, rpp, skp, op) = (
                cuda_ptr(q)?,
                cuda_ptr(k_cache)?,
                cuda_ptr(v_cache)?,
                cuda_ptr(block_tables)?,
                cuda_ptr(context_lens)?,
                cuda_ptr(rel_states)?,
                cuda_ptr(rel_proj_t)?,
                cuda_ptr(sinks)?,
                cuda_ptr(out)?,
            );
            let (gp, has_gate, gdt) = match gate {
                Some(g) => (cuda_ptr(g)?, 1u32, dtype_code(g.dtype)?),
                None => (qp, 0u32, 0i32),
            };
            let (qdt, kvdt, rdt, skdt, odt) = (
                dtype_code(q.dtype)?,
                dtype_code(k_cache.dtype)?,
                dtype_code(rel_states.dtype)?,
                dtype_code(sinks.dtype)?,
                dtype_code(out.dtype)?,
            );
            let use_vec = head_dim == 128
                && d_rel == 16
                && matches!(k_cache.dtype, DType::BF16 | DType::F16 | DType::F8E4M3)
                && (kcp & 15) == 0
                && (vcp & 15) == 0;
            if use_vec {
                let f = self.rt.func("inkling2_paged_attention_decode_d128_vec")?;
                let cfg = LaunchConfig {
                    grid_dim: (num_q_heads, num_seqs, 1),
                    block_dim: (32, 4, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&qp)
                        .arg(&kcp)
                        .arg(&vcp)
                        .arg(&btp)
                        .arg(&clp)
                        .arg(&rsp)
                        .arg(&rpp)
                        .arg(&skp)
                        .arg(&gp)
                        .arg(&op)
                        .arg(&num_seqs)
                        .arg(&num_q_heads)
                        .arg(&num_kv_heads)
                        .arg(&block_size)
                        .arg(&max_num_blocks)
                        .arg(&sw)
                        .arg(&rel_extent)
                        .arg(&has_gate)
                        .arg(&scale)
                        .arg(&ks)
                        .arg(&vs)
                        .arg(&qdt)
                        .arg(&kvdt)
                        .arg(&rdt)
                        .arg(&skdt)
                        .arg(&gdt)
                        .arg(&odt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda inkling2_pa_decode_vec: {e:?}")))?;
            } else {
                let f = self.rt.func("inkling2_paged_attention_decode_generic")?;
                let cfg = LaunchConfig {
                    grid_dim: (num_q_heads, num_seqs, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&qp)
                        .arg(&kcp)
                        .arg(&vcp)
                        .arg(&btp)
                        .arg(&clp)
                        .arg(&rsp)
                        .arg(&rpp)
                        .arg(&skp)
                        .arg(&gp)
                        .arg(&op)
                        .arg(&num_seqs)
                        .arg(&num_q_heads)
                        .arg(&num_kv_heads)
                        .arg(&head_dim)
                        .arg(&block_size)
                        .arg(&max_num_blocks)
                        .arg(&sw)
                        .arg(&d_rel)
                        .arg(&rel_extent)
                        .arg(&has_gate)
                        .arg(&scale)
                        .arg(&ks)
                        .arg(&vs)
                        .arg(&qdt)
                        .arg(&kvdt)
                        .arg(&rdt)
                        .arg(&skdt)
                        .arg(&gdt)
                        .arg(&odt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda inkling2_pa_decode_generic: {e:?}")))?;
            }
            Ok(())
        }

        fn inkling2_paged_attention_prefill(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            block_tables: &Tensor,
            query_start_loc: &Tensor,
            seq_lens: &Tensor,
            rel_states: &Tensor,
            rel_proj_t: &Tensor,
            sinks: &Tensor,
            scale: f32,
            sliding_window: Option<usize>,
            kv_scale: Option<(f32, f32)>,
            gate: Option<&Tensor>,
            out: &mut Tensor,
        ) -> Result<()> {
            let total_q = q.shape.dim(0)?;
            if total_q == 0 {
                return Ok(());
            }
            let num_seqs = seq_lens.numel() as u32;
            let total_qu = total_q as u32;
            let num_q_heads = q.shape.dim(1)? as u32;
            let head_dim = q.shape.dim(2)? as u32;
            let num_kv_heads = k_cache.shape.dim(1)? as u32;
            let block_size = k_cache.shape.dim(2)? as u32;
            let max_num_blocks = block_tables.shape.dim(1)? as u32;
            let d_rel = rel_states.shape.dim(2)? as u32;
            let rel_extent = rel_proj_t.shape.dim(0)? as u32;
            let sw = sliding_window.unwrap_or(0) as u32;
            let (ks, vs) = kv_scale.unwrap_or((1.0, 1.0));
            let gate_params = gate
                .map(|g| Ok::<_, RinferError>((cuda_ptr(g)?, 1u32, dtype_code(g.dtype)?)))
                .transpose()?;

            let mut meta_guard = self.rt.ink2_prefill_meta.lock();
            if !self.rt.is_capturing() {
                let need = total_q.max(1024);
                let cur = meta_guard.as_ref().map(|m| m.1).unwrap_or(0);
                if cur < total_q {
                    let buf = self
                        .rt
                        .stream
                        .alloc_zeros::<u8>(need * 2 * std::mem::size_of::<u32>())
                        .map_err(|e| RinferError::OutOfMemory(format!("ink2 prefill meta: {e:?}")))?;
                    *meta_guard = Some((buf, need));
                }
            }
            let mp = if let Some((ref slice, cap)) = *meta_guard {
                if cap >= total_q {
                    slice.device_ptr(&self.rt.stream).0
                } else {
                    drop(meta_guard);
                    let meta = self.alloc(Shape::from_dims(&[total_q, 2]), DType::U32)?;
                    let p = cuda_ptr(&meta)?;
                    if num_seqs > 0 {
                        let f_meta = self.rt.func("build_prefill_tok_seq_pos_kernel")?;
                        let (qsp, slp) = (cuda_ptr(query_start_loc)?, cuda_ptr(seq_lens)?);
                        let cfg_meta = LaunchConfig {
                            grid_dim: (num_seqs, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        unsafe {
                            self.rt
                                .stream
                                .launch_builder(&f_meta)
                                .arg(&qsp)
                                .arg(&slp)
                                .arg(&p)
                                .arg(&num_seqs)
                                .arg(&total_qu)
                                .launch(cfg_meta)
                        }
                        .map_err(|e| RinferError::BackendError(format!("cuda inkling2_pa_prefill meta: {e:?}")))?;
                    }
                    let (qp, kcp, vcp, btp, rsp, rpp, skp, op) = (
                        cuda_ptr(q)?,
                        cuda_ptr(k_cache)?,
                        cuda_ptr(v_cache)?,
                        cuda_ptr(block_tables)?,
                        cuda_ptr(rel_states)?,
                        cuda_ptr(rel_proj_t)?,
                        cuda_ptr(sinks)?,
                        cuda_ptr(out)?,
                    );
                    let (gp, has_gate, gdt) = gate_params.unwrap_or((qp, 0u32, 0i32));
                    let (qdt, kvdt, rdt, skdt, odt) = (
                        dtype_code(q.dtype)?,
                        dtype_code(k_cache.dtype)?,
                        dtype_code(rel_states.dtype)?,
                        dtype_code(sinks.dtype)?,
                        dtype_code(out.dtype)?,
                    );
                    let f = self.rt.func("inkling2_paged_attention_prefill_kernel")?;
                    let cfg = LaunchConfig {
                        grid_dim: (num_q_heads, total_qu, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f)
                            .arg(&qp)
                            .arg(&kcp)
                            .arg(&vcp)
                            .arg(&btp)
                            .arg(&p)
                            .arg(&rsp)
                            .arg(&rpp)
                            .arg(&skp)
                            .arg(&gp)
                            .arg(&op)
                            .arg(&total_qu)
                            .arg(&num_q_heads)
                            .arg(&num_kv_heads)
                            .arg(&head_dim)
                            .arg(&block_size)
                            .arg(&max_num_blocks)
                            .arg(&sw)
                            .arg(&d_rel)
                            .arg(&rel_extent)
                            .arg(&has_gate)
                            .arg(&scale)
                            .arg(&ks)
                            .arg(&vs)
                            .arg(&qdt)
                            .arg(&kvdt)
                            .arg(&rdt)
                            .arg(&skdt)
                            .arg(&gdt)
                            .arg(&odt)
                            .launch(cfg)
                    }
                    .map_err(|e| RinferError::BackendError(format!("cuda inkling2_pa_prefill: {e:?}")))?;
                    return Ok(());
                }
            } else {
                drop(meta_guard);
                return Err(RinferError::BackendError("ink2_prefill_meta unavailable during capture".into()));
            };

            if num_seqs > 0 {
                let f_meta = self.rt.func("build_prefill_tok_seq_pos_kernel")?;
                let (qsp, slp) = (cuda_ptr(query_start_loc)?, cuda_ptr(seq_lens)?);
                let cfg_meta = LaunchConfig {
                    grid_dim: (num_seqs, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f_meta)
                        .arg(&qsp)
                        .arg(&slp)
                        .arg(&mp)
                        .arg(&num_seqs)
                        .arg(&total_qu)
                        .launch(cfg_meta)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda inkling2_pa_prefill meta: {e:?}")))?;
            }

            let (qp, kcp, vcp, btp, rsp, rpp, skp, op) = (
                cuda_ptr(q)?,
                cuda_ptr(k_cache)?,
                cuda_ptr(v_cache)?,
                cuda_ptr(block_tables)?,
                cuda_ptr(rel_states)?,
                cuda_ptr(rel_proj_t)?,
                cuda_ptr(sinks)?,
                cuda_ptr(out)?,
            );
            let (gp, has_gate, gdt) = gate_params.unwrap_or((qp, 0u32, 0i32));
            let (qdt, kvdt, rdt, skdt, odt) = (
                dtype_code(q.dtype)?,
                dtype_code(k_cache.dtype)?,
                dtype_code(rel_states.dtype)?,
                dtype_code(sinks.dtype)?,
                dtype_code(out.dtype)?,
            );
            let use_vec = head_dim == 128
                && d_rel == 16
                && matches!(k_cache.dtype, DType::BF16 | DType::F16 | DType::F8E4M3)
                && (kcp & 15) == 0
                && (vcp & 15) == 0;
            if use_vec {
                let f = self.rt.func("inkling2_paged_attention_prefill_d128_vec")?;
                let cfg = LaunchConfig {
                    grid_dim: (num_q_heads, total_qu, 1),
                    block_dim: (32, 4, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&qp)
                        .arg(&kcp)
                        .arg(&vcp)
                        .arg(&btp)
                        .arg(&mp)
                        .arg(&rsp)
                        .arg(&rpp)
                        .arg(&skp)
                        .arg(&gp)
                        .arg(&op)
                        .arg(&total_qu)
                        .arg(&num_q_heads)
                        .arg(&num_kv_heads)
                        .arg(&block_size)
                        .arg(&max_num_blocks)
                        .arg(&sw)
                        .arg(&rel_extent)
                        .arg(&has_gate)
                        .arg(&scale)
                        .arg(&ks)
                        .arg(&vs)
                        .arg(&qdt)
                        .arg(&kvdt)
                        .arg(&rdt)
                        .arg(&skdt)
                        .arg(&gdt)
                        .arg(&odt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda inkling2_pa_prefill_vec: {e:?}")))?;
            } else {
                let f = self.rt.func("inkling2_paged_attention_prefill_kernel")?;
                let cfg = LaunchConfig {
                    grid_dim: (num_q_heads, total_qu, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&qp)
                        .arg(&kcp)
                        .arg(&vcp)
                        .arg(&btp)
                        .arg(&mp)
                        .arg(&rsp)
                        .arg(&rpp)
                        .arg(&skp)
                        .arg(&gp)
                        .arg(&op)
                        .arg(&total_qu)
                        .arg(&num_q_heads)
                        .arg(&num_kv_heads)
                        .arg(&head_dim)
                        .arg(&block_size)
                        .arg(&max_num_blocks)
                        .arg(&sw)
                        .arg(&d_rel)
                        .arg(&rel_extent)
                        .arg(&has_gate)
                        .arg(&scale)
                        .arg(&ks)
                        .arg(&vs)
                        .arg(&qdt)
                        .arg(&kvdt)
                        .arg(&rdt)
                        .arg(&skdt)
                        .arg(&gdt)
                        .arg(&odt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda inkling2_pa_prefill: {e:?}")))?;
            }
            Ok(())
        }

        fn inkling2_moe_nvfp4(
            &self,
            x: &Tensor,
            w13_qdata: &Tensor,
            w13_scales: &Tensor,
            w13_expert_scales: &Tensor,
            w2_qdata: &Tensor,
            w2_scales: &Tensor,
            w2_expert_scales: &Tensor,
            expert_ids: &Tensor,
            weights: &Tensor,
            gate_softcap: f32,
            up_softcap: f32,
            inter_buf: &mut Tensor,
            out: &mut Tensor,
            out_prezeroed: bool,
        ) -> Result<()> {
            let t = x.shape.dim(0)? as u32;
            let hidden = x.shape.dim(1)? as u32;
            let num_experts = w13_qdata.shape.dim(0)? as u32;
            let top_k = expert_ids.shape.dim(1)? as u32;
            let inter = inter_buf.shape.dim(1)? as u32;
            let total_slots = t * top_k;
            if total_slots == 0 {
                return Ok(());
            }
            let direct_f32 = out_prezeroed && out.dtype == DType::F32;
            let (xp, w13q, w13s, w13e, w2q, w2s, w2e, eidp, wtp, ip, op) = (
                cuda_ptr(x)?,
                cuda_ptr(w13_qdata)?,
                cuda_ptr(w13_scales)?,
                cuda_ptr(w13_expert_scales)?,
                cuda_ptr(w2_qdata)?,
                cuda_ptr(w2_scales)?,
                cuda_ptr(w2_expert_scales)?,
                cuda_ptr(expert_ids)?,
                cuda_ptr(weights)?,
                cuda_ptr(inter_buf)?,
                cuda_ptr(out)?,
            );
            let (xdt, idt, odt) = (
                dtype_code(x.dtype)?,
                dtype_code(inter_buf.dtype)?,
                dtype_code(out.dtype)?,
            );

            let aligned_fast = (hidden & 15) == 0 && (inter & 15) == 0 && (w13q & 7) == 0 && (w2q & 7) == 0;
            if t >= 3 && self.rt.sm_version >= 80 && num_experts <= 256 && (hidden & 31) == 0 && (inter & 31) == 0 && (w13q & 3) == 0 && (w2q & 3) == 0 {
                let need_slots = total_slots as usize;
                let need_out = (t as usize) * (hidden as usize);
                let ws_guard = self.rt.ensure_ink2_moe_ws(need_slots, if direct_f32 { 0 } else { need_out })?;
                if let Some(ref ws) = *ws_guard {
                    if ws.slots_cap >= need_slots && (direct_f32 || ws.out_f32_cap >= need_out) {
                        let tep = ws.tile_expert.device_ptr(&self.rt.stream).0;
                        let tmsp = ws.tile_m_start.device_ptr(&self.rt.stream).0;
                        let tmcp = ws.tile_m_count.device_ptr(&self.rt.stream).0;
                        let ttp = ws.total_tiles.device_ptr(&self.rt.stream).0;
                        let ssp = ws.sorted_slots.device_ptr(&self.rt.stream).0;
                        let ofp = if direct_f32 { op } else { ws.out_f32.device_ptr(&self.rt.stream).0 };
                        let bm = 16u32;
                        let act_max = num_experts.min(total_slots);
                        let max_m_tiles = (act_max + (total_slots - act_max) / 16).max(1);

                        let fg = self.rt.func("inkling2_moe_group_tokens_kernel")?;
                        unsafe {
                            self.rt.stream.launch_builder(&fg)
                                .arg(&eidp).arg(&tep).arg(&tmsp).arg(&tmcp).arg(&ttp).arg(&ssp)
                                .arg(&total_slots).arg(&num_experts).arg(&bm)
                                .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                        }.map_err(|e| RinferError::BackendError(format!("cuda ink2_moe_group: {e:?}")))?;

                        let f1 = self.rt.func("inkling2_moe_nvfp4_gate_up_grouped_tc_kernel")?;
                        unsafe {
                            self.rt.stream.launch_builder(&f1)
                                .arg(&xp).arg(&w13q).arg(&w13s).arg(&w13e)
                                .arg(&tep).arg(&tmsp).arg(&tmcp).arg(&ttp).arg(&ssp).arg(&ip)
                                .arg(&top_k).arg(&inter).arg(&hidden).arg(&gate_softcap).arg(&up_softcap).arg(&xdt).arg(&idt)
                                .launch(LaunchConfig { grid_dim: (inter.div_ceil(16), max_m_tiles, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 })
                        }.map_err(|e| RinferError::BackendError(format!("cuda ink2_moe_nvfp4_tc s1: {e:?}")))?;

                        let out_n = t * hidden;
                        if !direct_f32 {
                            let fz = self.rt.func("inkling2_zero_f32_kernel")?;
                            unsafe {
                                self.rt.stream.launch_builder(&fz)
                                    .arg(&ofp).arg(&out_n)
                                    .launch(LaunchConfig { grid_dim: (out_n.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                            }.map_err(|e| RinferError::BackendError(format!("cuda ink2_moe_zero: {e:?}")))?;
                        }

                        let f2 = self.rt.func("inkling2_moe_nvfp4_down_grouped_tc_kernel")?;
                        unsafe {
                            self.rt.stream.launch_builder(&f2)
                                .arg(&ip).arg(&w2q).arg(&w2s).arg(&w2e).arg(&wtp)
                                .arg(&tep).arg(&tmsp).arg(&tmcp).arg(&ttp).arg(&ssp).arg(&ofp)
                                .arg(&top_k).arg(&hidden).arg(&inter).arg(&idt)
                                .launch(LaunchConfig { grid_dim: (hidden.div_ceil(32), max_m_tiles, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 })
                        }.map_err(|e| RinferError::BackendError(format!("cuda ink2_moe_nvfp4_tc s2: {e:?}")))?;

                        if !direct_f32 {
                            let fc = self.rt.func("inkling2_cast_f32_to_out_kernel")?;
                            unsafe {
                                self.rt.stream.launch_builder(&fc)
                                    .arg(&ofp).arg(&op).arg(&out_n).arg(&odt)
                                    .launch(LaunchConfig { grid_dim: (out_n.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                            }.map_err(|e| RinferError::BackendError(format!("cuda ink2_moe_cast: {e:?}")))?;
                        }
                        return Ok(());
                    }
                }
            }

            if aligned_fast && hidden <= 4096 && inter <= 2048 {
                let f1 = self.rt.func("inkling2_moe_nvfp4_gate_up_swiglu_fast")?;
                let cfg1 = LaunchConfig {
                    grid_dim: (inter.div_ceil(8), total_slots, 1),
                    block_dim: (32, 8, 1),
                    shared_mem_bytes: hidden * 4,
                };
                unsafe {
                    self.rt.stream.launch_builder(&f1)
                        .arg(&xp).arg(&w13q).arg(&w13s).arg(&w13e).arg(&eidp).arg(&ip)
                        .arg(&t).arg(&top_k).arg(&inter).arg(&hidden).arg(&gate_softcap).arg(&up_softcap).arg(&xdt).arg(&idt)
                        .launch(cfg1)
                }.map_err(|e| RinferError::BackendError(format!("cuda inkling2_moe_nvfp4_fast s1: {e:?}")))?;

                let f2 = self.rt.func("inkling2_moe_nvfp4_down_reduce_fast")?;
                let cfg2 = LaunchConfig {
                    grid_dim: (hidden.div_ceil(4), t, 1),
                    block_dim: (32, 4, 1),
                    shared_mem_bytes: inter * 4,
                };
                unsafe {
                    self.rt.stream.launch_builder(&f2)
                        .arg(&ip).arg(&w2q).arg(&w2s).arg(&w2e).arg(&eidp).arg(&wtp).arg(&op)
                        .arg(&t).arg(&top_k).arg(&hidden).arg(&inter).arg(&idt).arg(&odt)
                        .launch(cfg2)
                }.map_err(|e| RinferError::BackendError(format!("cuda inkling2_moe_nvfp4_fast s2: {e:?}")))?;
                return Ok(());
            }

            let f1 = self.rt.func("inkling2_moe_nvfp4_gate_up_swiglu_kernel")?;
            let cfg1 = LaunchConfig {
                grid_dim: (inter.div_ceil(4), total_slots, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f1)
                    .arg(&xp)
                    .arg(&w13q)
                    .arg(&w13s)
                    .arg(&w13e)
                    .arg(&eidp)
                    .arg(&ip)
                    .arg(&t)
                    .arg(&top_k)
                    .arg(&inter)
                    .arg(&hidden)
                    .arg(&gate_softcap)
                    .arg(&up_softcap)
                    .arg(&xdt)
                    .arg(&idt)
                    .launch(cfg1)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda inkling2_moe_nvfp4 s1: {e:?}")))?;

            let f2 = self.rt.func("inkling2_moe_nvfp4_down_reduce_kernel")?;
            let cfg2 = LaunchConfig {
                grid_dim: (hidden, t, 1),
                block_dim: (32, 8, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f2)
                    .arg(&ip)
                    .arg(&w2q)
                    .arg(&w2s)
                    .arg(&w2e)
                    .arg(&eidp)
                    .arg(&wtp)
                    .arg(&op)
                    .arg(&t)
                    .arg(&top_k)
                    .arg(&hidden)
                    .arg(&inter)
                    .arg(&idt)
                    .arg(&odt)
                    .launch(cfg2)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda inkling2_moe_nvfp4 s2: {e:?}")))?;
            Ok(())
        }

        fn inkling2_moe_mxfp8(
            &self,
            x: &Tensor,
            w13_fp8: &Tensor,
            w13_scales: &Tensor,
            w2_fp8: &Tensor,
            w2_scales: &Tensor,
            expert_ids: &Tensor,
            weights: &Tensor,
            gate_softcap: f32,
            up_softcap: f32,
            inter_buf: &mut Tensor,
            out: &mut Tensor,
            out_prezeroed: bool,
        ) -> Result<()> {
            let t = x.shape.dim(0)? as u32;
            let hidden = x.shape.dim(1)? as u32;
            let num_experts = w13_fp8.shape.dim(0)? as u32;
            let top_k = expert_ids.shape.dim(1)? as u32;
            let inter = inter_buf.shape.dim(1)? as u32;
            let total_slots = t * top_k;
            if total_slots == 0 {
                return Ok(());
            }
            let direct_f32 = out_prezeroed && out.dtype == DType::F32;
            let (xp, w13f, w13s, w2f, w2s, eidp, wtp, ip, op) = (
                cuda_ptr(x)?,
                cuda_ptr(w13_fp8)?,
                cuda_ptr(w13_scales)?,
                cuda_ptr(w2_fp8)?,
                cuda_ptr(w2_scales)?,
                cuda_ptr(expert_ids)?,
                cuda_ptr(weights)?,
                cuda_ptr(inter_buf)?,
                cuda_ptr(out)?,
            );
            let (xdt, idt, odt) = (
                dtype_code(x.dtype)?,
                dtype_code(inter_buf.dtype)?,
                dtype_code(out.dtype)?,
            );

            if t >= 3 && self.rt.sm_version >= 80 && num_experts <= 256 && (hidden & 31) == 0 && (inter & 31) == 0 && (w13f & 7) == 0 && (w2f & 7) == 0 {
                let need_slots = total_slots as usize;
                let need_out = (t as usize) * (hidden as usize);
                let ws_guard = self.rt.ensure_ink2_moe_ws(need_slots, if direct_f32 { 0 } else { need_out })?;
                if let Some(ref ws) = *ws_guard {
                    if ws.slots_cap >= need_slots && (direct_f32 || ws.out_f32_cap >= need_out) {
                        let tep = ws.tile_expert.device_ptr(&self.rt.stream).0;
                        let tmsp = ws.tile_m_start.device_ptr(&self.rt.stream).0;
                        let tmcp = ws.tile_m_count.device_ptr(&self.rt.stream).0;
                        let ttp = ws.total_tiles.device_ptr(&self.rt.stream).0;
                        let ssp = ws.sorted_slots.device_ptr(&self.rt.stream).0;
                        let ofp = if direct_f32 { op } else { ws.out_f32.device_ptr(&self.rt.stream).0 };
                        let bm = 16u32;
                        let act_max = num_experts.min(total_slots);
                        let max_m_tiles = (act_max + (total_slots - act_max) / 16).max(1);

                        let fg = self.rt.func("inkling2_moe_group_tokens_kernel")?;
                        unsafe {
                            self.rt.stream.launch_builder(&fg)
                                .arg(&eidp).arg(&tep).arg(&tmsp).arg(&tmcp).arg(&ttp).arg(&ssp)
                                .arg(&total_slots).arg(&num_experts).arg(&bm)
                                .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                        }.map_err(|e| RinferError::BackendError(format!("cuda ink2_moe_group: {e:?}")))?;

                        let f1 = self.rt.func("inkling2_moe_mxfp8_gate_up_grouped_tc_kernel")?;
                        unsafe {
                            self.rt.stream.launch_builder(&f1)
                                .arg(&xp).arg(&w13f).arg(&w13s)
                                .arg(&tep).arg(&tmsp).arg(&tmcp).arg(&ttp).arg(&ssp).arg(&ip)
                                .arg(&top_k).arg(&inter).arg(&hidden).arg(&gate_softcap).arg(&up_softcap).arg(&xdt).arg(&idt)
                                .launch(LaunchConfig { grid_dim: (inter.div_ceil(32), max_m_tiles, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 })
                        }.map_err(|e| RinferError::BackendError(format!("cuda ink2_moe_mxfp8_tc s1: {e:?}")))?;

                        let out_n = t * hidden;
                        if !direct_f32 {
                            let fz = self.rt.func("inkling2_zero_f32_kernel")?;
                            unsafe {
                                self.rt.stream.launch_builder(&fz)
                                    .arg(&ofp).arg(&out_n)
                                    .launch(LaunchConfig { grid_dim: (out_n.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                            }.map_err(|e| RinferError::BackendError(format!("cuda ink2_moe_zero: {e:?}")))?;
                        }

                        let f2 = self.rt.func("inkling2_moe_mxfp8_down_grouped_tc_kernel")?;
                        unsafe {
                            self.rt.stream.launch_builder(&f2)
                                .arg(&ip).arg(&w2f).arg(&w2s).arg(&wtp)
                                .arg(&tep).arg(&tmsp).arg(&tmcp).arg(&ttp).arg(&ssp).arg(&ofp)
                                .arg(&top_k).arg(&hidden).arg(&inter).arg(&idt)
                                .launch(LaunchConfig { grid_dim: (hidden.div_ceil(64), max_m_tiles, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 })
                        }.map_err(|e| RinferError::BackendError(format!("cuda ink2_moe_mxfp8_tc s2: {e:?}")))?;

                        if !direct_f32 {
                            let fc = self.rt.func("inkling2_cast_f32_to_out_kernel")?;
                            unsafe {
                                self.rt.stream.launch_builder(&fc)
                                    .arg(&ofp).arg(&op).arg(&out_n).arg(&odt)
                                    .launch(LaunchConfig { grid_dim: (out_n.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                            }.map_err(|e| RinferError::BackendError(format!("cuda ink2_moe_cast: {e:?}")))?;
                        }
                        return Ok(());
                    }
                }
            }

            if (hidden & 31) == 0 && (inter & 31) == 0 && hidden <= 4096 && inter <= 2048 && (w13f & 15) == 0 && (w2f & 15) == 0 {
                let f1 = self.rt.func("inkling2_moe_mxfp8_gate_up_swiglu_fast")?;
                let cfg1 = LaunchConfig {
                    grid_dim: (inter.div_ceil(8), total_slots, 1),
                    block_dim: (32, 8, 1),
                    shared_mem_bytes: hidden * 4,
                };
                unsafe {
                    self.rt.stream.launch_builder(&f1)
                        .arg(&xp).arg(&w13f).arg(&w13s).arg(&eidp).arg(&ip)
                        .arg(&t).arg(&top_k).arg(&inter).arg(&hidden).arg(&gate_softcap).arg(&up_softcap).arg(&xdt).arg(&idt)
                        .launch(cfg1)
                }.map_err(|e| RinferError::BackendError(format!("cuda inkling2_moe_mxfp8_fast s1: {e:?}")))?;

                if direct_f32 {
                    let f2 = self.rt.func("inkling2_moe_mxfp8_down_reduce_split")?;
                    unsafe {
                        self.rt.stream.launch_builder(&f2)
                            .arg(&ip).arg(&w2f).arg(&w2s).arg(&eidp).arg(&wtp).arg(&op)
                            .arg(&t).arg(&top_k).arg(&hidden).arg(&inter).arg(&idt)
                            .launch(LaunchConfig {
                                grid_dim: (hidden.div_ceil(4), total_slots, 1),
                                block_dim: (32, 4, 1),
                                shared_mem_bytes: inter * 4,
                            })
                    }.map_err(|e| RinferError::BackendError(format!("cuda ink2_moe_mxfp8_split s2: {e:?}")))?;
                    return Ok(());
                }

                let need_out = (t as usize) * (hidden as usize);
                let ws_guard = self.rt.ensure_ink2_moe_ws(total_slots as usize, need_out)?;
                if let Some(ref ws) = *ws_guard {
                    if ws.out_f32_cap >= need_out {
                        let ofp = ws.out_f32.device_ptr(&self.rt.stream).0;
                        let out_n = t * hidden;
                        let fz = self.rt.func("inkling2_zero_f32_kernel")?;
                        unsafe {
                            self.rt.stream.launch_builder(&fz)
                                .arg(&ofp).arg(&out_n)
                                .launch(LaunchConfig { grid_dim: (out_n.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                        }.map_err(|e| RinferError::BackendError(format!("cuda ink2_moe_mxfp8_split_zero: {e:?}")))?;

                        let f2 = self.rt.func("inkling2_moe_mxfp8_down_reduce_split")?;
                        unsafe {
                            self.rt.stream.launch_builder(&f2)
                                .arg(&ip).arg(&w2f).arg(&w2s).arg(&eidp).arg(&wtp).arg(&ofp)
                                .arg(&t).arg(&top_k).arg(&hidden).arg(&inter).arg(&idt)
                                .launch(LaunchConfig {
                                    grid_dim: (hidden.div_ceil(4), total_slots, 1),
                                    block_dim: (32, 4, 1),
                                    shared_mem_bytes: inter * 4,
                                })
                        }.map_err(|e| RinferError::BackendError(format!("cuda ink2_moe_mxfp8_split s2: {e:?}")))?;

                        let fc = self.rt.func("inkling2_cast_f32_to_out_kernel")?;
                        unsafe {
                            self.rt.stream.launch_builder(&fc)
                                .arg(&ofp).arg(&op).arg(&out_n).arg(&odt)
                                .launch(LaunchConfig { grid_dim: (out_n.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                        }.map_err(|e| RinferError::BackendError(format!("cuda ink2_moe_mxfp8_split_cast: {e:?}")))?;
                        return Ok(());
                    }
                }

                let f2 = self.rt.func("inkling2_moe_mxfp8_down_reduce_fast")?;
                let cfg2 = LaunchConfig {
                    grid_dim: (hidden.div_ceil(4), t, 1),
                    block_dim: (32, 4, 1),
                    shared_mem_bytes: inter * 4,
                };
                unsafe {
                    self.rt.stream.launch_builder(&f2)
                        .arg(&ip).arg(&w2f).arg(&w2s).arg(&eidp).arg(&wtp).arg(&op)
                        .arg(&t).arg(&top_k).arg(&hidden).arg(&inter).arg(&idt).arg(&odt)
                        .launch(cfg2)
                }.map_err(|e| RinferError::BackendError(format!("cuda inkling2_moe_mxfp8_fast s2: {e:?}")))?;
                return Ok(());
            }

            let f1 = self.rt.func("inkling2_moe_mxfp8_gate_up_swiglu_kernel")?;
            let cfg1 = LaunchConfig {
                grid_dim: (inter.div_ceil(4), total_slots, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f1)
                    .arg(&xp)
                    .arg(&w13f)
                    .arg(&w13s)
                    .arg(&eidp)
                    .arg(&ip)
                    .arg(&t)
                    .arg(&top_k)
                    .arg(&inter)
                    .arg(&hidden)
                    .arg(&gate_softcap)
                    .arg(&up_softcap)
                    .arg(&xdt)
                    .arg(&idt)
                    .launch(cfg1)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda inkling2_moe_mxfp8 s1: {e:?}")))?;

            let f2 = self.rt.func("inkling2_moe_mxfp8_down_reduce_kernel")?;
            let cfg2 = LaunchConfig {
                grid_dim: (hidden, t, 1),
                block_dim: (32, 8, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f2)
                    .arg(&ip)
                    .arg(&w2f)
                    .arg(&w2s)
                    .arg(&eidp)
                    .arg(&wtp)
                    .arg(&op)
                    .arg(&t)
                    .arg(&top_k)
                    .arg(&hidden)
                    .arg(&inter)
                    .arg(&idt)
                    .arg(&odt)
                    .launch(cfg2)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda inkling2_moe_mxfp8 s2: {e:?}")))?;
            Ok(())
        }

        fn softcap_inplace(&self, x: &mut Tensor, cap: f32) -> Result<()> {
            let n = x.numel();
            if n == 0 {
                return Ok(());
            }
            let xp = cuda_ptr(x)?;
            let xdt = dtype_code(x.dtype)?;
            let nu = n as u32;
            let f = self.rt.func("softcap_inplace_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (nu.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&nu)
                    .arg(&cap)
                    .arg(&xdt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda softcap_inplace: {e:?}")))?;
            Ok(())
        }

        fn inkling2_repack_nvfp4(
            &self,
            qdata: &Tensor,
            scales: &Tensor,
        ) -> Result<Option<(Tensor, Tensor)>> {
            let e = qdata.shape.dim(0)?;
            let n = qdata.shape.dim(1)?;
            let k = qdata.shape.dim(2)? * 2;
            if self.rt.sm_version < 80 || (n & 15) != 0 || (k & 15) != 0 {
                return Ok(None);
            }
            let k_tiles = k / 16;
            let n_tiles = n / 16;
            let packed = self.alloc(Shape::new(&[e, k_tiles, n_tiles, 32])?, DType::U32)?;
            let scales_t = self.alloc(Shape::new(&[e, k_tiles, n])?, DType::F8E4M3)?;
            let (qp, sp, opp, ostp) = (
                cuda_ptr(qdata)?,
                cuda_ptr(scales)?,
                cuda_ptr(&packed)?,
                cuda_ptr(&scales_t)?,
            );
            let f = self.rt.func("repack_ink2_nvfp4_to_marlin_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (n_tiles as u32, k_tiles as u32, e as u32),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            let (eu, nu, ku) = (e as u32, n as u32, k as u32);
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&qp)
                    .arg(&sp)
                    .arg(&opp)
                    .arg(&ostp)
                    .arg(&eu)
                    .arg(&nu)
                    .arg(&ku)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda repack_ink2_nvfp4_to_marlin: {e:?}")))?;
            let _ = self.rt.ensure_ink2_moe_ws(16_384, 2048 * 2560)?;
            Ok(Some((packed, scales_t)))
        }

        fn inkling2_moe_nvfp4_marlin(
            &self,
            x: &Tensor,
            w13_packed: &Tensor,
            w13_scales_t: &Tensor,
            w13_expert_scales: &Tensor,
            w2_packed: &Tensor,
            w2_scales_t: &Tensor,
            w2_expert_scales: &Tensor,
            expert_ids: &Tensor,
            weights: &Tensor,
            gate_softcap: f32,
            up_softcap: f32,
            inter_buf: &mut Tensor,
            out: &mut Tensor,
            out_prezeroed: bool,
        ) -> Result<()> {
            let t = x.shape.dim(0)? as u32;
            let hidden = x.shape.dim(1)? as u32;
            let num_experts = w13_packed.shape.dim(0)? as u32;
            let top_k = expert_ids.shape.dim(1)? as u32;
            let inter = inter_buf.shape.dim(1)? as u32;
            let total_slots = t * top_k;
            if total_slots == 0 {
                return Ok(());
            }
            let direct_f32 = out_prezeroed && out.dtype == DType::F32;
            let (xp, w13p, w13s, w13e, w2p, w2s, w2e, eidp, wtp, ip, op) = (
                cuda_ptr(x)?,
                cuda_ptr(w13_packed)?,
                cuda_ptr(w13_scales_t)?,
                cuda_ptr(w13_expert_scales)?,
                cuda_ptr(w2_packed)?,
                cuda_ptr(w2_scales_t)?,
                cuda_ptr(w2_expert_scales)?,
                cuda_ptr(expert_ids)?,
                cuda_ptr(weights)?,
                cuda_ptr(inter_buf)?,
                cuda_ptr(out)?,
            );
            let (xdt, idt, odt) = (
                dtype_code(x.dtype)?,
                dtype_code(inter_buf.dtype)?,
                dtype_code(out.dtype)?,
            );

            if t >= 5 && self.rt.sm_version >= 80 && num_experts <= 256 && (hidden & 63) == 0 && (inter & 63) == 0 {
                let need_slots = total_slots as usize;
                let need_out = (t as usize) * (hidden as usize);
                let ws_guard = self.rt.ensure_ink2_moe_ws(need_slots, if direct_f32 { 0 } else { need_out })?;
                if let Some(ref ws) = *ws_guard {
                    if ws.slots_cap >= need_slots && (direct_f32 || ws.out_f32_cap >= need_out) {
                        let tep = ws.tile_expert.device_ptr(&self.rt.stream).0;
                        let tmsp = ws.tile_m_start.device_ptr(&self.rt.stream).0;
                        let tmcp = ws.tile_m_count.device_ptr(&self.rt.stream).0;
                        let ttp = ws.total_tiles.device_ptr(&self.rt.stream).0;
                        let ssp = ws.sorted_slots.device_ptr(&self.rt.stream).0;
                        let ofp = if direct_f32 { op } else { ws.out_f32.device_ptr(&self.rt.stream).0 };
                        let bm = 16u32;
                        let act_max = num_experts.min(total_slots);
                        let max_m_tiles = (act_max + (total_slots - act_max) / 16).max(1);
                        let need_x_elems = (t as usize) * (hidden as usize);
                        let (eff_xp, eff_xdt) = if x.dtype == DType::BF16
                            && (hidden & 7) == 0
                            && (xp & 15) == 0
                            && ws.x_f16_cap >= need_x_elems
                        {
                            let xfp = ws.x_f16.device_ptr(&self.rt.stream).0;
                            let n_elems = t * hidden;
                            let fc = self.rt.func("inkling2_cast_to_f16_kernel")?;
                            unsafe {
                                self.rt
                                    .stream
                                    .launch_builder(&fc)
                                    .arg(&xp)
                                    .arg(&xfp)
                                    .arg(&n_elems)
                                    .arg(&xdt)
                                    .launch(LaunchConfig {
                                        grid_dim: (n_elems.div_ceil(256), 1, 1),
                                        block_dim: (256, 1, 1),
                                        shared_mem_bytes: 0,
                                    })
                            }
                            .map_err(|e| RinferError::BackendError(format!("cuda ink2_cast_to_f16: {e:?}")))?;
                            (xfp, dtype_code(DType::F16)?)
                        } else {
                            (xp, xdt)
                        };

                        let fg = self.rt.func("inkling2_moe_group_tokens_kernel")?;
                        unsafe {
                            self.rt.stream.launch_builder(&fg)
                                .arg(&eidp).arg(&tep).arg(&tmsp).arg(&tmcp).arg(&ttp).arg(&ssp)
                                .arg(&total_slots).arg(&num_experts).arg(&bm)
                                .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                        }.map_err(|e| RinferError::BackendError(format!("cuda ink2_marlin_group: {e:?}")))?;

                        let f1 = self.rt.func("inkling2_moe_nvfp4_marlin_gate_up_grouped")?;
                        unsafe {
                            self.rt.stream.launch_builder(&f1)
                                .arg(&eff_xp).arg(&w13p).arg(&w13s).arg(&w13e)
                                .arg(&tep).arg(&tmsp).arg(&tmcp).arg(&ttp).arg(&ssp).arg(&ip)
                                .arg(&top_k).arg(&inter).arg(&hidden).arg(&gate_softcap).arg(&up_softcap).arg(&eff_xdt).arg(&idt)
                                .launch(LaunchConfig { grid_dim: (inter.div_ceil(64), max_m_tiles, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 })
                        }.map_err(|e| RinferError::BackendError(format!("cuda ink2_marlin_grouped s1: {e:?}")))?;

                        let out_n = t * hidden;
                        if !direct_f32 {
                            let fz = self.rt.func("inkling2_zero_f32_kernel")?;
                            unsafe {
                                self.rt.stream.launch_builder(&fz)
                                    .arg(&ofp).arg(&out_n)
                                    .launch(LaunchConfig { grid_dim: (out_n.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                            }.map_err(|e| RinferError::BackendError(format!("cuda ink2_marlin_zero: {e:?}")))?;
                        }

                        let f2 = self.rt.func("inkling2_moe_nvfp4_marlin_down_grouped")?;
                        unsafe {
                            self.rt.stream.launch_builder(&f2)
                                .arg(&ip).arg(&w2p).arg(&w2s).arg(&w2e).arg(&wtp)
                                .arg(&tep).arg(&tmsp).arg(&tmcp).arg(&ttp).arg(&ssp).arg(&ofp)
                                .arg(&top_k).arg(&hidden).arg(&inter).arg(&idt)
                                .launch(LaunchConfig { grid_dim: (hidden.div_ceil(128), max_m_tiles, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 })
                        }.map_err(|e| RinferError::BackendError(format!("cuda ink2_marlin_grouped s2: {e:?}")))?;

                        if !direct_f32 {
                            let fc = self.rt.func("inkling2_cast_f32_to_out_kernel")?;
                            unsafe {
                                self.rt.stream.launch_builder(&fc)
                                    .arg(&ofp).arg(&op).arg(&out_n).arg(&odt)
                                    .launch(LaunchConfig { grid_dim: (out_n.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                            }.map_err(|e| RinferError::BackendError(format!("cuda ink2_marlin_cast: {e:?}")))?;
                        }
                        return Ok(());
                    }
                }
            }

            let f1 = self.rt.func("inkling2_moe_nvfp4_marlin_gate_up_m1")?;
            unsafe {
                self.rt.stream.launch_builder(&f1)
                    .arg(&xp).arg(&w13p).arg(&w13s).arg(&w13e).arg(&eidp).arg(&ip)
                    .arg(&t).arg(&top_k).arg(&inter).arg(&hidden).arg(&gate_softcap).arg(&up_softcap).arg(&xdt).arg(&idt)
                    .launch(LaunchConfig { grid_dim: (inter.div_ceil(32), total_slots, 1), block_dim: (32, 4, 1), shared_mem_bytes: hidden * 2 })
            }.map_err(|e| RinferError::BackendError(format!("cuda ink2_marlin_m1 s1: {e:?}")))?;

            let use_n128 = (hidden & 63) == 0
                && (inter & 63) == 0
                && hidden.div_ceil(64) * total_slots > self.rt.num_sms
                && hidden.div_ceil(128) * total_slots >= (self.rt.num_sms * 2) / 3;
            let (down_kname, down_gx) = if use_n128 {
                ("inkling2_moe_nvfp4_marlin_down_m1_n128", hidden.div_ceil(128))
            } else {
                ("inkling2_moe_nvfp4_marlin_down_m1_split", hidden.div_ceil(64))
            };

            if direct_f32 {
                let f2 = self.rt.func(down_kname)?;
                unsafe {
                    self.rt.stream.launch_builder(&f2)
                        .arg(&ip).arg(&w2p).arg(&w2s).arg(&w2e).arg(&eidp).arg(&wtp).arg(&op)
                        .arg(&t).arg(&top_k).arg(&hidden).arg(&inter).arg(&idt)
                        .launch(LaunchConfig { grid_dim: (down_gx, total_slots, 1), block_dim: (32, 4, 1), shared_mem_bytes: inter * 2 })
                }.map_err(|e| RinferError::BackendError(format!("cuda {down_kname} s2: {e:?}")))?;
                return Ok(());
            }

            let need_out = (t as usize) * (hidden as usize);
            let ws_guard = self.rt.ensure_ink2_moe_ws(total_slots as usize, need_out)?;
            if let Some(ref ws) = *ws_guard {
                if ws.out_f32_cap >= need_out {
                    let ofp = ws.out_f32.device_ptr(&self.rt.stream).0;
                    let out_n = t * hidden;
                    let fz = self.rt.func("inkling2_zero_f32_kernel")?;
                    unsafe {
                        self.rt.stream.launch_builder(&fz)
                            .arg(&ofp).arg(&out_n)
                            .launch(LaunchConfig { grid_dim: (out_n.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                    }.map_err(|e| RinferError::BackendError(format!("cuda ink2_marlin_m1_zero: {e:?}")))?;

                    let f2 = self.rt.func(down_kname)?;
                    unsafe {
                        self.rt.stream.launch_builder(&f2)
                            .arg(&ip).arg(&w2p).arg(&w2s).arg(&w2e).arg(&eidp).arg(&wtp).arg(&ofp)
                            .arg(&t).arg(&top_k).arg(&hidden).arg(&inter).arg(&idt)
                            .launch(LaunchConfig { grid_dim: (down_gx, total_slots, 1), block_dim: (32, 4, 1), shared_mem_bytes: inter * 2 })
                    }.map_err(|e| RinferError::BackendError(format!("cuda {down_kname} s2: {e:?}")))?;

                    let fc = self.rt.func("inkling2_cast_f32_to_out_kernel")?;
                    unsafe {
                        self.rt.stream.launch_builder(&fc)
                            .arg(&ofp).arg(&op).arg(&out_n).arg(&odt)
                            .launch(LaunchConfig { grid_dim: (out_n.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                    }.map_err(|e| RinferError::BackendError(format!("cuda ink2_marlin_m1_cast: {e:?}")))?;
                    return Ok(());
                }
            }

            let f2 = self.rt.func("inkling2_moe_nvfp4_marlin_down_m1")?;
            unsafe {
                self.rt.stream.launch_builder(&f2)
                    .arg(&ip).arg(&w2p).arg(&w2s).arg(&w2e).arg(&eidp).arg(&wtp).arg(&op)
                    .arg(&t).arg(&top_k).arg(&hidden).arg(&inter).arg(&idt).arg(&odt)
                    .launch(LaunchConfig { grid_dim: (hidden.div_ceil(16), t, 1), block_dim: (32, 4, 1), shared_mem_bytes: inter * 2 })
            }.map_err(|e| RinferError::BackendError(format!("cuda ink2_marlin_m1 s2: {e:?}")))?;
            Ok(())
        }

        fn inkling2_dual_rmsnorm_concat(
            &self,
            h: &Tensor,
            m: &Tensor,
            eps: f32,
            out_cat: &mut Tensor,
        ) -> Result<()> {
            let t = h.shape.dim(0)? as u32;
            let hs = h.shape.dim(1)? as u32;
            if t == 0 {
                return Ok(());
            }
            let (hp, mp, op) = (cuda_ptr(h)?, cuda_ptr(m)?, cuda_ptr(out_cat)?);
            let (hdt, mdt, odt) = (dtype_code(h.dtype)?, dtype_code(m.dtype)?, dtype_code(out_cat.dtype)?);
            let f = self.rt.func("inkling2_dual_rmsnorm_concat_kernel")?;
            unsafe {
                self.rt.stream.launch_builder(&f)
                    .arg(&hp).arg(&mp).arg(&op).arg(&t).arg(&hs).arg(&eps).arg(&hdt).arg(&mdt).arg(&odt)
                    .launch(LaunchConfig { grid_dim: (t, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
            }.map_err(|e| RinferError::BackendError(format!("cuda ink2_dual_rmsnorm_concat: {e:?}")))?;
            Ok(())
        }

        fn inkling2_message_gate_down(
            &self,
            cat: &Tensor,
            down_w: &Tensor,
            out: &mut Tensor,
        ) -> Result<()> {
            let t = cat.shape.dim(0)? as u32;
            let k2 = cat.shape.dim(1)? as u32;
            let rank = down_w.shape.dim(0)? as u32;
            if t == 0 || rank == 0 {
                return Ok(());
            }
            let (cp, dwp, op) = (cuda_ptr(cat)?, cuda_ptr(down_w)?, cuda_ptr(out)?);
            let (cdt, dwdt, odt) = (
                dtype_code(cat.dtype)?,
                dtype_code(down_w.dtype)?,
                dtype_code(out.dtype)?,
            );
            let f = self.rt.func("inkling2_message_gate_down_kernel")?;
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&cp)
                    .arg(&dwp)
                    .arg(&op)
                    .arg(&t)
                    .arg(&k2)
                    .arg(&rank)
                    .arg(&cdt)
                    .arg(&dwdt)
                    .arg(&odt)
                    .launch(LaunchConfig {
                        grid_dim: (rank.div_ceil(4), t, 1),
                        block_dim: (32, 4, 1),
                        shared_mem_bytes: 0,
                    })
            }
            .map_err(|e| RinferError::BackendError(format!("cuda ink2_message_gate_down: {e:?}")))?;
            Ok(())
        }

        fn inkling2_dual_rmsnorm_concat_3(
            &self,
            hs: [&Tensor; 3],
            ms: [&Tensor; 3],
            eps: f32,
            out_cat: &mut Tensor,
        ) -> Result<()> {
            let t = hs[0].shape.dim(0)? as u32;
            let h = hs[0].shape.dim(1)? as u32;
            if t == 0 {
                return Ok(());
            }
            if hs[1].dtype != hs[0].dtype
                || hs[2].dtype != hs[0].dtype
                || ms[1].dtype != ms[0].dtype
                || ms[2].dtype != ms[0].dtype
            {
                for i in 0..3 {
                    let mut sub = out_cat.slice_outer(i * t as usize, (i + 1) * t as usize)?;
                    self.inkling2_dual_rmsnorm_concat(hs[i], ms[i], eps, &mut sub)?;
                }
                return Ok(());
            }
            let (h0p, h1p, h2p) = (cuda_ptr(hs[0])?, cuda_ptr(hs[1])?, cuda_ptr(hs[2])?);
            let (m0p, m1p, m2p) = (cuda_ptr(ms[0])?, cuda_ptr(ms[1])?, cuda_ptr(ms[2])?);
            let op = cuda_ptr(out_cat)?;
            let (hdt, mdt, odt) = (
                dtype_code(hs[0].dtype)?,
                dtype_code(ms[0].dtype)?,
                dtype_code(out_cat.dtype)?,
            );
            let f = self.rt.func("inkling2_dual_rmsnorm_concat_3_kernel")?;
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&h0p)
                    .arg(&h1p)
                    .arg(&h2p)
                    .arg(&m0p)
                    .arg(&m1p)
                    .arg(&m2p)
                    .arg(&op)
                    .arg(&t)
                    .arg(&h)
                    .arg(&eps)
                    .arg(&hdt)
                    .arg(&mdt)
                    .arg(&odt)
                    .launch(LaunchConfig {
                        grid_dim: (t, 3, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
            }
            .map_err(|e| RinferError::BackendError(format!("cuda ink2_dual_rmsnorm_concat_3: {e:?}")))?;
            Ok(())
        }

        fn inkling2_message_gate_down_3(
            &self,
            cat: &Tensor,
            dws: [&Tensor; 3],
            out_down: &mut Tensor,
        ) -> Result<()> {
            let t = (cat.shape.dim(0)? / 3) as u32;
            let k2 = cat.shape.dim(1)? as u32;
            let rank = dws[0].shape.dim(0)? as u32;
            if t == 0 || rank == 0 {
                return Ok(());
            }
            if dws[1].dtype != dws[0].dtype || dws[2].dtype != dws[0].dtype {
                for i in 0..3 {
                    let sub_c = cat.slice_outer(i * t as usize, (i + 1) * t as usize)?;
                    let mut sub_o = out_down.slice_outer(i * t as usize, (i + 1) * t as usize)?;
                    self.inkling2_message_gate_down(&sub_c, dws[i], &mut sub_o)?;
                }
                return Ok(());
            }
            let (cp, dw0, dw1, dw2, op) = (
                cuda_ptr(cat)?,
                cuda_ptr(dws[0])?,
                cuda_ptr(dws[1])?,
                cuda_ptr(dws[2])?,
                cuda_ptr(out_down)?,
            );
            let (cdt, dwdt, odt) = (
                dtype_code(cat.dtype)?,
                dtype_code(dws[0].dtype)?,
                dtype_code(out_down.dtype)?,
            );
            let f = self.rt.func("inkling2_message_gate_down_3_kernel")?;
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&cp)
                    .arg(&dw0)
                    .arg(&dw1)
                    .arg(&dw2)
                    .arg(&op)
                    .arg(&t)
                    .arg(&k2)
                    .arg(&rank)
                    .arg(&cdt)
                    .arg(&dwdt)
                    .arg(&odt)
                    .launch(LaunchConfig {
                        grid_dim: (rank.div_ceil(4), t, 3),
                        block_dim: (32, 4, 1),
                        shared_mem_bytes: 0,
                    })
            }
            .map_err(|e| RinferError::BackendError(format!("cuda ink2_message_gate_down_3: {e:?}")))?;
            Ok(())
        }

        fn inkling2_fused_fg_message_gate_3(
            &self,
            hs: [&Tensor; 3],
            ms: [&Tensor; 3],
            down: &Tensor,
            fws: [&Tensor; 3],
            gws: [&Tensor; 3],
            outs: &mut [&mut Tensor; 3],
        ) -> Result<()> {
            let t = hs[0].shape.dim(0)? as u32;
            let h = hs[0].shape.dim(1)? as u32;
            let rank = down.shape.dim(1)? as u32;
            if t == 0 || h == 0 {
                return Ok(());
            }
            let same_dt = hs[1].dtype == hs[0].dtype
                && hs[2].dtype == hs[0].dtype
                && ms[1].dtype == ms[0].dtype
                && ms[2].dtype == ms[0].dtype
                && fws[1].dtype == fws[0].dtype
                && fws[2].dtype == fws[0].dtype
                && gws[1].dtype == gws[0].dtype
                && gws[2].dtype == gws[0].dtype
                && outs[1].dtype == outs[0].dtype
                && outs[2].dtype == outs[0].dtype;
            if !same_dt || rank > 256 {
                for i in 0..3 {
                    let sub_d = down.slice_outer(i * t as usize, (i + 1) * t as usize)?;
                    self.inkling2_fused_fg_message_gate(hs[i], ms[i], &sub_d, fws[i], gws[i], outs[i])?;
                }
                return Ok(());
            }
            let (h0p, h1p, h2p) = (cuda_ptr(hs[0])?, cuda_ptr(hs[1])?, cuda_ptr(hs[2])?);
            let (m0p, m1p, m2p) = (cuda_ptr(ms[0])?, cuda_ptr(ms[1])?, cuda_ptr(ms[2])?);
            let dp = cuda_ptr(down)?;
            let (f0p, f1p, f2p) = (cuda_ptr(fws[0])?, cuda_ptr(fws[1])?, cuda_ptr(fws[2])?);
            let (g0p, g1p, g2p) = (cuda_ptr(gws[0])?, cuda_ptr(gws[1])?, cuda_ptr(gws[2])?);
            let (o0p, o1p, o2p) = (cuda_ptr(outs[0])?, cuda_ptr(outs[1])?, cuda_ptr(outs[2])?);
            let (hdt, mdt, ddt, fdt, gdt, odt) = (
                dtype_code(hs[0].dtype)?,
                dtype_code(ms[0].dtype)?,
                dtype_code(down.dtype)?,
                dtype_code(fws[0].dtype)?,
                dtype_code(gws[0].dtype)?,
                dtype_code(outs[0].dtype)?,
            );
            let f = self.rt.func("inkling2_fused_fg_message_gate_3_kernel")?;
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&h0p)
                    .arg(&h1p)
                    .arg(&h2p)
                    .arg(&m0p)
                    .arg(&m1p)
                    .arg(&m2p)
                    .arg(&dp)
                    .arg(&f0p)
                    .arg(&f1p)
                    .arg(&f2p)
                    .arg(&g0p)
                    .arg(&g1p)
                    .arg(&g2p)
                    .arg(&o0p)
                    .arg(&o1p)
                    .arg(&o2p)
                    .arg(&t)
                    .arg(&h)
                    .arg(&rank)
                    .arg(&hdt)
                    .arg(&mdt)
                    .arg(&ddt)
                    .arg(&fdt)
                    .arg(&gdt)
                    .arg(&odt)
                    .launch(LaunchConfig {
                        grid_dim: (h.div_ceil(4), t, 3),
                        block_dim: (32, 4, 1),
                        shared_mem_bytes: 0,
                    })
            }
            .map_err(|e| RinferError::BackendError(format!("cuda ink2_fused_fg_message_gate_3: {e:?}")))?;
            Ok(())
        }

        fn inkling2_rmsnorm_3(
            &self,
            xs: [&Tensor; 3],
            ws: [&Tensor; 3],
            eps: f32,
            offset: f32,
            outs: &mut [&mut Tensor; 3],
        ) -> Result<()> {
            let t = xs[0].shape.dim(0)? as u32;
            let h = xs[0].shape.dim(1)? as u32;
            if t == 0 || h == 0 {
                return Ok(());
            }
            let same_dt = xs[1].dtype == xs[0].dtype
                && xs[2].dtype == xs[0].dtype
                && ws[1].dtype == ws[0].dtype
                && ws[2].dtype == ws[0].dtype
                && outs[1].dtype == outs[0].dtype
                && outs[2].dtype == outs[0].dtype;
            if !same_dt {
                for i in 0..3 {
                    self.rmsnorm(xs[i], ws[i], eps, offset, outs[i])?;
                }
                return Ok(());
            }
            let (x0p, x1p, x2p) = (cuda_ptr(xs[0])?, cuda_ptr(xs[1])?, cuda_ptr(xs[2])?);
            let (w0p, w1p, w2p) = (cuda_ptr(ws[0])?, cuda_ptr(ws[1])?, cuda_ptr(ws[2])?);
            let (o0p, o1p, o2p) = (cuda_ptr(outs[0])?, cuda_ptr(outs[1])?, cuda_ptr(outs[2])?);
            let (xdt, wdt, odt) = (
                dtype_code(xs[0].dtype)?,
                dtype_code(ws[0].dtype)?,
                dtype_code(outs[0].dtype)?,
            );
            let f = self.rt.func("inkling2_rmsnorm_3_kernel")?;
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&x0p)
                    .arg(&x1p)
                    .arg(&x2p)
                    .arg(&w0p)
                    .arg(&w1p)
                    .arg(&w2p)
                    .arg(&o0p)
                    .arg(&o1p)
                    .arg(&o2p)
                    .arg(&t)
                    .arg(&h)
                    .arg(&eps)
                    .arg(&offset)
                    .arg(&xdt)
                    .arg(&wdt)
                    .arg(&odt)
                    .launch(LaunchConfig {
                        grid_dim: (t, 3, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
            }
            .map_err(|e| RinferError::BackendError(format!("cuda ink2_rmsnorm_3: {e:?}")))?;
            Ok(())
        }

        fn inkling2_fused_fg_message_gate(
            &self,
            h: &Tensor,
            m: &Tensor,
            down: &Tensor,
            forget_w: &Tensor,
            gain_w: &Tensor,
            out: &mut Tensor,
        ) -> Result<()> {
            let t = h.shape.dim(0)? as u32;
            let hs = h.shape.dim(1)? as u32;
            let rank = down.shape.dim(1)? as u32;
            if t == 0 {
                return Ok(());
            }
            let (hp, mp, dp, fp, gp, op) = (
                cuda_ptr(h)?, cuda_ptr(m)?, cuda_ptr(down)?,
                cuda_ptr(forget_w)?, cuda_ptr(gain_w)?, cuda_ptr(out)?,
            );
            let (hdt, mdt, ddt, fdt, gdt, odt) = (
                dtype_code(h.dtype)?, dtype_code(m.dtype)?, dtype_code(down.dtype)?,
                dtype_code(forget_w.dtype)?, dtype_code(gain_w.dtype)?, dtype_code(out.dtype)?,
            );
            let f = self.rt.func("inkling2_fused_fg_message_gate_kernel")?;
            unsafe {
                self.rt.stream.launch_builder(&f)
                    .arg(&hp).arg(&mp).arg(&dp).arg(&fp).arg(&gp).arg(&op)
                    .arg(&t).arg(&hs).arg(&rank)
                    .arg(&hdt).arg(&mdt).arg(&ddt).arg(&fdt).arg(&gdt).arg(&odt)
                    .launch(LaunchConfig { grid_dim: (hs.div_ceil(4), t, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 })
            }.map_err(|e| RinferError::BackendError(format!("cuda ink2_fused_fg_message_gate: {e:?}")))?;
            Ok(())
        }

        fn inkling2_split_qgrs_l2_clip(
            &self,
            qgrs: &Tensor,
            q_scale: &Tensor,
            rel_scale: &Tensor,
            positions: Option<&Tensor>,
            num_heads: usize,
            head_dim: usize,
            d_rel: usize,
            qk_thresh: f32,
            rel_thresh: f32,
            log_alpha: f32,
            log_n_floor: f32,
            q_out: &mut Tensor,
            gate_out: &mut Tensor,
            rel_out: &mut Tensor,
            sink_out: &mut Tensor,
        ) -> Result<()> {
            let t = qgrs.shape.dim(0)? as u32;
            if t == 0 {
                return Ok(());
            }
            let (hu, du, dru) = (num_heads as u32, head_dim as u32, d_rel as u32);
            let (ip, qsp, rsp, pp, qop, gop, rop, sop) = (
                cuda_ptr(qgrs)?,
                cuda_ptr(q_scale)?,
                cuda_ptr(rel_scale)?,
                positions.map(cuda_ptr).transpose()?.unwrap_or(0),
                cuda_ptr(q_out)?,
                cuda_ptr(gate_out)?,
                cuda_ptr(rel_out)?,
                cuda_ptr(sink_out)?,
            );
            let has_pos: u32 = u32::from(positions.is_some());
            let (idt, qsdt, rsdt, qodt, godt, rodt, sodt) = (
                dtype_code(qgrs.dtype)?,
                dtype_code(q_scale.dtype)?,
                dtype_code(rel_scale.dtype)?,
                dtype_code(q_out.dtype)?,
                dtype_code(gate_out.dtype)?,
                dtype_code(rel_out.dtype)?,
                dtype_code(sink_out.dtype)?,
            );
            let f = self.rt.func("inkling2_split_qgrs_l2_clip_kernel")?;
            unsafe {
                self.rt.stream.launch_builder(&f)
                    .arg(&ip).arg(&qsp).arg(&rsp).arg(&pp)
                    .arg(&qop).arg(&gop).arg(&rop).arg(&sop)
                    .arg(&t).arg(&hu).arg(&du).arg(&dru).arg(&has_pos)
                    .arg(&qk_thresh).arg(&rel_thresh).arg(&log_alpha).arg(&log_n_floor)
                    .arg(&idt).arg(&qsdt).arg(&rsdt).arg(&qodt).arg(&godt).arg(&rodt).arg(&sodt)
                    .launch(LaunchConfig { grid_dim: (hu, t, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 })
            }.map_err(|e| RinferError::BackendError(format!("cuda ink2_split_qgrs_l2_clip: {e:?}")))?;
            Ok(())
        }

        fn inkling2_sconv_static_add_residual(
            &self,
            x: &mut Tensor,
            weight: &Tensor,
            conv_pool: &mut Tensor,
            seq_slots: &Tensor,
            query_start_loc: Option<&Tensor>,
            num_seqs: usize,
            kernel_size: usize,
            residual_in: Option<&Tensor>,
            residual_f32: &mut Tensor,
            mut out_dt: Option<&mut Tensor>,
            clear_x: bool,
        ) -> Result<()> {
            let t = x.shape.dim(0)?;
            let c = x.shape.dim(1)?;
            if num_seqs == 0 || t == 0 || c == 0 {
                return Ok(());
            }
            if residual_f32.dtype != DType::F32 {
                return Err(RinferError::InvalidArgument(
                    "inkling2_sconv_static_add_residual requires F32 residual_f32".into(),
                ));
            }
            let (xp, wp, cp, ssp, rfp) = (
                cuda_ptr(x)?,
                cuda_ptr(weight)?,
                cuda_ptr(conv_pool)?,
                cuda_ptr(seq_slots)?,
                cuda_ptr(residual_f32)?,
            );
            let (rip, has_res_in, res_in_dt) = match residual_in {
                Some(r) => (cuda_ptr(r)?, 1u32, dtype_code(r.dtype)?),
                None => (xp, 0u32, 0i32),
            };
            let (odp, has_out_dt, out_dt_code) = match out_dt.as_deref_mut() {
                Some(o) => (cuda_ptr(o)?, 1u32, dtype_code(o.dtype)?),
                None => (rfp, 0u32, 0i32),
            };
            let clear_u = u32::from(clear_x && x.dtype == DType::F32);
            let (nseq_u, cu, ku) = (num_seqs as u32, c as u32, kernel_size as u32);
            let (xdt, wdt) = (dtype_code(x.dtype)?, dtype_code(weight.dtype)?);
            let cfg = LaunchConfig {
                grid_dim: (cu.div_ceil(256), nseq_u, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            if let Some(qsl) = query_start_loc {
                let qslp = cuda_ptr(qsl)?;
                let f = self.rt.func("inkling2_sconv_static_add_residual_prefill_kernel")?;
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&xp)
                        .arg(&wp)
                        .arg(&cp)
                        .arg(&ssp)
                        .arg(&qslp)
                        .arg(&rip)
                        .arg(&rfp)
                        .arg(&odp)
                        .arg(&nseq_u)
                        .arg(&cu)
                        .arg(&ku)
                        .arg(&has_res_in)
                        .arg(&has_out_dt)
                        .arg(&clear_u)
                        .arg(&xdt)
                        .arg(&wdt)
                        .arg(&res_in_dt)
                        .arg(&out_dt_code)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda ink2_sconv_static_add_res_prefill: {e:?}")))?;
            } else {
                let f = self.rt.func("inkling2_sconv_static_add_residual_decode_kernel")?;
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&xp)
                        .arg(&wp)
                        .arg(&cp)
                        .arg(&ssp)
                        .arg(&rip)
                        .arg(&rfp)
                        .arg(&odp)
                        .arg(&nseq_u)
                        .arg(&cu)
                        .arg(&ku)
                        .arg(&has_res_in)
                        .arg(&has_out_dt)
                        .arg(&clear_u)
                        .arg(&xdt)
                        .arg(&wdt)
                        .arg(&res_in_dt)
                        .arg(&out_dt_code)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda ink2_sconv_static_add_res_decode: {e:?}")))?;
            }
            Ok(())
        }

        fn inkling2_kv_norm_and_cache(
            &self,
            k: &Tensor,
            v: &Tensor,
            k_cache: &mut Tensor,
            v_cache: &mut Tensor,
            slot_mapping: &Tensor,
            qk_thresh: f32,
            eps: f32,
            kv_scale: Option<(f32, f32)>,
        ) -> Result<()> {
            let num_tokens = k.shape.dim(0)? as u32;
            let num_kv_heads = k.shape.dim(1)? as u32;
            let head_dim = k.shape.dim(2)? as u32;
            if num_tokens == 0 || num_kv_heads == 0 || head_dim == 0 {
                return Ok(());
            }
            let block_size = k_cache.shape.dim(2)? as u32;
            let (k_inv, v_inv) = match kv_scale {
                Some((ks, vs)) => (1.0 / ks.max(1e-8), 1.0 / vs.max(1e-8)),
                None => (1.0, 1.0),
            };
            let (kp, vp, kcp, vcp, sp) = (
                cuda_ptr(k)?,
                cuda_ptr(v)?,
                cuda_ptr(k_cache)?,
                cuda_ptr(v_cache)?,
                cuda_ptr(slot_mapping)?,
            );
            let (kdt, vdt, cache_dt) = (
                dtype_code(k.dtype)?,
                dtype_code(v.dtype)?,
                dtype_code(k_cache.dtype)?,
            );
            let f = self.rt.func("inkling2_kv_norm_and_cache_kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (num_kv_heads, num_tokens, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                self.rt
                    .stream
                    .launch_builder(&f)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&kcp)
                    .arg(&vcp)
                    .arg(&sp)
                    .arg(&num_tokens)
                    .arg(&num_kv_heads)
                    .arg(&head_dim)
                    .arg(&block_size)
                    .arg(&qk_thresh)
                    .arg(&eps)
                    .arg(&k_inv)
                    .arg(&v_inv)
                    .arg(&kdt)
                    .arg(&vdt)
                    .arg(&cache_dt)
                    .launch(cfg)
            }
            .map_err(|e| RinferError::BackendError(format!("cuda ink2_kv_norm_and_cache: {e:?}")))?;
            Ok(())
        }

        fn inkling2_record_event(&self) -> Result<Option<Box<dyn std::any::Any + Send + Sync>>> {
            let ev = self
                .rt
                .stream
                .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
                .map_err(|e| RinferError::BackendError(format!("CUDA record_event: {e:?}")))?;
            Ok(Some(Box::new(ev)))
        }

        fn inkling2_elapsed_ms(
            &self,
            start: &dyn std::any::Any,
            end: &dyn std::any::Any,
        ) -> Result<Option<f32>> {
            let (Some(s), Some(e)) = (
                start.downcast_ref::<CudaEvent>(),
                end.downcast_ref::<CudaEvent>(),
            ) else {
                return Ok(None);
            };
            let ms = s
                .elapsed_ms(e)
                .map_err(|err| RinferError::BackendError(format!("CUDA elapsed_ms: {err:?}")))?;
            Ok(Some(ms))
        }

        fn inkling2_router_topk_fused(
            &self,
            x: &Tensor,
            gate_weight: &Tensor,
            gate_bias: Option<&Tensor>,
            top_k: usize,
            norm_topk_prob: bool,
            use_sigmoid: bool,
            route_scale: f32,
            out_expert_ids: &mut Tensor,
            out_weights: &mut Tensor,
        ) -> Result<()> {
            let t = x.shape.dim(0)? as u32;
            let h = x.shape.dim(1)? as u32;
            let e_cnt = gate_weight.shape.dim(0)? as u32;
            if t == 0 || e_cnt == 0 {
                return Ok(());
            }
            if e_cnt <= 256 && h <= 8192 {
                let (xp, gwp, oip, owp) = (
                    cuda_ptr(x)?,
                    cuda_ptr(gate_weight)?,
                    cuda_ptr(out_expert_ids)?,
                    cuda_ptr(out_weights)?,
                );
                let (gbp, has_bias, gbdt) = match gate_bias {
                    Some(b) => (cuda_ptr(b)?, 1u32, dtype_code(b.dtype)?),
                    None => (gwp, 0u32, 0i32),
                };
                let (ku, norm_u, sig_u) = (
                    top_k as u32,
                    u32::from(norm_topk_prob),
                    u32::from(use_sigmoid),
                );
                let (xdt, gwdt) = (dtype_code(x.dtype)?, dtype_code(gate_weight.dtype)?);
                let need_logits = (t as usize) * (e_cnt as usize);
                if let Some(ref ws_guard) = self.rt.ensure_router_logits_ws(need_logits)? {
                    let lp = ws_guard.0.device_ptr(&self.rt.stream).0;
                    let f1 = self.rt.func("inkling2_router_gemv_kernel")?;
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f1)
                            .arg(&xp)
                            .arg(&gwp)
                            .arg(&lp)
                            .arg(&t)
                            .arg(&h)
                            .arg(&e_cnt)
                            .arg(&xdt)
                            .arg(&gwdt)
                            .launch(LaunchConfig {
                                grid_dim: (e_cnt, t, 1),
                                block_dim: (32, 4, 1),
                                shared_mem_bytes: 0,
                            })
                    }
                    .map_err(|e| RinferError::BackendError(format!("cuda ink2_router_gemv: {e:?}")))?;

                    let f2 = self.rt.func("moe_topk_route_kernel")?;
                    let ldt: i32 = 0; // DTYPE_F32
                    unsafe {
                        self.rt
                            .stream
                            .launch_builder(&f2)
                            .arg(&lp)
                            .arg(&gbp)
                            .arg(&oip)
                            .arg(&owp)
                            .arg(&t)
                            .arg(&e_cnt)
                            .arg(&ku)
                            .arg(&sig_u)
                            .arg(&norm_u)
                            .arg(&has_bias)
                            .arg(&route_scale)
                            .arg(&ldt)
                            .arg(&gbdt)
                            .launch(LaunchConfig {
                                grid_dim: (t, 1, 1),
                                block_dim: (64, 1, 1),
                                shared_mem_bytes: 0,
                            })
                    }
                    .map_err(|e| RinferError::BackendError(format!("cuda ink2_router_topk: {e:?}")))?;
                    return Ok(());
                }

                let f = self.rt.func("inkling2_router_topk_fused_kernel")?;
                let cfg = LaunchConfig {
                    grid_dim: (t, 1, 1),
                    block_dim: (32, 16, 1),
                    shared_mem_bytes: h * 4,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&xp)
                        .arg(&gwp)
                        .arg(&gbp)
                        .arg(&oip)
                        .arg(&owp)
                        .arg(&t)
                        .arg(&h)
                        .arg(&e_cnt)
                        .arg(&ku)
                        .arg(&has_bias)
                        .arg(&norm_u)
                        .arg(&sig_u)
                        .arg(&route_scale)
                        .arg(&xdt)
                        .arg(&gwdt)
                        .arg(&gbdt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda ink2_router_topk_fused: {e:?}")))?;
                return Ok(());
            }
            let mut r_in = self.alloc(Shape::new(&[t as usize, h as usize])?, DType::F32)?;
            self.cast_dtype(x, &mut r_in)?;
            let mut r_log = self.alloc(Shape::new(&[t as usize, e_cnt as usize])?, DType::F32)?;
            self.matmul(&r_in, gate_weight, &mut r_log)?;
            self.moe_topk_route(
                &r_log,
                gate_bias,
                top_k,
                norm_topk_prob,
                use_sigmoid,
                route_scale,
                out_expert_ids,
                out_weights,
            )
        }

        fn inkling2_message_gate_fused(
            &self,
            h: &Tensor,
            m: &Tensor,
            down_w: &Tensor,
            forget_w: &Tensor,
            gain_w: &Tensor,
            eps: f32,
            out: &mut Tensor,
        ) -> Result<()> {
            let t = h.shape.dim(0)? as u32;
            let hs = h.shape.dim(1)? as u32;
            let rank = down_w.shape.dim(0)? as u32;
            if t == 0 || hs == 0 {
                return Ok(());
            }
            if t <= 16 && hs <= 4096 && rank <= 256 {
                let (hp, mp, dwp, fwp, gwp, op) = (
                    cuda_ptr(h)?,
                    cuda_ptr(m)?,
                    cuda_ptr(down_w)?,
                    cuda_ptr(forget_w)?,
                    cuda_ptr(gain_w)?,
                    cuda_ptr(out)?,
                );
                let (hdt, mdt, dwdt, fwdt, gwdt, odt) = (
                    dtype_code(h.dtype)?,
                    dtype_code(m.dtype)?,
                    dtype_code(down_w.dtype)?,
                    dtype_code(forget_w.dtype)?,
                    dtype_code(gain_w.dtype)?,
                    dtype_code(out.dtype)?,
                );
                let f = self.rt.func("inkling2_message_gate_fused_kernel")?;
                let cfg = LaunchConfig {
                    grid_dim: (t, 1, 1),
                    block_dim: (32, 32, 1),
                    shared_mem_bytes: (2 * hs + rank) * 4,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&hp)
                        .arg(&mp)
                        .arg(&dwp)
                        .arg(&fwp)
                        .arg(&gwp)
                        .arg(&op)
                        .arg(&t)
                        .arg(&hs)
                        .arg(&rank)
                        .arg(&eps)
                        .arg(&hdt)
                        .arg(&mdt)
                        .arg(&dwdt)
                        .arg(&fwdt)
                        .arg(&gwdt)
                        .arg(&odt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda ink2_message_gate_fused: {e:?}")))?;
                return Ok(());
            }
            let dt = down_w.dtype;
            let mut cat = self.alloc(Shape::new(&[t as usize, 2 * hs as usize])?, dt)?;
            let mut down = self.alloc(Shape::new(&[t as usize, rank as usize])?, dt)?;
            self.inkling2_dual_rmsnorm_concat(h, m, eps, &mut cat)?;
            self.matmul(&cat, down_w, &mut down)?;
            self.inkling2_fused_fg_message_gate(h, m, &down, forget_w, gain_w, out)
        }

        fn inkling2_attn_res_mix_rmsnorm(
            &self,
            states: &[&Tensor],
            queries: &Tensor,
            norm_weights: &[&Tensor],
            eps: f32,
            outs: &mut [&mut Tensor],
        ) -> Result<()> {
            let k = states.len();
            if k == 0 || k > 6 {
                return Err(RinferError::InvalidArgument(format!(
                    "inkling2_attn_res_mix_rmsnorm expects 1..=6 states, got {k}"
                )));
            }
            let t = states[0].shape.dim(0)?;
            let h = states[0].shape.dim(1)?;
            let q = queries.shape.dim(0)?;
            if q == 0 || q > 4 || norm_weights.len() != q || outs.len() != q {
                return Err(RinferError::InvalidArgument(format!(
                    "inkling2_attn_res_mix_rmsnorm invalid Q={q} / norm_weights={} / outs={}",
                    norm_weights.len(),
                    outs.len()
                )));
            }
            if t == 0 || h == 0 {
                return Ok(());
            }
            if q * h <= 8192 {
                let mut s_ptrs = [cuda_ptr(states[0])?; 6];
                let mut state_dts: u32 = 0;
                for (i, s) in states.iter().enumerate() {
                    s_ptrs[i] = cuda_ptr(s)?;
                    let dt = dtype_code(s.dtype)? as u32;
                    state_dts |= (dt & 0xF) << (i * 4);
                }
                let mut nw_ptrs = [cuda_ptr(norm_weights[0])?; 4];
                let mut nw_dts: u32 = 0;
                for (i, w) in norm_weights.iter().enumerate() {
                    nw_ptrs[i] = cuda_ptr(w)?;
                    let dt = dtype_code(w.dtype)? as u32;
                    nw_dts |= (dt & 0xF) << (i * 4);
                }
                let mut out_ptrs = [cuda_ptr(outs[0])?; 4];
                let mut out_dts: u32 = 0;
                for (i, o) in outs.iter().enumerate() {
                    out_ptrs[i] = cuda_ptr(o)?;
                    let dt = dtype_code(o.dtype)? as u32;
                    out_dts |= (dt & 0xF) << (i * 4);
                }
                let qp = cuda_ptr(queries)?;
                let qdt = dtype_code(queries.dtype)?;
                let (ku, qu, tu, hu) = (k as u32, q as u32, t as u32, h as u32);
                let f = self.rt.func("inkling2_attn_res_mix_rmsnorm_kernel")?;
                let cfg = LaunchConfig {
                    grid_dim: (tu, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: (q * h * 4) as u32,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&s_ptrs[0])
                        .arg(&s_ptrs[1])
                        .arg(&s_ptrs[2])
                        .arg(&s_ptrs[3])
                        .arg(&s_ptrs[4])
                        .arg(&s_ptrs[5])
                        .arg(&state_dts)
                        .arg(&ku)
                        .arg(&qp)
                        .arg(&qu)
                        .arg(&nw_ptrs[0])
                        .arg(&nw_ptrs[1])
                        .arg(&nw_ptrs[2])
                        .arg(&nw_ptrs[3])
                        .arg(&nw_dts)
                        .arg(&out_ptrs[0])
                        .arg(&out_ptrs[1])
                        .arg(&out_ptrs[2])
                        .arg(&out_ptrs[3])
                        .arg(&out_dts)
                        .arg(&tu)
                        .arg(&hu)
                        .arg(&eps)
                        .arg(&qdt)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda ink2_attn_res_mix_rmsnorm: {e:?}")))?;
                return Ok(());
            }
            let mut ar = self.alloc(Shape::new(&[q, t, h])?, DType::F32)?;
            self.inkling2_attn_res_mix(states, queries, eps, &mut ar)?;
            for qi in 0..q {
                let sub = ar.slice_outer(qi, qi + 1)?.view_reshape(&[t, h])?;
                self.rmsnorm(&sub, norm_weights[qi], eps, 0.0, outs[qi])?;
            }
            Ok(())
        }

        fn inkling2_attn_res_msg_gate_rmsnorm(
            &self,
            states: &[&Tensor],
            queries: Option<&Tensor>,
            shared_res_q: bool,
            msgs: &[&Tensor],
            down_ws: &[&Tensor],
            forget_ws: &[&Tensor],
            gain_ws: &[&Tensor],
            norm_ws: &[&Tensor],
            eps: f32,
            outs: &mut [&mut Tensor],
        ) -> Result<()> {
            let k = states.len();
            let q = outs.len();
            if k == 0
                || k > 6
                || q == 0
                || q > 3
                || msgs.len() != q
                || down_ws.len() != q
                || forget_ws.len() != q
                || gain_ws.len() != q
                || norm_ws.len() != q
            {
                return Err(RinferError::InvalidArgument(format!(
                    "inkling2_attn_res_msg_gate_rmsnorm invalid K={k} Q={q}"
                )));
            }
            let t = states[0].shape.dim(0)?;
            let h = states[0].shape.dim(1)?;
            let rank = down_ws[0].shape.dim(0)?;
            if t == 0 || h == 0 {
                return Ok(());
            }
            if h <= 4096 && rank <= 256 {
                let mut s_ptrs = [cuda_ptr(states[0])?; 6];
                let mut state_dts: u32 = 0;
                for (i, s) in states.iter().enumerate() {
                    s_ptrs[i] = cuda_ptr(s)?;
                    let dt = dtype_code(s.dtype)? as u32;
                    state_dts |= (dt & 0xF) << (i * 4);
                }
                let mut m_ptrs = [cuda_ptr(msgs[0])?; 3];
                let mut dw_ptrs = [cuda_ptr(down_ws[0])?; 3];
                let mut fw_ptrs = [cuda_ptr(forget_ws[0])?; 3];
                let mut gw_ptrs = [cuda_ptr(gain_ws[0])?; 3];
                let mut nw_ptrs = [cuda_ptr(norm_ws[0])?; 3];
                let mut out_ptrs = [cuda_ptr(outs[0])?; 3];
                let (mut m_dts, mut dw_dts, mut fw_dts, mut gw_dts, mut nw_dts, mut out_dts) =
                    (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
                for qi in 0..q {
                    m_ptrs[qi] = cuda_ptr(msgs[qi])?;
                    dw_ptrs[qi] = cuda_ptr(down_ws[qi])?;
                    fw_ptrs[qi] = cuda_ptr(forget_ws[qi])?;
                    gw_ptrs[qi] = cuda_ptr(gain_ws[qi])?;
                    nw_ptrs[qi] = cuda_ptr(norm_ws[qi])?;
                    out_ptrs[qi] = cuda_ptr(outs[qi])?;
                    m_dts |= ((dtype_code(msgs[qi].dtype)? as u32) & 0xF) << (qi * 4);
                    dw_dts |= ((dtype_code(down_ws[qi].dtype)? as u32) & 0xF) << (qi * 4);
                    fw_dts |= ((dtype_code(forget_ws[qi].dtype)? as u32) & 0xF) << (qi * 4);
                    gw_dts |= ((dtype_code(gain_ws[qi].dtype)? as u32) & 0xF) << (qi * 4);
                    nw_dts |= ((dtype_code(norm_ws[qi].dtype)? as u32) & 0xF) << (qi * 4);
                    out_dts |= ((dtype_code(outs[qi].dtype)? as u32) & 0xF) << (qi * 4);
                }
                let (qp, has_queries, qdt) = match queries {
                    Some(qt) => (cuda_ptr(qt)?, 1u32, dtype_code(qt.dtype)?),
                    None => (s_ptrs[0], 0u32, 0i32),
                };
                let shared_u: u32 = u32::from(shared_res_q);
                let (ku, qu, tu, hu, ranku) = (k as u32, q as u32, t as u32, h as u32, rank as u32);
                let f = self.rt.func("inkling2_attn_res_msg_gate_rmsnorm_kernel")?;
                let cfg = LaunchConfig {
                    grid_dim: (tu, qu, 1),
                    block_dim: (32, 16, 1),
                    shared_mem_bytes: ((2 * h + rank) * 4) as u32,
                };
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&s_ptrs[0])
                        .arg(&s_ptrs[1])
                        .arg(&s_ptrs[2])
                        .arg(&s_ptrs[3])
                        .arg(&s_ptrs[4])
                        .arg(&s_ptrs[5])
                        .arg(&state_dts)
                        .arg(&ku)
                        .arg(&qp)
                        .arg(&has_queries)
                        .arg(&shared_u)
                        .arg(&qu)
                        .arg(&qdt)
                        .arg(&m_ptrs[0])
                        .arg(&m_ptrs[1])
                        .arg(&m_ptrs[2])
                        .arg(&m_dts)
                        .arg(&dw_ptrs[0])
                        .arg(&dw_ptrs[1])
                        .arg(&dw_ptrs[2])
                        .arg(&dw_dts)
                        .arg(&fw_ptrs[0])
                        .arg(&fw_ptrs[1])
                        .arg(&fw_ptrs[2])
                        .arg(&fw_dts)
                        .arg(&gw_ptrs[0])
                        .arg(&gw_ptrs[1])
                        .arg(&gw_ptrs[2])
                        .arg(&gw_dts)
                        .arg(&nw_ptrs[0])
                        .arg(&nw_ptrs[1])
                        .arg(&nw_ptrs[2])
                        .arg(&nw_dts)
                        .arg(&out_ptrs[0])
                        .arg(&out_ptrs[1])
                        .arg(&out_ptrs[2])
                        .arg(&out_dts)
                        .arg(&tu)
                        .arg(&hu)
                        .arg(&ranku)
                        .arg(&eps)
                        .launch(cfg)
                }
                .map_err(|e| RinferError::BackendError(format!("cuda ink2_attn_res_msg_gate_rmsnorm: {e:?}")))?;
                return Ok(());
            }

            let ar_opt = if let Some(q_t) = queries {
                let num_q = if shared_res_q { 1 } else { q };
                let mut ar = self.alloc(Shape::new(&[num_q, t, h])?, DType::F32)?;
                self.inkling2_attn_res_mix(states, q_t, eps, &mut ar)?;
                Some(ar)
            } else {
                None
            };
            let mut cat = self.alloc(Shape::new(&[t, 2 * h])?, DType::F32)?;
            let mut down = self.alloc(Shape::new(&[t, rank])?, DType::F32)?;
            let mut gated = self.alloc(Shape::new(&[t, h])?, DType::F32)?;
            for qi in 0..q {
                let h_view = if let Some(ref ar) = ar_opt {
                    let slice_i = if shared_res_q { 0 } else { qi };
                    ar.slice_outer(slice_i, slice_i + 1)?.view_reshape(&[t, h])?
                } else {
                    let mut f = self.alloc(Shape::new(&[t, h])?, DType::F32)?;
                    self.cast_dtype(states[0], &mut f)?;
                    f
                };
                self.inkling2_dual_rmsnorm_concat(&h_view, msgs[qi], eps, &mut cat)?;
                self.inkling2_message_gate_down(&cat, down_ws[qi], &mut down)?;
                self.inkling2_fused_fg_message_gate(
                    &h_view,
                    msgs[qi],
                    &down,
                    forget_ws[qi],
                    gain_ws[qi],
                    &mut gated,
                )?;
                self.rmsnorm(&gated, norm_ws[qi], eps, 0.0, outs[qi])?;
            }
            Ok(())
        }

        fn inkling2_kv_sconv_norm_cache(
            &self,
            k_proj: &Tensor,
            v_proj: &Tensor,
            k_static_w: &Tensor,
            k_dyn_w: Option<&Tensor>,
            v_static_w: &Tensor,
            v_dyn_w: Option<&Tensor>,
            k_conv_pool: &mut Tensor,
            v_conv_pool: &mut Tensor,
            seq_slots: &Tensor,
            k_cache: &mut Tensor,
            v_cache: &mut Tensor,
            slot_mapping: &Tensor,
            num_kv_heads: usize,
            head_dim: usize,
            kernel_size: usize,
            qk_thresh: f32,
            eps: f32,
            kv_scales: Option<(f32, f32)>,
        ) -> Result<()> {
            let num_seqs = k_proj.shape.dim(0)? as u32;
            let kv_dim = k_proj.shape.dim(1)?;
            if num_seqs == 0 || num_kv_heads == 0 || head_dim == 0 {
                return Ok(());
            }
            if head_dim <= 256 {
                let block_size = k_cache.shape.dim(2)? as u32;
                let (k_inv, v_inv) = match kv_scales {
                    Some((ks, vs)) => (1.0 / ks.max(1e-8), 1.0 / vs.max(1e-8)),
                    None => (1.0, 1.0),
                };
                let (kpp, vpp, kswp, vswp) = (
                    cuda_ptr(k_proj)?,
                    cuda_ptr(v_proj)?,
                    cuda_ptr(k_static_w)?,
                    cuda_ptr(v_static_w)?,
                );
                let (kdwp, k_is_dyn, kdw_dt) = match k_dyn_w {
                    Some(t) => (cuda_ptr(t)?, 1u32, dtype_code(t.dtype)?),
                    None => (kswp, 0u32, 0i32),
                };
                let (vdwp, v_is_dyn, vdw_dt) = match v_dyn_w {
                    Some(t) => (cuda_ptr(t)?, 1u32, dtype_code(t.dtype)?),
                    None => (vswp, 0u32, 0i32),
                };
                let (kpoolp, vpoolp, ssp, kcp, vcp, smp) = (
                    cuda_ptr(k_conv_pool)?,
                    cuda_ptr(v_conv_pool)?,
                    cuda_ptr(seq_slots)?,
                    cuda_ptr(k_cache)?,
                    cuda_ptr(v_cache)?,
                    cuda_ptr(slot_mapping)?,
                );
                let (kp_dt, vp_dt, ksw_dt, vsw_dt, cache_dt) = (
                    dtype_code(k_proj.dtype)?,
                    dtype_code(v_proj.dtype)?,
                    dtype_code(k_static_w.dtype)?,
                    dtype_code(v_static_w.dtype)?,
                    dtype_code(k_cache.dtype)?,
                );
                let (hkvu, du, ksz) = (num_kv_heads as u32, head_dim as u32, kernel_size as u32);
                let f = self.rt.func("inkling2_kv_sconv_norm_cache_decode_kernel")?;
                unsafe {
                    self.rt
                        .stream
                        .launch_builder(&f)
                        .arg(&kpp)
                        .arg(&vpp)
                        .arg(&kswp)
                        .arg(&kdwp)
                        .arg(&vswp)
                        .arg(&vdwp)
                        .arg(&k_is_dyn)
                        .arg(&v_is_dyn)
                        .arg(&kpoolp)
                        .arg(&vpoolp)
                        .arg(&ssp)
                        .arg(&kcp)
                        .arg(&vcp)
                        .arg(&smp)
                        .arg(&num_seqs)
                        .arg(&hkvu)
                        .arg(&du)
                        .arg(&ksz)
                        .arg(&block_size)
                        .arg(&qk_thresh)
                        .arg(&eps)
                        .arg(&k_inv)
                        .arg(&v_inv)
                        .arg(&kp_dt)
                        .arg(&vp_dt)
                        .arg(&ksw_dt)
                        .arg(&kdw_dt)
                        .arg(&vsw_dt)
                        .arg(&vdw_dt)
                        .arg(&cache_dt)
                        .launch(LaunchConfig {
                            grid_dim: (hkvu, num_seqs, 1),
                            block_dim: (32, 1, 1),
                            shared_mem_bytes: 0,
                        })
                }
                .map_err(|e| RinferError::BackendError(format!("cuda ink2_kv_sconv_norm_cache: {e:?}")))?;
                return Ok(());
            }

            let t = num_seqs as usize;
            let mut k_conv = self.alloc(Shape::new(&[t, kv_dim])?, k_proj.dtype)?;
            let mut v_conv = self.alloc(Shape::new(&[t, kv_dim])?, v_proj.dtype)?;
            if let Some(kdw) = k_dyn_w {
                self.inkling2_sconv_dynamic(
                    k_proj,
                    k_static_w,
                    kdw,
                    k_conv_pool,
                    seq_slots,
                    None,
                    t,
                    num_kv_heads,
                    kernel_size,
                    &mut k_conv,
                )?;
            } else {
                self.inkling2_sconv_static(
                    k_proj,
                    k_static_w,
                    k_conv_pool,
                    seq_slots,
                    None,
                    t,
                    kernel_size,
                    &mut k_conv,
                )?;
            }
            if let Some(vdw) = v_dyn_w {
                self.inkling2_sconv_dynamic(
                    v_proj,
                    v_static_w,
                    vdw,
                    v_conv_pool,
                    seq_slots,
                    None,
                    t,
                    num_kv_heads,
                    kernel_size,
                    &mut v_conv,
                )?;
            } else {
                self.inkling2_sconv_static(
                    v_proj,
                    v_static_w,
                    v_conv_pool,
                    seq_slots,
                    None,
                    t,
                    kernel_size,
                    &mut v_conv,
                )?;
            }
            let k_h = k_conv.view_reshape(&[t, num_kv_heads, head_dim])?;
            let v_h = v_conv.view_reshape(&[t, num_kv_heads, head_dim])?;
            self.inkling2_kv_norm_and_cache(
                &k_h,
                &v_h,
                k_cache,
                v_cache,
                slot_mapping,
                qk_thresh,
                eps,
                kv_scales,
            )
        }

        fn split_qgate_kv(
            &self,
            fused: &Tensor,
            q_dim: usize,
            head_dim: usize,
            kv_dim: usize,
            q_out: &mut Tensor,
            gate_out: &mut Tensor,
            mut k_out: Option<&mut Tensor>,
            mut v_out: Option<&mut Tensor>,
        ) -> Result<()> {
            let t = fused.shape.dim(0)? as u32;
            if t == 0 {
                return Ok(());
            }
            let has_kv = k_out.is_some() && v_out.is_some();
            let has_kvu: u32 = u32::from(has_kv);
            let (qdu, hdu, kvdu) = (q_dim as u32, head_dim as u32, kv_dim as u32);
            let (fp, qop, gop) = (cuda_ptr(fused)?, cuda_ptr(q_out)?, cuda_ptr(gate_out)?);
            let kop = k_out.as_deref_mut().map(|x| cuda_ptr(x)).transpose()?.unwrap_or(0);
            let vop = v_out.as_deref_mut().map(|x| cuda_ptr(x)).transpose()?.unwrap_or(0);
            let (idt, qdt, gdt) = (dtype_code(fused.dtype)?, dtype_code(q_out.dtype)?, dtype_code(gate_out.dtype)?);
            let kdt = k_out.as_deref().map(|x| dtype_code(x.dtype)).transpose()?.unwrap_or(0);
            let vdt = v_out.as_deref().map(|x| dtype_code(x.dtype)).transpose()?.unwrap_or(0);
            let per_tok = qdu + if has_kv { kvdu } else { 0 };
            let total = t * per_tok;
            if total == 0 {
                return Ok(());
            }
            let f = self.rt.func("split_qgate_kv_kernel")?;
            unsafe {
                self.rt.stream.launch_builder(&f)
                    .arg(&fp).arg(&qop).arg(&gop).arg(&kop).arg(&vop)
                    .arg(&t).arg(&qdu).arg(&hdu).arg(&kvdu).arg(&has_kvu)
                    .arg(&idt).arg(&qdt).arg(&gdt).arg(&kdt).arg(&vdt)
                    .launch(LaunchConfig { grid_dim: (total.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
            }.map_err(|e| RinferError::BackendError(format!("cuda split_qgate_kv: {e:?}")))?;
            Ok(())
        }
    }
}

#[cfg(feature = "cuda-runtime")]
pub use cuda_backend::CudaBackend;

#[cfg(not(feature = "cuda-runtime"))]
pub struct CudaBackend;

#[cfg(not(feature = "cuda-runtime"))]
impl CudaBackend {
    pub fn new(_device_index: usize) -> rinfer_core::Result<Self> {
        Err(rinfer_core::RinferError::Unsupported(
            "rinfer compiled without `cuda` or `cuda13` feature".into(),
        ))
    }
}
