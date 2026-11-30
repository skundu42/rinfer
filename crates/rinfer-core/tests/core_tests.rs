use rinfer_core::{
    e4m3_to_f32, f32_to_e4m3, BufferPool, DType, DeviceBuffer, DeviceId, RawBuffer, Shape, Tensor,
};

#[derive(Debug)]
struct DummyBuf {
    len: usize,
}

impl RawBuffer for DummyBuf {
    fn device(&self) -> DeviceId {
        DeviceId::Cpu
    }
    fn len_bytes(&self) -> usize {
        self.len
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[test]
fn test_fp8_e4m3_roundtrip() {
    let vals = [0.0f32, 1.0, -1.0, 0.5, -0.25, 16.0, 448.0, -448.0, 0.001953125];
    for v in vals {
        let enc = f32_to_e4m3(v);
        let dec = e4m3_to_f32(enc);
        assert!(
            (dec - v).abs() <= 1e-6 * v.abs().max(1.0),
            "v={v} enc={enc:#x} dec={dec}"
        );
    }
    // Saturation above 448.0
    assert_eq!(e4m3_to_f32(f32_to_e4m3(1000.0)), 448.0);
    assert_eq!(e4m3_to_f32(f32_to_e4m3(-1000.0)), -448.0);
    // NaN check
    assert!(e4m3_to_f32(0x7F).is_nan());
    assert!(e4m3_to_f32(0xFF).is_nan());
}

#[test]
fn test_shape_and_tensor_views() {
    let s = Shape::new(&[4, 8, 16]).unwrap();
    assert_eq!(s.numel(), 512);
    let buf = DeviceBuffer::new(DummyBuf { len: 512 * 4 });
    let t = Tensor::from_buffer(buf, s, DType::F32).unwrap();
    assert!(t.is_contiguous());

    let reshaped = t.view_reshape(&[32, 16]).unwrap();
    assert_eq!(reshaped.shape.as_slice(), &[32, 16]);
    assert!(reshaped.is_contiguous());

    let sliced = reshaped.slice_outer(4, 12).unwrap();
    assert_eq!(sliced.shape.as_slice(), &[8, 16]);
    assert_eq!(sliced.byte_offset, 4 * 16 * 4);

    let transposed = reshaped.transpose(0, 1).unwrap();
    assert!(!transposed.is_contiguous());
    assert_eq!(transposed.shape.as_slice(), &[16, 32]);
}

#[test]
fn test_buffer_pool_deferred_release() {
    let pool: BufferPool<Vec<u8>> = BufferPool::new(1024 * 1024);
    let b = BufferPool::<Vec<u8>>::bucket_size(3000);
    assert!(b >= 3000);
    pool.defer_release(b, vec![0u8; b]);
    assert!(pool.try_pop(b).is_none());
    pool.flush_pending();
    let popped = pool.try_pop(b);
    assert!(popped.is_some());
    assert_eq!(popped.unwrap().len(), b);
}
