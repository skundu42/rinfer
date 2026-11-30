pub mod backend;
pub mod comm;
pub mod device;
pub mod dtype;
pub mod error;
pub mod shape;

pub use backend::{
    ComputeBackend, Conv2dParams, RopeConfig, RopeScaling, RopeStyle, StepAttentionHints,
    StepHandle, SyncStepHandle,
};
pub use comm::{Communicator, LocalChannelComm, SingleDeviceComm, TcpCommunicator};
pub use device::{BufferPool, DeviceBuffer, DeviceId, QuantizedTensor, RawBuffer, Tensor};
pub use dtype::{
    e4m3_to_f32, e8m0_to_f32, f32_to_e4m3, read_f32_elem, tq3_k_row_bytes,
    tq3_supported_head_dim, tq3_v_row_bytes, write_f32_elem, DType, KvCacheMode, QuantScheme,
    FP4_E2M1_LUT, FP8_E4M3_TO_F32_LUT, TQ3_SEED_K, TQ3_SEED_QJL, TQ3_SEED_V,
};
pub use error::{Result, RinferError};
pub use shape::{Shape, Strides, MAX_DIMS};
