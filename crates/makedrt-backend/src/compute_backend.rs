pub mod config;

use crate::{
    compute_backend::config::*,
    errors::BackendError,
    tensor::{DType, Tensor},
};

pub trait ComputeBackend {
    fn alloc(&self, shape: &[usize], dtype: DType) -> Result<Tensor, BackendError>;

    fn copy(&self, src: &Tensor, dst: &mut Tensor) -> Result<(), BackendError>;

    fn embedding(&self, table: &Tensor, ids: &[u32], out: &mut Tensor) -> Result<(), BackendError>;

    fn matmul(
        &self,
        a: &Tensor,
        b: &Tensor,
        cfg: &MatmulConfig,
        out: &mut Tensor,
    ) -> Result<(), BackendError>;

    fn add(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<(), BackendError>;

    fn rms_norm(
        &self,
        x: &Tensor,
        weight: &Tensor,
        eps: f32,
        out: &mut Tensor,
    ) -> Result<(), BackendError>;

    fn rope(&self, q: &mut Tensor, k: &mut Tensor, cfg: &RopeConfig) -> Result<(), BackendError>;

    fn softmax(
        &self,
        x: &Tensor,
        cfg: &SoftmaxConfig,
        out: &mut Tensor,
    ) -> Result<(), BackendError>;

    fn silu_mul(&self, gate: &Tensor, up: &Tensor, out: &mut Tensor) -> Result<(), BackendError>;
}
