pub mod cpu_storage;

use crate::errors::BackendError;
use cpu_storage::CpuStorage;
use strum_macros::Display;

#[derive(Display)]
#[strum(suffix = "Storage")]
pub enum Storage {
    Cpu(CpuStorage),
    Cuda,
    Metal,
}

impl Storage {
    pub fn nbytes(&self) -> usize {
        match self {
            Storage::Cpu(s) => s.nbytes(),
            _ => 0, // TODO: remove stub when add new implementations
        }
    }

    pub fn as_cpu(&self) -> Result<&CpuStorage, BackendError> {
        match self {
            Storage::Cpu(s) => Ok(s),
            other => Err(BackendError::DeviceMismatch {
                expected: "CpuBackend",
                got: other.to_string(),
            }),
        }
    }
}
