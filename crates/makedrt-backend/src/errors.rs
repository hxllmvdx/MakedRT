use thiserror::Error;

#[derive(Error, Debug)]
pub enum BackendError {
    #[error("got unexpected device storage: expected {expected}, got {got}")]
    DeviceMismatch { expected: &'static str, got: String },

    #[error("can not store data in {storage} as Tensor with dtype {dtype} and shape {shape:?}")]
    ShapeStorageMismatch {
        storage: String,
        dtype: String,
        shape: Vec<usize>,
    },

    #[error("tensor is not contiguous")]
    NonContiguous,

    #[error("numel mismatch: expected {expected}, got {got}")]
    NumelMismatch { expected: usize, got: usize },

    #[error("dtype mismatch: expected {expected}, got {got}")]
    DTypeMismatch { expected: String, got: String },

    #[error("dimmension is out of range: max possible {max_possible}, got {got}")]
    DimOutOfRange { max_possible: usize, got: usize },

    #[error(
        "invalid slice: cannot narrow slice with len {len_a} to slice with start {start} and len {len_b}"
    )]
    InvalidSlice {
        len_a: usize,
        start: usize,
        len_b: usize,
    },

    #[error("invalid tensor shape: expected {expected}, got {got}")]
    InvalidShape { expected: String, got: String },

    #[error("token id is out of range: vocab size is {vocab_size}, got id {id}")]
    TokenIdOutOfRange { id: usize, vocab_size: usize },

    #[error("aliasing is not supported")]
    AliasingNotSupported,

    #[error("invalid config: {0}")]
    InvalidConfig(String),
}
