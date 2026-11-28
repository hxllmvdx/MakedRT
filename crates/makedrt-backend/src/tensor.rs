use crate::errors::BackendError;
use crate::storage::Storage;
use smallvec::SmallVec;
use std::sync::Arc;
use strum_macros::Display;

type Dims = SmallVec<[usize; 4]>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum DType {
    F32,
    F16,
    BF16,
}

impl DType {
    pub fn size(&self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
        }
    }
}

pub struct Tensor {
    storage: Arc<Storage>,
    dtype: DType,
    shape: Dims,
    strides: Dims,
    offset: usize,
}

impl Tensor {
    pub fn from_storage(
        storage: Storage,
        shape: &[usize],
        dtype: DType,
    ) -> Result<Tensor, BackendError> {
        let numel: usize = shape.iter().product();

        if numel * dtype.size() != storage.nbytes() {
            return Err(BackendError::ShapeStorageMismatch {
                storage: storage.to_string(),
                dtype: dtype.to_string(),
                shape: shape.to_vec(),
            });
        }

        Ok(Tensor {
            storage: Arc::new(storage),
            dtype,
            shape: SmallVec::from_slice(shape),
            strides: contiguous_strides(shape),
            offset: 0,
        })
    }

    pub fn storage(&self) -> &Storage {
        &self.storage
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn nbytes(&self) -> usize {
        self.numel() * self.dtype.size()
    }

    pub fn is_contiguous(&self) -> bool {
        self.strides == contiguous_strides(self.shape.as_slice())
    }

    pub fn view(&self, new_shape: &[usize]) -> Result<Tensor, BackendError> {
        if !self.is_contiguous() {
            return Err(BackendError::NonContiguous);
        }

        let new_numel: usize = new_shape.iter().product();
        if new_numel != self.numel() {
            return Err(BackendError::NumelMismatch {
                expected: self.numel(),
                got: new_numel,
            });
        }

        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            dtype: self.dtype,
            shape: SmallVec::from_slice(new_shape),
            strides: contiguous_strides(new_shape),
            offset: self.offset,
        })
    }

    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Tensor, BackendError> {
        if dim >= self.ndim() {
            return Err(BackendError::DimOutOfRange {
                max_possible: self.ndim().saturating_sub(1),
                got: dim,
            });
        }
        if start + len > self.shape[dim] {
            return Err(BackendError::InvalidSlice {
                len_a: self.shape[dim],
                start,
                len_b: len,
            });
        }

        let mut shape = self.shape.clone();
        shape[dim] = len;

        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            dtype: self.dtype,
            shape,
            strides: self.strides.clone(),
            offset: self.offset + start * self.strides[dim],
        })
    }
}

fn contiguous_strides(shape: &[usize]) -> Dims {
    let mut strides = SmallVec::from_elem(1, shape.len());
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{Storage, cpu_storage::CpuStorage};

    fn storage_of(data: &[f32]) -> Storage {
        Storage::Cpu(CpuStorage::from_bytes(bytemuck::cast_slice(data).to_vec()))
    }

    #[test]
    fn narrow_second_row_of_2x3() {
        let t = Tensor::from_storage(storage_of(&[0., 1., 2., 3., 4., 5.]), &[2, 3], DType::F32)
            .unwrap();
        let row = t.narrow(0, 1, 1).unwrap();

        let Storage::Cpu(st) = row.storage() else {
            panic!()
        };

        let buf = st.read();
        let data: &[f32] = bytemuck::cast_slice(&buf[..]);

        let start = row.offset();
        assert_eq!(&data[start..start + row.numel()], &[3.0, 4.0, 5.0]);
    }

    #[test]
    fn narrow_inner_dim_is_not_contiguous() {
        let t = Tensor::from_storage(storage_of(&[0., 1., 2., 3., 4., 5.]), &[2, 3], DType::F32)
            .unwrap();
        let col = t.narrow(1, 1, 2).unwrap();

        assert!(!col.is_contiguous());
        assert!(col.view(&[2]).is_err());
    }

    #[test]
    fn view_numel_mismatch_errs() {
        let t = Tensor::from_storage(storage_of(&[0., 1., 2., 3., 4., 5.]), &[2, 3], DType::F32)
            .unwrap();
        assert!(t.view(&[2, 2]).is_err());
        assert!(t.view(&[3, 2]).is_ok());
    }
}
