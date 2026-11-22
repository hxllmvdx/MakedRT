use bytemuck::{cast_slice, cast_slice_mut, Pod};

pub struct CpuStorage {
    buf: Vec<u8>,
}

impl CpuStorage {
    pub fn new(nbytes: usize) -> Self {
        Self {
            buf: vec![0u8; nbytes],
        }
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self { buf: bytes }
    }

    pub fn nbytes(&self) -> usize {
        self.buf.len()
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.buf
    }

    pub fn as_slice<T: Pod>(&self) -> &[T] {
        cast_slice(&self.buf)
    }

    pub fn as_slice_mut<T: Pod>(&mut self) -> &mut [T] {
        cast_slice_mut(&mut self.buf)
    }
}
