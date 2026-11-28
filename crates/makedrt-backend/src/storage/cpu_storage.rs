use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

pub struct CpuStorage {
    buf: RwLock<Vec<u8>>,
}

impl CpuStorage {
    pub fn new(nbytes: usize) -> Self {
        Self {
            buf: RwLock::new(vec![0u8; nbytes]),
        }
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self {
            buf: RwLock::new(bytes),
        }
    }

    pub fn nbytes(&self) -> usize {
        self.buf.read().unwrap().len()
    }

    pub fn read(&self) -> RwLockReadGuard<'_, Vec<u8>> {
        self.buf.read().unwrap()
    }

    pub fn write(&self) -> RwLockWriteGuard<'_, Vec<u8>> {
        self.buf.write().unwrap()
    }
}
