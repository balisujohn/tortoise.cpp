//! CNG private keys.

use crate::bindings::{NCryptFreeObject, NCRYPT_KEY_HANDLE};

/// A CNG handle to a key.
pub struct NcryptKey(NCRYPT_KEY_HANDLE);

impl Drop for NcryptKey {
    fn drop(&mut self) {
        unsafe {
            NCryptFreeObject(self.0);
        }
    }
}

inner!(NcryptKey, NCRYPT_KEY_HANDLE);
