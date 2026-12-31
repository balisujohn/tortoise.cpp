//! CryptoAPI private keys.

use crate::bindings::CryptDestroyKey;

/// A handle to a key.
pub struct CryptKey(usize);

impl Drop for CryptKey {
    fn drop(&mut self) {
        unsafe {
            CryptDestroyKey(self.0);
        }
    }
}

inner!(CryptKey, usize);
