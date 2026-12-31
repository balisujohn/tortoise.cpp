//! Schannel credentials.
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::{io, mem};

use crate::bindings::{
    AcquireCredentialsHandleA, FreeCredentialsHandle, GetModuleHandleW, GetProcAddress, SecHandle,
    ALG_CLASS_DATA_ENCRYPT, ALG_CLASS_HASH, ALG_CLASS_KEY_EXCHANGE, ALG_CLASS_SIGNATURE,
    ALG_SID_3DES, ALG_SID_3DES_112, ALG_SID_AES, ALG_SID_AES_128, ALG_SID_AES_192, ALG_SID_AES_256,
    ALG_SID_AGREED_KEY_ANY, ALG_SID_ANY, ALG_SID_CYLINK_MEK, ALG_SID_DES, ALG_SID_DESX,
    ALG_SID_DH_EPHEM, ALG_SID_DH_SANDF, ALG_SID_DSS_ANY, ALG_SID_ECDH, ALG_SID_ECDH_EPHEM,
    ALG_SID_ECDSA, ALG_SID_HASH_REPLACE_OWF, ALG_SID_HMAC, ALG_SID_MAC, ALG_SID_MD2, ALG_SID_MD4,
    ALG_SID_MD5, ALG_SID_RC2, ALG_SID_RC4, ALG_SID_RC5, ALG_SID_RSA_ANY, ALG_SID_SHA1,
    ALG_SID_SHA_256, ALG_SID_SHA_384, ALG_SID_SHA_512, ALG_TYPE_ANY, ALG_TYPE_BLOCK, ALG_TYPE_DH,
    ALG_TYPE_DSS, ALG_TYPE_ECDH, ALG_TYPE_RSA, ALG_TYPE_STREAM, CERT_CONTEXT, HCERTSTORE,
    OSVERSIONINFOW, SCHANNEL_CRED, SCHANNEL_CRED_VERSION, SCH_CREDENTIALS_VERSION,
    SCH_CRED_NO_DEFAULT_CREDS, SCH_USE_STRONG_CRYPTO, SECPKG_CRED_INBOUND, SECPKG_CRED_OUTBOUND,
    SEC_E_OK, SP_PROT_SSL3_CLIENT, SP_PROT_SSL3_SERVER, SP_PROT_TLS1_0_CLIENT,
    SP_PROT_TLS1_0_SERVER, SP_PROT_TLS1_1_CLIENT, SP_PROT_TLS1_1_SERVER, SP_PROT_TLS1_2_CLIENT,
    SP_PROT_TLS1_2_SERVER, SP_PROT_TLS1_3_CLIENT, SP_PROT_TLS1_3_SERVER, UNISP_NAME_A,
};

use crate::cert_context::CertContext;
use crate::Inner;

/// The communication direction that an `SchannelCred` will support.
#[derive(Copy, Debug, Clone, PartialEq, Eq)]
pub enum Direction {
    /// Server-side, inbound connections.
    Inbound,
    /// Client-side, outbound connections.
    Outbound,
}

/// Algorithms supported by Schannel.
// https://msdn.microsoft.com/en-us/library/windows/desktop/aa375549(v=vs.85).aspx
#[derive(Debug, Copy, Clone)]
#[repr(u32)]
#[non_exhaustive]
pub enum Algorithm {
    /// Advanced Encryption Standard (AES).
    Aes = (ALG_CLASS_DATA_ENCRYPT | ALG_TYPE_BLOCK | ALG_SID_AES) as u32,
    /// 128 bit AES.
    Aes128 = (ALG_CLASS_DATA_ENCRYPT | ALG_TYPE_BLOCK | ALG_SID_AES_128) as u32,
    /// 192 bit AES.
    Aes192 = (ALG_CLASS_DATA_ENCRYPT | ALG_TYPE_BLOCK | ALG_SID_AES_192) as u32,
    /// 256 bit AES.
    Aes256 = (ALG_CLASS_DATA_ENCRYPT | ALG_TYPE_BLOCK | ALG_SID_AES_256) as u32,
    /// Temporary algorithm identifier for handles of Diffie-Hellman–agreed keys.
    AgreedkeyAny = (ALG_CLASS_KEY_EXCHANGE | ALG_TYPE_DH | ALG_SID_AGREED_KEY_ANY) as u32,
    /// An algorithm to create a 40-bit DES key that has parity bits and zeroed key bits to make
    /// its key length 64 bits.
    CylinkMek = (ALG_CLASS_DATA_ENCRYPT | ALG_TYPE_BLOCK | ALG_SID_CYLINK_MEK) as u32,
    /// DES encryption algorithm.
    Des = (ALG_CLASS_DATA_ENCRYPT | ALG_TYPE_BLOCK | ALG_SID_DES) as u32,
    /// DESX encryption algorithm.
    Desx = (ALG_CLASS_DATA_ENCRYPT | ALG_TYPE_BLOCK | ALG_SID_DESX) as u32,
    /// Diffie-Hellman ephemeral key exchange algorithm.
    DhEphem = (ALG_CLASS_KEY_EXCHANGE | ALG_TYPE_DH | ALG_SID_DH_EPHEM) as u32,
    /// Diffie-Hellman store and forward key exchange algorithm.
    DhSf = (ALG_CLASS_KEY_EXCHANGE | ALG_TYPE_DH | ALG_SID_DH_SANDF) as u32,
    /// DSA public key signature algorithm.
    DssSign = (ALG_CLASS_SIGNATURE | ALG_TYPE_DSS | ALG_SID_DSS_ANY) as u32,
    /// Elliptic curve Diffie-Hellman key exchange algorithm.
    Ecdh = (ALG_CLASS_KEY_EXCHANGE | ALG_TYPE_DH | ALG_SID_ECDH) as u32,
    /// Ephemeral elliptic curve Diffie-Hellman key exchange algorithm.
    EcdhEphem = (ALG_CLASS_KEY_EXCHANGE | ALG_TYPE_ECDH | ALG_SID_ECDH_EPHEM) as u32,
    /// Elliptic curve digital signature algorithm.
    Ecdsa = (ALG_CLASS_SIGNATURE | ALG_TYPE_DSS | ALG_SID_ECDSA) as u32,
    /// One way function hashing algorithm.
    HashReplaceOwf = (ALG_CLASS_HASH | ALG_TYPE_ANY | ALG_SID_HASH_REPLACE_OWF) as u32,
    /// Hughes MD5 hashing algorithm.
    HughesMd5 = (ALG_CLASS_KEY_EXCHANGE | ALG_TYPE_ANY | ALG_SID_MD5) as u32,
    /// HMAC keyed hash algorithm.
    Hmac = (ALG_CLASS_HASH | ALG_TYPE_ANY | ALG_SID_HMAC) as u32,
    /// MAC keyed hash algorithm.
    Mac = (ALG_CLASS_HASH | ALG_TYPE_ANY | ALG_SID_MAC) as u32,
    /// MD2 hashing algorithm.
    Md2 = (ALG_CLASS_HASH | ALG_TYPE_ANY | ALG_SID_MD2) as u32,
    /// MD4 hashing algorithm.
    Md4 = (ALG_CLASS_HASH | ALG_TYPE_ANY | ALG_SID_MD4) as u32,
    /// MD5 hashing algorithm.
    Md5 = (ALG_CLASS_HASH | ALG_TYPE_ANY | ALG_SID_MD5) as u32,
    /// No signature algorithm..
    NoSign = (ALG_CLASS_SIGNATURE | ALG_TYPE_ANY | ALG_SID_ANY) as u32,
    /// RC2 block encryption algorithm.
    Rc2 = (ALG_CLASS_DATA_ENCRYPT | ALG_TYPE_BLOCK | ALG_SID_RC2) as u32,
    /// RC4 stream encryption algorithm.
    Rc4 = (ALG_CLASS_DATA_ENCRYPT | ALG_TYPE_STREAM | ALG_SID_RC4) as u32,
    /// RC5 block encryption algorithm.
    Rc5 = (ALG_CLASS_DATA_ENCRYPT | ALG_TYPE_BLOCK | ALG_SID_RC5) as u32,
    /// RSA public key exchange algorithm.
    RsaKeyx = (ALG_CLASS_KEY_EXCHANGE | ALG_TYPE_RSA | ALG_SID_RSA_ANY) as u32,
    /// RSA public key signature algorithm.
    RsaSign = (ALG_CLASS_SIGNATURE | ALG_TYPE_RSA | ALG_SID_RSA_ANY) as u32,
    /// SHA hashing algorithm.
    Sha1 = (ALG_CLASS_HASH | ALG_TYPE_ANY | ALG_SID_SHA1) as u32,
    /// 256 bit SHA hashing algorithm.
    Sha256 = (ALG_CLASS_HASH | ALG_TYPE_ANY | ALG_SID_SHA_256) as u32,
    /// 384 bit SHA hashing algorithm.
    Sha384 = (ALG_CLASS_HASH | ALG_TYPE_ANY | ALG_SID_SHA_384) as u32,
    /// 512 bit SHA hashing algorithm.
    Sha512 = (ALG_CLASS_HASH | ALG_TYPE_ANY | ALG_SID_SHA_512) as u32,
    /// Triple DES encryption algorithm.
    TripleDes = (ALG_CLASS_DATA_ENCRYPT | ALG_TYPE_BLOCK | ALG_SID_3DES) as u32,
    /// Two-key triple DES encryption with effective key length equal to 112 bits.
    TripleDes112 = (ALG_CLASS_DATA_ENCRYPT | ALG_TYPE_BLOCK | ALG_SID_3DES_112) as u32,
}

/// Protocols supported by Schannel.
#[derive(Debug, Copy, Clone)]
#[non_exhaustive]
pub enum Protocol {
    /// Secure Sockets Layer 3.0
    Ssl3,
    /// Transport Layer Security 1.0
    Tls10,
    /// Transport Layer Security 1.1
    Tls11,
    /// Transport Layer Security 1.2
    Tls12,
    /// Transport Layer Security 1.3
    Tls13,
}

impl Protocol {
    fn dword(self, direction: Direction) -> u32 {
        let flags = match (self, direction) {
            (Protocol::Ssl3, Direction::Inbound) => SP_PROT_SSL3_SERVER,
            (Protocol::Tls10, Direction::Inbound) => SP_PROT_TLS1_0_SERVER,
            (Protocol::Tls11, Direction::Inbound) => SP_PROT_TLS1_1_SERVER,
            (Protocol::Tls12, Direction::Inbound) => SP_PROT_TLS1_2_SERVER,
            (Protocol::Tls13, Direction::Inbound) => SP_PROT_TLS1_3_SERVER,
            (Protocol::Ssl3, Direction::Outbound) => SP_PROT_SSL3_CLIENT,
            (Protocol::Tls10, Direction::Outbound) => SP_PROT_TLS1_0_CLIENT,
            (Protocol::Tls11, Direction::Outbound) => SP_PROT_TLS1_1_CLIENT,
            (Protocol::Tls12, Direction::Outbound) => SP_PROT_TLS1_2_CLIENT,
            (Protocol::Tls13, Direction::Outbound) => SP_PROT_TLS1_3_CLIENT,
        };
        flags as u32
    }
}

fn verify_min_os_build(major: u32, build: u32) -> Option<()> {
    let ntdll = "ntdll.dll\0".encode_utf16().collect::<Vec<u16>>();
    let handle = std::ptr::NonNull::new(unsafe { GetModuleHandleW(ntdll.as_ptr()) })?;
    let rtl_get_ver = unsafe { GetProcAddress(handle.as_ptr(), b"RtlGetVersion\0".as_ptr()) }?;

    type RtlGetVersionFunc = unsafe extern "system" fn(*mut OSVERSIONINFOW) -> i32;
    let proc: RtlGetVersionFunc = unsafe { mem::transmute(rtl_get_ver) };

    let mut info: OSVERSIONINFOW = unsafe { mem::zeroed() };
    info.dwOSVersionInfoSize = mem::size_of::<OSVERSIONINFOW>() as u32;

    unsafe { proc(&mut info) };

    if info.dwMajorVersion > major || (info.dwMajorVersion == major && info.dwBuildNumber >= build)
    {
        Some(())
    } else {
        None
    }
}

/// A builder type for `SchannelCred`s.
#[derive(Default, Debug)]
pub struct Builder {
    supported_algorithms: Option<Vec<Algorithm>>,
    enabled_protocols: Option<Vec<Protocol>>,
    certs: Vec<CertContext>,
}

impl Builder {
    /// Returns a new `Builder`.
    pub fn new() -> Builder {
        Builder::default()
    }

    /// Sets the algorithms supported for credentials created from this builder.
    pub fn supported_algorithms(&mut self, supported_algorithms: &[Algorithm]) -> &mut Builder {
        self.supported_algorithms = Some(supported_algorithms.to_owned());
        self
    }

    /// Sets the protocols enabled for credentials created from this builder.
    pub fn enabled_protocols(&mut self, enabled_protocols: &[Protocol]) -> &mut Builder {
        self.enabled_protocols = Some(enabled_protocols.to_owned());
        self
    }

    /// Add a certificate to get passed down when the credentials are acquired.
    ///
    /// Certificates passed here may specify a certificate that contains a
    /// private key to be used in authenticating the application. Typically,
    /// this is called once for each key exchange method supported by
    /// servers.
    ///
    /// Clients often do not call this function and either depend on Schannel to
    /// find an appropriate certificate or create a certificate later if needed.
    pub fn cert(&mut self, cx: CertContext) -> &mut Builder {
        self.certs.push(cx);
        self
    }

    /// Creates a new `SchannelCred`.
    pub fn acquire(&self, direction: Direction) -> io::Result<SchannelCred> {
        let mut enabled_protocols: u32 = 0;
        if let Some(ref enable_list) = self.enabled_protocols {
            enabled_protocols = enable_list
                .iter()
                .map(|p| p.dword(direction))
                .fold(0, |acc, p| acc | p);
        }

        unsafe {
            let mut cred_data: SCHANNEL_CRED = mem::zeroed();
            cred_data.dwVersion = SCHANNEL_CRED_VERSION as u32;
            cred_data.dwFlags = (SCH_USE_STRONG_CRYPTO | SCH_CRED_NO_DEFAULT_CREDS) as u32;
            cred_data.grbitEnabledProtocols = enabled_protocols;
            let mut certs = self.certs.iter().map(|c| c.as_inner()).collect::<Vec<_>>();
            cred_data.cCreds = certs.len() as u32;
            cred_data.paCred = certs.as_mut_ptr() as _;

            let mut tls_param: TLS_PARAMETERS = mem::zeroed();
            let mut cred_data2: SCH_CREDENTIALS = mem::zeroed();

            let mut pauthdata: *const core::ffi::c_void = ptr::null();
            if let Some(ref supported_algorithms) = self.supported_algorithms {
                cred_data.cSupportedAlgs = supported_algorithms.len() as u32;
                cred_data.palgSupportedAlgs = supported_algorithms.as_ptr() as *mut _;
            } else if verify_min_os_build(10, 17763).is_some() {
                // If no algorithms specified and should be supported, use new SCH_CREDENTIALS interface which supports TLS1.3.
                // Although we check for win10 build 17763 above, I have only seen this work on win 11.
                if enabled_protocols != 0 {
                    tls_param.grbitDisabledProtocols = !enabled_protocols;
                }
                // TODO: support something to select tls13-ciphers
                cred_data2.dwVersion = SCH_CREDENTIALS_VERSION as u32;
                cred_data2.dwFlags = (SCH_USE_STRONG_CRYPTO | SCH_CRED_NO_DEFAULT_CREDS) as u32;
                cred_data2.cCreds = certs.len() as u32;
                cred_data2.paCred = certs.as_mut_ptr() as _;
                cred_data2.cTlsParameters = 1;
                cred_data2.pTlsParameters = &mut tls_param;
                pauthdata = &mut cred_data2 as *const _ as *const _;
            }

            if pauthdata.is_null() {
                pauthdata = &mut cred_data as *const _ as *const _;
            }
            let direction = match direction {
                Direction::Inbound => SECPKG_CRED_INBOUND,
                Direction::Outbound => SECPKG_CRED_OUTBOUND,
            };
            let mut handle: SecHandle = mem::zeroed();

            match AcquireCredentialsHandleA(
                ptr::null(),
                UNISP_NAME_A,
                direction as u32,
                ptr::null_mut(),
                pauthdata,
                None,
                ptr::null_mut(),
                &mut handle,
                ptr::null_mut(),
            ) {
                SEC_E_OK => Ok(SchannelCred::from_inner(handle)),
                err => Err(io::Error::from_raw_os_error(err)),
            }
        }
    }
}

/// An SChannel credential.
#[derive(Clone)]
pub struct SchannelCred(Arc<RawCredHandle>);

struct RawCredHandle(SecHandle);

impl Drop for RawCredHandle {
    fn drop(&mut self) {
        unsafe {
            FreeCredentialsHandle(&mut self.0);
        }
    }
}

impl SchannelCred {
    /// Returns a builder.
    pub fn builder() -> Builder {
        Builder::new()
    }

    unsafe fn from_inner(inner: SecHandle) -> SchannelCred {
        SchannelCred(Arc::new(RawCredHandle(inner)))
    }

    pub(crate) fn as_inner(&self) -> SecHandle {
        self.0.as_ref().0
    }
}

// `SCH_CREDENTIALS` and `TLS_PARAMETERS` are missing from the metadata used by windows-bindgen.
#[allow(non_snake_case)]
#[repr(C)]
struct SCH_CREDENTIALS {
    dwVersion: u32,
    dwCredFormat: u32,
    cCreds: u32,
    paCred: *mut *mut CERT_CONTEXT,
    hRootStore: HCERTSTORE,
    cMappers: u32,
    aphMappers: *mut *mut c_void,
    dwSessionLifespan: u32,
    dwFlags: u32,
    cTlsParameters: u32,
    pTlsParameters: *mut TLS_PARAMETERS,
}

#[allow(non_snake_case)]
#[repr(C)]
struct TLS_PARAMETERS {
    cAlpnIds: u32,
    rgstrAlpnIds: *mut c_void,
    grbitDisabledProtocols: u32,
    cDisabledCrypto: u32,
    pDisabledCrypto: *mut c_void,
    dwFlags: u32,
}
