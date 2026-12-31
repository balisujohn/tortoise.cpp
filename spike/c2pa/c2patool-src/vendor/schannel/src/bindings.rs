windows_link::link!("secur32.dll" "system" fn AcceptSecurityContext(phcredential : PCredHandle, phcontext : PCtxtHandle, pinput : PSecBufferDesc, fcontextreq : u32, targetdatarep : u32, phnewcontext : PCtxtHandle, poutput : PSecBufferDesc, pfcontextattr : *mut u32, ptsexpiry : PTimeStamp) -> SECURITY_STATUS);
windows_link::link!("secur32.dll" "system" fn AcquireCredentialsHandleA(pszprincipal : PCSTR, pszpackage : PCSTR, fcredentialuse : u32, pvlogonid : *const core::ffi::c_void, pauthdata : *const core::ffi::c_void, pgetkeyfn : SEC_GET_KEY_FN, pvgetkeyargument : *const core::ffi::c_void, phcredential : PCredHandle, ptsexpiry : PTimeStamp) -> SECURITY_STATUS);
windows_link::link!("secur32.dll" "system" fn ApplyControlToken(phcontext : PCtxtHandle, pinput : PSecBufferDesc) -> SECURITY_STATUS);
windows_link::link!("crypt32.dll" "system" fn CertAddCertificateContextToStore(hcertstore : HCERTSTORE, pcertcontext : PCCERT_CONTEXT, dwadddisposition : DWORD, ppstorecontext : *mut PCCERT_CONTEXT) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CertAddEncodedCTLToStore(hcertstore : HCERTSTORE, dwmsgandcertencodingtype : DWORD, pbctlencoded : *const BYTE, cbctlencoded : DWORD, dwadddisposition : DWORD, ppctlcontext : *mut PCCTL_CONTEXT) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CertAddEncodedCertificateToStore(hcertstore : HCERTSTORE, dwcertencodingtype : DWORD, pbcertencoded : *const BYTE, cbcertencoded : DWORD, dwadddisposition : DWORD, ppcertcontext : *mut PCCERT_CONTEXT) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CertCloseStore(hcertstore : HCERTSTORE, dwflags : DWORD) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CertCreateCTLEntryFromCertificateContextProperties(pcertcontext : PCCERT_CONTEXT, coptattr : DWORD, rgoptattr : PCRYPT_ATTRIBUTE, dwflags : DWORD, pvreserved : *mut core::ffi::c_void, pctlentry : PCTL_ENTRY, pcbctlentry : *mut DWORD) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CertCreateCertificateContext(dwcertencodingtype : DWORD, pbcertencoded : *const BYTE, cbcertencoded : DWORD) -> PCCERT_CONTEXT);
windows_link::link!("crypt32.dll" "system" fn CertCreateSelfSignCertificate(hcryptprovorncryptkey : HCRYPTPROV_OR_NCRYPT_KEY_HANDLE, psubjectissuerblob : PCERT_NAME_BLOB, dwflags : DWORD, pkeyprovinfo : PCRYPT_KEY_PROV_INFO, psignaturealgorithm : PCRYPT_ALGORITHM_IDENTIFIER, pstarttime : PSYSTEMTIME, pendtime : PSYSTEMTIME, pextensions : PCERT_EXTENSIONS) -> PCCERT_CONTEXT);
windows_link::link!("crypt32.dll" "system" fn CertDeleteCertificateFromStore(pcertcontext : PCCERT_CONTEXT) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CertDuplicateCertificateChain(pchaincontext : PCCERT_CHAIN_CONTEXT) -> PCCERT_CHAIN_CONTEXT);
windows_link::link!("crypt32.dll" "system" fn CertDuplicateCertificateContext(pcertcontext : PCCERT_CONTEXT) -> PCCERT_CONTEXT);
windows_link::link!("crypt32.dll" "system" fn CertDuplicateStore(hcertstore : HCERTSTORE) -> HCERTSTORE);
windows_link::link!("crypt32.dll" "system" fn CertEnumCertificatesInStore(hcertstore : HCERTSTORE, pprevcertcontext : PCCERT_CONTEXT) -> PCCERT_CONTEXT);
windows_link::link!("crypt32.dll" "system" fn CertFreeCTLContext(pctlcontext : PCCTL_CONTEXT) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CertFreeCertificateChain(pchaincontext : PCCERT_CHAIN_CONTEXT));
windows_link::link!("crypt32.dll" "system" fn CertFreeCertificateContext(pcertcontext : PCCERT_CONTEXT) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CertGetCertificateChain(hchainengine : HCERTCHAINENGINE, pcertcontext : PCCERT_CONTEXT, ptime : LPFILETIME, hadditionalstore : HCERTSTORE, pchainpara : PCERT_CHAIN_PARA, dwflags : DWORD, pvreserved : LPVOID, ppchaincontext : *mut PCCERT_CHAIN_CONTEXT) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CertGetCertificateContextProperty(pcertcontext : PCCERT_CONTEXT, dwpropid : DWORD, pvdata : *mut core::ffi::c_void, pcbdata : *mut DWORD) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CertGetEnhancedKeyUsage(pcertcontext : PCCERT_CONTEXT, dwflags : DWORD, pusage : PCERT_ENHKEY_USAGE, pcbusage : *mut DWORD) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CertOpenStore(lpszstoreprovider : PCSTR, dwencodingtype : DWORD, hcryptprov : HCRYPTPROV_LEGACY, dwflags : DWORD, pvpara : *const core::ffi::c_void) -> HCERTSTORE);
windows_link::link!("crypt32.dll" "system" fn CertSetCertificateContextProperty(pcertcontext : PCCERT_CONTEXT, dwpropid : DWORD, dwflags : DWORD, pvdata : *const core::ffi::c_void) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CertStrToNameW(dwcertencodingtype : DWORD, pszx500 : PCWSTR, dwstrtype : DWORD, pvreserved : *mut core::ffi::c_void, pbencoded : *mut BYTE, pcbencoded : *mut DWORD, ppszerror : *mut PCWSTR) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CertVerifyCertificateChainPolicy(pszpolicyoid : PCSTR, pchaincontext : PCCERT_CHAIN_CONTEXT, ppolicypara : PCERT_CHAIN_POLICY_PARA, ppolicystatus : PCERT_CHAIN_POLICY_STATUS) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CertVerifyTimeValidity(ptimetoverify : LPFILETIME, pcertinfo : PCERT_INFO) -> LONG);
windows_link::link!("crypt32.dll" "system" fn CryptAcquireCertificatePrivateKey(pcert : PCCERT_CONTEXT, dwflags : DWORD, pvparameters : *const core::ffi::c_void, phcryptprovorncryptkey : *mut HCRYPTPROV_OR_NCRYPT_KEY_HANDLE, pdwkeyspec : *mut DWORD, pfcallerfreeprovorncryptkey : *mut BOOL) -> BOOL);
windows_link::link!("advapi32.dll" "system" fn CryptAcquireContextW(phprov : *mut HCRYPTPROV, szcontainer : PCWSTR, szprovider : PCWSTR, dwprovtype : DWORD, dwflags : DWORD) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CryptBinaryToStringA(pbbinary : *const BYTE, cbbinary : DWORD, dwflags : DWORD, pszstring : PSTR, pcchstring : *mut DWORD) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CryptDecodeObjectEx(dwcertencodingtype : DWORD, lpszstructtype : PCSTR, pbencoded : *const BYTE, cbencoded : DWORD, dwflags : DWORD, pdecodepara : PCRYPT_DECODE_PARA, pvstructinfo : *mut core::ffi::c_void, pcbstructinfo : *mut DWORD) -> BOOL);
windows_link::link!("advapi32.dll" "system" fn CryptDestroyKey(hkey : HCRYPTKEY) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CryptEncodeObjectEx(dwcertencodingtype : DWORD, lpszstructtype : PCSTR, pvstructinfo : *const core::ffi::c_void, dwflags : DWORD, pencodepara : PCRYPT_ENCODE_PARA, pvencoded : *mut core::ffi::c_void, pcbencoded : *mut DWORD) -> BOOL);
windows_link::link!("advapi32.dll" "system" fn CryptGenKey(hprov : HCRYPTPROV, algid : ALG_ID, dwflags : DWORD, phkey : *mut HCRYPTKEY) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CryptHashCertificate(hcryptprov : HCRYPTPROV_LEGACY, algid : ALG_ID, dwflags : DWORD, pbencoded : *const BYTE, cbencoded : DWORD, pbcomputedhash : *mut BYTE, pcbcomputedhash : *mut DWORD) -> BOOL);
windows_link::link!("advapi32.dll" "system" fn CryptImportKey(hprov : HCRYPTPROV, pbdata : *const BYTE, dwdatalen : DWORD, hpubkey : HCRYPTKEY, dwflags : DWORD, phkey : *mut HCRYPTKEY) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CryptMsgEncodeAndSignCTL(dwmsgencodingtype : DWORD, pctlinfo : PCTL_INFO, psigninfo : PCMSG_SIGNED_ENCODE_INFO, dwflags : DWORD, pbencoded : *mut BYTE, pcbencoded : *mut DWORD) -> BOOL);
windows_link::link!("advapi32.dll" "system" fn CryptReleaseContext(hprov : HCRYPTPROV, dwflags : DWORD) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn CryptStringToBinaryA(pszstring : PCSTR, cchstring : DWORD, dwflags : DWORD, pbbinary : *mut BYTE, pcbbinary : *mut DWORD, pdwskip : *mut DWORD, pdwflags : *mut DWORD) -> BOOL);
windows_link::link!("secur32.dll" "system" fn DecryptMessage(phcontext : PCtxtHandle, pmessage : PSecBufferDesc, messageseqno : u32, pfqop : *mut u32) -> SECURITY_STATUS);
windows_link::link!("secur32.dll" "system" fn DeleteSecurityContext(phcontext : PCtxtHandle) -> SECURITY_STATUS);
windows_link::link!("secur32.dll" "system" fn EncryptMessage(phcontext : PCtxtHandle, fqop : u32, pmessage : PSecBufferDesc, messageseqno : u32) -> SECURITY_STATUS);
windows_link::link!("kernel32.dll" "system" fn FileTimeToSystemTime(lpfiletime : *const FILETIME, lpsystemtime : LPSYSTEMTIME) -> BOOL);
windows_link::link!("secur32.dll" "system" fn FreeContextBuffer(pvcontextbuffer : PVOID) -> SECURITY_STATUS);
windows_link::link!("secur32.dll" "system" fn FreeCredentialsHandle(phcredential : PCredHandle) -> SECURITY_STATUS);
windows_link::link!("kernel32.dll" "system" fn GetModuleHandleW(lpmodulename : PCWSTR) -> HMODULE);
windows_link::link!("kernel32.dll" "system" fn GetProcAddress(hmodule : HMODULE, lpprocname : PCSTR) -> FARPROC);
windows_link::link!("kernel32.dll" "system" fn GetSystemTime(lpsystemtime : LPSYSTEMTIME));
windows_link::link!("secur32.dll" "system" fn InitializeSecurityContextW(phcredential : PCredHandle, phcontext : PCtxtHandle, psztargetname : *const SEC_WCHAR, fcontextreq : u32, reserved1 : u32, targetdatarep : u32, pinput : PSecBufferDesc, reserved2 : u32, phnewcontext : PCtxtHandle, poutput : PSecBufferDesc, pfcontextattr : *mut u32, ptsexpiry : PTimeStamp) -> SECURITY_STATUS);
windows_link::link!("kernel32.dll" "system" fn LocalFree(hmem : HLOCAL) -> HLOCAL);
windows_link::link!("ncrypt.dll" "system" fn NCryptFreeObject(hobject : NCRYPT_HANDLE) -> SECURITY_STATUS);
windows_link::link!("crypt32.dll" "system" fn PFXExportCertStore(hstore : HCERTSTORE, ppfx : *mut CRYPT_DATA_BLOB, szpassword : PCWSTR, dwflags : DWORD) -> BOOL);
windows_link::link!("crypt32.dll" "system" fn PFXImportCertStore(ppfx : *const CRYPT_DATA_BLOB, szpassword : PCWSTR, dwflags : DWORD) -> HCERTSTORE);
windows_link::link!("secur32.dll" "system" fn QueryContextAttributesW(phcontext : PCtxtHandle, ulattribute : u32, pbuffer : *mut core::ffi::c_void) -> SECURITY_STATUS);
windows_link::link!("kernel32.dll" "system" fn SystemTimeToFileTime(lpsystemtime : *const SYSTEMTIME, lpfiletime : LPFILETIME) -> BOOL);
pub const ALG_CLASS_DATA_ENCRYPT: i32 = 24576;
pub const ALG_CLASS_HASH: i32 = 32768;
pub const ALG_CLASS_KEY_EXCHANGE: i32 = 40960;
pub const ALG_CLASS_SIGNATURE: i32 = 8192;
pub type ALG_ID = u32;
pub const ALG_SID_3DES: i32 = 3;
pub const ALG_SID_3DES_112: i32 = 9;
pub const ALG_SID_AES: i32 = 17;
pub const ALG_SID_AES_128: i32 = 14;
pub const ALG_SID_AES_192: i32 = 15;
pub const ALG_SID_AES_256: i32 = 16;
pub const ALG_SID_AGREED_KEY_ANY: i32 = 3;
pub const ALG_SID_ANY: i32 = 0;
pub const ALG_SID_CYLINK_MEK: i32 = 12;
pub const ALG_SID_DES: i32 = 1;
pub const ALG_SID_DESX: i32 = 4;
pub const ALG_SID_DH_EPHEM: i32 = 2;
pub const ALG_SID_DH_SANDF: i32 = 1;
pub const ALG_SID_DSS_ANY: i32 = 0;
pub const ALG_SID_ECDH: i32 = 5;
pub const ALG_SID_ECDH_EPHEM: i32 = 6;
pub const ALG_SID_ECDSA: i32 = 3;
pub const ALG_SID_HASH_REPLACE_OWF: i32 = 11;
pub const ALG_SID_HMAC: i32 = 9;
pub const ALG_SID_MAC: i32 = 5;
pub const ALG_SID_MD2: i32 = 1;
pub const ALG_SID_MD4: i32 = 2;
pub const ALG_SID_MD5: i32 = 3;
pub const ALG_SID_RC2: i32 = 2;
pub const ALG_SID_RC4: i32 = 1;
pub const ALG_SID_RC5: i32 = 13;
pub const ALG_SID_RSA_ANY: i32 = 0;
pub const ALG_SID_SHA1: i32 = 4;
pub const ALG_SID_SHA_256: i32 = 12;
pub const ALG_SID_SHA_384: i32 = 13;
pub const ALG_SID_SHA_512: i32 = 14;
pub const ALG_TYPE_ANY: i32 = 0;
pub const ALG_TYPE_BLOCK: i32 = 1536;
pub const ALG_TYPE_DH: i32 = 2560;
pub const ALG_TYPE_DSS: i32 = 512;
pub const ALG_TYPE_ECDH: i32 = 3584;
pub const ALG_TYPE_RSA: i32 = 1024;
pub const ALG_TYPE_STREAM: i32 = 2048;
pub const ASC_REQ_ALLOCATE_MEMORY: i32 = 256;
pub const ASC_REQ_CONFIDENTIALITY: i32 = 16;
pub const ASC_REQ_REPLAY_DETECT: i32 = 4;
pub const ASC_REQ_SEQUENCE_DETECT: i32 = 8;
pub const ASC_REQ_STREAM: i32 = 65536;
pub const AT_KEYEXCHANGE: i32 = 1;
pub const AT_SIGNATURE: i32 = 2;
pub const AUTHTYPE_SERVER: i32 = 2;
pub type BOOL = i32;
pub type BYTE = u8;
pub const CERT_CHAIN_CACHE_END_CERT: i32 = 1;
pub type CERT_CHAIN_CONTEXT = _CERT_CHAIN_CONTEXT;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CERT_CHAIN_ELEMENT {
    pub cbSize: DWORD,
    pub pCertContext: PCCERT_CONTEXT,
    pub TrustStatus: CERT_TRUST_STATUS,
    pub pRevocationInfo: PCERT_REVOCATION_INFO,
    pub pIssuanceUsage: PCERT_ENHKEY_USAGE,
    pub pApplicationUsage: PCERT_ENHKEY_USAGE,
    pub pwszExtendedErrorInfo: PCWSTR,
}
impl Default for CERT_CHAIN_ELEMENT {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CERT_CHAIN_PARA {
    pub cbSize: DWORD,
    pub RequestedUsage: CERT_USAGE_MATCH,
}
pub const CERT_CHAIN_POLICY_ALLOW_UNKNOWN_CA_FLAG: i32 = 16;
pub const CERT_CHAIN_POLICY_IGNORE_ALL_REV_UNKNOWN_FLAGS: i32 = 3840;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CERT_CHAIN_POLICY_PARA {
    pub cbSize: DWORD,
    pub dwFlags: DWORD,
    pub pvExtraPolicyPara: *mut core::ffi::c_void,
}
impl Default for CERT_CHAIN_POLICY_PARA {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub const CERT_CHAIN_POLICY_SSL: PCSTR = 4 as _;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CERT_CHAIN_POLICY_STATUS {
    pub cbSize: DWORD,
    pub dwError: DWORD,
    pub lChainIndex: LONG,
    pub lElementIndex: LONG,
    pub pvExtraPolicyStatus: *mut core::ffi::c_void,
}
impl Default for CERT_CHAIN_POLICY_STATUS {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub const CERT_CHAIN_REVOCATION_CHECK_CACHE_ONLY: u32 = 2147483648;
pub const CERT_CHAIN_REVOCATION_CHECK_CHAIN_EXCLUDE_ROOT: i32 = 1073741824;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CERT_CONTEXT {
    pub dwCertEncodingType: DWORD,
    pub pbCertEncoded: *mut BYTE,
    pub cbCertEncoded: DWORD,
    pub pCertInfo: PCERT_INFO,
    pub hCertStore: HCERTSTORE,
}
impl Default for CERT_CONTEXT {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub const CERT_DESCRIPTION_PROP_ID: i32 = 13;
pub type CERT_ENHKEY_USAGE = _CTL_USAGE;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CERT_EXTENSION {
    pub pszObjId: PSTR,
    pub fCritical: BOOL,
    pub Value: CRYPT_OBJID_BLOB,
}
impl Default for CERT_EXTENSION {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CERT_EXTENSIONS {
    pub cExtension: DWORD,
    pub rgExtension: PCERT_EXTENSION,
}
impl Default for CERT_EXTENSIONS {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub const CERT_E_CN_NO_MATCH: HRESULT = 0x800B010F_u32 as _;
pub const CERT_E_EXPIRED: HRESULT = 0x800B0101_u32 as _;
pub const CERT_E_UNTRUSTEDROOT: HRESULT = 0x800B0109_u32 as _;
pub const CERT_FRIENDLY_NAME_PROP_ID: i32 = 11;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CERT_INFO {
    pub dwVersion: DWORD,
    pub SerialNumber: CRYPT_INTEGER_BLOB,
    pub SignatureAlgorithm: CRYPT_ALGORITHM_IDENTIFIER,
    pub Issuer: CERT_NAME_BLOB,
    pub NotBefore: FILETIME,
    pub NotAfter: FILETIME,
    pub Subject: CERT_NAME_BLOB,
    pub SubjectPublicKeyInfo: CERT_PUBLIC_KEY_INFO,
    pub IssuerUniqueId: CRYPT_BIT_BLOB,
    pub SubjectUniqueId: CRYPT_BIT_BLOB,
    pub cExtension: DWORD,
    pub rgExtension: PCERT_EXTENSION,
}
impl Default for CERT_INFO {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub const CERT_INFO_SUBJECT_PUBLIC_KEY_INFO_FLAG: i32 = 8;
pub const CERT_KEY_PROV_INFO_PROP_ID: i32 = 2;
pub type CERT_NAME_BLOB = _CRYPTOAPI_BLOB;
pub const CERT_NCRYPT_KEY_SPEC: u32 = 4294967295;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CERT_PUBLIC_KEY_INFO {
    pub Algorithm: CRYPT_ALGORITHM_IDENTIFIER,
    pub PublicKey: CRYPT_BIT_BLOB,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CERT_REVOCATION_CRL_INFO {
    pub cbSize: DWORD,
    pub pBaseCrlContext: PCCRL_CONTEXT,
    pub pDeltaCrlContext: PCCRL_CONTEXT,
    pub pCrlEntry: PCRL_ENTRY,
    pub fDeltaCrlEntry: BOOL,
}
impl Default for CERT_REVOCATION_CRL_INFO {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CERT_REVOCATION_INFO {
    pub cbSize: DWORD,
    pub dwRevocationResult: DWORD,
    pub pszRevocationOid: PCSTR,
    pub pvOidSpecificInfo: LPVOID,
    pub fHasFreshnessTime: BOOL,
    pub dwFreshnessTime: DWORD,
    pub pCrlInfo: PCERT_REVOCATION_CRL_INFO,
}
impl Default for CERT_REVOCATION_INFO {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub const CERT_SET_KEY_PROV_HANDLE_PROP_ID: i32 = 1;
pub const CERT_SIGNATURE_HASH_PROP_ID: i32 = 15;
pub const CERT_SIGN_HASH_CNG_ALG_PROP_ID: i32 = 89;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CERT_SIMPLE_CHAIN {
    pub cbSize: DWORD,
    pub TrustStatus: CERT_TRUST_STATUS,
    pub cElement: DWORD,
    pub rgpElement: *mut PCERT_CHAIN_ELEMENT,
    pub pTrustListInfo: PCERT_TRUST_LIST_INFO,
    pub fHasRevocationFreshnessTime: BOOL,
    pub dwRevocationFreshnessTime: DWORD,
}
impl Default for CERT_SIMPLE_CHAIN {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub const CERT_STORE_ADD_ALWAYS: i32 = 4;
pub const CERT_STORE_ADD_NEW: i32 = 1;
pub const CERT_STORE_ADD_NEWER: i32 = 6;
pub const CERT_STORE_ADD_NEWER_INHERIT_PROPERTIES: i32 = 7;
pub const CERT_STORE_ADD_REPLACE_EXISTING: i32 = 3;
pub const CERT_STORE_ADD_REPLACE_EXISTING_INHERIT_PROPERTIES: i32 = 5;
pub const CERT_STORE_ADD_USE_EXISTING: i32 = 2;
pub const CERT_STORE_PROV_MEMORY: PCSTR = 2 as _;
pub const CERT_STORE_PROV_SYSTEM_W: PCSTR = 10 as _;
pub const CERT_STORE_READONLY_FLAG: i32 = 32768;
pub const CERT_SYSTEM_STORE_CURRENT_USER_ID: i32 = 1;
pub const CERT_SYSTEM_STORE_LOCAL_MACHINE_ID: i32 = 2;
pub const CERT_SYSTEM_STORE_LOCATION_SHIFT: i32 = 16;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CERT_TRUST_LIST_INFO {
    pub cbSize: DWORD,
    pub pCtlEntry: PCTL_ENTRY,
    pub pCtlContext: PCCTL_CONTEXT,
}
impl Default for CERT_TRUST_LIST_INFO {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CERT_TRUST_STATUS {
    pub dwErrorStatus: DWORD,
    pub dwInfoStatus: DWORD,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CERT_USAGE_MATCH {
    pub dwType: DWORD,
    pub Usage: CERT_ENHKEY_USAGE,
}
pub const CERT_X500_NAME_STR: i32 = 3;
pub const CMSG_ENCODE_HASHED_SUBJECT_IDENTIFIER_FLAG: i32 = 2;
pub const CMSG_ENCODE_SORTED_CTL_FLAG: i32 = 1;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMSG_SIGNED_ENCODE_INFO {
    pub cbSize: DWORD,
    pub cSigners: DWORD,
    pub rgSigners: PCMSG_SIGNER_ENCODE_INFO,
    pub cCertEncoded: DWORD,
    pub rgCertEncoded: PCERT_BLOB,
    pub cCrlEncoded: DWORD,
    pub rgCrlEncoded: PCRL_BLOB,
}
impl Default for CMSG_SIGNED_ENCODE_INFO {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMSG_SIGNER_ENCODE_INFO {
    pub cbSize: DWORD,
    pub pCertInfo: PCERT_INFO,
    pub Anonymous: CMSG_SIGNER_ENCODE_INFO_0,
    pub dwKeySpec: DWORD,
    pub HashAlgorithm: CRYPT_ALGORITHM_IDENTIFIER,
    pub pvHashAuxInfo: *mut core::ffi::c_void,
    pub cAuthAttr: DWORD,
    pub rgAuthAttr: PCRYPT_ATTRIBUTE,
    pub cUnauthAttr: DWORD,
    pub rgUnauthAttr: PCRYPT_ATTRIBUTE,
}
impl Default for CMSG_SIGNER_ENCODE_INFO {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub union CMSG_SIGNER_ENCODE_INFO_0 {
    pub hCryptProv: HCRYPTPROV,
    pub hNCryptKey: NCRYPT_KEY_HANDLE,
}
impl Default for CMSG_SIGNER_ENCODE_INFO_0 {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRL_CONTEXT {
    pub dwCertEncodingType: DWORD,
    pub pbCrlEncoded: *mut BYTE,
    pub cbCrlEncoded: DWORD,
    pub pCrlInfo: PCRL_INFO,
    pub hCertStore: HCERTSTORE,
}
impl Default for CRL_CONTEXT {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRL_ENTRY {
    pub SerialNumber: CRYPT_INTEGER_BLOB,
    pub RevocationDate: FILETIME,
    pub cExtension: DWORD,
    pub rgExtension: PCERT_EXTENSION,
}
impl Default for CRL_ENTRY {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRL_INFO {
    pub dwVersion: DWORD,
    pub SignatureAlgorithm: CRYPT_ALGORITHM_IDENTIFIER,
    pub Issuer: CERT_NAME_BLOB,
    pub ThisUpdate: FILETIME,
    pub NextUpdate: FILETIME,
    pub cCRLEntry: DWORD,
    pub rgCRLEntry: PCRL_ENTRY,
    pub cExtension: DWORD,
    pub rgExtension: PCERT_EXTENSION,
}
impl Default for CRL_INFO {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub const CRYPT_ACQUIRE_ALLOW_NCRYPT_KEY_FLAG: i32 = 65536;
pub const CRYPT_ACQUIRE_COMPARE_KEY_FLAG: i32 = 4;
pub const CRYPT_ACQUIRE_SILENT_FLAG: i32 = 64;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRYPT_ALGORITHM_IDENTIFIER {
    pub pszObjId: PSTR,
    pub Parameters: CRYPT_OBJID_BLOB,
}
impl Default for CRYPT_ALGORITHM_IDENTIFIER {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRYPT_ATTRIBUTE {
    pub pszObjId: PSTR,
    pub cValue: DWORD,
    pub rgValue: PCRYPT_ATTR_BLOB,
}
impl Default for CRYPT_ATTRIBUTE {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRYPT_ATTRIBUTES {
    pub cAttr: DWORD,
    pub rgAttr: PCRYPT_ATTRIBUTE,
}
impl Default for CRYPT_ATTRIBUTES {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRYPT_BIT_BLOB {
    pub cbData: DWORD,
    pub pbData: *mut BYTE,
    pub cUnusedBits: DWORD,
}
impl Default for CRYPT_BIT_BLOB {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub type CRYPT_DATA_BLOB = _CRYPTOAPI_BLOB;
pub const CRYPT_DECODE_ALLOC_FLAG: i32 = 32768;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CRYPT_DECODE_PARA {
    pub cbSize: DWORD,
    pub pfnAlloc: PFN_CRYPT_ALLOC,
    pub pfnFree: PFN_CRYPT_FREE,
}
pub const CRYPT_DELETEKEYSET: i32 = 16;
pub type CRYPT_DER_BLOB = _CRYPTOAPI_BLOB;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CRYPT_ENCODE_PARA {
    pub cbSize: DWORD,
    pub pfnAlloc: PFN_CRYPT_ALLOC,
    pub pfnFree: PFN_CRYPT_FREE,
}
pub const CRYPT_EXPORTABLE: i32 = 1;
pub const CRYPT_E_NOT_FOUND: HRESULT = 0x80092004_u32 as _;
pub type CRYPT_INTEGER_BLOB = _CRYPTOAPI_BLOB;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRYPT_KEY_PROV_INFO {
    pub pwszContainerName: PWSTR,
    pub pwszProvName: PWSTR,
    pub dwProvType: DWORD,
    pub dwFlags: DWORD,
    pub cProvParam: DWORD,
    pub rgProvParam: PCRYPT_KEY_PROV_PARAM,
    pub dwKeySpec: DWORD,
}
impl Default for CRYPT_KEY_PROV_INFO {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRYPT_KEY_PROV_PARAM {
    pub dwParam: DWORD,
    pub pbData: *mut BYTE,
    pub cbData: DWORD,
    pub dwFlags: DWORD,
}
impl Default for CRYPT_KEY_PROV_PARAM {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub const CRYPT_MACHINE_KEYSET: i32 = 32;
pub const CRYPT_NEWKEYSET: i32 = 8;
pub type CRYPT_OBJID_BLOB = _CRYPTOAPI_BLOB;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRYPT_PRIVATE_KEY_INFO {
    pub Version: DWORD,
    pub Algorithm: CRYPT_ALGORITHM_IDENTIFIER,
    pub PrivateKey: CRYPT_DER_BLOB,
    pub pAttributes: PCRYPT_ATTRIBUTES,
}
impl Default for CRYPT_PRIVATE_KEY_INFO {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub const CRYPT_SILENT: i32 = 64;
pub const CRYPT_STRING_BASE64HEADER: i32 = 0;
pub const CRYPT_STRING_BASE64_ANY: i32 = 6;
pub const CRYPT_VERIFYCONTEXT: u32 = 4026531840;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CTL_CONTEXT {
    pub dwMsgAndCertEncodingType: DWORD,
    pub pbCtlEncoded: *mut BYTE,
    pub cbCtlEncoded: DWORD,
    pub pCtlInfo: PCTL_INFO,
    pub hCertStore: HCERTSTORE,
    pub hCryptMsg: HCRYPTMSG,
    pub pbCtlContent: *mut BYTE,
    pub cbCtlContent: DWORD,
}
impl Default for CTL_CONTEXT {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CTL_ENTRY {
    pub SubjectIdentifier: CRYPT_DATA_BLOB,
    pub cAttribute: DWORD,
    pub rgAttribute: PCRYPT_ATTRIBUTE,
}
impl Default for CTL_ENTRY {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub const CTL_ENTRY_FROM_PROP_CHAIN_FLAG: i32 = 1;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CTL_INFO {
    pub dwVersion: DWORD,
    pub SubjectUsage: CTL_USAGE,
    pub ListIdentifier: CRYPT_DATA_BLOB,
    pub SequenceNumber: CRYPT_INTEGER_BLOB,
    pub ThisUpdate: FILETIME,
    pub NextUpdate: FILETIME,
    pub SubjectAlgorithm: CRYPT_ALGORITHM_IDENTIFIER,
    pub cCTLEntry: DWORD,
    pub rgCTLEntry: PCTL_ENTRY,
    pub cExtension: DWORD,
    pub rgExtension: PCERT_EXTENSION,
}
impl Default for CTL_INFO {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub type CTL_USAGE = _CTL_USAGE;
pub const CTL_V1: i32 = 0;
pub type DWORD = u32;
pub const ERROR_ACCESS_DENIED: i32 = 5;
pub const ERROR_SUCCESS: i32 = 0;
pub const EXPORT_PRIVATE_KEYS: i32 = 4;
#[cfg(target_arch = "x86")]
pub type FARPROC = Option<unsafe extern "system" fn() -> i32>;
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "arm64ec",
    target_arch = "x86_64"
))]
pub type FARPROC = Option<unsafe extern "system" fn() -> INT_PTR>;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FILETIME {
    pub dwLowDateTime: DWORD,
    pub dwHighDateTime: DWORD,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GUID {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}
pub type HCERTCHAINENGINE = *mut core::ffi::c_void;
pub type HCERTSTORE = *mut core::ffi::c_void;
pub type HCRYPTKEY = usize;
pub type HCRYPTMSG = *mut core::ffi::c_void;
pub type HCRYPTPROV = usize;
pub type HCRYPTPROV_LEGACY = usize;
pub type HCRYPTPROV_OR_NCRYPT_KEY_HANDLE = usize;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct HINSTANCE__ {
    pub unused: i32,
}
pub type HLOCAL = *mut core::ffi::c_void;
pub type HMODULE = *mut HINSTANCE__;
pub type HRESULT = i32;
pub type HTTPSPolicyCallbackData = _HTTPSPolicyCallbackData;
#[cfg_attr(target_arch = "x86", allow(dead_code))]
pub type INT_PTR = isize;
pub const ISC_REQ_ALLOCATE_MEMORY: i32 = 256;
pub const ISC_REQ_CONFIDENTIALITY: i32 = 16;
pub const ISC_REQ_INTEGRITY: i32 = 65536;
pub const ISC_REQ_MANUAL_CRED_VALIDATION: i32 = 524288;
pub const ISC_REQ_REPLAY_DETECT: i32 = 4;
pub const ISC_REQ_SEQUENCE_DETECT: i32 = 8;
pub const ISC_REQ_STREAM: i32 = 32768;
pub const ISC_REQ_USE_SUPPLIED_CREDS: i32 = 128;
#[repr(C)]
#[derive(Clone, Copy)]
pub union LARGE_INTEGER {
    pub Anonymous: LARGE_INTEGER_0,
    pub u: LARGE_INTEGER_1,
    pub QuadPart: LONGLONG,
}
impl Default for LARGE_INTEGER {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct LARGE_INTEGER_0 {
    pub LowPart: DWORD,
    pub HighPart: LONG,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct LARGE_INTEGER_1 {
    pub LowPart: DWORD,
    pub HighPart: LONG,
}
pub type LONG = i32;
pub type LONGLONG = i64;
pub type LPFILETIME = *mut FILETIME;
pub type LPSYSTEMTIME = *mut SYSTEMTIME;
pub type LPVOID = *mut core::ffi::c_void;
pub type NCRYPT_HANDLE = usize;
pub type NCRYPT_KEY_HANDLE = usize;
pub type OSVERSIONINFOW = _OSVERSIONINFOW;
pub type PCCERT_CHAIN_CONTEXT = *const _CERT_CHAIN_CONTEXT;
pub type PCCERT_CONTEXT = *const CERT_CONTEXT;
pub type PCCRL_CONTEXT = *const CRL_CONTEXT;
pub type PCCTL_CONTEXT = *const CTL_CONTEXT;
pub type PCERT_BLOB = *mut _CRYPTOAPI_BLOB;
pub type PCERT_CHAIN_ELEMENT = *mut CERT_CHAIN_ELEMENT;
pub type PCERT_CHAIN_PARA = *mut CERT_CHAIN_PARA;
pub type PCERT_CHAIN_POLICY_PARA = *mut CERT_CHAIN_POLICY_PARA;
pub type PCERT_CHAIN_POLICY_STATUS = *mut CERT_CHAIN_POLICY_STATUS;
pub type PCERT_ENHKEY_USAGE = *mut _CTL_USAGE;
pub type PCERT_EXTENSION = *mut CERT_EXTENSION;
pub type PCERT_EXTENSIONS = *mut CERT_EXTENSIONS;
pub type PCERT_INFO = *mut CERT_INFO;
pub type PCERT_NAME_BLOB = *mut _CRYPTOAPI_BLOB;
pub type PCERT_REVOCATION_CRL_INFO = *mut CERT_REVOCATION_CRL_INFO;
pub type PCERT_REVOCATION_INFO = *mut CERT_REVOCATION_INFO;
pub type PCERT_SIMPLE_CHAIN = *mut CERT_SIMPLE_CHAIN;
pub type PCERT_TRUST_LIST_INFO = *mut CERT_TRUST_LIST_INFO;
pub type PCMSG_SIGNED_ENCODE_INFO = *mut CMSG_SIGNED_ENCODE_INFO;
pub type PCMSG_SIGNER_ENCODE_INFO = *mut CMSG_SIGNER_ENCODE_INFO;
pub type PCRL_BLOB = *mut _CRYPTOAPI_BLOB;
pub type PCRL_ENTRY = *mut CRL_ENTRY;
pub type PCRL_INFO = *mut CRL_INFO;
pub type PCRYPT_ALGORITHM_IDENTIFIER = *mut CRYPT_ALGORITHM_IDENTIFIER;
pub type PCRYPT_ATTRIBUTE = *mut CRYPT_ATTRIBUTE;
pub type PCRYPT_ATTRIBUTES = *mut CRYPT_ATTRIBUTES;
pub type PCRYPT_ATTR_BLOB = *mut _CRYPTOAPI_BLOB;
pub type PCRYPT_DECODE_PARA = *mut CRYPT_DECODE_PARA;
pub type PCRYPT_ENCODE_PARA = *mut CRYPT_ENCODE_PARA;
pub type PCRYPT_KEY_PROV_INFO = *mut CRYPT_KEY_PROV_INFO;
pub type PCRYPT_KEY_PROV_PARAM = *mut CRYPT_KEY_PROV_PARAM;
pub type PCSTR = *const u8;
pub type PCTL_ENTRY = *mut CTL_ENTRY;
pub type PCTL_INFO = *mut CTL_INFO;
pub type PCWSTR = *const u16;
pub type PCredHandle = *mut SecHandle;
pub type PCtxtHandle = *mut SecHandle;
pub type PFN_CRYPT_ALLOC = Option<unsafe extern "system" fn(cbsize: size_t) -> LPVOID>;
pub type PFN_CRYPT_FREE = Option<unsafe extern "system" fn(pv: LPVOID)>;
pub const PKCS12_INCLUDE_EXTENDED_PROPERTIES: i32 = 16;
pub const PKCS12_NO_PERSIST_KEY: i32 = 32768;
pub const PKCS_7_ASN_ENCODING: i32 = 65536;
pub const PKCS_PRIVATE_KEY_INFO: PCSTR = 44 as _;
pub const PKCS_RSA_PRIVATE_KEY: PCSTR = 43 as _;
pub const PROV_DH_SCHANNEL: i32 = 18;
pub const PROV_DSS: i32 = 3;
pub const PROV_DSS_DH: i32 = 13;
pub const PROV_FORTEZZA: i32 = 4;
pub const PROV_MS_EXCHANGE: i32 = 5;
pub const PROV_RSA_AES: i32 = 24;
pub const PROV_RSA_FULL: i32 = 1;
pub const PROV_RSA_SCHANNEL: i32 = 12;
pub const PROV_RSA_SIG: i32 = 2;
pub const PROV_SSL: i32 = 6;
pub type PSTR = *mut u8;
pub type PSYSTEMTIME = *mut SYSTEMTIME;
pub type PSecBuffer = *mut SecBuffer;
pub type PSecBufferDesc = *mut SecBufferDesc;
pub type PTimeStamp = *mut LARGE_INTEGER;
pub type PVOID = *mut core::ffi::c_void;
pub type PWSTR = *mut u16;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SCHANNEL_CRED {
    pub dwVersion: DWORD,
    pub cCreds: DWORD,
    pub paCred: *mut PCCERT_CONTEXT,
    pub hRootStore: HCERTSTORE,
    pub cMappers: DWORD,
    pub aphMappers: *mut *mut _HMAPPER,
    pub cSupportedAlgs: DWORD,
    pub palgSupportedAlgs: *mut ALG_ID,
    pub grbitEnabledProtocols: DWORD,
    pub dwMinimumCipherStrength: DWORD,
    pub dwMaximumCipherStrength: DWORD,
    pub dwSessionLifespan: DWORD,
    pub dwFlags: DWORD,
    pub dwCredFormat: DWORD,
}
impl Default for SCHANNEL_CRED {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub const SCHANNEL_CRED_VERSION: i32 = 4;
pub const SCHANNEL_SHUTDOWN: i32 = 1;
pub const SCH_CREDENTIALS_VERSION: i32 = 5;
pub const SCH_CRED_NO_DEFAULT_CREDS: i32 = 16;
pub const SCH_USE_STRONG_CRYPTO: i32 = 4194304;
pub const SECBUFFER_ALERT: i32 = 17;
pub const SECBUFFER_APPLICATION_PROTOCOLS: i32 = 18;
pub const SECBUFFER_DATA: i32 = 1;
pub const SECBUFFER_EMPTY: i32 = 0;
pub const SECBUFFER_EXTRA: i32 = 5;
pub const SECBUFFER_MISSING: i32 = 4;
pub const SECBUFFER_STREAM_HEADER: i32 = 7;
pub const SECBUFFER_STREAM_TRAILER: i32 = 6;
pub const SECBUFFER_TOKEN: i32 = 2;
pub const SECBUFFER_VERSION: i32 = 0;
pub const SECPKG_ATTR_APPLICATION_PROTOCOL: i32 = 35;
pub const SECPKG_ATTR_LOCAL_CERT_CONTEXT: i32 = 84;
pub const SECPKG_ATTR_REMOTE_CERT_CONTEXT: i32 = 83;
pub const SECPKG_ATTR_SESSION_INFO: i32 = 93;
pub const SECPKG_ATTR_STREAM_SIZES: i32 = 4;
pub const SECPKG_CRED_INBOUND: i32 = 1;
pub const SECPKG_CRED_OUTBOUND: i32 = 2;
pub type SECURITY_STATUS = i32;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SEC_APPLICATION_PROTOCOLS {
    pub ProtocolListsSize: u32,
    pub ProtocolLists: [SEC_APPLICATION_PROTOCOL_LIST; 1],
}
impl Default for SEC_APPLICATION_PROTOCOLS {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SEC_APPLICATION_PROTOCOL_LIST {
    pub ProtoNegoExt: SEC_APPLICATION_PROTOCOL_NEGOTIATION_EXT,
    pub ProtocolListSize: u16,
    pub ProtocolList: [u8; 1],
}
impl Default for SEC_APPLICATION_PROTOCOL_LIST {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub type SEC_APPLICATION_PROTOCOL_NEGOTIATION_EXT = i32;
pub type SEC_APPLICATION_PROTOCOL_NEGOTIATION_STATUS = i32;
pub const SEC_E_ALGORITHM_MISMATCH: HRESULT = 0x80090331_u32 as _;
pub const SEC_E_CONTEXT_EXPIRED: HRESULT = 0x80090317_u32 as _;
pub const SEC_E_INCOMPLETE_MESSAGE: HRESULT = 0x80090318_u32 as _;
pub const SEC_E_OK: HRESULT = 0x0_u32 as _;
pub const SEC_E_UNSUPPORTED_FUNCTION: HRESULT = 0x80090302_u32 as _;
pub type SEC_GET_KEY_FN = Option<
    unsafe extern "system" fn(
        arg: *mut core::ffi::c_void,
        principal: *mut core::ffi::c_void,
        keyver: u32,
        key: *mut *mut core::ffi::c_void,
        status: *mut SECURITY_STATUS,
    ),
>;
pub const SEC_I_CONTEXT_EXPIRED: HRESULT = 0x90317_u32 as _;
pub const SEC_I_CONTINUE_NEEDED: HRESULT = 0x90312_u32 as _;
pub const SEC_I_RENEGOTIATE: HRESULT = 0x90321_u32 as _;
pub type SEC_WCHAR = u16;
pub const SP_PROT_SSL3_CLIENT: i32 = 32;
pub const SP_PROT_SSL3_SERVER: i32 = 16;
pub const SP_PROT_TLS1_0_CLIENT: i32 = 128;
pub const SP_PROT_TLS1_0_SERVER: i32 = 64;
pub const SP_PROT_TLS1_1_CLIENT: i32 = 512;
pub const SP_PROT_TLS1_1_SERVER: i32 = 256;
pub const SP_PROT_TLS1_2_CLIENT: i32 = 2048;
pub const SP_PROT_TLS1_2_SERVER: i32 = 1024;
pub const SP_PROT_TLS1_3_CLIENT: i32 = 8192;
pub const SP_PROT_TLS1_3_SERVER: i32 = 4096;
pub const SSL_SESSION_RECONNECT: i32 = 1;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SYSTEMTIME {
    pub wYear: WORD,
    pub wMonth: WORD,
    pub wDayOfWeek: WORD,
    pub wDay: WORD,
    pub wHour: WORD,
    pub wMinute: WORD,
    pub wSecond: WORD,
    pub wMilliseconds: WORD,
}
pub const S_OK: HRESULT = 0x0_u32 as _;
pub const SecApplicationProtocolNegotiationExt_ALPN: SEC_APPLICATION_PROTOCOL_NEGOTIATION_EXT = 2;
pub const SecApplicationProtocolNegotiationStatus_Success:
    SEC_APPLICATION_PROTOCOL_NEGOTIATION_STATUS = 1;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SecBuffer {
    pub cbBuffer: u32,
    pub BufferType: u32,
    pub pvBuffer: *mut core::ffi::c_void,
}
impl Default for SecBuffer {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SecBufferDesc {
    pub ulVersion: u32,
    pub cBuffers: u32,
    pub pBuffers: PSecBuffer,
}
impl Default for SecBufferDesc {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SecHandle {
    pub dwLower: ULONG_PTR,
    pub dwUpper: ULONG_PTR,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SecPkgContext_ApplicationProtocol {
    pub ProtoNegoStatus: SEC_APPLICATION_PROTOCOL_NEGOTIATION_STATUS,
    pub ProtoNegoExt: SEC_APPLICATION_PROTOCOL_NEGOTIATION_EXT,
    pub ProtocolIdSize: u8,
    pub ProtocolId: [u8; 255],
}
impl Default for SecPkgContext_ApplicationProtocol {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SecPkgContext_SessionInfo {
    pub dwFlags: DWORD,
    pub cbSessionId: DWORD,
    pub rgbSessionId: [BYTE; 32],
}
impl Default for SecPkgContext_SessionInfo {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SecPkgContext_StreamSizes {
    pub cbHeader: u32,
    pub cbTrailer: u32,
    pub cbMaximumMessage: u32,
    pub cBuffers: u32,
    pub cbBlockSize: u32,
}
pub type ULONG_PTR = usize;
pub const UNISP_NAME_A: PCSTR = [
    77, 105, 99, 114, 111, 115, 111, 102, 116, 32, 85, 110, 105, 102, 105, 101, 100, 32, 83, 101,
    99, 117, 114, 105, 116, 121, 32, 80, 114, 111, 116, 111, 99, 111, 108, 32, 80, 114, 111, 118,
    105, 100, 101, 114, 0,
]
.as_ptr();
pub const USAGE_MATCH_TYPE_OR: i32 = 1;
pub type WCHAR = u16;
pub type WORD = u16;
pub const X509_ASN_ENCODING: i32 = 1;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct _CERT_CHAIN_CONTEXT {
    pub cbSize: DWORD,
    pub TrustStatus: CERT_TRUST_STATUS,
    pub cChain: DWORD,
    pub rgpChain: *mut PCERT_SIMPLE_CHAIN,
    pub cLowerQualityChainContext: DWORD,
    pub rgpLowerQualityChainContext: *mut PCCERT_CHAIN_CONTEXT,
    pub fHasRevocationFreshnessTime: BOOL,
    pub dwRevocationFreshnessTime: DWORD,
    pub dwCreateFlags: DWORD,
    pub ChainId: GUID,
}
impl Default for _CERT_CHAIN_CONTEXT {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct _CRYPTOAPI_BLOB {
    pub cbData: DWORD,
    pub pbData: *mut BYTE,
}
impl Default for _CRYPTOAPI_BLOB {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct _CTL_USAGE {
    pub cUsageIdentifier: DWORD,
    pub rgpszUsageIdentifier: *mut PSTR,
}
impl Default for _CTL_USAGE {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct _HMAPPER(pub u8);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct _HTTPSPolicyCallbackData {
    pub Anonymous: _HTTPSPolicyCallbackData_0,
    pub dwAuthType: DWORD,
    pub fdwChecks: DWORD,
    pub pwszServerName: *mut WCHAR,
}
impl Default for _HTTPSPolicyCallbackData {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub union _HTTPSPolicyCallbackData_0 {
    pub cbStruct: DWORD,
    pub cbSize: DWORD,
}
impl Default for _HTTPSPolicyCallbackData_0 {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct _OSVERSIONINFOW {
    pub dwOSVersionInfoSize: DWORD,
    pub dwMajorVersion: DWORD,
    pub dwMinorVersion: DWORD,
    pub dwBuildNumber: DWORD,
    pub dwPlatformId: DWORD,
    pub szCSDVersion: [WCHAR; 128],
}
impl Default for _OSVERSIONINFOW {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
pub type size_t = usize;
pub const szOID_OIWSEC_sha1: PCSTR =
    [49, 46, 51, 46, 49, 52, 46, 51, 46, 50, 46, 50, 54, 0].as_ptr();
pub const szOID_PKIX_KP_SERVER_AUTH: PCSTR = [
    49, 46, 51, 46, 54, 46, 49, 46, 53, 46, 53, 46, 55, 46, 51, 46, 49, 0,
]
.as_ptr();
pub const szOID_RSA_SHA256RSA: PCSTR = [
    49, 46, 50, 46, 56, 52, 48, 46, 49, 49, 51, 53, 52, 57, 46, 49, 46, 49, 46, 49, 49, 0,
]
.as_ptr();
pub const szOID_SERVER_GATED_CRYPTO: PCSTR = [
    49, 46, 51, 46, 54, 46, 49, 46, 52, 46, 49, 46, 51, 49, 49, 46, 49, 48, 46, 51, 46, 51, 0,
]
.as_ptr();
pub const szOID_SGC_NETSCAPE: PCSTR = [
    50, 46, 49, 54, 46, 56, 52, 48, 46, 49, 46, 49, 49, 51, 55, 51, 48, 46, 52, 46, 49, 0,
]
.as_ptr();
