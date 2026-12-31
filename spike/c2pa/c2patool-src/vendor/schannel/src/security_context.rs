use std::io;
use std::mem;
use std::ptr;

use crate::bindings::{
    DeleteSecurityContext, InitializeSecurityContextW, QueryContextAttributesW, SecHandle,
    SecPkgContext_ApplicationProtocol, SecPkgContext_SessionInfo, SecPkgContext_StreamSizes,
    SECBUFFER_APPLICATION_PROTOCOLS, SECBUFFER_EMPTY, SECPKG_ATTR_APPLICATION_PROTOCOL,
    SECPKG_ATTR_LOCAL_CERT_CONTEXT, SECPKG_ATTR_REMOTE_CERT_CONTEXT, SECPKG_ATTR_SESSION_INFO,
    SECPKG_ATTR_STREAM_SIZES, SEC_E_OK, SEC_I_CONTINUE_NEEDED,
};

use crate::alpn_list::AlpnList;
use crate::cert_context::CertContext;
use crate::context_buffer::ContextBuffer;
use crate::schannel_cred::SchannelCred;
use crate::{secbuf, secbuf_desc, Inner, INIT_REQUESTS};

pub struct SecurityContext(SecHandle);

impl Drop for SecurityContext {
    fn drop(&mut self) {
        unsafe {
            DeleteSecurityContext(&mut self.0);
        }
    }
}

impl Inner<SecHandle> for SecurityContext {
    unsafe fn from_inner(inner: SecHandle) -> SecurityContext {
        SecurityContext(inner)
    }

    fn as_inner(&self) -> SecHandle {
        self.0
    }

    fn get_mut(&mut self) -> &mut SecHandle {
        &mut self.0
    }
}

impl SecurityContext {
    pub fn initialize(
        cred: &mut SchannelCred,
        accept: bool,
        domain: Option<&[u16]>,
        requested_application_protocols: &Option<Vec<Vec<u8>>>,
    ) -> io::Result<(SecurityContext, Option<ContextBuffer>)> {
        unsafe {
            let mut ctxt = mem::zeroed();

            if accept {
                // If we're performing an accept then we need to wait to call
                // `AcceptSecurityContext` until we've actually read some data.
                return Ok((SecurityContext(ctxt), None));
            }

            let domain = domain.map(|b| b.as_ptr()).unwrap_or(ptr::null_mut());

            let mut inbufs = vec![];

            // Make sure `AlpnList` is kept alive for the duration of this function.
            let mut alpns = requested_application_protocols
                .as_ref()
                .map(|alpn| AlpnList::new(alpn));
            if let Some(ref mut alpns) = alpns {
                inbufs.push(secbuf(
                    SECBUFFER_APPLICATION_PROTOCOLS,
                    Some(&mut alpns[..]),
                ));
            };

            let mut inbuf_desc = secbuf_desc(&mut inbufs[..]);

            let mut outbuf = [secbuf(SECBUFFER_EMPTY, None)];
            let mut outbuf_desc = secbuf_desc(&mut outbuf);

            let mut attributes = 0;

            match InitializeSecurityContextW(
                &mut cred.as_inner(),
                ptr::null_mut(),
                domain,
                INIT_REQUESTS,
                0,
                0,
                &mut inbuf_desc,
                0,
                &mut ctxt,
                &mut outbuf_desc,
                &mut attributes,
                ptr::null_mut(),
            ) {
                SEC_I_CONTINUE_NEEDED => {
                    Ok((SecurityContext(ctxt), Some(ContextBuffer(outbuf[0]))))
                }
                err => Err(io::Error::from_raw_os_error(err)),
            }
        }
    }

    unsafe fn attribute<T>(&self, attr: i32) -> io::Result<T> {
        let mut value = mem::zeroed();
        let status = QueryContextAttributesW(
            &self.0 as *const _ as *mut _,
            attr as u32,
            &mut value as *mut _ as *mut _,
        );
        match status {
            SEC_E_OK => Ok(value),
            err => Err(io::Error::from_raw_os_error(err)),
        }
    }

    pub fn application_protocol(&self) -> io::Result<SecPkgContext_ApplicationProtocol> {
        unsafe { self.attribute(SECPKG_ATTR_APPLICATION_PROTOCOL) }
    }

    pub fn session_info(&self) -> io::Result<SecPkgContext_SessionInfo> {
        unsafe { self.attribute(SECPKG_ATTR_SESSION_INFO) }
    }

    pub fn stream_sizes(&self) -> io::Result<SecPkgContext_StreamSizes> {
        unsafe { self.attribute(SECPKG_ATTR_STREAM_SIZES) }
    }

    pub fn remote_cert(&self) -> io::Result<CertContext> {
        unsafe {
            self.attribute(SECPKG_ATTR_REMOTE_CERT_CONTEXT)
                .map(|p| CertContext::from_inner(p))
        }
    }

    pub fn local_cert(&self) -> io::Result<CertContext> {
        unsafe {
            self.attribute(SECPKG_ATTR_LOCAL_CERT_CONTEXT)
                .map(|p| CertContext::from_inner(p))
        }
    }
}
