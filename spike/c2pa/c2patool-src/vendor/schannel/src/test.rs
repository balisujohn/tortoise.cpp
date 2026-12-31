use std::env;
use std::io::{self, Error, Read, Write};
use std::mem;
use std::net::{TcpListener, TcpStream};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Once;
use std::thread;
use std::time::{Duration, SystemTime};

use crate::alpn_list::AlpnList;
use crate::bindings::{
    szOID_RSA_SHA256RSA, CertCreateSelfSignCertificate, CertStrToNameW, CryptAcquireContextW,
    CryptGenKey, FileTimeToSystemTime, GetSystemTime, SystemTimeToFileTime, AT_KEYEXCHANGE,
    AT_SIGNATURE, CERT_E_CN_NO_MATCH, CERT_E_EXPIRED, CERT_E_UNTRUSTEDROOT, CERT_X500_NAME_STR,
    CRYPT_ALGORITHM_IDENTIFIER, CRYPT_DELETEKEYSET, CRYPT_EXPORTABLE, CRYPT_INTEGER_BLOB,
    CRYPT_KEY_PROV_INFO, CRYPT_MACHINE_KEYSET, CRYPT_NEWKEYSET, ERROR_ACCESS_DENIED, FILETIME,
    PROV_RSA_FULL, SEC_E_ALGORITHM_MISMATCH, SEC_E_UNSUPPORTED_FUNCTION, SYSTEMTIME,
    X509_ASN_ENCODING,
};
use crate::cert_context::{CertContext, KeySpec};
use crate::cert_store::{CertAdd, CertStore, Memory};
use crate::crypt_key::CryptKey;
use crate::crypt_prov::{AcquireOptions, ProviderType};
use crate::schannel_cred::{Algorithm, Direction, Protocol, SchannelCred};
use crate::tls_stream::{self, HandshakeError};
use crate::Inner;

#[test]
fn basic() {
    let creds = SchannelCred::builder()
        .acquire(Direction::Outbound)
        .unwrap();
    let stream = TcpStream::connect("google.com:443").unwrap();
    let mut stream = tls_stream::Builder::new()
        .domain("google.com")
        .connect(creds, stream)
        .unwrap();
    stream.write_all(b"GET / HTTP/1.0\r\n\r\n").unwrap();
    let mut out = vec![];
    stream.read_to_end(&mut out).unwrap();
    assert!(out.starts_with(b"HTTP/1.0 200 OK") || out.starts_with(b"HTTP/1.0 302 Found"));
    assert!(out.ends_with(b"</html>") || out.ends_with(b"</HTML>\r\n"));
}

#[test]
fn invalid_algorithms() {
    let creds = SchannelCred::builder()
        .supported_algorithms(&[Algorithm::Rc2, Algorithm::Ecdsa])
        .acquire(Direction::Outbound);
    assert_eq!(
        creds.err().unwrap().raw_os_error().unwrap(),
        SEC_E_ALGORITHM_MISMATCH
    );
}

#[test]
fn valid_algorithms() {
    let creds = SchannelCred::builder()
        .supported_algorithms(&[Algorithm::Aes128, Algorithm::Ecdsa])
        .acquire(Direction::Outbound)
        .unwrap();
    let stream = TcpStream::connect("google.com:443").unwrap();
    let mut stream = tls_stream::Builder::new()
        .domain("google.com")
        .connect(creds, stream)
        .unwrap();
    stream.write_all(b"GET / HTTP/1.0\r\n\r\n").unwrap();
    let mut out = vec![];
    stream.read_to_end(&mut out).unwrap();
    assert!(out.starts_with(b"HTTP/1.0 200 OK") || out.starts_with(b"HTTP/1.0 302 Found"));
    assert!(out.ends_with(b"</html>") || out.ends_with(b"</HTML>\r\n"));
}

fn unwrap_handshake<S>(e: HandshakeError<S>) -> io::Error {
    match e {
        HandshakeError::Failure(e) => e,
        HandshakeError::Interrupted(_) => panic!("not an I/O error"),
    }
}

#[test]
#[ignore] // google's inconsistent about disallowing sslv3
fn invalid_protocol() {
    let creds = SchannelCred::builder()
        .enabled_protocols(&[Protocol::Ssl3])
        .acquire(Direction::Outbound)
        .unwrap();
    let stream = TcpStream::connect("google.com:443").unwrap();
    let err = tls_stream::Builder::new()
        .domain("google.com")
        .connect(creds, stream)
        .err()
        .unwrap();
    let err = unwrap_handshake(err);
    assert_eq!(
        err.raw_os_error().unwrap(),
        SEC_E_UNSUPPORTED_FUNCTION
    );
}

#[test]
fn valid_protocol() {
    let creds = SchannelCred::builder()
        .enabled_protocols(&[Protocol::Tls12])
        .acquire(Direction::Outbound)
        .unwrap();
    let stream = TcpStream::connect("google.com:443").unwrap();
    let mut stream = tls_stream::Builder::new()
        .domain("google.com")
        .connect(creds, stream)
        .unwrap();
    stream.write_all(b"GET / HTTP/1.0\r\n\r\n").unwrap();
    let mut out = vec![];
    stream.read_to_end(&mut out).unwrap();
    assert!(out.starts_with(b"HTTP/1.0 200 OK") || out.starts_with(b"HTTP/1.0 302 Found"));
    assert!(out.ends_with(b"</html>") || out.ends_with(b"</HTML>\r\n"));
}

#[test]
fn valid_protocol_with_intermediate_certs() {
    let creds = SchannelCred::builder()
        .enabled_protocols(&[Protocol::Tls12])
        .acquire(Direction::Outbound)
        .unwrap();
    let stream = TcpStream::connect("lh3.googleusercontent.com:443").unwrap();
    let mut stream = tls_stream::Builder::new()
        .domain("lh3.googleusercontent.com")
        .connect(creds, stream)
        .unwrap();
    stream.write_all(b"GET / HTTP/1.0\r\n\r\n").unwrap();
    let mut out = vec![];
    stream.read_to_end(&mut out).unwrap();
    assert!(out.starts_with(b"HTTP/1.0 200 OK") || out.starts_with(b"HTTP/1.0 302 Found"));
    assert!(out.ends_with(b"</html>") || out.ends_with(b"</HTML>\r\n"));
}

#[test]
fn shutdown() {
    let creds = SchannelCred::builder()
        .acquire(Direction::Outbound)
        .unwrap();
    let stream = TcpStream::connect("google.com:443").unwrap();
    let mut stream = tls_stream::Builder::new()
        .domain("google.com")
        .connect(creds, stream)
        .unwrap();
    stream.shutdown().unwrap();
}

#[test]
fn tls_13() {
    if env::var("SCHANNEL_SKIP_TLS_13_TEST") == Ok("1".to_owned()) {
        return;
    }

    let creds = SchannelCred::builder()
        .enabled_protocols(&[Protocol::Tls12, Protocol::Tls13])
        .acquire(Direction::Outbound)
        .unwrap();
    let stream = TcpStream::connect("tls13.akamai.io:443").unwrap();
    let mut stream = tls_stream::Builder::new()
        .domain("tls13.akamai.io")
        .connect(creds, stream)
        .unwrap();
    stream
        .write_all(b"GET / HTTP/1.0\r\nHost: tls13.akamai.io\r\n\r\n")
        .unwrap();
    let mut out = vec![];
    stream.read_to_end(&mut out).unwrap();

    let pattern = b"Your client negotiated TLS 1.3";
    assert!(out.windows(pattern.len()).any(|x| x == pattern));
}

#[test]
fn verify_callback_error() {
    let creds = SchannelCred::builder()
        .acquire(Direction::Outbound)
        .unwrap();
    let stream = TcpStream::connect("google.com:443").unwrap();
    let err = tls_stream::Builder::new()
        .domain("google.com")
        .verify_callback(|validation_result| {
            assert!(validation_result.result().is_ok());
            Err(io::Error::from_raw_os_error(
                CERT_E_UNTRUSTEDROOT,
            ))
        })
        .connect(creds, stream)
        .err()
        .unwrap();
    let err = unwrap_handshake(err);
    assert_eq!(
        err.raw_os_error().unwrap(),
        CERT_E_UNTRUSTEDROOT
    );
}

#[test]
fn no_session_resumed() {
    for _ in 0..2 {
        let creds = SchannelCred::builder()
            .acquire(Direction::Outbound)
            .unwrap();
        let stream = TcpStream::connect("google.com:443").unwrap();
        let stream = tls_stream::Builder::new()
            .domain("google.com")
            .connect(creds, stream)
            .unwrap();
        assert!(!stream.session_resumed().unwrap());
    }
}

#[test]
fn basic_session_resumed() {
    let creds = SchannelCred::builder()
        // TOOD: figure out why Tls13 doesnt resume
        .enabled_protocols(&[Protocol::Tls12])
        .acquire(Direction::Outbound)
        .unwrap();
    let creds_copy = creds.clone();

    let stream = TcpStream::connect("google.com:443").unwrap();
    let stream = tls_stream::Builder::new()
        .domain("google.com")
        .connect(creds_copy, stream)
        .unwrap();
    assert!(!stream.session_resumed().unwrap());

    let stream = TcpStream::connect("google.com:443").unwrap();
    let stream = tls_stream::Builder::new()
        .domain("google.com")
        .connect(creds, stream)
        .unwrap();
    assert!(stream.session_resumed().unwrap());
}

#[test]
fn session_resumption_thread_safety() {
    let creds = SchannelCred::builder()
        // TOOD: figure out why Tls13 doesnt resume
        .enabled_protocols(&[Protocol::Tls12])
        .acquire(Direction::Outbound)
        .unwrap();

    // Connect once so that the session ticket is cached.
    let creds_copy = creds.clone();
    let stream = TcpStream::connect("google.com:443").unwrap();
    let stream = tls_stream::Builder::new()
        .domain("google.com")
        .connect(creds_copy, stream)
        .unwrap();
    assert!(!stream.session_resumed().unwrap());

    let mut threads = vec![];
    for _ in 0..4 {
        let creds_copy = creds.clone();
        threads.push(thread::spawn(move || {
            for _ in 0..10 {
                let creds = creds_copy.clone();
                let stream = TcpStream::connect("google.com:443").unwrap();
                let stream = tls_stream::Builder::new()
                    .domain("google.com")
                    .connect(creds, stream)
                    .unwrap();
                assert!(stream.session_resumed().unwrap());
            }
        }));
    }

    for thread in threads.into_iter() {
        thread.join().unwrap()
    }
}

const FRIENDLY_NAME: &str = "schannel-rs localhost testing cert";

fn install_certificate() -> io::Result<CertContext> {
    unsafe {
        let mut provider = 0;
        let mut hkey = 0;

        let mut buffer = "schannel-rs test suite"
            .encode_utf16()
            .chain(Some(0))
            .collect::<Vec<_>>();
        let res = CryptAcquireContextW(
            &mut provider,
            buffer.as_ptr(),
            ptr::null(),
            PROV_RSA_FULL as u32,
            CRYPT_MACHINE_KEYSET as u32,
        );
        if res == 0 {
            // create a new key container (since it does not exist)
            let res = CryptAcquireContextW(
                &mut provider,
                buffer.as_ptr(),
                ptr::null(),
                PROV_RSA_FULL as u32,
                (CRYPT_NEWKEYSET | CRYPT_MACHINE_KEYSET) as u32,
            );
            if res == 0 {
                return Err(Error::last_os_error());
            }
        }

        // create a new keypair (RSA-2048)
        let res = CryptGenKey(
            provider,
            AT_SIGNATURE as u32,
            0x0800 << 16 | CRYPT_EXPORTABLE as u32,
            &mut hkey,
        );
        if res == 0 {
            return Err(Error::last_os_error());
        }

        let key_provider = CRYPT_KEY_PROV_INFO {
            pwszContainerName: buffer.as_mut_ptr(),
            pwszProvName: ptr::null_mut(),
            dwProvType: PROV_RSA_FULL as u32,
            dwFlags: CRYPT_MACHINE_KEYSET as u32,
            cProvParam: 0,
            rgProvParam: ptr::null_mut(),
            dwKeySpec: AT_SIGNATURE as u32,
        };
        let cert_context = self_signed_cert(
            "CN=localhost,O=schannel-rs,OU=schannel-rs,G=schannel_rs",
            &key_provider,
            0,
            1,
        )?;
        cert_context.set_friendly_name(FRIENDLY_NAME)?;

        // install the certificate to the machine's local store
        io::stdout()
            .write_all(
                br#"

The schannel-rs test suite is about to add a certificate to your set of root
and trusted certificates. This certificate should be for the domain "localhost"
with the description related to "schannel". This certificate is only valid for
one day and will be automatically deleted if you re-run the schannel-rs test
suite later.

If you would rather not do this please cancel the addition and re-run the
test suite with SCHANNEL_RS_SKIP_SERVER_TESTS=1.

"#,
            )
            .unwrap();
        local_root_store().add_cert(&cert_context, CertAdd::ReplaceExisting)?;
        Ok(cert_context)
    }
}

fn self_signed_cert(
    name: &str,
    key_provider: &CRYPT_KEY_PROV_INFO,
    start_days: i64,
    end_days: i64,
) -> io::Result<CertContext> {
    unsafe {
        let name = name.encode_utf16().chain(Some(0)).collect::<Vec<_>>();
        let mut cname_buffer = [0u8; 512];
        let mut cname_len = cname_buffer.len() as u32;
        let res = CertStrToNameW(
            X509_ASN_ENCODING as u32,
            name.as_ptr(),
            CERT_X500_NAME_STR as u32,
            ptr::null_mut(),
            cname_buffer.as_mut_ptr(),
            &mut cname_len,
            ptr::null_mut(),
        );
        if res == 0 {
            return Err(Error::last_os_error());
        }

        let mut subject_issuer = CRYPT_INTEGER_BLOB {
            cbData: cname_len,
            pbData: cname_buffer.as_mut_ptr(),
        };
        let mut sig_algorithm = CRYPT_ALGORITHM_IDENTIFIER {
            pszObjId: szOID_RSA_SHA256RSA as *mut _,
            Parameters: mem::zeroed(),
        };
        let mut system_time: SYSTEMTIME = mem::zeroed();
        GetSystemTime(&mut system_time);
        let mut now: FILETIME = mem::zeroed();
        if SystemTimeToFileTime(&system_time, &mut now) == 0 {
            return Err(Error::last_os_error());
        }
        let mut start = offset_file_time(now, start_days)?;
        let mut end = offset_file_time(now, end_days)?;
        let mut key_provider = *key_provider;

        // create a self signed certificate
        let cert_context = CertCreateSelfSignCertificate(
            0,
            &mut subject_issuer,
            0,
            &mut key_provider,
            &mut sig_algorithm,
            &mut start,
            &mut end,
            ptr::null_mut(),
        );
        if cert_context.is_null() {
            return Err(Error::last_os_error());
        }
        Ok(CertContext::from_inner(cert_context))
    }
}

fn offset_file_time(now: FILETIME, days: i64) -> io::Result<SYSTEMTIME> {
    // FILETIME counts 100-nanosecond intervals.
    let timestamp = (i64::from(now.dwLowDateTime) | (i64::from(now.dwHighDateTime) << 32))
        + days * 24 * 60 * 60 * 10_000_000;
    let time = FILETIME {
        dwLowDateTime: timestamp as u32,
        dwHighDateTime: (timestamp >> 32) as u32,
    };
    unsafe {
        let mut system_time = mem::zeroed();
        if FileTimeToSystemTime(&time, &mut system_time) == 0 {
            return Err(Error::last_os_error());
        }
        Ok(system_time)
    }
}

// Schannel opens the private key by name. Give each test its own temporary
// current-user container so concurrent tests cannot replace each other's keys.
struct LoopbackKeyset(Vec<u16>);

impl Drop for LoopbackKeyset {
    fn drop(&mut self) {
        unsafe {
            let mut unused = 0;
            CryptAcquireContextW(
                &mut unused,
                self.0.as_ptr(),
                ptr::null(),
                PROV_RSA_FULL as u32,
                CRYPT_DELETEKEYSET as u32,
            );
        }
    }
}

struct LoopbackIdentity {
    cert: CertContext,
    _keyset: LoopbackKeyset,
}

impl LoopbackIdentity {
    const DOMAIN: &'static str = "schannel-rs.test";

    fn new(start_days: i64, end_days: i64) -> Self {
        static NEXT_KEYSET: AtomicUsize = AtomicUsize::new(0);
        let name = format!(
            "schannel-rs-loopback-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT_KEYSET.fetch_add(1, Ordering::Relaxed),
        );
        let provider = AcquireOptions::new()
            .container(&name)
            .new_keyset(true)
            .acquire(ProviderType::rsa_full())
            .unwrap();
        let mut keyset = LoopbackKeyset(name.encode_utf16().chain(Some(0)).collect());
        let _key = unsafe {
            let mut handle = 0;
            let res = CryptGenKey(
                provider.as_inner(),
                AT_KEYEXCHANGE as u32,
                2048 << 16,
                &mut handle,
            );
            assert_ne!(res, 0, "CryptGenKey: {}", Error::last_os_error());
            CryptKey::from_inner(handle)
        };
        let key_provider = CRYPT_KEY_PROV_INFO {
            pwszContainerName: keyset.0.as_mut_ptr(),
            pwszProvName: ptr::null_mut(),
            dwProvType: PROV_RSA_FULL as u32,
            dwFlags: 0,
            cProvParam: 0,
            rgProvParam: ptr::null_mut(),
            dwKeySpec: AT_KEYEXCHANGE as u32,
        };
        let cert = self_signed_cert(
            &format!("CN={}", Self::DOMAIN),
            &key_provider,
            start_days,
            end_days,
        )
        .unwrap();
        LoopbackIdentity {
            cert,
            _keyset: keyset,
        }
    }

    fn valid() -> Self {
        Self::new(-1, 1)
    }

    fn trust_store(&self) -> CertStore {
        let mut store = Memory::new().unwrap();
        store.add_encoded_certificate(self.cert.to_der()).unwrap();
        store.into_store()
    }

    fn serve(&self, socket: TcpStream) -> thread::JoinHandle<Result<(), HandshakeError<TcpStream>>> {
        let creds = loopback_creds()
            .cert(self.cert.clone())
            .acquire(Direction::Inbound)
            .unwrap();
        thread::spawn(move || {
            let mut stream = tls_stream::Builder::new().accept(creds, socket)?;
            stream.write_all(b"ok").map_err(HandshakeError::Failure)?;
            stream.flush().map_err(HandshakeError::Failure)
        })
    }

    fn connect(
        &self,
        builder: &mut tls_stream::Builder,
    ) -> Result<tls_stream::TlsStream<TcpStream>, HandshakeError<TcpStream>> {
        let (client, server) = loopback_sockets();
        let creds = loopback_creds().acquire(Direction::Outbound).unwrap();
        let server = self.serve(server);
        let result = builder.connect(creds, client);
        let served = server.join().unwrap();
        // A client that rejects the certificate may close before the server
        // finishes the handshake or writes application data.
        if result.is_ok() {
            served.unwrap();
        }
        result
    }
}

fn loopback_creds() -> crate::schannel_cred::Builder {
    let mut builder = SchannelCred::builder();
    builder.enabled_protocols(&[Protocol::Tls12]);
    builder
}

fn loopback_sockets() -> (TcpStream, TcpStream) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server, _) = listener.accept().unwrap();
    for socket in [&client, &server] {
        socket
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        socket
            .set_write_timeout(Some(Duration::from_secs(10)))
            .unwrap();
    }
    (client, server)
}

fn assert_loopback_data(mut stream: tls_stream::TlsStream<TcpStream>) {
    let mut data = [0; 2];
    stream.read_exact(&mut data).unwrap();
    assert_eq!(&data, b"ok");
}

fn assert_handshake_error(
    result: Result<tls_stream::TlsStream<TcpStream>, HandshakeError<TcpStream>>,
    expected: i32,
) {
    assert_eq!(
        unwrap_handshake(result.unwrap_err()).raw_os_error(),
        Some(expected)
    );
}

#[test]
fn expired_cert() {
    let identity = LoopbackIdentity::new(-2, -1);
    assert_handshake_error(
        identity.connect(
            tls_stream::Builder::new()
                .domain(LoopbackIdentity::DOMAIN)
                .cert_store(identity.trust_store()),
        ),
        CERT_E_EXPIRED,
    );
}

#[test]
fn self_signed_cert_rejected() {
    let identity = LoopbackIdentity::valid();
    assert_handshake_error(
        identity.connect(tls_stream::Builder::new().domain(LoopbackIdentity::DOMAIN)),
        CERT_E_UNTRUSTEDROOT,
    );
}

#[test]
fn self_signed_cert_manual_trust() {
    let identity = LoopbackIdentity::valid();
    let stream = identity
        .connect(
            tls_stream::Builder::new()
                .domain(LoopbackIdentity::DOMAIN)
                .cert_store(identity.trust_store()),
        )
        .unwrap();
    assert_loopback_data(stream);
}

#[test]
fn wrong_host_cert() {
    let identity = LoopbackIdentity::valid();
    assert_handshake_error(
        identity.connect(
            tls_stream::Builder::new()
                .domain("wrong-host.test")
                .cert_store(identity.trust_store()),
        ),
        CERT_E_CN_NO_MATCH,
    );
}

#[test]
fn wrong_host_cert_ignored() {
    let identity = LoopbackIdentity::valid();
    let stream = identity
        .connect(
            tls_stream::Builder::new()
                .domain("wrong-host.test")
                .cert_store(identity.trust_store())
                .accept_invalid_hostnames(true),
        )
        .unwrap();
    assert_loopback_data(stream);
}

#[test]
fn validation_failure_after_interrupted_handshake() {
    let identity = LoopbackIdentity::valid();
    let (client, server) = loopback_sockets();
    client.set_nonblocking(true).unwrap();
    let creds = loopback_creds().acquire(Direction::Outbound).unwrap();
    let handshake = tls_stream::Builder::new()
        .domain(LoopbackIdentity::DOMAIN)
        .connect(creds, client);
    let interrupted = match handshake {
        Err(HandshakeError::Interrupted(stream)) => stream,
        other => panic!("expected an interrupted handshake, got {:?}", other),
    };
    interrupted.get_ref().set_nonblocking(false).unwrap();
    let server = identity.serve(server);
    let handshake = interrupted.handshake();
    let _ = server.join().unwrap();
    assert_handshake_error(handshake, CERT_E_UNTRUSTEDROOT);
}

#[test]
fn verify_callback_success() {
    let identity = LoopbackIdentity::valid();
    let stream = identity
        .connect(
            tls_stream::Builder::new()
                .domain(LoopbackIdentity::DOMAIN)
                .verify_callback(|validation| {
                    assert_eq!(
                        validation.result().unwrap_err().raw_os_error(),
                        Some(CERT_E_UNTRUSTEDROOT)
                    );
                    Ok(())
                }),
        )
        .unwrap();
    assert_loopback_data(stream);
}

#[test]
fn verify_callback_gives_failed_cert() {
    let identity = LoopbackIdentity::valid();
    let expected_cert = identity.cert.to_der().to_vec();
    let callback_error = ERROR_ACCESS_DENIED;
    assert_handshake_error(
        identity.connect(
            tls_stream::Builder::new()
                .domain(LoopbackIdentity::DOMAIN)
                .verify_callback(move |validation| {
                    assert_eq!(
                        validation.failed_certificate().unwrap().to_der(),
                        expected_cert.as_slice()
                    );
                    Err(io::Error::from_raw_os_error(callback_error))
                }),
        ),
        callback_error,
    );
}

fn local_root_store() -> CertStore {
    if env::var("APPVEYOR").is_ok() || env::var("CI").is_ok() {
        CertStore::open_local_machine("Root").unwrap()
    } else {
        CertStore::open_current_user("Root").unwrap()
    }
}

fn localhost_cert() -> Option<CertContext> {
    if env::var("SCHANNEL_RS_SKIP_SERVER_TESTS").is_ok() {
        return None;
    }

    // Our tests need a certficiate that the system trusts to run with, and we
    // do this by basically generating a certificate on the fly. This
    // initialization block synchronizes tests to ensure that we only generate
    // one certificate which is then used by all the tests.
    //
    // First we check to see if the root trust store already has one of our
    // certificates, identified by the "friendly name" we set when the
    // certificate was created. If it's expired, then we delete it and generate
    // another. If none is found, we also generate another.
    //
    // Note that generating a certificate and adding it to the root trust store
    // will likely trigger a prompt to the user asking if they want to do that,
    // so we generate certificates that are valid for some amount of time so you
    // don't have to hit the "OK" button each time you run `cargo test`.
    //
    // After the initialization is performed we just probe the root store again
    // and find the certificate we added (or was already there).
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        for cert in local_root_store().certs() {
            let name = match cert.friendly_name() {
                Ok(name) => name,
                Err(_) => continue,
            };
            if name != FRIENDLY_NAME {
                continue;
            }
            if !cert.is_time_valid().unwrap() {
                io::stdout()
                    .write_all(
                        br#"

The schannel-rs test suite is about to delete an old copy of one of its
certificates from your root trust store. This certificate was only valid for one
day and it is no longer needed. The host should be "localhost" and the
description should mention "schannel".

"#,
                    )
                    .unwrap();
                cert.delete().unwrap();
            } else {
                return;
            }
        }

        install_certificate().unwrap();
    });

    for cert in local_root_store().certs() {
        let name = match cert.friendly_name() {
            Ok(name) => name,
            Err(_) => continue,
        };
        if name == FRIENDLY_NAME {
            return Some(cert);
        }
    }

    panic!("couldn't find a cert");
}

#[test]
fn accept_a_socket() {
    let cert = match localhost_cert() {
        Some(cert) => cert,
        None => return,
    };

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let t = thread::spawn(move || {
        let stream = TcpStream::connect(&addr).unwrap();
        let creds = SchannelCred::builder()
            .acquire(Direction::Outbound)
            .unwrap();
        let mut stream = tls_stream::Builder::new()
            .domain("localhost")
            .connect(creds, stream)
            .unwrap();
        stream.write_all(&[1, 2, 3, 4]).unwrap();
        stream.flush().unwrap();
        assert_eq!(stream.read(&mut [0; 1024]).unwrap(), 4);
        stream.shutdown().unwrap();
    });

    let stream = listener.accept().unwrap().0;
    let creds = SchannelCred::builder()
        .cert(cert)
        .acquire(Direction::Inbound)
        .unwrap();
    let mut stream = tls_stream::Builder::new().accept(creds, stream).unwrap();
    assert_eq!(stream.read(&mut [0; 1024]).unwrap(), 4);
    stream.write_all(&[1, 2, 3, 4]).unwrap();
    stream.flush().unwrap();
    let mut buf = [0; 1];
    assert_eq!(stream.read(&mut buf).unwrap(), 0);

    t.join().unwrap();
}

#[test]
fn accept_one_byte_at_a_time() {
    let cert = match localhost_cert() {
        Some(cert) => cert,
        None => return,
    };

    #[derive(Debug)]
    struct OneByteAtATime<S> {
        inner: S,
    }

    impl<S: Read> Read for OneByteAtATime<S> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.inner.read(&mut buf[..1])
        }
    }

    impl<S: Write> Write for OneByteAtATime<S> {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.inner.write(&buf[..1])
        }

        fn flush(&mut self) -> io::Result<()> {
            self.inner.flush()
        }
    }

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let t = thread::spawn(move || {
        let stream = TcpStream::connect(&addr).unwrap();
        let creds = SchannelCred::builder()
            .acquire(Direction::Outbound)
            .unwrap();
        let mut stream = tls_stream::Builder::new()
            .domain("localhost")
            .connect(creds, OneByteAtATime { inner: stream })
            .unwrap();
        stream.write_all(&[1, 2, 3, 4]).unwrap();
        stream.flush().unwrap();
        assert_eq!(stream.read(&mut [0; 1024]).unwrap(), 4);
        stream.shutdown().unwrap();
    });

    let stream = listener.accept().unwrap().0;
    let creds = SchannelCred::builder()
        .cert(cert)
        .acquire(Direction::Inbound)
        .unwrap();
    let mut stream = tls_stream::Builder::new()
        .accept(creds, OneByteAtATime { inner: stream })
        .unwrap();
    assert_eq!(stream.read(&mut [0; 1024]).unwrap(), 4);
    stream.write_all(&[1, 2, 3, 4]).unwrap();
    stream.flush().unwrap();
    let mut buf = [0; 1];
    assert_eq!(stream.read(&mut buf).unwrap(), 0);

    t.join().unwrap();
}

#[test]
fn split_cert_key() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let t = thread::spawn(move || {
        let cert = include_bytes!("../test/cert.der");
        let mut store = Memory::new().unwrap();
        store.add_encoded_certificate(cert).unwrap();
        let store = store.into_store();

        let stream = TcpStream::connect(&addr).unwrap();
        let creds = SchannelCred::builder()
            .acquire(Direction::Outbound)
            .unwrap();
        let mut stream = tls_stream::Builder::new()
            .domain("foobar.com")
            .cert_store(store)
            .connect(creds, stream)
            .unwrap();
        stream.write_all(&[1, 2, 3, 4]).unwrap();
        stream.flush().unwrap();
        assert_eq!(stream.read(&mut [0; 1024]).unwrap(), 4);
        stream.shutdown().unwrap();
    });

    let cert = include_bytes!("../test/cert.der");
    let cert = CertContext::new(cert).unwrap();

    let mut options = AcquireOptions::new();
    options.container("schannel-test");
    let type_ = ProviderType::rsa_full();

    let mut container = match options.acquire(type_) {
        Ok(container) => container,
        Err(_) => options.new_keyset(true).acquire(type_).unwrap(),
    };
    let key = include_bytes!("../test/key.key");
    container.import().import(key).unwrap();

    cert.set_key_prov_info()
        .container("schannel-test")
        .type_(type_)
        .keep_open(true)
        .key_spec(KeySpec::key_exchange())
        .set()
        .unwrap();

    let stream = listener.accept().unwrap().0;
    let creds = SchannelCred::builder()
        .cert(cert)
        .acquire(Direction::Inbound)
        .unwrap();
    let mut stream = tls_stream::Builder::new().accept(creds, stream).unwrap();
    assert_eq!(stream.read(&mut [0; 1024]).unwrap(), 4);
    stream.write_all(&[1, 2, 3, 4]).unwrap();
    stream.flush().unwrap();
    let mut buf = [0; 1];
    assert_eq!(stream.read(&mut buf).unwrap(), 0);

    t.join().unwrap();
}

#[test]
fn test_loopback_alpn() {
    let cert = match localhost_cert() {
        Some(cert) => cert,
        None => return,
    };

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let t = thread::spawn(move || {
        let stream = TcpStream::connect(&addr).unwrap();
        let creds = SchannelCred::builder()
            .acquire(Direction::Outbound)
            .unwrap();
        let mut stream = tls_stream::Builder::new()
            .domain("localhost")
            .request_application_protocols(&[b"h2"])
            .connect(creds, stream)
            .unwrap();
        assert_eq!(
            stream
                .negotiated_application_protocol()
                .expect("localhost unreachable"),
            Some(b"h2".to_vec())
        );

        stream.shutdown().unwrap();
    });

    let stream = listener.accept().unwrap().0;
    let creds = SchannelCred::builder()
        .cert(cert)
        .acquire(Direction::Inbound)
        .unwrap();
    let stream = tls_stream::Builder::new()
        .request_application_protocols(&[b"h2"])
        .accept(creds, stream)
        .unwrap();
    assert_eq!(
        stream
            .negotiated_application_protocol()
            .expect("localhost unreachable"),
        Some(b"h2".to_vec())
    );

    t.join().unwrap();
}

#[test]
fn test_loopback_alpn_mismatch() {
    let cert = match localhost_cert() {
        Some(cert) => cert,
        None => return,
    };

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let t = thread::spawn(move || {
        let stream = TcpStream::connect(&addr).unwrap();
        let creds = SchannelCred::builder()
            .acquire(Direction::Outbound)
            .unwrap();
        let mut stream = tls_stream::Builder::new()
            .domain("localhost")
            .connect(creds, stream)
            .unwrap();
        assert_eq!(
            stream
                .negotiated_application_protocol()
                .expect("localhost unreachable"),
            None
        );

        stream.shutdown().unwrap();
    });

    let stream = listener.accept().unwrap().0;
    let creds = SchannelCred::builder()
        .cert(cert)
        .acquire(Direction::Inbound)
        .unwrap();
    let stream = tls_stream::Builder::new()
        .request_application_protocols(&[b"h2"])
        .accept(creds, stream)
        .unwrap();
    assert_eq!(
        stream
            .negotiated_application_protocol()
            .expect("localhost unreachable"),
        None
    );

    t.join().unwrap();
}

#[test]
fn test_external_alpn() {
    let creds = SchannelCred::builder()
        .acquire(Direction::Outbound)
        .unwrap();
    let stream = TcpStream::connect("google.com:443").unwrap();
    let stream = tls_stream::Builder::new()
        .request_application_protocols(&[b"h2"])
        .domain("google.com")
        .connect(creds, stream)
        .unwrap();
    assert_eq!(
        stream
            .negotiated_application_protocol()
            .expect("google.com unreachable"),
        Some(b"h2".to_vec())
    );
}

#[test]
fn test_alpn_list() {
    let raw_proto_alpn_list = b"\x02h2";
    // Little-endian bit representation of the expected `SEC_APPLICATION_PROTOCOL_LIST`.
    let proto_list = &[
        // `sspi::SecApplicationProtocolNegotiationExt_ALPN` equals 2.
        &[2, 0, 0, 0, raw_proto_alpn_list.len() as u8, 0] as &[u8],
        raw_proto_alpn_list,
    ]
    .concat();
    let full_alpn_list = [&[proto_list.len() as u8, 0, 0, 0] as &[u8], proto_list].concat();
    assert_eq!(
        &AlpnList::new(&[b"h2".to_vec()]) as &[u8],
        &full_alpn_list as &[u8]
    );

    let raw_proto_alpn_list = b"\x02h2\x08http/1.1";
    // Little-endian bit representation of the expected `SEC_APPLICATION_PROTOCOL_LIST`.
    let proto_list = &[
        // `sspi::SecApplicationProtocolNegotiationExt_ALPN` equals 2.
        &[2, 0, 0, 0, raw_proto_alpn_list.len() as u8, 0] as &[u8],
        raw_proto_alpn_list,
    ]
    .concat();
    let full_alpn_list = [&[proto_list.len() as u8, 0, 0, 0] as &[u8], proto_list].concat();
    assert_eq!(
        &AlpnList::new(&[b"h2".to_vec(), b"http/1.1".to_vec()]) as &[u8],
        &full_alpn_list as &[u8]
    );
}

/// This should reproduce renegotiation error on TLS1.3.
/// It also verifies the same works on TLS1.2 because why not.
#[test]
fn test_renegotiation_corruption() {
    // This did not reproduce with 2 MB so not sure how reliant this test is.
    let payload_size = 4 * 1024 * 1024;
    
    let mut protos = vec![Protocol::Tls12];
    if std::env::var("SCHANNEL_SKIP_TLS_13_TEST") != Ok("1".to_owned()) {
        protos.push(Protocol::Tls13);
    }

    for proto in protos {
        let mut data_to_send = vec![0u8; payload_size];
        let pattern = [0,1,2,3,4];
        for (i, byte) in data_to_send.iter_mut().enumerate() {
            *byte = pattern[i % pattern.len()];
        }

        let cert = match localhost_cert() {
            Some(cert) => cert,
            None => return,
        };

        // 1. Setup TCP on random port
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        // 2. Server Thread
        let server_handle = thread::spawn(move || {
            let (tcp_stream, _) = listener.accept().unwrap();
            tcp_stream.set_nonblocking(true).unwrap();

            let creds = SchannelCred::builder()
                .cert(cert)
                .enabled_protocols(&[proto])
                .acquire(Direction::Inbound)
                .unwrap();

            // Drive Handshake
            let mut res = tls_stream::Builder::new().accept(creds, tcp_stream);
            let mut stream = loop {
                match res {
                    Ok(s) => break s,
                    Err(crate::tls_stream::HandshakeError::Interrupted(mid)) => {
                        res = mid.handshake();
                    }
                    Err(e) => panic!("Server handshake failed: {:?}", e),
                }
            };

            // Server Read Loop
            let mut received = Vec::with_capacity(payload_size);
            let mut buf = [0u8; 16384];
            while received.len() < payload_size {
                match stream.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => received.extend_from_slice(&buf[..n]),
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::yield_now(),
                    Err(e) => panic!("Server read error: {:?}", e),
                }
            }
            received
        });

        // 3. Client Logic
        let tcp_stream = TcpStream::connect(addr).unwrap();
        tcp_stream.set_nonblocking(true).unwrap();

        let creds = SchannelCred::builder()
            .enabled_protocols(&[proto])
            .acquire(Direction::Outbound)
            .unwrap();

        // Drive Handshake
        let mut res = tls_stream::Builder::new()
            .domain("localhost")
            .connect(creds, tcp_stream);
        
        let mut client_tls = loop {
            match res {
                Ok(s) => break s,
                Err(crate::tls_stream::HandshakeError::Interrupted(mid)) => {
                    res = mid.handshake();
                }
                Err(e) => panic!("Client handshake failed: {:?}", e),
            }
        };

        // 4. The Interleaved Write/Read Loop
        let mut total_sent = 0;
        while total_sent < payload_size {
            let chunk = &data_to_send[total_sent..];
            match client_tls.write(chunk) {
                Ok(n) => total_sent += n,
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    // FORCE THE ISSUE: 
                    // While waiting for buffer space, try to read.
                    // This pulls in the NewSessionTicket and triggers SEC_I_RENEGOTIATE.
                    let mut dummy = [0u8; 1];
                    let _ = client_tls.read(&mut dummy);
                }
                Err(e) => panic!("Client write error: {:?}", e),
            }
        }

        let received_data = server_handle.join().expect("Server thread panicked");

        // 5. Validation
        assert_eq!(received_data.len(), payload_size, "{:?} Data length mismatch!", proto);
        let mismatch_count = received_data.iter()
            .zip(data_to_send.iter())
            .filter(|(a, b)| a != b)
            .count();

        // Calculate any difference in length as well
        let length_diff = (received_data.len() as i128 - data_to_send.len() as i128).abs();

        assert_eq!(mismatch_count, 0, "{:?} DATA CORRUPTION DETECTED: {} bytes do not match (Length diff: {})", proto, mismatch_count, length_diff);
    }
}
