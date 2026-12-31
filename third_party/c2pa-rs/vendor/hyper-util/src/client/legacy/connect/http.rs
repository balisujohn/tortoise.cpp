use std::error::Error as StdError;
use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::task::{self, Poll, ready};
use std::time::Duration;

use futures_util::future::Either;
use futures_util::stream::{FuturesUnordered, StreamExt as _};
use http::uri::{Scheme, Uri};
use pin_project_lite::pin_project;
use socket2::TcpKeepalive;
use tokio::net::TcpStream;
use tokio::time::{Instant, Sleep};
use tracing::{debug, trace, warn};

use super::dns::{self, GaiResolver, Resolve, resolve};
use super::{Connected, Connection};
use crate::rt::TokioIo;

/// A connector for the `http` scheme.
///
/// Performs DNS resolution in a thread pool, and then connects over TCP.
///
/// # Note
///
/// Sets the [`HttpInfo`](HttpInfo) value on responses, which includes
/// transport information such as the remote socket address used.
#[derive(Clone)]
pub struct HttpConnector<R = GaiResolver> {
    config: Arc<Config>,
    resolver: R,
}

/// Extra information about the transport when an HttpConnector is used.
///
/// # Example
///
/// ```
/// # fn doc(res: http::Response<()>) {
/// use hyper_util::client::legacy::connect::HttpInfo;
///
/// // res = http::Response
/// res
///     .extensions()
///     .get::<HttpInfo>()
///     .map(|info| {
///         println!("remote addr = {}", info.remote_addr());
///     });
/// # }
/// ```
///
/// # Note
///
/// If a different connector is used besides [`HttpConnector`](HttpConnector),
/// this value will not exist in the extensions. Consult that specific
/// connector to see what "extra" information it might provide to responses.
#[derive(Clone, Debug)]
pub struct HttpInfo {
    remote_addr: SocketAddr,
    local_addr: SocketAddr,
}

#[derive(Clone)]
struct Config {
    connect_timeout: Option<Duration>,
    enforce_http: bool,
    happy_eyeballs_timeout: Option<Duration>,
    linger: Option<Duration>,
    tcp_keepalive_config: TcpKeepaliveConfig,
    local_address_ipv4: Option<Ipv4Addr>,
    local_address_ipv6: Option<Ipv6Addr>,
    nodelay: bool,
    reuse_address: bool,
    send_buffer_size: Option<usize>,
    recv_buffer_size: Option<usize>,
    #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
    interface: Option<String>,
    #[cfg(any(
        target_os = "illumos",
        target_os = "ios",
        target_os = "macos",
        target_os = "solaris",
        target_os = "tvos",
        target_os = "visionos",
        target_os = "watchos",
    ))]
    interface: Option<std::ffi::CString>,
    #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
    mark: Option<u32>,
    #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
    tcp_user_timeout: Option<Duration>,
    /// RFC 8305: Delay between staggered connection attempts.
    /// When Some(_), enables RFC 8305 mode. When None (default), uses RFC 6555 mode.
    connection_attempt_delay: Option<Duration>,
    /// RFC 8305: Number of preferred family addresses before interleaving.
    /// Clamped to 0..=8 to prevent fallback family starvation.
    first_address_family_count: u8,
}

#[derive(Default, Debug, Clone, Copy)]
struct TcpKeepaliveConfig {
    time: Option<Duration>,
    interval: Option<Duration>,
    retries: Option<u32>,
}

impl TcpKeepaliveConfig {
    /// Converts into a `socket2::TcpKeealive` if there is any keep alive configuration.
    fn into_tcpkeepalive(self) -> Option<TcpKeepalive> {
        let mut dirty = false;
        let mut ka = TcpKeepalive::new();
        if let Some(time) = self.time {
            ka = ka.with_time(time);
            dirty = true
        }
        if let Some(interval) = self.interval {
            ka = Self::ka_with_interval(ka, interval, &mut dirty)
        };
        if let Some(retries) = self.retries {
            ka = Self::ka_with_retries(ka, retries, &mut dirty)
        };
        if dirty { Some(ka) } else { None }
    }

    #[cfg(
        // See https://docs.rs/socket2/0.5.8/src/socket2/lib.rs.html#511-525
        any(
            target_os = "android",
            target_os = "dragonfly",
            target_os = "freebsd",
            target_os = "fuchsia",
            target_os = "illumos",
            target_os = "ios",
            target_os = "visionos",
            target_os = "linux",
            target_os = "macos",
            target_os = "netbsd",
            target_os = "tvos",
            target_os = "watchos",
            target_os = "windows",
        )
    )]
    fn ka_with_interval(ka: TcpKeepalive, interval: Duration, dirty: &mut bool) -> TcpKeepalive {
        *dirty = true;
        ka.with_interval(interval)
    }

    #[cfg(not(
         // See https://docs.rs/socket2/0.5.8/src/socket2/lib.rs.html#511-525
        any(
            target_os = "android",
            target_os = "dragonfly",
            target_os = "freebsd",
            target_os = "fuchsia",
            target_os = "illumos",
            target_os = "ios",
            target_os = "visionos",
            target_os = "linux",
            target_os = "macos",
            target_os = "netbsd",
            target_os = "tvos",
            target_os = "watchos",
            target_os = "windows",
        )
    ))]
    fn ka_with_interval(ka: TcpKeepalive, _: Duration, _: &mut bool) -> TcpKeepalive {
        ka // no-op as keepalive interval is not supported on this platform
    }

    #[cfg(
        // See https://docs.rs/socket2/0.5.8/src/socket2/lib.rs.html#557-570
        any(
            target_os = "android",
            target_os = "dragonfly",
            target_os = "freebsd",
            target_os = "fuchsia",
            target_os = "illumos",
            target_os = "ios",
            target_os = "visionos",
            target_os = "linux",
            target_os = "macos",
            target_os = "netbsd",
            target_os = "tvos",
            target_os = "watchos",
        )
    )]
    fn ka_with_retries(ka: TcpKeepalive, retries: u32, dirty: &mut bool) -> TcpKeepalive {
        *dirty = true;
        ka.with_retries(retries)
    }

    #[cfg(not(
        // See https://docs.rs/socket2/0.5.8/src/socket2/lib.rs.html#557-570
        any(
            target_os = "android",
            target_os = "dragonfly",
            target_os = "freebsd",
            target_os = "fuchsia",
            target_os = "illumos",
            target_os = "ios",
            target_os = "visionos",
            target_os = "linux",
            target_os = "macos",
            target_os = "netbsd",
            target_os = "tvos",
            target_os = "watchos",
        )
    ))]
    fn ka_with_retries(ka: TcpKeepalive, _: u32, _: &mut bool) -> TcpKeepalive {
        ka // no-op as keepalive retries is not supported on this platform
    }
}

// ===== impl HttpConnector =====

impl HttpConnector {
    /// Construct a new HttpConnector.
    pub fn new() -> HttpConnector {
        HttpConnector::new_with_resolver(GaiResolver::new())
    }
}

impl<R> HttpConnector<R> {
    /// Construct a new HttpConnector.
    ///
    /// Takes a [`Resolver`](crate::client::legacy::connect::dns#resolvers-are-services) to handle DNS lookups.
    pub fn new_with_resolver(resolver: R) -> HttpConnector<R> {
        HttpConnector {
            config: Arc::new(Config {
                connect_timeout: None,
                enforce_http: true,
                happy_eyeballs_timeout: Some(Duration::from_millis(300)),
                linger: None,
                tcp_keepalive_config: TcpKeepaliveConfig::default(),
                local_address_ipv4: None,
                local_address_ipv6: None,
                nodelay: false,
                reuse_address: false,
                send_buffer_size: None,
                recv_buffer_size: None,
                #[cfg(any(
                    target_os = "android",
                    target_os = "fuchsia",
                    target_os = "illumos",
                    target_os = "ios",
                    target_os = "linux",
                    target_os = "macos",
                    target_os = "solaris",
                    target_os = "tvos",
                    target_os = "visionos",
                    target_os = "watchos",
                ))]
                interface: None,
                #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
                mark: None,
                #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
                tcp_user_timeout: None,
                connection_attempt_delay: None,
                first_address_family_count: 1,
            }),
            resolver,
        }
    }

    /// Option to enforce all `Uri`s have the `http` scheme.
    ///
    /// Enabled by default.
    #[inline]
    pub fn enforce_http(&mut self, is_enforced: bool) {
        self.config_mut().enforce_http = is_enforced;
    }

    /// Set that all sockets have `SO_KEEPALIVE` set with the supplied duration
    /// to remain idle before sending TCP keepalive probes.
    ///
    /// If `None`, keepalive is disabled.
    ///
    /// Default is `None`.
    #[inline]
    pub fn set_keepalive(&mut self, time: Option<Duration>) {
        self.config_mut().tcp_keepalive_config.time = time;
    }

    /// Set the duration between two successive TCP keepalive retransmissions,
    /// if acknowledgement to the previous keepalive transmission is not received.
    #[inline]
    pub fn set_keepalive_interval(&mut self, interval: Option<Duration>) {
        self.config_mut().tcp_keepalive_config.interval = interval;
    }

    /// Set the number of retransmissions to be carried out before declaring that remote end is not available.
    #[inline]
    pub fn set_keepalive_retries(&mut self, retries: Option<u32>) {
        self.config_mut().tcp_keepalive_config.retries = retries;
    }

    /// Sets the `SO_LINGER` duration for TCP sockets.
    ///
    /// Default is `None`, leaving the socket's linger option unchanged.
    ///
    /// A zero duration enables abortive close: closing the socket discards
    /// unsent data and resets the connection instead of closing it gracefully.
    /// A nonzero duration may block socket closure while pending data is sent,
    /// depending on the platform. This option does not close active connections.
    ///
    /// If the platform rejects the option, a warning is logged and the
    /// connection attempt continues.
    #[inline]
    pub fn set_linger(&mut self, linger: Option<Duration>) {
        self.config_mut().linger = linger;
    }

    /// Set that all sockets have `SO_NODELAY` set to the supplied value `nodelay`.
    ///
    /// Default is `false`.
    #[inline]
    pub fn set_nodelay(&mut self, nodelay: bool) {
        self.config_mut().nodelay = nodelay;
    }

    /// Sets the value of the SO_SNDBUF option on the socket.
    #[inline]
    pub fn set_send_buffer_size(&mut self, size: Option<usize>) {
        self.config_mut().send_buffer_size = size;
    }

    /// Sets the value of the SO_RCVBUF option on the socket.
    #[inline]
    pub fn set_recv_buffer_size(&mut self, size: Option<usize>) {
        self.config_mut().recv_buffer_size = size;
    }

    /// Set that all sockets are bound to the configured address before connection.
    ///
    /// If `None`, the sockets will not be bound.
    ///
    /// Default is `None`.
    #[inline]
    pub fn set_local_address(&mut self, addr: Option<IpAddr>) {
        let (v4, v6) = match addr {
            Some(IpAddr::V4(a)) => (Some(a), None),
            Some(IpAddr::V6(a)) => (None, Some(a)),
            _ => (None, None),
        };

        let cfg = self.config_mut();

        cfg.local_address_ipv4 = v4;
        cfg.local_address_ipv6 = v6;
    }

    /// Set that all sockets are bound to the configured IPv4 or IPv6 address (depending on host's
    /// preferences) before connection.
    #[inline]
    pub fn set_local_addresses(&mut self, addr_ipv4: Ipv4Addr, addr_ipv6: Ipv6Addr) {
        let cfg = self.config_mut();

        cfg.local_address_ipv4 = Some(addr_ipv4);
        cfg.local_address_ipv6 = Some(addr_ipv6);
    }

    /// Set the connect timeout.
    ///
    /// If a domain resolves to multiple IP addresses, the timeout will be
    /// evenly divided across them.
    ///
    /// If [`set_connection_attempt_delay`] enables RFC 8305 mode, the timeout
    /// is not divided. It is a deadline for all connection attempts together.
    ///
    /// Default is `None`.
    ///
    /// [`set_connection_attempt_delay`]: Self::set_connection_attempt_delay
    #[inline]
    pub fn set_connect_timeout(&mut self, dur: Option<Duration>) {
        self.config_mut().connect_timeout = dur;
    }

    /// Set timeout for [RFC 6555 (Happy Eyeballs)][RFC 6555] algorithm.
    ///
    /// If hostname resolves to both IPv4 and IPv6 addresses and connection
    /// cannot be established using preferred address family before timeout
    /// elapses, then connector will in parallel attempt connection using other
    /// address family.
    ///
    /// If `None`, parallel connection attempts are disabled.
    ///
    /// Default is 300 milliseconds.
    ///
    /// [RFC 6555]: https://tools.ietf.org/html/rfc6555
    #[inline]
    pub fn set_happy_eyeballs_timeout(&mut self, dur: Option<Duration>) {
        self.config_mut().happy_eyeballs_timeout = dur;
    }

    /// Set the delay between connection attempts for [RFC 8305 (Happy Eyeballs v2)][RFC 8305].
    ///
    /// When set to `Some(duration)`, enables RFC 8305 mode:
    /// - Addresses are interleaved by family (IPv6, IPv4, IPv6, IPv4, ...)
    /// - New connection attempts start every `duration`, also between
    ///   addresses of the same family
    /// - If an attempt fails, the next attempt starts without waiting for
    ///   the rest of `duration`
    /// - Multiple connections race in parallel
    /// - The connect timeout applies to all attempts together
    ///
    /// When `None` (default), uses RFC 6555 behavior with `happy_eyeballs_timeout`.
    ///
    /// Recommended value is `Some(Duration::from_millis(250))` per RFC 8305.
    /// Values below 10ms are clamped to 10ms per RFC 8305 Section 5.
    ///
    /// [RFC 8305]: https://tools.ietf.org/html/rfc8305
    #[inline]
    pub fn set_connection_attempt_delay(&mut self, dur: Option<Duration>) {
        self.config_mut().connection_attempt_delay = dur.map(|d| d.max(Duration::from_millis(10)));
    }

    /// Set the number of addresses from the preferred family to try before interleaving.
    ///
    /// This controls how many addresses from the preferred family (determined by
    /// the first resolved address) are attempted before interleaving with the
    /// fallback family.
    ///
    /// - `1` (default): `[v6_1, v4_1, v6_2, v4_2, ...]`
    /// - `2`: `[v6_1, v6_2, v4_1, v6_3, v4_2, ...]`
    /// - `0`: Immediately interleave starting with fallback family
    ///
    /// Values above 8 are clamped to 8 to prevent fallback family starvation.
    ///
    /// Only takes effect when RFC 8305 mode is enabled via [`set_connection_attempt_delay`].
    ///
    /// [`set_connection_attempt_delay`]: Self::set_connection_attempt_delay
    #[inline]
    pub fn set_first_address_family_count(&mut self, count: u8) {
        self.config_mut().first_address_family_count = count.min(8);
    }

    /// Set that all socket have `SO_REUSEADDR` set to the supplied value `reuse_address`.
    ///
    /// Default is `false`.
    #[inline]
    pub fn set_reuse_address(&mut self, reuse_address: bool) -> &mut Self {
        self.config_mut().reuse_address = reuse_address;
        self
    }

    /// Sets the name of the interface to bind sockets produced by this
    /// connector.
    ///
    /// On Linux, this sets the `SO_BINDTODEVICE` option on this socket (see
    /// [`man 7 socket`] for details). On macOS (and macOS-derived systems like
    /// iOS), illumos, and Solaris, this will instead use the `IP_BOUND_IF`
    /// socket option (see [`man 7p ip`]).
    ///
    /// If a socket is bound to an interface, only packets received from that particular
    /// interface are processed by the socket. Note that this only works for some socket
    /// types, particularly `AF_INET`` sockets.
    ///
    /// On Linux it can be used to specify a [VRF], but the binary needs
    /// to either have `CAP_NET_RAW` or to be run as root.
    ///
    /// This function is only available on the following operating systems:
    /// - Linux, including Android
    /// - Fuchsia
    /// - illumos and Solaris
    /// - macOS, iOS, visionOS, watchOS, and tvOS
    ///
    /// [VRF]: https://www.kernel.org/doc/Documentation/networking/vrf.txt
    /// [`man 7 socket`]: https://man7.org/linux/man-pages/man7/socket.7.html
    /// [`man 7p ip`]: https://docs.oracle.com/cd/E86824_01/html/E54777/ip-7p.html
    #[cfg(any(
        target_os = "android",
        target_os = "fuchsia",
        target_os = "illumos",
        target_os = "ios",
        target_os = "linux",
        target_os = "macos",
        target_os = "solaris",
        target_os = "tvos",
        target_os = "visionos",
        target_os = "watchos",
    ))]
    #[inline]
    pub fn set_interface<S: Into<String>>(&mut self, interface: S) -> &mut Self {
        let interface = interface.into();
        #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
        {
            self.config_mut().interface = Some(interface);
        }
        #[cfg(not(any(target_os = "android", target_os = "fuchsia", target_os = "linux")))]
        {
            let interface = std::ffi::CString::new(interface)
                .expect("interface name should not have nulls in it");
            self.config_mut().interface = Some(interface);
        }
        self
    }

    /// Sets the mark on sockets produced by this connector.
    ///
    /// This sets the `SO_MARK` option on the socket (see [`man 7 socket`]
    /// for details). The mark can be matched by policy routing rules and
    /// packet filters.
    ///
    /// Setting the mark requires the binary to either have `CAP_NET_ADMIN`
    /// or to be run as root.
    ///
    /// This function is only available on the following operating systems:
    /// - Linux, including Android
    /// - Fuchsia
    ///
    /// [`man 7 socket`]: https://man7.org/linux/man-pages/man7/socket.7.html
    #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
    #[inline]
    pub fn set_mark(&mut self, mark: Option<u32>) {
        self.config_mut().mark = mark;
    }

    /// Sets the value of the TCP_USER_TIMEOUT option on the socket.
    #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
    #[inline]
    pub fn set_tcp_user_timeout(&mut self, time: Option<Duration>) {
        self.config_mut().tcp_user_timeout = time;
    }

    // private

    fn config_mut(&mut self) -> &mut Config {
        // If the are HttpConnector clones, this will clone the inner
        // config. So mutating the config won't ever affect previous
        // clones.
        Arc::make_mut(&mut self.config)
    }
}

static INVALID_NOT_HTTP: &str = "invalid URL, scheme is not http";
static INVALID_MISSING_SCHEME: &str = "invalid URL, scheme is missing";
static INVALID_MISSING_HOST: &str = "invalid URL, host is missing";

// R: Debug required for now to allow adding it to debug output later...
impl<R: fmt::Debug> fmt::Debug for HttpConnector<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpConnector").finish()
    }
}

impl<R> tower_service::Service<Uri> for HttpConnector<R>
where
    R: Resolve + Clone + Send + Sync + 'static,
    R::Future: Send,
{
    type Response = TokioIo<TcpStream>;
    type Error = ConnectError;
    type Future = HttpConnecting<R>;

    fn poll_ready(&mut self, cx: &mut task::Context<'_>) -> Poll<Result<(), Self::Error>> {
        ready!(self.resolver.poll_ready(cx)).map_err(ConnectError::dns)?;
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, dst: Uri) -> Self::Future {
        let mut self_ = self.clone();
        HttpConnecting {
            fut: Box::pin(async move { self_.call_async(dst).await }),
            _marker: PhantomData,
        }
    }
}

fn get_host_port<'u>(config: &Config, dst: &'u Uri) -> Result<(&'u str, u16), ConnectError> {
    trace!(
        "Http::connect; scheme={:?}, host={:?}, port={:?}",
        dst.scheme(),
        dst.host(),
        dst.port(),
    );

    if config.enforce_http {
        if dst.scheme() != Some(&Scheme::HTTP) {
            return Err(ConnectError {
                msg: INVALID_NOT_HTTP,
                addr: None,
                cause: None,
            });
        }
    } else if dst.scheme().is_none() {
        return Err(ConnectError {
            msg: INVALID_MISSING_SCHEME,
            addr: None,
            cause: None,
        });
    }

    let host = match dst.host() {
        Some(s) => s,
        None => {
            return Err(ConnectError {
                msg: INVALID_MISSING_HOST,
                addr: None,
                cause: None,
            });
        }
    };
    let port = match dst.port() {
        Some(port) => port.as_u16(),
        None => {
            if dst.scheme() == Some(&Scheme::HTTPS) {
                443
            } else {
                80
            }
        }
    };

    Ok((host, port))
}

impl<R> HttpConnector<R>
where
    R: Resolve,
{
    async fn call_async(&mut self, dst: Uri) -> Result<TokioIo<TcpStream>, ConnectError> {
        let config = &self.config;

        let (host, port) = get_host_port(config, &dst)?;
        let host = crate::client::strip_ipv6_brackets(host);

        // If the host is already an IP addr (v4 or v6),
        // skip resolving the dns and start connecting right away.
        let addrs = if let Some(addrs) = dns::SocketAddrs::try_parse(host, port) {
            addrs
        } else {
            let addrs = resolve(&mut self.resolver, dns::Name::new(host.into()))
                .await
                .map_err(ConnectError::dns)?;
            let addrs = addrs
                .map(|mut addr| {
                    set_port(&mut addr, port, dst.port().is_some());

                    addr
                })
                .collect();
            dns::SocketAddrs::new(addrs)
        };

        let c = ConnectingTcp::new(addrs, config);

        let sock = c.connect().await?;

        if let Err(e) = sock.set_nodelay(config.nodelay) {
            warn!("tcp set_nodelay error: {}", e);
        }

        Ok(TokioIo::new(sock))
    }
}

impl Connection for TcpStream {
    fn connected(&self) -> Connected {
        let connected = Connected::new();
        if let (Ok(remote_addr), Ok(local_addr)) = (self.peer_addr(), self.local_addr()) {
            connected.extra(HttpInfo {
                remote_addr,
                local_addr,
            })
        } else {
            connected
        }
    }
}

#[cfg(unix)]
impl Connection for tokio::net::UnixStream {
    fn connected(&self) -> Connected {
        Connected::new()
    }
}

#[cfg(windows)]
impl Connection for tokio::net::windows::named_pipe::NamedPipeClient {
    fn connected(&self) -> Connected {
        Connected::new()
    }
}

// Implement `Connection` for generic `TokioIo<T>` so that external crates can
// implement their own `HttpConnector` with `TokioIo<CustomTcpStream>`.
impl<T> Connection for TokioIo<T>
where
    T: Connection,
{
    fn connected(&self) -> Connected {
        self.inner().connected()
    }
}

impl HttpInfo {
    /// Get the remote address of the transport used.
    pub fn remote_addr(&self) -> SocketAddr {
        self.remote_addr
    }

    /// Get the local address of the transport used.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }
}

pin_project! {
    // Not publicly exported (so missing_docs doesn't trigger).
    //
    // We return this `Future` instead of the `Pin<Box<dyn Future>>` directly
    // so that users don't rely on it fitting in a `Pin<Box<dyn Future>>` slot
    // (and thus we can change the type in the future).
    #[must_use = "futures do nothing unless polled"]
    #[allow(missing_debug_implementations)]
    pub struct HttpConnecting<R> {
        #[pin]
        fut: BoxConnecting,
        _marker: PhantomData<R>,
    }
}

type ConnectResult = Result<TokioIo<TcpStream>, ConnectError>;
type BoxConnecting = Pin<Box<dyn Future<Output = ConnectResult> + Send>>;

impl<R: Resolve> Future for HttpConnecting<R> {
    type Output = ConnectResult;

    fn poll(self: Pin<&mut Self>, cx: &mut task::Context<'_>) -> Poll<Self::Output> {
        self.project().fut.poll(cx)
    }
}

// Not publicly exported (so missing_docs doesn't trigger).
pub struct ConnectError {
    msg: &'static str,
    addr: Option<SocketAddr>,
    cause: Option<Box<dyn StdError + Send + Sync>>,
}

impl ConnectError {
    fn new<E>(msg: &'static str, cause: E) -> ConnectError
    where
        E: Into<Box<dyn StdError + Send + Sync>>,
    {
        ConnectError {
            msg,
            addr: None,
            cause: Some(cause.into()),
        }
    }

    fn dns<E>(cause: E) -> ConnectError
    where
        E: Into<Box<dyn StdError + Send + Sync>>,
    {
        ConnectError::new("dns error", cause)
    }

    fn m<E>(msg: &'static str) -> impl FnOnce(E) -> ConnectError
    where
        E: Into<Box<dyn StdError + Send + Sync>>,
    {
        move |cause| ConnectError::new(msg, cause)
    }
}

impl fmt::Debug for ConnectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut b = f.debug_tuple("ConnectError");
        b.field(&self.msg);
        if let Some(ref addr) = self.addr {
            b.field(addr);
        }
        if let Some(ref cause) = self.cause {
            b.field(cause);
        }
        b.finish()
    }
}

impl fmt::Display for ConnectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.msg)
    }
}

impl StdError for ConnectError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.cause.as_ref().map(|e| &**e as _)
    }
}

/// Connection state machine that supports both RFC 6555 and RFC 8305 modes.
enum ConnectingTcp<'a> {
    /// RFC 6555 mode: preferred/fallback with single delay
    V1 {
        preferred: ConnectingTcpRemote,
        fallback: Option<ConnectingTcpFallback>,
        config: &'a Config,
    },
    /// RFC 8305 mode: interleaved addresses with staggered attempts
    V2(ConnectingTcpV2<'a>),
}

impl<'a> ConnectingTcp<'a> {
    fn new(remote_addrs: dns::SocketAddrs, config: &'a Config) -> Self {
        // Use RFC 8305 mode if connection_attempt_delay is set
        if let Some(delay) = config.connection_attempt_delay {
            return ConnectingTcp::V2(ConnectingTcpV2::new(remote_addrs, delay, config));
        }

        // Otherwise use RFC 6555 mode (unchanged behavior)
        if let Some(fallback_timeout) = config.happy_eyeballs_timeout {
            let (preferred_addrs, fallback_addrs) = remote_addrs
                .split_by_preference(config.local_address_ipv4, config.local_address_ipv6);
            if fallback_addrs.is_empty() {
                return ConnectingTcp::V1 {
                    preferred: ConnectingTcpRemote::new(preferred_addrs, config.connect_timeout),
                    fallback: None,
                    config,
                };
            }

            ConnectingTcp::V1 {
                preferred: ConnectingTcpRemote::new(preferred_addrs, config.connect_timeout),
                fallback: Some(ConnectingTcpFallback {
                    delay: tokio::time::sleep(fallback_timeout),
                    remote: ConnectingTcpRemote::new(fallback_addrs, config.connect_timeout),
                }),
                config,
            }
        } else {
            ConnectingTcp::V1 {
                preferred: ConnectingTcpRemote::new(
                    remote_addrs.filter_by_local_address(
                        config.local_address_ipv4,
                        config.local_address_ipv6,
                    ),
                    config.connect_timeout,
                ),
                fallback: None,
                config,
            }
        }
    }
}

/// RFC 8305 Section 5: a new connection attempt must not start within
/// 10 milliseconds of the previous attempt.
const MIN_CONNECTION_ATTEMPT_DELAY: Duration = Duration::from_millis(10);

/// RFC 8305 (Happy Eyeballs v2) staggered connection state machine.
struct ConnectingTcpV2<'a> {
    addresses: dns::InterleavedAddrs,
    total_addrs: usize,
    connection_attempt_delay: Duration,
    config: &'a Config,
}

type BoxTcpConnecting = Pin<Box<dyn Future<Output = Result<TcpStream, ConnectError>> + Send>>;

impl<'a> ConnectingTcpV2<'a> {
    fn new(
        remote_addrs: dns::SocketAddrs,
        connection_attempt_delay: Duration,
        config: &'a Config,
    ) -> Self {
        let addresses = remote_addrs
            .filter_by_local_address(config.local_address_ipv4, config.local_address_ipv6)
            .interleave_by_family(config.first_address_family_count as usize);
        let total_addrs = addresses.len();

        Self {
            addresses,
            total_addrs,
            connection_attempt_delay,
            config,
        }
    }

    /// Races the connection attempts and returns the first stream that connects.
    ///
    /// A new attempt starts each time the connection attempt delay elapses.
    /// If an attempt fails, the next attempt starts without waiting for the
    /// rest of the delay. The connect timeout is a deadline for the whole race,
    /// so every attempt can run until that deadline.
    async fn connect(mut self) -> Result<TcpStream, ConnectError> {
        let deadline = self.config.connect_timeout.map(|t| Instant::now() + t);
        let mut attempts = FuturesUnordered::new();
        let mut next_attempt = pin!(tokio::time::sleep(Duration::ZERO));
        let mut last_attempt_started = Instant::now();
        let mut first_error = None;

        std::future::poll_fn(|cx| {
            loop {
                while let Poll::Ready(Some(result)) = attempts.poll_next_unpin(cx) {
                    match result {
                        Ok(stream) => return Poll::Ready(Ok(stream)),
                        Err(e) => {
                            trace!(error = ?e, "connect error");
                            first_error.get_or_insert(e);
                            // Do not wait for the rest of the delay after a failure.
                            let earliest = last_attempt_started + MIN_CONNECTION_ATTEMPT_DELAY;
                            if earliest < next_attempt.deadline() {
                                next_attempt.as_mut().reset(earliest);
                            }
                        }
                    }
                }

                if self.addresses.len() > 0 && next_attempt.as_mut().poll(cx).is_ready() {
                    let now = Instant::now();
                    let remaining = deadline.map(|d| d.saturating_duration_since(now));
                    if remaining == Some(Duration::ZERO) {
                        // The connect timeout elapsed. Do not start more attempts.
                        self.addresses.by_ref().for_each(drop);
                        first_error.get_or_insert_with(|| {
                            ConnectError::new(
                                "tcp connect error",
                                io::Error::new(io::ErrorKind::TimedOut, "connect timed out"),
                            )
                        });
                        continue;
                    }

                    let delay = match self.start_attempt(remaining) {
                        Ok(attempt) => {
                            attempts.push(attempt);
                            self.connection_attempt_delay
                        }
                        Err(e) => {
                            trace!(error = ?e, "connect error");
                            first_error.get_or_insert(e);
                            MIN_CONNECTION_ATTEMPT_DELAY
                        }
                    };
                    last_attempt_started = now;
                    next_attempt.as_mut().reset(now + delay);
                    continue;
                }

                if attempts.is_empty() && self.addresses.len() == 0 {
                    return Poll::Ready(Err(first_error.take().unwrap_or_else(|| {
                        ConnectError::new(
                            "tcp connect error",
                            io::Error::new(io::ErrorKind::NotConnected, "Network unreachable"),
                        )
                    })));
                }

                return Poll::Pending;
            }
        })
        .await
    }

    /// Starts a connection attempt to the next address.
    ///
    /// The caller makes sure that at least one address is left.
    fn start_attempt(
        &mut self,
        connect_timeout: Option<Duration>,
    ) -> Result<BoxTcpConnecting, ConnectError> {
        let addr = self.addresses.next().expect("an address is left");
        debug!(
            attempt = self.total_addrs - self.addresses.len(),
            total_addrs = self.total_addrs,
            %addr,
            "Happy Eyeballs v2: starting connection",
        );

        let with_addr = move |mut e: ConnectError| {
            e.addr = Some(addr);
            e
        };
        let attempt = connect(&addr, self.config, connect_timeout).map_err(with_addr)?;
        Ok(Box::pin(async move { attempt.await.map_err(with_addr) }))
    }
}

struct ConnectingTcpFallback {
    delay: Sleep,
    remote: ConnectingTcpRemote,
}

struct ConnectingTcpRemote {
    addrs: dns::SocketAddrs,
    connect_timeout: Option<Duration>,
}

impl ConnectingTcpRemote {
    fn new(addrs: dns::SocketAddrs, connect_timeout: Option<Duration>) -> Self {
        let connect_timeout = connect_timeout.and_then(|t| t.checked_div(addrs.len() as u32));

        Self {
            addrs,
            connect_timeout,
        }
    }
}

impl ConnectingTcpRemote {
    async fn connect(&mut self, config: &Config) -> Result<TcpStream, ConnectError> {
        let mut err = None;
        for addr in &mut self.addrs {
            debug!("connecting to {}", addr);
            match connect(&addr, config, self.connect_timeout)?.await {
                Ok(tcp) => {
                    debug!("connected to {}", addr);
                    return Ok(tcp);
                }
                Err(mut e) => {
                    trace!("connect error for {}: {:?}", addr, e);
                    e.addr = Some(addr);
                    // only return the first error, we assume it's the most relevant
                    if err.is_none() {
                        err = Some(e);
                    }
                }
            }
        }

        match err {
            Some(e) => Err(e),
            None => Err(ConnectError::new(
                "tcp connect error",
                std::io::Error::new(std::io::ErrorKind::NotConnected, "Network unreachable"),
            )),
        }
    }
}

fn bind_local_address(
    socket: &socket2::Socket,
    dst_addr: &SocketAddr,
    local_addr_ipv4: &Option<Ipv4Addr>,
    local_addr_ipv6: &Option<Ipv6Addr>,
) -> io::Result<()> {
    match (*dst_addr, local_addr_ipv4, local_addr_ipv6) {
        (SocketAddr::V4(_), Some(addr), _) => {
            socket.bind(&SocketAddr::new((*addr).into(), 0).into())?;
        }
        (SocketAddr::V6(_), _, Some(addr)) => {
            socket.bind(&SocketAddr::new((*addr).into(), 0).into())?;
        }
        _ => {
            if cfg!(windows) {
                // Windows requires a socket be bound before calling connect
                let any: SocketAddr = match *dst_addr {
                    SocketAddr::V4(_) => ([0, 0, 0, 0], 0).into(),
                    SocketAddr::V6(_) => ([0, 0, 0, 0, 0, 0, 0, 0], 0).into(),
                };
                socket.bind(&any.into())?;
            }
        }
    }

    Ok(())
}

fn connect(
    addr: &SocketAddr,
    config: &Config,
    connect_timeout: Option<Duration>,
) -> Result<impl Future<Output = Result<TcpStream, ConnectError>> + use<>, ConnectError> {
    // TODO(eliza): if Tokio's `TcpSocket` gains support for setting the
    // keepalive timeout, it would be nice to use that instead of socket2,
    // and avoid the unsafe `into_raw_fd`/`from_raw_fd` dance...
    use socket2::{Domain, Protocol, Socket, Type};

    let domain = Domain::for_address(*addr);
    let socket = Socket::new(domain, Type::STREAM, Some(Protocol::TCP))
        .map_err(ConnectError::m("tcp open error"))?;

    if let Some(linger) = config.linger {
        if let Err(e) = socket.set_linger(Some(linger)) {
            warn!("tcp set_linger error: {}", e);
        }
    }

    // When constructing a Tokio `TcpSocket` from a raw fd/socket, the user is
    // responsible for ensuring O_NONBLOCK is set.
    socket
        .set_nonblocking(true)
        .map_err(ConnectError::m("tcp set_nonblocking error"))?;

    if let Some(tcp_keepalive) = &config.tcp_keepalive_config.into_tcpkeepalive() {
        if let Err(e) = socket.set_tcp_keepalive(tcp_keepalive) {
            warn!("tcp set_keepalive error: {}", e);
        }
    }

    // That this only works for some socket types, particularly AF_INET sockets.
    #[cfg(any(
        target_os = "android",
        target_os = "fuchsia",
        target_os = "illumos",
        target_os = "ios",
        target_os = "linux",
        target_os = "macos",
        target_os = "solaris",
        target_os = "tvos",
        target_os = "visionos",
        target_os = "watchos",
    ))]
    if let Some(interface) = &config.interface {
        // On Linux-like systems, set the interface to bind using
        // `SO_BINDTODEVICE`.
        #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
        socket
            .bind_device(Some(interface.as_bytes()))
            .map_err(ConnectError::m("tcp bind interface error"))?;

        // On macOS-like and Solaris-like systems, we instead use `IP_BOUND_IF`.
        // This socket option desires an integer index for the interface, so we
        // must first determine the index of the requested interface name using
        // `if_nametoindex`.
        #[cfg(any(
            target_os = "illumos",
            target_os = "ios",
            target_os = "macos",
            target_os = "solaris",
            target_os = "tvos",
            target_os = "visionos",
            target_os = "watchos",
        ))]
        {
            let idx = unsafe { libc::if_nametoindex(interface.as_ptr()) };
            let idx = std::num::NonZeroU32::new(idx).ok_or_else(|| {
                // If the index is 0, check errno and return an I/O error.
                ConnectError::new(
                    "error converting interface name to index",
                    io::Error::last_os_error(),
                )
            })?;
            // Different setsockopt calls are necessary depending on whether the
            // address is IPv4 or IPv6.
            match addr {
                SocketAddr::V4(_) => socket.bind_device_by_index_v4(Some(idx)),
                SocketAddr::V6(_) => socket.bind_device_by_index_v6(Some(idx)),
            }
            .map_err(ConnectError::m("tcp bind interface error"))?;
        }
    }

    // On Linux-like systems, set the packet mark using `SO_MARK`.
    #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
    if let Some(mark) = config.mark {
        socket
            .set_mark(mark)
            .map_err(ConnectError::m("tcp set_mark error"))?;
    }

    #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
    if let Some(tcp_user_timeout) = &config.tcp_user_timeout {
        if let Err(e) = socket.set_tcp_user_timeout(Some(*tcp_user_timeout)) {
            warn!("tcp set_tcp_user_timeout error: {}", e);
        }
    }

    bind_local_address(
        &socket,
        addr,
        &config.local_address_ipv4,
        &config.local_address_ipv6,
    )
    .map_err(ConnectError::m("tcp bind local error"))?;

    // Convert the `Socket` to a Tokio `TcpSocket`.
    let socket = tokio::net::TcpSocket::from_std_stream(socket.into());

    if config.reuse_address {
        if let Err(e) = socket.set_reuseaddr(true) {
            warn!("tcp set_reuse_address error: {}", e);
        }
    }

    if let Some(size) = config.send_buffer_size {
        if let Err(e) = socket.set_send_buffer_size(size.try_into().unwrap_or(u32::MAX)) {
            warn!("tcp set_buffer_size error: {}", e);
        }
    }

    if let Some(size) = config.recv_buffer_size {
        if let Err(e) = socket.set_recv_buffer_size(size.try_into().unwrap_or(u32::MAX)) {
            warn!("tcp set_recv_buffer_size error: {}", e);
        }
    }

    let connect = socket.connect(*addr);
    Ok(async move {
        match connect_timeout {
            Some(dur) => match tokio::time::timeout(dur, connect).await {
                Ok(Ok(s)) => Ok(s),
                Ok(Err(e)) => Err(e),
                Err(e) => Err(io::Error::new(io::ErrorKind::TimedOut, e)),
            },
            None => connect.await,
        }
        .map_err(ConnectError::m("tcp connect error"))
    })
}

impl ConnectingTcp<'_> {
    async fn connect(self) -> Result<TcpStream, ConnectError> {
        match self {
            ConnectingTcp::V1 {
                mut preferred,
                fallback,
                config,
            } => match fallback {
                None => preferred.connect(config).await,
                Some(mut fallback) => {
                    let preferred_fut = pin!(preferred.connect(config));
                    let fallback_fut = pin!(fallback.remote.connect(config));
                    let fallback_delay = pin!(fallback.delay);

                    let (result, future) =
                        match futures_util::future::select(preferred_fut, fallback_delay).await {
                            Either::Left((result, _fallback_delay)) => {
                                (result, Either::Right(fallback_fut))
                            }
                            Either::Right(((), preferred_fut)) => {
                                // Delay is done, start polling both the preferred and the fallback
                                futures_util::future::select(preferred_fut, fallback_fut)
                                    .await
                                    .factor_first()
                            }
                        };

                    if result.is_err() {
                        // Fallback to the remaining future (could be preferred or fallback)
                        // if we get an error
                        future.await
                    } else {
                        result
                    }
                }
            },
            ConnectingTcp::V2(v2) => v2.connect().await,
        }
    }
}

/// Respect explicit ports in the URI, if none, either
/// keep non `0` ports resolved from a custom dns resolver,
/// or use the default port for the scheme.
fn set_port(addr: &mut SocketAddr, host_port: u16, explicit: bool) {
    if explicit || addr.port() == 0 {
        addr.set_port(host_port)
    };
}

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;

    use ::http::Uri;

    use crate::client::legacy::connect::http::TcpKeepaliveConfig;

    use super::super::sealed::{Connect, ConnectSvc};
    use super::{ConnectingTcp, HttpConnector, dns};

    use super::set_port;

    async fn connect<C>(
        connector: C,
        dst: Uri,
    ) -> Result<<C::_Svc as ConnectSvc>::Connection, <C::_Svc as ConnectSvc>::Error>
    where
        C: Connect,
    {
        connector.connect(super::super::sealed::Internal, dst).await
    }

    #[tokio::test]
    async fn test_errors_enforce_http() {
        let dst = "https://example.domain/foo/bar?baz".parse().unwrap();
        let connector = HttpConnector::new();

        let err = connect(connector, dst).await.unwrap_err();
        assert_eq!(&*err.msg, super::INVALID_NOT_HTTP);
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn get_local_ips() -> (Option<std::net::Ipv4Addr>, Option<std::net::Ipv6Addr>) {
        use std::net::{IpAddr, TcpListener};

        let mut ip_v4 = None;
        let mut ip_v6 = None;

        let ips = pnet_datalink::interfaces()
            .into_iter()
            .flat_map(|i| i.ips.into_iter().map(|n| n.ip()));

        for ip in ips {
            match ip {
                IpAddr::V4(ip) if TcpListener::bind((ip, 0)).is_ok() => ip_v4 = Some(ip),
                IpAddr::V6(ip) if TcpListener::bind((ip, 0)).is_ok() => ip_v6 = Some(ip),
                _ => (),
            }

            if ip_v4.is_some() && ip_v6.is_some() {
                break;
            }
        }

        (ip_v4, ip_v6)
    }

    #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
    fn default_interface() -> Option<String> {
        pnet_datalink::interfaces()
            .iter()
            .find(|e| e.is_up() && !e.is_loopback() && !e.ips.is_empty())
            .map(|e| e.name.clone())
    }

    #[tokio::test]
    async fn test_errors_missing_scheme() {
        let dst = "example.domain".parse().unwrap();
        let mut connector = HttpConnector::new();
        connector.enforce_http(false);

        let err = connect(connector, dst).await.unwrap_err();
        assert_eq!(&*err.msg, super::INVALID_MISSING_SCHEME);
    }

    // NOTE: pnet crate that we use in this test doesn't compile on Windows
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[cfg_attr(miri, ignore)]
    #[tokio::test]
    async fn local_address() {
        use std::net::{IpAddr, TcpListener};

        let (bind_ip_v4, bind_ip_v6) = get_local_ips();
        let server4 = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = server4.local_addr().unwrap().port();
        let server6 = TcpListener::bind(format!("[::1]:{port}")).unwrap();

        let assert_client_ip = |dst: String, server: TcpListener, expected_ip: IpAddr| async move {
            let mut connector = HttpConnector::new();

            match (bind_ip_v4, bind_ip_v6) {
                (Some(v4), Some(v6)) => connector.set_local_addresses(v4, v6),
                (Some(v4), None) => connector.set_local_address(Some(v4.into())),
                (None, Some(v6)) => connector.set_local_address(Some(v6.into())),
                _ => unreachable!(),
            }

            connect(connector, dst.parse().unwrap()).await.unwrap();

            let (_, client_addr) = server.accept().unwrap();

            assert_eq!(client_addr.ip(), expected_ip);
        };

        if let Some(ip) = bind_ip_v4 {
            assert_client_ip(format!("http://127.0.0.1:{port}"), server4, ip.into()).await;
        }

        if let Some(ip) = bind_ip_v6 {
            assert_client_ip(format!("http://[::1]:{port}"), server6, ip.into()).await;
        }
    }

    #[tokio::test]
    async fn local_address_filters_incompatible_remote_addrs_without_happy_eyeballs() {
        use std::net::TcpListener;

        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = server.local_addr().unwrap().port();

        let mut connector = HttpConnector::new();
        connector.set_local_address(Some("::1".parse().unwrap()));
        connector.set_happy_eyeballs_timeout(None);

        let err = connect(
            connector,
            format!("http://127.0.0.1:{port}").parse().unwrap(),
        )
        .await
        .unwrap_err();
        assert_eq!(&*err.msg, "tcp connect error");
    }

    #[tokio::test]
    async fn local_address_filters_incompatible_remote_addrs_with_happy_eyeballs_v2() {
        use std::net::TcpListener;

        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = server.local_addr().unwrap().port();

        let mut connector = HttpConnector::new();
        connector.set_local_address(Some("::1".parse().unwrap()));
        connector.set_connection_attempt_delay(Some(Duration::from_millis(250)));

        let err = connect(
            connector,
            format!("http://127.0.0.1:{port}").parse().unwrap(),
        )
        .await
        .unwrap_err();
        assert_eq!(&*err.msg, "tcp connect error");
    }

    // NOTE: pnet crate that we use in this test doesn't compile on Windows
    #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
    #[tokio::test]
    #[ignore = "setting `SO_BINDTODEVICE` requires the `CAP_NET_RAW` capability (works when running as root)"]
    async fn interface() {
        use socket2::{Domain, Protocol, Socket, Type};
        use std::net::TcpListener;

        let interface: Option<String> = default_interface();

        let server4 = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = server4.local_addr().unwrap().port();

        let server6 = TcpListener::bind(format!("[::1]:{port}")).unwrap();

        let assert_interface_name =
            |dst: String,
             server: TcpListener,
             bind_iface: Option<String>,
             expected_interface: Option<String>| async move {
                let mut connector = HttpConnector::new();
                if let Some(iface) = bind_iface {
                    connector.set_interface(iface);
                }

                connect(connector, dst.parse().unwrap()).await.unwrap();
                let domain = Domain::for_address(server.local_addr().unwrap());
                let socket = Socket::new(domain, Type::STREAM, Some(Protocol::TCP)).unwrap();

                assert_eq!(
                    socket.device().unwrap().as_deref(),
                    expected_interface.as_deref().map(|val| val.as_bytes())
                );
            };

        assert_interface_name(
            format!("http://127.0.0.1:{port}"),
            server4,
            interface.clone(),
            interface.clone(),
        )
        .await;
        assert_interface_name(
            format!("http://[::1]:{port}"),
            server6,
            interface.clone(),
            interface.clone(),
        )
        .await;
    }

    use std::time::Duration;

    #[test]
    fn no_tcp_keepalive_config() {
        assert!(TcpKeepaliveConfig::default().into_tcpkeepalive().is_none());
    }

    #[test]
    fn tcp_keepalive_time_config() {
        let kac = TcpKeepaliveConfig {
            time: Some(Duration::from_secs(60)),
            ..Default::default()
        };
        if let Some(tcp_keepalive) = kac.into_tcpkeepalive() {
            assert!(format!("{tcp_keepalive:?}").contains("time: Some(60s)"));
        } else {
            panic!("test failed");
        }
    }

    #[cfg(not(any(target_os = "openbsd", target_os = "redox", target_os = "solaris")))]
    #[test]
    fn tcp_keepalive_interval_config() {
        let kac = TcpKeepaliveConfig {
            interval: Some(Duration::from_secs(1)),
            ..Default::default()
        };
        if let Some(tcp_keepalive) = kac.into_tcpkeepalive() {
            assert!(format!("{tcp_keepalive:?}").contains("interval: Some(1s)"));
        } else {
            panic!("test failed");
        }
    }

    #[cfg(not(any(
        target_os = "openbsd",
        target_os = "redox",
        target_os = "solaris",
        target_os = "windows"
    )))]
    #[test]
    fn tcp_keepalive_retries_config() {
        let kac = TcpKeepaliveConfig {
            retries: Some(3),
            ..Default::default()
        };
        if let Some(tcp_keepalive) = kac.into_tcpkeepalive() {
            assert!(format!("{tcp_keepalive:?}").contains("retries: Some(3)"));
        } else {
            panic!("test failed");
        }
    }

    #[test]
    fn test_set_port() {
        // Respect explicit ports no matter what the resolved port is.
        let mut addr = SocketAddr::from(([0, 0, 0, 0], 6881));
        set_port(&mut addr, 42, true);
        assert_eq!(addr.port(), 42);

        // Ignore default  host port, and use the socket port instead.
        let mut addr = SocketAddr::from(([0, 0, 0, 0], 6881));
        set_port(&mut addr, 443, false);
        assert_eq!(addr.port(), 6881);

        // Use the default port if the resolved port is `0`.
        let mut addr = SocketAddr::from(([0, 0, 0, 0], 0));
        set_port(&mut addr, 443, false);
        assert_eq!(addr.port(), 443);
    }

    #[test]
    fn test_connection_attempt_delay_default() {
        let connector = HttpConnector::new();
        let connecting_tcp = ConnectingTcp::new(dns::SocketAddrs::new(vec![]), &connector.config);
        // Default should be Happy Eyeballs v1 for backward compatibility
        assert!(matches!(connecting_tcp, ConnectingTcp::V1 { .. }));
    }

    #[test]
    fn test_set_connection_attempt_delay() {
        let mut connector = HttpConnector::new();
        connector.set_connection_attempt_delay(Some(Duration::from_millis(250)));
        let connecting_tcp = ConnectingTcp::new(dns::SocketAddrs::new(vec![]), &connector.config);
        // Setting connection_attempt_delay should use Happy Eyeballs v2
        assert!(matches!(connecting_tcp, ConnectingTcp::V2 { .. }));
    }

    #[test]
    fn test_connection_attempt_delay_clamped_to_10ms() {
        let mut connector = HttpConnector::new();

        // Setting 0ms should clamp to 10ms per RFC 8305
        connector.set_connection_attempt_delay(Some(Duration::from_millis(0)));
        assert_eq!(
            connector.config.connection_attempt_delay,
            Some(Duration::from_millis(10))
        );

        // Setting 5ms should clamp to 10ms
        connector.set_connection_attempt_delay(Some(Duration::from_millis(5)));
        assert_eq!(
            connector.config.connection_attempt_delay,
            Some(Duration::from_millis(10))
        );

        // Setting 100ms should stay 100ms
        connector.set_connection_attempt_delay(Some(Duration::from_millis(100)));
        assert_eq!(
            connector.config.connection_attempt_delay,
            Some(Duration::from_millis(100))
        );

        // Setting None should stay None
        connector.set_connection_attempt_delay(None);
        assert!(connector.config.connection_attempt_delay.is_none());
    }

    #[test]
    fn test_first_address_family_count_clamped() {
        let mut connector = HttpConnector::new();

        // Setting 100 should clamp to 8
        connector.set_first_address_family_count(100);
        assert_eq!(connector.config.first_address_family_count, 8);

        // Setting 0 should stay 0
        connector.set_first_address_family_count(0);
        assert_eq!(connector.config.first_address_family_count, 0);
    }

    #[test]
    fn test_happy_eyeballs_timeout_still_works() {
        let mut connector = HttpConnector::new();
        connector.set_happy_eyeballs_timeout(Some(Duration::from_millis(500)));

        assert_eq!(
            connector.config.happy_eyeballs_timeout,
            Some(Duration::from_millis(500))
        );
    }

    /// Returns true if Happy Eyeballs v2 tests can run on this system.
    /// Checks: IPv4 localhost bindable, IPv6 available, RFC 6666 prefix routable.
    fn can_run_happy_eyeballs_v2_test() -> bool {
        use std::net::{SocketAddr, TcpListener, TcpStream};

        // Check IPv4 localhost
        if TcpListener::bind("127.0.0.1:0").is_err() {
            eprintln!("IPv4 localhost not bindable");
            return false;
        }

        // Check IPv6 localhost
        if TcpListener::bind("[::1]:0").is_err() {
            eprintln!("IPv6 localhost not bindable");
            return false;
        }

        // Check RFC 6666 discard prefix is routable (connection should timeout, not "no route")
        let addr: SocketAddr = "[100::1]:80".parse().unwrap();
        match TcpStream::connect_timeout(&addr, Duration::from_millis(100)) {
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => true, // Good - routable but blackholed
            Err(e) if e.kind() == std::io::ErrorKind::NetworkUnreachable => {
                // No route
                eprintln!("No route to RFC 6666 discard prefix");
                false
            }
            _ => true, // Other errors (connection refused, etc.) - assume routable
        }
    }

    /// Returns true if a connection to the RFC 6666 discard prefix times out.
    ///
    /// Some networks reject the connection at once instead of dropping the
    /// packets. Tests that need an address that never answers must check this.
    fn discard_prefix_is_silent() -> bool {
        let addr: std::net::SocketAddr = "[100::1]:80".parse().unwrap();
        match std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(100)) {
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => true,
            result => {
                eprintln!("RFC 6666 discard prefix is not silent: {result:?}");
                false
            }
        }
    }

    #[cfg_attr(miri, ignore)]
    #[tokio::test]
    async fn test_happy_eyeballs_v2_staggered_fallback() {
        use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

        if !can_run_happy_eyeballs_v2_test() {
            eprintln!(
                "Skipping test_happy_eyeballs_v2_staggered_fallback: network requirements not met"
            );
            return;
        }

        let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = server.local_addr().unwrap().port();

        let _handle = tokio_util::task::AbortOnDropHandle::new(tokio::spawn(async move {
            let _ = server.accept().await;
        }));

        let addrs = vec![
            // Blackhole IPv6 address (will timeout)
            SocketAddr::new(IpAddr::V6(Ipv6Addr::new(0x100, 0, 0, 0, 0, 0, 0, 1)), port),
            // IPv4 localhost (will succeed)
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port),
        ];

        let mut http_connector = HttpConnector::new();
        http_connector.set_connection_attempt_delay(Some(Duration::from_millis(250)));

        let connecting =
            super::ConnectingTcp::new(dns::SocketAddrs::new(addrs), &http_connector.config);
        assert!(matches!(connecting, super::ConnectingTcp::V2 { .. }));
        let result = connecting.connect().await;
        assert_eq!(
            result.unwrap().peer_addr().unwrap(),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)
        );
    }

    #[cfg_attr(miri, ignore)]
    #[tokio::test]
    async fn test_happy_eyeballs_v2_immediate_success() {
        use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

        if !can_run_happy_eyeballs_v2_test() {
            eprintln!(
                "Skipping test_happy_eyeballs_v2_immediate_success: network requirements not met"
            );
            return;
        }

        let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = server.local_addr().unwrap().port();
        let _handle = tokio_util::task::AbortOnDropHandle::new(tokio::spawn(async move {
            let _ = server.accept().await;
        }));

        // IPv4 first (will succeed immediately) - no stagger delay needed
        let addrs = vec![
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port),
            SocketAddr::new(IpAddr::V6(Ipv6Addr::new(0x100, 0, 0, 0, 0, 0, 0, 1)), port),
        ];

        let mut http_connector = HttpConnector::new();
        http_connector.set_connection_attempt_delay(Some(Duration::from_millis(250)));

        let connecting =
            super::ConnectingTcp::new(dns::SocketAddrs::new(addrs), &http_connector.config);
        assert!(matches!(connecting, super::ConnectingTcp::V2 { .. }));
        let result = connecting.connect().await;
        assert_eq!(
            result.unwrap().peer_addr().unwrap(),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)
        );
    }

    #[cfg_attr(miri, ignore)]
    #[tokio::test]
    async fn test_happy_eyeballs_v2_timeout() {
        use std::net::{IpAddr, Ipv6Addr, SocketAddr};

        if !can_run_happy_eyeballs_v2_test() {
            eprintln!("Skipping test_happy_eyeballs_v2_timeout: network requirements not met");
            return;
        }

        // All blackhole IPv6 addresses (will timeout)
        let addrs = vec![
            SocketAddr::new(IpAddr::V6(Ipv6Addr::new(0x100, 0, 0, 0, 0, 0, 0, 1)), 4242),
            SocketAddr::new(IpAddr::V6(Ipv6Addr::new(0x100, 0, 0, 0, 0, 0, 0, 2)), 4242),
            SocketAddr::new(IpAddr::V6(Ipv6Addr::new(0x100, 0, 0, 0, 0, 0, 0, 3)), 4242),
        ];

        let mut http_connector = HttpConnector::new();
        http_connector.set_connection_attempt_delay(Some(Duration::from_millis(250)));
        http_connector.set_connect_timeout(Some(Duration::from_secs(2)));

        let connecting =
            super::ConnectingTcp::new(dns::SocketAddrs::new(addrs), &http_connector.config);
        assert!(matches!(connecting, super::ConnectingTcp::V2 { .. }));
        let result = connecting.connect().await;
        assert_eq!(result.unwrap_err().msg, "tcp connect error");
    }

    /// A silent address must not delay the next address of the same family
    /// by its share of the connect timeout (RFC 8305 Section 5).
    #[cfg_attr(miri, ignore)]
    #[tokio::test]
    async fn test_happy_eyeballs_v2_staggers_within_family() {
        use std::net::{IpAddr, Ipv6Addr, SocketAddr};
        use std::time::Instant;

        if !can_run_happy_eyeballs_v2_test() || !discard_prefix_is_silent() {
            eprintln!(
                "Skipping test_happy_eyeballs_v2_staggers_within_family: network requirements not met"
            );
            return;
        }

        let server = tokio::net::TcpListener::bind("[::1]:0").await.unwrap();
        let port = server.local_addr().unwrap().port();
        let _handle = tokio_util::task::AbortOnDropHandle::new(tokio::spawn(async move {
            loop {
                let _ = server.accept().await;
            }
        }));

        let silent = SocketAddr::new(IpAddr::V6(Ipv6Addr::new(0x100, 0, 0, 0, 0, 0, 0, 1)), port);
        let local = SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), port);

        for connect_timeout in [Duration::from_secs(2), Duration::from_secs(8)] {
            let mut http_connector = HttpConnector::new();
            http_connector.set_connection_attempt_delay(Some(Duration::from_millis(250)));
            http_connector.set_connect_timeout(Some(connect_timeout));

            let connecting = super::ConnectingTcp::new(
                dns::SocketAddrs::new(vec![silent, local]),
                &http_connector.config,
            );
            let start = Instant::now();
            let stream = connecting.connect().await.unwrap();
            let elapsed = start.elapsed();

            assert_eq!(stream.peer_addr().unwrap(), local);
            // RFC 6555 mode needs half of the connect timeout (1 s and 4 s) here.
            assert!(
                elapsed < Duration::from_millis(900),
                "connect_timeout {connect_timeout:?}: connected after {elapsed:?}"
            );
        }
    }

    /// If an attempt fails while others are in flight, the next attempt
    /// starts without waiting for the rest of the connection attempt delay.
    #[cfg_attr(miri, ignore)]
    // Windows retries the SYN after a reset, so a refused connection to a
    // closed local port does not fail at once.
    #[cfg_attr(windows, ignore = "a refused connection is slow to fail on Windows")]
    #[tokio::test]
    async fn test_happy_eyeballs_v2_failed_attempt_starts_next() {
        use std::net::{IpAddr, Ipv6Addr, SocketAddr};
        use std::time::Instant;

        if !can_run_happy_eyeballs_v2_test() || !discard_prefix_is_silent() {
            eprintln!(
                "Skipping test_happy_eyeballs_v2_failed_attempt_starts_next: network requirements not met"
            );
            return;
        }

        let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let open = server.local_addr().unwrap();
        let _handle = tokio_util::task::AbortOnDropHandle::new(tokio::spawn(async move {
            let _ = server.accept().await;
        }));
        let closed = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();

        let silent = SocketAddr::new(IpAddr::V6(Ipv6Addr::new(0x100, 0, 0, 0, 0, 0, 0, 1)), 80);

        let mut http_connector = HttpConnector::new();
        http_connector.set_connection_attempt_delay(Some(Duration::from_secs(1)));

        // Attempt order: silent (t = 0), closed (t = 1 s, refused), open.
        let connecting = super::ConnectingTcp::new(
            dns::SocketAddrs::new(vec![silent, closed, open]),
            &http_connector.config,
        );
        let start = Instant::now();
        let stream = connecting.connect().await.unwrap();
        let elapsed = start.elapsed();

        assert_eq!(stream.peer_addr().unwrap(), open);
        // Waiting for the full delay after the refused attempt takes 2 s.
        assert!(
            elapsed < Duration::from_millis(1600),
            "connected after {elapsed:?}"
        );
    }

    /// The connect timeout is a deadline for all attempts together. It is not
    /// divided across the addresses.
    #[cfg_attr(miri, ignore)]
    #[tokio::test]
    async fn test_happy_eyeballs_v2_connect_timeout_is_overall_deadline() {
        use std::net::{IpAddr, Ipv6Addr, SocketAddr};
        use std::time::Instant;

        if !can_run_happy_eyeballs_v2_test() || !discard_prefix_is_silent() {
            eprintln!(
                "Skipping test_happy_eyeballs_v2_connect_timeout_is_overall_deadline: network requirements not met"
            );
            return;
        }

        let addrs = (1..=4)
            .map(|i| SocketAddr::new(IpAddr::V6(Ipv6Addr::new(0x100, 0, 0, 0, 0, 0, 0, i)), 80))
            .collect();

        let mut http_connector = HttpConnector::new();
        http_connector.set_connection_attempt_delay(Some(Duration::from_millis(100)));
        http_connector.set_connect_timeout(Some(Duration::from_secs(1)));

        let connecting =
            super::ConnectingTcp::new(dns::SocketAddrs::new(addrs), &http_connector.config);
        let start = Instant::now();
        let err = connecting.connect().await.unwrap_err();
        let elapsed = start.elapsed();

        assert_eq!(err.msg, "tcp connect error");
        // With a divided timeout (250 ms each), the last attempt ends at 550 ms.
        assert!(
            elapsed >= Duration::from_millis(900) && elapsed < Duration::from_millis(1500),
            "failed after {elapsed:?}"
        );
    }
}
