use std::borrow::Cow;
use std::{fmt, mem};

use http::uri::Scheme;
use http::{HeaderMap, HeaderName, HeaderValue, Method, Request, Uri, Version, header};

use crate::Error;
use crate::body::{BodyWriter, parse_content_length_value};
use crate::client::rawheaders::HeaderCasing;
use crate::ext::HeaderIterExt;
use crate::ext::{MethodExt, SchemeExt};

/// `Request` with amends.
///
/// The user provides the `Request<()>`, which we consider an immutable object.
/// When executing a request there are a couple of changes/overrides required to
/// that immutable object. The `AmendedRequest` encapsulates the original request
/// and the amends.
///
/// The expected amends are:
///
/// 1.  Cookie headers. Cookie jar functionality is out of scope, but the
///     `headers from such a jar should be possible to add.
/// 2.  `Host` header. Taken from the Request URI unless already set.
/// 3.  `Content-Type` header. The actual request body handling is out of scope,
///     but an implementation must be able to autodetect the content type for a given body
///     and provide that on the request.
/// 4.  `Content-Length` header. When sending non chunked transfer bodies (and not HTTP/1.0
///     which closes the connection).
/// 5.  `Transfer-Encoding: chunked` header when the content length for a body is unknown.
/// 6.  `Content-Encoding` header to indicate on-the-wire compression. The compression itself
///     is out of scope, but the user must be able to set it.
/// 7.  `User-Agent` header.
/// 8.  `Accept` header.
///
pub(crate) struct AmendedRequest {
    request: Request<()>,
    headers: Vec<(HeaderName, HeaderValue)>,
}

enum AllHeaders<N, R> {
    Normal(N),
    Raw(R),
}

impl<N, R> Iterator for AllHeaders<N, R>
where
    N: Iterator,
    R: Iterator<Item = N::Item>,
{
    type Item = N::Item;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            AllHeaders::Normal(headers) => headers.next(),
            AllHeaders::Raw(headers) => headers.next(),
        }
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        match self {
            AllHeaders::Normal(headers) => headers.nth(n),
            AllHeaders::Raw(headers) => headers.nth(n),
        }
    }
}

impl AmendedRequest {
    pub fn new(request: Request<()>) -> Self {
        AmendedRequest {
            request,
            headers: vec![],
        }
    }

    pub fn take_request(&mut self) -> Request<()> {
        let empty = Request::new(());
        mem::replace(&mut self.request, empty)
    }

    pub fn uri(&self) -> &Uri {
        self.request.uri()
    }

    pub fn prelude(&self, absolute_form: bool) -> (&Method, impl fmt::Display + '_, Version) {
        let r = &self.request;

        let target = if r.method() == Method::CONNECT {
            // unwrap allowed as previous code returns error if no authority exists for CONNECT request
            self.uri().authority().unwrap().as_str()
        } else {
            self.uri()
                .path_and_query()
                .map(|p| p.as_str())
                .unwrap_or("/")
        };

        let origin = if absolute_form && r.method() != Method::CONNECT {
            self.absolute_form_origin()
        } else {
            None
        };

        (r.method(), RequestTarget { origin, target }, r.version())
    }

    /// The `scheme://host[:port]` to put before the path for an absolute-form
    /// request target.
    ///
    /// Returns `None` when the URI has no scheme or host.
    fn absolute_form_origin(&self) -> Option<AbsoluteFormOrigin<'_>> {
        let uri = self.uri();
        let scheme = uri.scheme()?;
        // Not authority(): the userinfo must not end up in the request line.
        let host = uri.host()?;
        let port = uri.port_u16().filter(|p| Some(*p) != scheme.default_port());

        Some(AbsoluteFormOrigin { scheme, host, port })
    }

    pub fn set_header<K, V>(&mut self, name: K, value: V) -> Result<(), Error>
    where
        HeaderName: TryFrom<K>,
        <HeaderName as TryFrom<K>>::Error: Into<http::Error>,
        HeaderValue: TryFrom<V>,
        <HeaderValue as TryFrom<V>>::Error: Into<http::Error>,
    {
        let name = <HeaderName as TryFrom<K>>::try_from(name)
            .map_err(Into::into)
            .map_err(|e| Error::BadHeader(e.to_string()))?;
        let value = <HeaderValue as TryFrom<V>>::try_from(value)
            .map_err(Into::into)
            .map_err(|e| Error::BadHeader(e.to_string()))?;
        self.headers.push((name, value));
        Ok(())
    }

    pub fn original_request_headers(&self) -> &HeaderMap {
        self.request.headers()
    }

    pub fn headers(&self) -> impl Iterator<Item = (&HeaderName, &HeaderValue)> {
        self.headers
            .iter()
            .map(|v| (&v.0, &v.1))
            .chain(self.request.headers().iter())
    }

    /// Iterate over all headers with the name casing used for transmission.
    pub fn all_headers(&self) -> impl Iterator<Item = (&str, &HeaderValue)> {
        let Some(casing) = self.request.extensions().get::<HeaderCasing>() else {
            return AllHeaders::Normal(self.headers().map(|(name, value)| (name.as_str(), value)));
        };
        AllHeaders::Raw(
            self.headers
                .iter()
                .map(|(name, value)| (name.as_str(), value))
                .chain(self.request.headers().keys().flat_map(move |name| {
                    self.request
                        .headers()
                        .get_all(name)
                        .iter()
                        .enumerate()
                        .map(move |(index, value)| (casing.get(name, index), value))
                })),
        )
    }

    fn headers_get_all(&self, key: HeaderName) -> impl Iterator<Item = &HeaderValue> {
        self.headers()
            .filter(move |(k, _)| *k == key)
            .map(|(_, v)| v)
    }

    fn headers_get(&self, key: HeaderName) -> Option<&HeaderValue> {
        self.headers_get_all(key).next()
    }

    pub fn headers_len(&self) -> usize {
        self.headers().count()
    }

    #[cfg(test)]
    pub fn headers_vec(&self) -> Vec<(&str, &str)> {
        self.headers()
            // unwrap here is ok because the tests using this method should
            // only use header values representable as utf-8.
            // If we want to test non-utf8 header values, use .headers()
            // iterator instead.
            .map(|(k, v)| (k.as_str(), v.to_str().unwrap()))
            .collect()
    }

    pub fn method(&self) -> &Method {
        self.request.method()
    }

    pub(crate) fn version(&self) -> Version {
        self.request.version()
    }

    pub fn new_uri_from_location(&self, location: &str) -> Result<Uri, Error> {
        let base = self.uri().clone();
        join(base, location)
    }

    pub fn analyze(
        &self,
        wanted_mode: BodyWriter,
        allow_non_standard_methods: bool,
    ) -> Result<RequestInfo, Error> {
        let v = self.request.version();
        let m = self.method();

        if !allow_non_standard_methods {
            m.verify_version(v)?;
        }

        let count_host = self.headers_get_all(header::HOST).count();
        if count_host > 1 {
            return Err(Error::TooManyHostHeaders);
        }

        let count_len = self.headers_get_all(header::CONTENT_LENGTH).count();
        if count_len > 1 {
            return Err(Error::TooManyContentLengthHeaders);
        }

        let mut req_host_header = false;
        if let Some(h) = self.headers_get(header::HOST) {
            h.to_str().map_err(|_| Error::BadHostHeader)?;
            req_host_header = true;
        }

        let mut req_auth_header = false;
        if let Some(h) = self.headers_get(header::AUTHORIZATION) {
            h.to_str().map_err(|_| Error::BadAuthorizationHeader)?;
            req_auth_header = true;
        }

        // We control what we send: a single header line holding a single
        // number. A comma separated list must not reach the wire.
        let content_length = self
            .headers_get(header::CONTENT_LENGTH)
            .map(|h| parse_content_length_value(h.as_bytes()))
            .transpose()?;

        let has_chunked = self.headers().has(header::TRANSFER_ENCODING, "chunked");

        // https://www.rfc-editor.org/rfc/rfc9112#section-6.1
        // A sender MUST NOT send a Content-Length header field in any message
        // that contains a Transfer-Encoding header field.
        if has_chunked && content_length.is_some() {
            return Err(Error::ConflictingBodyHeaders);
        }

        let req_body_header = has_chunked || content_length.is_some();

        let body_mode = if has_chunked {
            BodyWriter::new_chunked()
        } else if let Some(n) = content_length {
            BodyWriter::new_sized(n)
        } else {
            wanted_mode
        };

        Ok(RequestInfo {
            body_mode,
            req_host_header,
            req_auth_header,
            req_body_header,
        })
    }
}

fn join(base: Uri, location: &str) -> Result<Uri, Error> {
    if location.is_empty() {
        return Err(Error::BadLocationHeader(location.to_string()));
    }

    let invalid = || Error::BadLocationHeader(location.to_string());
    let reference = location.split('#').next().unwrap();
    let reference = encode_location(reference);

    // Network-path references inherit only the scheme.
    let absolute = if reference.starts_with("//") {
        let scheme = base.scheme().ok_or_else(invalid)?;
        let uri = format!("{scheme}:{reference}")
            .parse::<Uri>()
            .map_err(|_| invalid())?;
        Some(uri)
    } else {
        reference
            .parse::<Uri>()
            .ok()
            .filter(|uri| uri.scheme().is_some())
    };

    // Only repair the path and query. Use http::Uri's parsed suffix to
    // verify that escaping left the scheme and authority untouched.
    if let (Some(uri), Cow::Owned(encoded)) = (&absolute, &reference) {
        let target = uri.path_and_query().ok_or_else(invalid)?;
        let prefix = encoded.strip_suffix(target.as_str()).unwrap_or(encoded);
        if !location.starts_with(prefix) {
            return Err(invalid());
        }
    }

    let (path, query) = match &absolute {
        Some(uri) => (uri.path(), uri.query()),
        None => reference
            .split_once('?')
            .map_or((reference.as_ref(), None), |(p, q)| (p, Some(q))),
    };

    // A colon in the first relative segment indicates an unsupported or malformed scheme.
    if path.split('/').next().unwrap().contains(':') {
        return Err(invalid());
    }

    let base_path = if base.path().is_empty() {
        "/"
    } else {
        base.path()
    };
    let mut target = if path.is_empty() && query.is_some() {
        base_path.to_owned()
    } else {
        // Like curl, a fragment alone resolves to the base directory.
        join_path(base_path, path)
    };
    if let Some(query) = query {
        target.push('?');
        target.push_str(query);
    }

    let mut parts = absolute.unwrap_or(base).into_parts();
    parts.path_and_query = Some(target.parse().map_err(|_| invalid())?);
    Uri::from_parts(parts).map_err(|_| invalid())
}

// Like curl, escape raw bytes and distinguish path spaces from query spaces.
// Also escape punctuation that http::Uri rejects. Leave existing escapes alone.
fn encode_location(location: &str) -> Cow<'_, str> {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let needs_escape = |b: u8| matches!(b, b' ' | b'"' | b'<' | b'>' | b'`' | 0x80..);
    let count = location.bytes().filter(|&b| needs_escape(b)).count();
    if count == 0 {
        return Cow::Borrowed(location);
    }

    let mut encoded = String::with_capacity(location.len() + 2 * count);
    let mut in_query = false;
    for b in location.bytes() {
        if in_query && b == b' ' {
            encoded.push('+');
        } else if needs_escape(b) {
            encoded.push('%');
            encoded.push(HEX[(b >> 4) as usize] as char);
            encoded.push(HEX[(b & 15) as usize] as char);
        } else {
            in_query |= b == b'?';
            encoded.push(b as char);
        }
    }
    Cow::Owned(encoded)
}

fn join_path(base_path: &str, path: &str) -> String {
    let (directory, relative) = match path.strip_prefix('/') {
        Some(rooted) => ("", rooted),
        None => (base_path.rsplit_once('/').map_or("", |(dir, _)| dir), path),
    };
    let mut segments: Vec<_> = directory.split('/').collect();

    for segment in relative.split('/') {
        match segment {
            "." => {}
            ".." => {
                // Parent references stop at the root.
                if segments.len() > 1 {
                    segments.pop();
                }
            }
            _ => segments.push(segment),
        }
    }

    if matches!(relative.rsplit('/').next(), Some("." | "..")) {
        segments.push("");
    }
    segments.join("/")
}

pub(crate) struct RequestInfo {
    pub body_mode: BodyWriter,
    pub req_host_header: bool,
    pub req_auth_header: bool,
    pub req_body_header: bool,
}

struct RequestTarget<'a> {
    origin: Option<AbsoluteFormOrigin<'a>>,
    target: &'a str,
}

impl fmt::Display for RequestTarget<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(origin) = &self.origin {
            write!(f, "{origin}")?;
        }
        if self.target.starts_with('?') {
            f.write_str("/")?;
        }
        f.write_str(self.target)
    }
}

/// Scheme, host and port that start an absolute-form request target.
struct AbsoluteFormOrigin<'a> {
    scheme: &'a Scheme,
    host: &'a str,
    port: Option<u16>,
}

impl fmt::Display for AbsoluteFormOrigin<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // host() keeps the brackets of an IPv6 address.
        write!(f, "{}://{}", self.scheme, self.host)?;
        if let Some(port) = self.port {
            write!(f, ":{}", port)?;
        }
        Ok(())
    }
}

impl fmt::Debug for AmendedRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AmendedRequest")
            .field("method", &self.request.method())
            .field("headers", &self.headers)
            .finish()
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn join_things() {
        let uri: Uri = "foo.html".parse().unwrap();
        println!("{:?}", uri.into_parts());
    }

    #[test]
    fn join_absolute_uri() {
        let base: Uri = "https://example.com/a/b".parse().unwrap();
        let uri = join(base, "http://other.example.com/c").unwrap();
        assert_eq!(uri, "http://other.example.com/c");
    }

    #[test]
    fn join_root_relative_path() {
        let base: Uri = "https://example.com/a/b".parse().unwrap();
        let uri = join(base, "/c").unwrap();
        assert_eq!(uri, "https://example.com/c");
    }

    #[test]
    fn join_relative_path() {
        let base: Uri = "https://example.com/a/b".parse().unwrap();
        let uri = join(base, "c/d").unwrap();
        assert_eq!(uri, "https://example.com/a/c/d");
    }

    #[test]
    fn join_network_path_reference() {
        // https://github.com/algesten/ureq/issues/1196
        let base: Uri = "https://www.wikidata.org/wiki/Special:EntityData/Q2"
            .parse()
            .unwrap();
        let uri = join(base, "//www.wikidata.org/wiki/Special:EntityData/Q2.ttl").unwrap();
        assert_eq!(
            uri,
            "https://www.wikidata.org/wiki/Special:EntityData/Q2.ttl"
        );
    }

    #[test]
    fn join_network_path_reference_keeps_base_scheme() {
        let base: Uri = "http://example.com/a/b".parse().unwrap();
        let uri = join(base, "//other.example.com/c").unwrap();
        assert_eq!(uri, "http://other.example.com/c");
    }

    #[test]
    fn join_network_path_reference_keeps_authority_details() {
        let base: Uri = "https://example.com/x".parse().unwrap();
        let uri = join(base, "//other.example.com:8443/y?q=1").unwrap();
        assert_eq!(uri, "https://other.example.com:8443/y?q=1");
    }

    #[test]
    fn join_query_empty_and_fragments() {
        let base: Uri = "https://example.com/a/b?old=1".parse().unwrap();
        assert_eq!(
            join(base.clone(), "").unwrap_err(),
            Error::BadLocationHeader(String::new())
        );
        for (location, expected) in [
            ("?page=2", "https://example.com/a/b?page=2"),
            ("?", "https://example.com/a/b?"),
            ("#section", "https://example.com/a/"),
            ("?page=2#section", "https://example.com/a/b?page=2"),
            ("/c#section", "https://example.com/c"),
            ("/x/../y", "https://example.com/y"),
            ("//other.example.com/c#s", "https://other.example.com/c"),
            ("http://other.example.com/c#s", "http://other.example.com/c"),
            (
                "login?next=/x/../y/.#s",
                "https://example.com/a/login?next=/x/../y/.",
            ),
            (
                "//other.test:8080/a/../b?q=/x/../y#f",
                "https://other.test:8080/b?q=/x/../y",
            ),
            ("http://other.test/a/./b?x=1#f", "http://other.test/a/b?x=1"),
            ("//other.test?x=1", "https://other.test/?x=1"),
            ("http://other.test?x=1", "http://other.test/?x=1"),
            ("./foo:bar", "https://example.com/a/foo:bar"),
        ] {
            assert_eq!(
                join(base.clone(), location).unwrap(),
                expected,
                "{location}"
            );
        }
    }

    #[test]
    fn already_encoded_location_is_borrowed() {
        let location = "/My%20caf%C3%A9?q=a+b";
        assert!(matches!(encode_location(location), Cow::Borrowed(_)));
    }

    #[test]
    fn join_encodes_location() {
        let base: Uri = "https://a.test/start".parse().unwrap();
        for (location, expected) in [
            ("/My report.pdf", "https://a.test/My%20report.pdf"),
            ("/search?q=my report", "https://a.test/search?q=my+report"),
            ("/café?q=ü", "https://a.test/caf%C3%A9?q=%C3%BC"),
            ("https://b.test/日本", "https://b.test/%E6%97%A5%E6%9C%AC"),
            ("//b.test/é", "https://b.test/%C3%A9"),
            ("//[::1]/a b", "https://[::1]/a%20b"),
            ("https://[::1]?q=a b", "https://[::1]/?q=a+b"),
            ("/a\"<b>`", "https://a.test/a%22%3Cb%3E%60"),
            // What is encoded already stays as it is.
            (
                "/My%20caf%C3%A9?q=a+b",
                "https://a.test/My%20caf%C3%A9?q=a+b",
            ),
            ("/a b?q=a+b c#ignored", "https://a.test/a%20b?q=a+b+c"),
            ("//b.test?q=a b", "https://b.test/?q=a+b"),
            ("/a//b c", "https://a.test/a//b%20c"),
            (
                "/?next=https://b.test/a b",
                "https://a.test/?next=https://b.test/a+b",
            ),
            ("/start# é", "https://a.test/start"),
        ] {
            assert_eq!(
                join(base.clone(), location).unwrap(),
                expected,
                "{location}"
            );
        }

        for bad in [
            "https://é.test/",
            "https://b c.test/",
            "https://[2001: db8::1]/",
            "//[2001: db8::1]/a b",
            "https://[2001: db8::1]",
        ] {
            assert_eq!(
                join(base.clone(), bad).unwrap_err(),
                Error::BadLocationHeader(bad.to_string())
            );
        }
    }

    #[test]
    fn join_parent_at_root() {
        let base: Uri = "https://a.test/start".parse().unwrap();
        for location in ["/../y", "/x/../../y"] {
            assert_eq!(join(base.clone(), location).unwrap(), "https://a.test/y");
        }
    }

    #[test]
    fn join_dot_segments_with_authority() {
        let base: Uri = "https://a.test/start".parse().unwrap();
        for location in ["//b.test/x/../y", "https://b.test/x/../y"] {
            assert_eq!(join(base.clone(), location).unwrap(), "https://b.test/y");
        }
    }

    #[test]
    fn join_bare_dot_segments_and_empty_base_path() {
        for (base, location, expected) in [
            ("https://example.com/a", ".", "https://example.com/"),
            ("https://example.com/a/b", "..", "https://example.com/"),
            ("https://example.com/a/b/c", ".", "https://example.com/a/b/"),
            ("https://example.com/a/b/c", "..", "https://example.com/a/"),
            ("https://example.com/a/b", "c/.", "https://example.com/a/c/"),
            ("https://example.com/a/b", "c/..", "https://example.com/a/"),
            ("http://example.com?q=1", "bar", "http://example.com/bar"),
            ("http://example.com?q=1", "#top", "http://example.com/"),
        ] {
            let base: Uri = base.parse().unwrap();
            assert_eq!(join(base, location).unwrap(), expected, "{location}");
        }

        let base: Uri = "https://example.com/a/b".parse().unwrap();
        for bad in ["http://", "http:/foo", "mailto:user@example.com", ":foo"] {
            assert_eq!(
                join(base.clone(), bad).unwrap_err(),
                Error::BadLocationHeader(bad.to_string())
            );
        }
    }
}

#[cfg(test)]
mod transfer_encoding_tests {
    use super::*;

    #[test]
    fn request_writer_detects_chunked_in_lists_and_repeated_headers() {
        for values in [
            vec!["gzip, chunked"],
            vec!["chunked, gzip"],
            vec!["gzip", "ChUnKeD"],
        ] {
            let mut request = Request::builder()
                .method("POST")
                .uri("http://example.test/");
            for value in values {
                request = request.header(header::TRANSFER_ENCODING, value);
            }
            let request = AmendedRequest::new(request.body(()).unwrap());
            assert!(
                request
                    .analyze(BodyWriter::new_none(), false)
                    .unwrap()
                    .body_mode
                    .is_chunked()
            );
        }
    }
}
