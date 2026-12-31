use http::uri::Scheme;
use http::{Method, StatusCode, Uri, header};

use crate::Error;
use crate::ext::{MethodExt, StatusCodeExt};

use super::state::{Cleanup, Prepare, Redirect};
use super::{Call, RedirectAuthHeaders};

impl Call<Redirect> {
    /// Construct a new `Call` by following the redirect.
    /// For compatibility with servers that send unescaped UTF-8, the client
    /// percent-encodes its bytes and preserves existing escapes. Like curl,
    /// it sends path spaces as `%20` and query spaces as `+`.
    /// Invalid UTF-8 returns [`Error::BadLocationHeader`].
    ///
    /// An empty `Location` returns `None` because there is no target to follow.
    ///
    /// * For 307/308, POST, PUT, PATCH, and QUERY return `None` because replaying
    ///   the request would require resending its body. DELETE is
    ///   [excluded intentionally](https://stackoverflow.com/questions/299628).
    ///   Other methods are retained.
    /// * For 301/302, QUERY returns `None` because
    ///   [RFC 10008 §2.5](https://www.rfc-editor.org/rfc/rfc10008.html#section-2.5)
    ///   requires preserving the method when following the redirect.
    /// * For other cases, GET and HEAD are retained. Other methods become GET.
    pub fn as_new_call(
        &mut self,
        redirect_auth_headers: RedirectAuthHeaders,
    ) -> Result<Option<Call<Prepare>>, Error> {
        let header = match &self.inner.location {
            Some(v) => v,
            None => return Err(Error::NoLocationHeader),
        };

        // HeaderValue::to_str only accepts ASCII. Borrow UTF-8 without copying.
        let bytes = header.as_bytes();
        let location = match std::str::from_utf8(bytes) {
            Ok("") => return Ok(None),
            Ok(v) => v,
            Err(_) => {
                let value = String::from_utf8_lossy(bytes).into_owned();
                return Err(Error::BadLocationHeader(value));
            }
        };

        // Previous request
        let previous = &mut self.inner.request;

        // Unwrap is OK, because we can't be here without having read a response.
        let status = self.inner.status.unwrap();
        let method = previous.method();

        // A new uri by combining the base from the previous request and the new location.
        let uri = previous.new_uri_from_location(location)?;

        // Perform the redirect method differently depending on 3xx code.
        let new_method = if status.is_redirect_retaining_status() {
            if method.need_request_body() {
                // only resend the request if it cannot have a body
                return Ok(None);
            } else if method == Method::DELETE {
                // NOTE: DELETE is intentionally excluded: https://stackoverflow.com/questions/299628
                return Ok(None);
            } else {
                method.clone()
            }
        } else {
            // this is to follow how curl does it. POST, PUT etc change
            // to GET on a redirect.
            if matches!(*method, Method::GET | Method::HEAD) {
                method.clone()
            } else if method == Method::QUERY
                && matches!(status, StatusCode::MOVED_PERMANENTLY | StatusCode::FOUND)
            {
                // QUERY does not change to GET on 301/302: https://www.rfc-editor.org/rfc/rfc10008#section-2.5
                return Ok(None);
            } else {
                Method::GET
            }
        };

        let is_method_changed = new_method != *method;

        let mut request = previous.take_request();

        // The calculated redirect method
        *request.method_mut() = new_method;

        let keep_auth_header = match redirect_auth_headers {
            RedirectAuthHeaders::Never => false,
            RedirectAuthHeaders::SameHost => can_redirect_auth_header(request.uri(), &uri),
        };

        // Like curl, an explicit `Host` header is only for the host it was set for.
        let keep_host_header = is_same_host(request.uri(), &uri);

        // The redirect URI
        *request.uri_mut() = uri;

        // Mutate the original request to remove headers we cannot keep in the redirect.
        let headers = request.headers_mut();
        if !keep_auth_header {
            headers.remove(header::AUTHORIZATION);
        }
        if !keep_host_header {
            headers.remove(header::HOST);
        }
        headers.remove(header::COOKIE);
        headers.remove(header::CONTENT_LENGTH);
        if is_method_changed {
            // The body is not sent again, so neither are the headers about it.
            // https://www.rfc-editor.org/rfc/rfc9110#section-15.4
            headers.remove(header::CONTENT_ENCODING);
            headers.remove(header::CONTENT_LANGUAGE);
            headers.remove(header::CONTENT_LOCATION);
            headers.remove(header::CONTENT_RANGE);
            headers.remove(header::CONTENT_TYPE);
            headers.remove(header::LAST_MODIFIED);
            headers.remove("digest");
            headers.remove("content-digest");
            headers.remove("repr-digest");
            headers.remove(header::TRAILER);
            headers.remove(header::TRANSFER_ENCODING);
            headers.remove(header::EXPECT);
        }

        // Next state
        let next = Call::new(request)?;

        Ok(Some(next))
    }

    /// The redirect status code.
    pub fn status(&self) -> StatusCode {
        self.inner.status.unwrap()
    }

    /// Whether we must close the connection corresponding to the current call.
    ///
    /// This is used to inform connection pooling.
    pub fn must_close_connection(&self) -> bool {
        self.close_reason().is_some()
    }

    /// If we are closing the connection, give a reason why.
    pub fn close_reason(&self) -> Option<&'static str> {
        self.inner.close_reason.first().map(|s| s.explain())
    }

    /// Proceed to the cleanup state.
    pub fn proceed(self) -> Call<Cleanup> {
        Call::wrap(self.inner)
    }
}

fn can_redirect_auth_header(prev: &Uri, next: &Uri) -> bool {
    let host_prev = prev.authority().map(|a| a.host());
    let host_next = next.authority().map(|a| a.host());
    let scheme_prev = prev.scheme();
    let scheme_next = next.scheme();
    host_prev == host_next && (scheme_prev == scheme_next || scheme_next == Some(&Scheme::HTTPS))
}

fn is_same_host(prev: &Uri, next: &Uri) -> bool {
    match (prev.host(), next.host()) {
        (Some(prev), Some(next)) => prev.eq_ignore_ascii_case(next),
        (prev, next) => prev == next,
    }
}
