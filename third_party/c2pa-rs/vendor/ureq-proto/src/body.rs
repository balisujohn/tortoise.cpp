use std::fmt;
use std::io::Write;

use http::{HeaderMap, HeaderName, HeaderValue, Method, header};

use crate::Error;
use crate::chunk::Dechunker;
use crate::util::{Writer, log_data};

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BodyWriter {
    mode: SenderMode,
    ended: bool,
}

#[derive(Debug, Clone, Copy, Default)]
enum SenderMode {
    #[default]
    None,
    Sized(u64),
    Chunked,
    /// Raw bytes until the connection closes. HTTP/1.0 responses without a
    /// `Content-Length` are framed this way.
    #[cfg(feature = "server")]
    CloseDelimited,
}

// This is 0x2800 in hex.
pub(crate) const DEFAULT_CHUNK_SIZE: usize = 10 * 1024;
// 4 is 0x2800 and the other + 4 is for the \r\n\r\n overhead.
pub(crate) const DEFAULT_CHUNK_OVERHEAD: usize = 4 + 4;
pub(crate) const DEFAULT_CHUNK_AND_OVERHEAD: usize = DEFAULT_CHUNK_SIZE + DEFAULT_CHUNK_OVERHEAD;

impl BodyWriter {
    pub fn new_none() -> Self {
        BodyWriter {
            mode: SenderMode::None,
            ended: true,
        }
    }

    pub fn new_chunked() -> Self {
        BodyWriter {
            mode: SenderMode::Chunked,
            ended: false,
        }
    }

    pub fn new_sized(size: u64) -> Self {
        BodyWriter {
            mode: SenderMode::Sized(size),
            ended: false,
        }
    }

    #[cfg(feature = "server")]
    pub fn new_close_delimited() -> Self {
        BodyWriter {
            mode: SenderMode::CloseDelimited,
            ended: false,
        }
    }

    pub fn has_body(&self) -> bool {
        match self.mode {
            SenderMode::Sized(n) => n > 0,
            SenderMode::Chunked => true,
            SenderMode::None => false,
            #[cfg(feature = "server")]
            SenderMode::CloseDelimited => true,
        }
    }

    pub fn is_chunked(&self) -> bool {
        matches!(self.mode, SenderMode::Chunked)
    }

    #[cfg(feature = "server")]
    pub fn is_close_delimited(&self) -> bool {
        matches!(self.mode, SenderMode::CloseDelimited)
    }

    pub fn write(&mut self, input: &[u8], w: &mut Writer) -> usize {
        match &mut self.mode {
            SenderMode::None => unreachable!(),
            SenderMode::Sized(left) => {
                let left_usize = (*left).min(usize::MAX as u64) as usize;
                let to_write = w.available().min(input.len()).min(left_usize);

                let success = w.try_write(|w| w.write_all(&input[..to_write]));
                assert!(success);

                *left -= to_write as u64;

                if *left == 0 {
                    self.ended = true;
                }

                to_write
            }
            SenderMode::Chunked => {
                let mut input_used = 0;

                if input.is_empty() {
                    if !self.ended && self.finish(w) {
                        self.ended = true;
                    }
                } else {
                    // The chunk size might be smaller than the entire input, in which case
                    // we continue to send chunks frome the same input.
                    while write_chunk(
                        //
                        &input[input_used..],
                        &mut input_used,
                        w,
                        DEFAULT_CHUNK_SIZE,
                    ) {}
                }

                input_used
            }
            #[cfg(feature = "server")]
            SenderMode::CloseDelimited => {
                if input.is_empty() {
                    self.ended = true;
                    return 0;
                }

                let to_write = w.available().min(input.len());

                let success = w.try_write(|w| w.write_all(&input[..to_write]));
                assert!(success);

                to_write
            }
        }
    }

    fn finish(&self, w: &mut Writer) -> bool {
        if self.is_chunked() {
            let success = w.try_write(|w| w.write_all(b"0\r\n\r\n"));
            if !success {
                return false;
            }
        }
        true
    }

    pub(crate) fn body_header(&self) -> (HeaderName, HeaderValue) {
        match self.mode {
            SenderMode::None => unreachable!(),
            SenderMode::Sized(size) => (
                header::CONTENT_LENGTH,
                // TODO(martin): avoid allocation here
                HeaderValue::from_str(&size.to_string()).unwrap(),
            ),
            SenderMode::Chunked => (
                header::TRANSFER_ENCODING,
                HeaderValue::from_static("chunked"),
            ),
            #[cfg(feature = "server")]
            SenderMode::CloseDelimited => unreachable!(),
        }
    }

    pub(crate) fn is_ended(&self) -> bool {
        self.ended
    }

    pub(crate) fn left_to_send(&self) -> Option<u64> {
        match self.mode {
            SenderMode::Sized(v) => Some(v),
            _ => None,
        }
    }

    pub(crate) fn consume_direct_write(&mut self, amount: usize) {
        match &mut self.mode {
            SenderMode::None => unreachable!(),
            SenderMode::Sized(left) => {
                *left -= amount as u64;

                if *left == 0 {
                    self.ended = true;
                }
            }
            SenderMode::Chunked => unreachable!(),
            // There is no length to account for.
            #[cfg(feature = "server")]
            SenderMode::CloseDelimited => {}
        }
    }
}

#[allow(unused)]
pub(crate) fn calculate_chunk_overhead(output_len: usize) -> usize {
    // The + 1 and floor() is to make even powers of 16 right.
    // The + 4 is for the \r\n overhead.
    //
    // A chunk is with length is:
    // <digits_in_hex>\r\n
    // <chunk>\r\n
    //
    // And an end/0-sized chunk is:
    // 0\r\n
    // \r\n
    ((output_len as f64).log(16.0) + 1.0).floor() as usize + 4
}

pub(crate) fn calculate_max_input(output_len: usize) -> usize {
    let chunks = output_len / DEFAULT_CHUNK_AND_OVERHEAD;
    let remaining = output_len % DEFAULT_CHUNK_AND_OVERHEAD;

    // We can safely assume remaining is < DEFAULT_CHUNK_AND_OVERHEAD which requires
    // DEFAULT_CHUNK_HEX number of chars to write. Thus whatever the remaining length is,
    // it will fit into DEFAULT_CHUNK_HEX + 4 (for the \r\n overhead)
    let tail = remaining.saturating_sub(DEFAULT_CHUNK_OVERHEAD);

    chunks * DEFAULT_CHUNK_SIZE + tail
}

fn write_chunk(input: &[u8], input_used: &mut usize, w: &mut Writer, max_chunk: usize) -> bool {
    // TODO(martin): Redo this to  try and calculate a perfect fit of the
    // input into the output.

    // 5 is the smallest possible overhead
    let available = w.available().saturating_sub(5);

    let to_write = input.len().min(max_chunk).min(available);

    let success = w.try_write(|w| {
        // chunk length
        write!(w, "{:0x?}\r\n", to_write)?;

        // chunk
        w.write_all(&input[..to_write])?;

        // chunk end
        write!(w, "\r\n")
    });

    if success {
        *input_used += to_write;
    }

    // write another chunk?
    success && input.len() > to_write
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BodyReader {
    /// No body is expected either due to the status or method.
    NoBody,
    /// Delimited by content-length.
    /// The value is what's left to receive.
    LengthDelimited(u64),
    /// Chunked transfer encoding
    Chunked(Dechunker),
    /// Expect remote to close at end of body.
    #[cfg(feature = "client")]
    CloseDelimited,
}

/// Kind of body
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyMode {
    /// No body is expected either due to the status or method.
    NoBody,
    /// Delimited by content-length.
    /// The value is what's left to receive.
    LengthDelimited(u64),
    /// Chunked transfer encoding
    Chunked,
    /// Expect remote to close at end of body.
    CloseDelimited,
}

impl BodyReader {
    pub fn body_mode(&self) -> BodyMode {
        match self {
            BodyReader::NoBody => BodyMode::NoBody,
            // TODO(martin): if we read body_mode at the wrong time, this v is
            // not the total length, but the the remaining.
            BodyReader::LengthDelimited(v) => BodyMode::LengthDelimited(*v),
            BodyReader::Chunked(_) => BodyMode::Chunked,
            #[cfg(feature = "client")]
            BodyReader::CloseDelimited => BodyMode::CloseDelimited,
        }
    }

    #[cfg(feature = "server")]
    pub fn has_body(&self) -> bool {
        match self {
            BodyReader::NoBody => false,
            BodyReader::LengthDelimited(v) if *v == 0 => false,
            _ => true,
        }
    }

    #[cfg(feature = "server")]
    pub fn for_request(
        http10: bool,
        method: &Method,
        force_send: bool,
        headers: &HeaderMap,
        did_declare: &mut bool,
    ) -> Result<Self, Error> {
        use crate::ext::MethodExt;

        // Validate framing even when the method makes us ignore the body.
        let has_transfer_encoding = headers.contains_key(header::TRANSFER_ENCODING);

        if has_transfer_encoding && http10 {
            // RFC 9112 section 6.1: Transfer-Encoding in HTTP/1.0 is faulty framing.
            return Err(Error::TransferEncodingInHttp10);
        }

        // RFC 9112 section 6.3: a request with both Transfer-Encoding and
        // Content-Length may be an attempt at request smuggling. Reject it
        // instead of picking one framing.
        if has_transfer_encoding && headers.contains_key(header::CONTENT_LENGTH) {
            return Err(Error::ConflictingBodyHeaders);
        }

        let chunked = request_transfer_encoding(headers)?;
        let content_length = parse_content_length(headers.get_all(header::CONTENT_LENGTH).iter())?;

        *did_declare = chunked || content_length.unwrap_or(0) > 0;
        if !method.allow_request_body() && !force_send {
            return Ok(Self::NoBody);
        }

        Ok(match content_length {
            _ if chunked => Self::Chunked(Dechunker::new()),
            Some(len) => Self::LengthDelimited(len),
            // RFC 9112 section 6.3: unframed requests have a zero-length body.
            None => Self::NoBody,
        })
    }

    #[cfg(feature = "client")]
    // https://datatracker.ietf.org/doc/html/rfc2616#section-4.3
    pub fn for_response(
        http10: bool,
        method: &Method,
        status_code: u16,
        force_recv: bool,
        headers: &HeaderMap,
    ) -> Result<Self, Error> {
        let header_defined = Self::header_defined(http10, headers)?;

        // Is body mode being defined in headers?
        let body_mode_defined = header_defined.is_some();
        let header_defined = header_defined.unwrap_or(Self::CloseDelimited);

        // Are we allowed to receive a body?
        let body_allowed = response_body_allowed(method, status_code);

        if body_mode_defined && (body_allowed || force_recv) {
            // Response contains a body header (even Content-Length: 0)
            // and expects a body or is forcing a body.
            Ok(header_defined)
        } else if !body_mode_defined && body_allowed {
            // Response has no body header but a body might follow.
            // Assume close-delimited body.
            Ok(header_defined)
        } else {
            Ok(Self::NoBody)
        }
    }

    #[cfg(feature = "client")]
    fn header_defined(http10: bool, headers: &HeaderMap) -> Result<Option<Self>, Error> {
        let content_length = parse_content_length(headers.get_all(header::CONTENT_LENGTH).iter())?;

        let te = headers.get_all(header::TRANSFER_ENCODING);
        if te.iter().next().is_some() {
            // https://datatracker.ietf.org/doc/html/rfc2616#section-4.4
            // Messages MUST NOT include both a Content-Length header field and a
            // non-identity transfer-coding. If the message does include a non-
            // identity transfer-coding, the Content-Length MUST be ignored.

            // Only a final chunked coding frames the body (RFC 9112 section 6.3).
            if !http10 && final_coding_is_chunked(te) {
                return Ok(Some(Self::Chunked(Dechunker::new())));
            }
            return Ok(Some(Self::CloseDelimited));
        }

        if let Some(len) = content_length {
            return Ok(Some(Self::LengthDelimited(len)));
        }

        Ok(None)
    }

    /// A request is allowed to have a body based solely upon it's method. A response,
    /// however, requires a number of factors to be examined. This function checks these
    /// factors.
    pub fn read(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        stop_on_chunk_boundary: bool,
        strict_chunk_len: bool,
    ) -> Result<(usize, usize), Error> {
        // unwrap is ok because we can't be in state RECV_BODY without setting it.
        let part = match self {
            BodyReader::LengthDelimited(_) => self.read_limit(src, dst),
            BodyReader::Chunked(_) => {
                self.read_chunked(src, dst, stop_on_chunk_boundary, strict_chunk_len)
            }
            BodyReader::NoBody => return Ok((0, 0)),
            #[cfg(feature = "client")]
            BodyReader::CloseDelimited => self.read_unlimit(src, dst),
        }?;

        log_data(&src[..part.0]);

        Ok(part)
    }

    fn read_limit(&mut self, src: &[u8], dst: &mut [u8]) -> Result<(usize, usize), Error> {
        let left = match self {
            BodyReader::LengthDelimited(v) => v,
            _ => unreachable!(),
        };
        let left_usize = (*left).min(usize::MAX as u64) as usize;

        let to_read = src.len().min(dst.len()).min(left_usize);

        dst[..to_read].copy_from_slice(&src[..to_read]);

        *left -= to_read as u64;

        Ok((to_read, to_read))
    }

    fn read_chunked(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        stop_on_chunk_boundary: bool,
        strict_chunk_len: bool,
    ) -> Result<(usize, usize), Error> {
        let dechunker = match self {
            BodyReader::Chunked(v) => v,
            _ => unreachable!(),
        };

        let mut input_used = 0;
        let mut output_used = 0;

        loop {
            let (i, o) = dechunker.parse_input(
                &src[input_used..],
                &mut dst[output_used..],
                strict_chunk_len,
            )?;

            input_used += i;
            output_used += o;

            if i == 0 || input_used == src.len() || output_used == dst.len() {
                break;
            }

            if dechunker.is_ended() {
                break;
            }

            if stop_on_chunk_boundary && dechunker.is_on_chunk_boundary() {
                break;
            }
        }

        Ok((input_used, output_used))
    }

    #[cfg(feature = "client")]
    fn read_unlimit(&mut self, src: &[u8], dst: &mut [u8]) -> Result<(usize, usize), Error> {
        let to_read = src.len().min(dst.len());

        dst[..to_read].copy_from_slice(&src[..to_read]);

        Ok((to_read, to_read))
    }

    pub fn is_ended(&self) -> bool {
        match self {
            BodyReader::NoBody => true,
            BodyReader::LengthDelimited(v) => *v == 0,
            BodyReader::Chunked(v) => v.is_ended(),
            #[cfg(feature = "client")]
            BodyReader::CloseDelimited => false,
        }
    }

    #[cfg(feature = "client")]
    pub fn is_ended_chunked(&self) -> bool {
        match self {
            BodyReader::Chunked(v) => v.is_ending() || v.is_ended(),
            _ => false,
        }
    }

    pub(crate) fn is_on_chunk_boundary(&self) -> bool {
        match self {
            BodyReader::NoBody => false,
            BodyReader::LengthDelimited(_) => false,
            BodyReader::Chunked(v) => v.is_on_chunk_boundary(),
            #[cfg(feature = "client")]
            BodyReader::CloseDelimited => false,
        }
    }
}

/// A request is allowed to have a body based solely upon it's method. A response,
/// however, requires a number of factors to be examined. This function checks these
/// factors.
pub fn response_body_allowed(method: &Method, status_code: u16) -> bool {
    let is_success = (200..=299).contains(&status_code);
    let is_informational = (100..=199).contains(&status_code);

    // https://datatracker.ietf.org/doc/html/rfc2616#section-4.3
    // All responses to the HEAD request method
    // MUST NOT include a message-body, even though the presence of entity-
    // header fields might lead one to believe they do.
    let body_not_allowed = method == Method::HEAD ||
            // A client MUST ignore any Content-Length or Transfer-Encoding
            // header fields received in a successful response to CONNECT.
            is_success && method == Method::CONNECT ||
            // All 1xx (informational), 204 (no content), and 304 (not modified) responses
            // MUST NOT include a message-body.
            is_informational ||
            matches!(status_code, 204 | 304);

    !body_not_allowed
}

impl fmt::Debug for BodyReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoBody => write!(f, "NoBody"),
            Self::LengthDelimited(arg0) => f.debug_tuple("LengthDelimited").field(arg0).finish(),
            Self::Chunked(_) => write!(f, "Chunked"),
            #[cfg(feature = "client")]
            Self::CloseDelimited => write!(f, "CloseDelimited"),
        }
    }
}

/// Parse the `Content-Length` of a message from all of its header lines.
///
/// This follows RFC 9110 §8.6 and RFC 9112 §6.3 the way libcurl does.
///
/// * A value is `1*DIGIT`. Leading zeros are allowed. A sign, whitespace
///   inside the number or any other character is an error.
/// * Repeated header lines are equivalent to one comma separated list
///   (RFC 9110 §5.3). Every element must be a valid value and all elements
///   must be the same number, `42` and `042` included. Differing values are
///   rejected, there is no first-wins or last-wins.
/// * An empty value, an empty list element and a number that does not fit
///   in a `u64` are errors.
///
/// Returns `Ok(None)` when there is no `Content-Length` header at all.
pub(crate) fn parse_content_length<'a>(
    values: impl Iterator<Item = &'a HeaderValue>,
) -> Result<Option<u64>, Error> {
    let mut result = None;

    for value in values {
        for element in value.as_bytes().split(|b| *b == b',') {
            let n = parse_content_length_value(element)?;

            if result.is_some_and(|prev| prev != n) {
                return Err(Error::TooManyContentLengthHeaders);
            }

            result = Some(n);
        }
    }

    Ok(result)
}

/// Parse one `Content-Length` value: `1*DIGIT` with optional surrounding
/// whitespace, nothing else.
///
/// This is the grammar a sender must produce (RFC 9110 §8.6), so it is what
/// the outgoing request and response analyzers use. The list tolerance in
/// [`parse_content_length`] is for received messages only.
pub(crate) fn parse_content_length_value(value: &[u8]) -> Result<u64, Error> {
    let trimmed = trim_ows(value);

    if trimmed.is_empty() || !trimmed.iter().all(u8::is_ascii_digit) {
        return Err(Error::BadContentLengthHeader);
    }

    // Only ASCII digits, so this is valid UTF-8 and cannot carry a sign.
    // A number too large for u64 fails to parse.
    std::str::from_utf8(trimmed)
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or(Error::BadContentLengthHeader)
}

#[cfg(feature = "client")]
fn final_coding_is_chunked(te: header::GetAll<'_, HeaderValue>) -> bool {
    te.iter()
        .flat_map(|v| v.as_bytes().split(|&b| b == b','))
        .map(trim_ows)
        .rfind(|v| !v.is_empty())
        .is_some_and(|v| v.eq_ignore_ascii_case(b"chunked"))
}

/// Strip optional whitespace (SP / HTAB) from both ends.
fn trim_ows(mut b: &[u8]) -> &[u8] {
    while let [b' ' | b'\t', rest @ ..] = b {
        b = rest;
    }
    while let [rest @ .., b' ' | b'\t'] = b {
        b = rest;
    }
    b
}

/// Validate the `Transfer-Encoding` of a request across all of its header lines.
///
/// Returns whether the request body is chunked. The only coding we decode is
/// `chunked`, and RFC 9112 section 6.1 requires it to be the final coding of a
/// request, applied once and without parameters. Any other coding before it is
/// reported as [`Error::UnsupportedTransferCoding`] so the caller can answer
/// 501 (RFC 9112 section 6.1). Empty list elements are ignored (RFC 9110
/// section 5.6.1.2), but at least one coding is required.
#[cfg(feature = "server")]
fn request_transfer_encoding(headers: &HeaderMap) -> Result<bool, Error> {
    let mut chunked = false;
    let mut unsupported = false;

    for value in headers.get_all(header::TRANSFER_ENCODING) {
        let mut remaining = value.as_bytes();
        while !remaining.is_empty() {
            let (element, rest) = next_transfer_element(remaining)?;
            remaining = rest;
            let element = trim_ows(element);
            if element.is_empty() {
                continue;
            }
            if chunked {
                // chunked was not the final coding.
                return Err(Error::BadTransferEncodingHeader);
            }
            if transfer_element_is_chunked(element)? {
                chunked = true;
                continue;
            }
            unsupported = true;
        }
    }

    // A header without any coding is as ambiguous as one not ending in chunked.
    if headers.contains_key(header::TRANSFER_ENCODING) && !chunked {
        return Err(Error::BadTransferEncodingHeader);
    }
    if unsupported {
        return Err(Error::UnsupportedTransferCoding);
    }

    Ok(chunked)
}

#[cfg(feature = "server")]
fn next_transfer_element(bytes: &[u8]) -> Result<(&[u8], &[u8]), Error> {
    let mut quoted = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        if quoted && b == b'\\' {
            escaped = true;
            continue;
        }
        if b == b'"' {
            quoted = !quoted;
            continue;
        }
        if b == b',' && !quoted {
            return Ok((&bytes[..i], &bytes[i + 1..]));
        }
    }
    if quoted {
        return Err(Error::BadTransferEncodingHeader);
    }
    Ok((bytes, &[]))
}

#[cfg(feature = "server")]
fn transfer_element_is_chunked(element: &[u8]) -> Result<bool, Error> {
    let name_len = element.iter().take_while(|b| is_token(**b)).count();
    if name_len == 0 {
        return Err(Error::BadTransferEncodingHeader);
    }
    let (name, params) = element.split_at(name_len);
    if name.eq_ignore_ascii_case(b"chunked") {
        if !trim_ows(params).is_empty() {
            return Err(Error::BadTransferEncodingHeader);
        }
        return Ok(true);
    }
    if !valid_transfer_parameters(params) {
        return Err(Error::BadTransferEncodingHeader);
    }
    Ok(false)
}

#[cfg(feature = "server")]
fn is_token(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

#[cfg(feature = "server")]
fn valid_transfer_parameters(mut params: &[u8]) -> bool {
    loop {
        params = trim_ows(params);
        if params.is_empty() {
            return true;
        }
        let Some(rest) = params.strip_prefix(b";") else {
            return false;
        };
        params = trim_ows(rest);
        let len = params.iter().take_while(|b| is_token(**b)).count();
        if len == 0 {
            return false;
        }
        params = trim_ows(&params[len..]);
        let Some(rest) = params.strip_prefix(b"=") else {
            return false;
        };
        params = trim_ows(rest);
        if let Some(rest) = params.strip_prefix(b"\"") {
            let Some(rest) = after_quoted_string(rest) else {
                return false;
            };
            params = rest;
            continue;
        }
        let len = params.iter().take_while(|b| is_token(**b)).count();
        if len == 0 {
            return false;
        }
        params = &params[len..];
    }
}

#[cfg(feature = "server")]
fn after_quoted_string(bytes: &[u8]) -> Option<&[u8]> {
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if escaped {
            if !(b == b'\t' || b == b' ' || (0x21..=0x7e).contains(&b) || b >= 0x80) {
                return None;
            }
            escaped = false;
            continue;
        }
        if b == b'\\' {
            escaped = true;
            continue;
        }
        if b == b'"' {
            return Some(&bytes[i + 1..]);
        }
        if !(b == b'\t'
            || b == b' '
            || b == 0x21
            || (0x23..=0x5b).contains(&b)
            || (0x5d..=0x7e).contains(&b)
            || b >= 0x80)
        {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod test {
    use super::*;

    fn cl(values: &[&str]) -> Result<Option<u64>, Error> {
        let headers: Vec<HeaderValue> = values
            .iter()
            .map(|v| HeaderValue::from_bytes(v.as_bytes()).unwrap())
            .collect();
        parse_content_length(headers.iter())
    }

    #[test]
    fn content_length_single_values() {
        assert_eq!(cl(&[]), Ok(None));
        assert_eq!(cl(&["0"]), Ok(Some(0)));
        assert_eq!(cl(&["42"]), Ok(Some(42)));
        assert_eq!(cl(&["042"]), Ok(Some(42)));
        assert_eq!(cl(&[" 42 "]), Ok(Some(42)));
        assert_eq!(cl(&["18446744073709551615"]), Ok(Some(u64::MAX)));
    }

    #[test]
    fn content_length_repeats_must_agree() {
        assert_eq!(cl(&["42", "42"]), Ok(Some(42)));
        assert_eq!(cl(&["42, 42"]), Ok(Some(42)));
        assert_eq!(cl(&["42", "042"]), Ok(Some(42)));
        assert_eq!(cl(&["42,42", "42"]), Ok(Some(42)));
        assert_eq!(cl(&["42", "43"]), Err(Error::TooManyContentLengthHeaders));
        assert_eq!(cl(&["42, 43"]), Err(Error::TooManyContentLengthHeaders));
        assert_eq!(
            cl(&["43", "42, 42"]),
            Err(Error::TooManyContentLengthHeaders)
        );
    }

    #[test]
    fn content_length_must_be_digits() {
        assert_eq!(cl(&["+42"]), Err(Error::BadContentLengthHeader));
        assert_eq!(cl(&["-1"]), Err(Error::BadContentLengthHeader));
        assert_eq!(cl(&["4 2"]), Err(Error::BadContentLengthHeader));
        assert_eq!(cl(&["42abc"]), Err(Error::BadContentLengthHeader));
        assert_eq!(cl(&["0x2a"]), Err(Error::BadContentLengthHeader));
        assert_eq!(cl(&[""]), Err(Error::BadContentLengthHeader));
        assert_eq!(cl(&["  "]), Err(Error::BadContentLengthHeader));
        assert_eq!(cl(&["42,"]), Err(Error::BadContentLengthHeader));
        assert_eq!(cl(&["42,,42"]), Err(Error::BadContentLengthHeader));
        assert_eq!(cl(&["42", ""]), Err(Error::BadContentLengthHeader));
        assert_eq!(
            cl(&["18446744073709551616"]),
            Err(Error::BadContentLengthHeader)
        );
        assert_eq!(
            cl(&["99999999999999999999999"]),
            Err(Error::BadContentLengthHeader)
        );
    }

    #[test]
    fn test_calculate_max_input() {
        assert_eq!(calculate_max_input(0), 0);
        assert_eq!(calculate_max_input(1), 0);
        assert_eq!(calculate_max_input(2), 0);
        assert_eq!(calculate_max_input(9), 1);
        assert_eq!(calculate_max_input(10), 2);
        assert_eq!(calculate_max_input(11), 3);

        assert_eq!(calculate_max_input(10247), 10239);
        assert_eq!(calculate_max_input(10248), 10240);
        assert_eq!(calculate_max_input(10249), 10240);
        assert_eq!(calculate_max_input(10250), 10240);

        assert_eq!(calculate_max_input(10257), 10241);
        assert_eq!(calculate_max_input(10258), 10242);
        assert_eq!(calculate_max_input(10259), 10243);
    }

    #[test]
    fn chunked_finish_requires_buffer_capacity() {
        let mut writer = BodyWriter::new_chunked();

        // Output buffer too small for "0\r\n\r\n" (5 bytes): must not mark ended.
        for len in 0..5 {
            let mut out = vec![0u8; len];
            let mut w = Writer::new(&mut out);
            assert_eq!(writer.write(&[], &mut w), 0);
            assert_eq!(w.len(), 0);
            assert!(!writer.is_ended());
        }

        // Exact 5-byte buffer succeeds and marks ended.
        let mut out = [0u8; 5];
        let written = {
            let mut w = Writer::new(&mut out);
            assert_eq!(writer.write(&[], &mut w), 0);
            w.len()
        };
        assert_eq!(written, 5);
        assert_eq!(&out, b"0\r\n\r\n");
        assert!(writer.is_ended());

        // Subsequent empty writes do not emit a duplicate terminator.
        let mut extra = [0u8; 5];
        let mut w = Writer::new(&mut extra);
        assert_eq!(writer.write(&[], &mut w), 0);
        assert_eq!(w.len(), 0);
    }
}

#[cfg(test)]
mod transfer_encoding_tests {
    use super::*;

    fn transfer_encoding(values: &[&str]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for value in values {
            headers.append(
                header::TRANSFER_ENCODING,
                HeaderValue::from_str(value).unwrap(),
            );
        }
        headers
    }

    /// Responses we receive are decoded leniently: any list ending in chunked is
    /// read as chunked.
    #[cfg(feature = "client")]
    #[test]
    fn response_reader_detects_chunked_in_lists_and_repeated_headers() {
        for values in [
            &["gzip, chunked"][..],
            &["gzip", " ChUnKeD "],
            &["custom; p=\"a,b\", chunked, ", ""],
        ] {
            let headers = transfer_encoding(values);
            assert_eq!(
                BodyReader::for_response(false, &Method::GET, 200, false, &headers)
                    .unwrap()
                    .body_mode(),
                BodyMode::Chunked
            );
        }
    }

    #[cfg(feature = "client")]
    #[test]
    fn response_transfer_encoding_overrides_content_length() {
        use BodyMode::{Chunked, CloseDelimited};

        for (http10, values, mode) in [
            (false, &["gzip, chunked"][..], Chunked),
            (false, &["chunked, gzip"], CloseDelimited),
            (false, &["chunked", "gzip"], CloseDelimited),
            (false, &["gzip"], CloseDelimited),
            (false, &["", " , "], CloseDelimited),
            (true, &["chunked"], CloseDelimited),
        ] {
            let mut headers = transfer_encoding(values);
            headers.insert(header::CONTENT_LENGTH, HeaderValue::from_static("5"));
            let reader =
                BodyReader::for_response(http10, &Method::GET, 200, false, &headers).unwrap();
            assert_eq!(reader.body_mode(), mode, "{values:?}");
        }
    }

    /// Requests we receive are framed strictly: chunked must be the only
    /// coding (RFC 9112 section 6.1), and only chunked is decoded.
    #[cfg(feature = "server")]
    #[test]
    fn request_reader_rejects_codings_other_than_chunked() {
        for (values, err) in [
            (&["gzip, chunked"][..], Error::UnsupportedTransferCoding),
            (&["chunked, gzip"], Error::BadTransferEncodingHeader),
            (&["gzip", " ChUnKeD "], Error::UnsupportedTransferCoding),
        ] {
            let headers = transfer_encoding(values);
            assert_eq!(
                BodyReader::for_request(false, &Method::POST, false, &headers, &mut false)
                    .unwrap_err(),
                err,
                "{values:?}"
            );
        }
    }
}
