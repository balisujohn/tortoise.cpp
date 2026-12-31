use core::str;

use crate::Error;
use crate::util::find_crlf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dechunker {
    Size,
    Chunk(usize),
    CrLf,
    Ending,
    Trailer,
    Ended,
}

#[derive(Debug)]
struct Pos {
    index_in: usize,
    index_out: usize,
}

impl Dechunker {
    pub fn new() -> Self {
        Dechunker::Size
    }

    pub fn parse_input(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        strict: bool,
    ) -> Result<(usize, usize), Error> {
        let mut pos = Pos {
            index_in: 0,
            index_out: 0,
        };

        loop {
            let more = match self {
                Dechunker::Size => self.read_size(src, &mut pos, strict)?,
                Dechunker::Chunk(_) => self.read_data(src, dst, &mut pos)?,
                Dechunker::CrLf => self.expect_crlf(src, &mut pos)?,
                Dechunker::Ending => self.trailer_or_ended(src, &mut pos)?,
                Dechunker::Trailer => self.trailer(src, &mut pos)?,
                Dechunker::Ended => false,
            };

            if !more {
                break;
            }
        }

        Ok((pos.index_in, pos.index_out))
    }

    pub fn is_on_chunk_boundary(&self) -> bool {
        *self == Self::Size
    }

    #[cfg(test)]
    fn left(&self) -> usize {
        if let Self::Chunk(l) = self { *l } else { 0 }
    }

    pub fn is_ended(&self) -> bool {
        matches!(self, Self::Ended)
    }

    #[cfg(feature = "client")]
    pub fn is_ending(&self) -> bool {
        matches!(self, Self::Ending)
    }

    fn read_size(&mut self, src: &[u8], pos: &mut Pos, strict: bool) -> Result<bool, Error> {
        let src = &src[pos.index_in..];

        // A bare LF can make readers disagree about where the chunk starts.
        let i = match src.iter().position(|b| matches!(b, b'\r' | b'\n')) {
            Some(i) if src[i] == b'\n' => return Err(Error::ChunkLenNotANumber),
            Some(i) if src.get(i + 1) == Some(&b'\n') => i,
            Some(i) if i + 1 < src.len() => return Err(Error::ChunkExpectedCrLf),
            _ => return Ok(false),
        };

        const SANITY_CHECK: usize = 20;

        // Some sanity check for how long the chunk length is
        if i > SANITY_CHECK {
            return Err(Error::ChunkExpectedCrLf);
        }

        let len_end = src[..i].iter().position(|c| *c == b';').unwrap_or(i);
        let size = str::from_utf8(&src[..len_end]).map_err(|_| Error::ChunkLenNotAscii)?;

        // RFC 9112 §7.1.1 permits whitespace before an extension.
        let len_str = match (strict, len_end < i) {
            (false, _) => size.trim_matches([' ', '\t']),
            (true, true) => size.trim_end_matches([' ', '\t']),
            (true, false) => size,
        };
        // from_str_radix also accepts a leading plus sign.
        if len_str.starts_with('+') {
            return Err(Error::ChunkLenNotANumber);
        }

        let len = usize::from_str_radix(len_str, 16).map_err(|_| Error::ChunkLenNotANumber)?;

        pos.index_in += i + 2;
        *self = if len == 0 {
            Self::Ending
        } else {
            Self::Chunk(len)
        };

        Ok(true)
    }

    fn read_data(&mut self, src: &[u8], dst: &mut [u8], pos: &mut Pos) -> Result<bool, Error> {
        let src = &src[pos.index_in..];
        let dst = &mut dst[pos.index_out..];

        let left = match self {
            Self::Chunk(v) => v,
            _ => unreachable!(),
        };

        // Read the smallest amount of input/output or length left of chunk.
        let to_read = src.len().min(dst.len()).min(*left);

        dst[..to_read].copy_from_slice(&src[..to_read]);
        pos.index_in += to_read;
        pos.index_out += to_read;
        *left -= to_read;

        if *left == 0 {
            *self = Self::CrLf;
        }

        Ok(to_read > 0)
    }

    fn expect_crlf(&mut self, src: &[u8], pos: &mut Pos) -> Result<bool, Error> {
        let src = &src[pos.index_in..];

        let i = match find_crlf(src) {
            Some(v) => v,
            None => return Ok(false),
        };

        if i > 0 {
            return Err(Error::ChunkExpectedCrLf);
        }

        pos.index_in += 2;
        *self = Self::Size;

        Ok(false)
    }

    fn trailer_or_ended(&mut self, src: &[u8], pos: &mut Pos) -> Result<bool, Error> {
        let src = &src[pos.index_in..];

        let i = match find_crlf(src) {
            Some(v) => v,
            None => return Ok(false),
        };

        if i == 0 {
            pos.index_in += 2;
            *self = Self::Ended;
        } else {
            // Non-crlf before
            *self = Self::Trailer;
        }

        Ok(true)
    }

    fn trailer(&mut self, src: &[u8], pos: &mut Pos) -> Result<bool, Error> {
        let src = &src[pos.index_in..];

        let i = match find_crlf(src) {
            Some(v) => v,
            None => return Ok(false),
        };
        assert!(i > 0);

        // advance the trailer, and 2 for the crlf.
        pos.index_in += i + 2;
        *self = Self::Ending;

        Ok(true)
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_dechunk_size() -> Result<(), Error> {
        let mut d = Dechunker::new();
        let mut b = [0; 1024];
        assert_eq!(d.parse_input(b"", &mut b, true)?, (0, 0));
        assert_eq!(d.parse_input(b"2", &mut b, true)?, (0, 0));
        assert_eq!(d.parse_input(b"2\r", &mut b, true)?, (0, 0));
        assert_eq!(d.left(), 0);
        assert_eq!(d.parse_input(b"2\r\n", &mut b, true)?, (3, 0));
        assert_eq!(d.left(), 2);
        Ok(())
    }

    #[test]
    fn test_dechunk_size_meta() -> Result<(), Error> {
        let mut d = Dechunker::new();
        let mut b = [0; 1024];
        assert_eq!(d.parse_input(b"2;meta\r", &mut b, true)?, (0, 0));
        assert_eq!(d.parse_input(b"2;meta\r\n", &mut b, true)?, (8, 0));
        Ok(())
    }

    #[test]
    fn test_dechunk_size_not_meta() -> Result<(), Error> {
        let mut d = Dechunker::new();
        let mut b = [0; 1024];
        assert_eq!(d.parse_input(b"9\r\nnot meta;\r\n", &mut b, true)?, (14, 9));
        assert_eq!(String::from_utf8_lossy(&b[..9]), "not meta;");
        Ok(())
    }

    #[test]
    fn test_dechunk_size_padding() {
        for line in ["5", "05", "5;a=b", "5 ;a=b", "5 \t; a"] {
            assert_eq!(parse_size(line, true), Ok(5));
            assert_eq!(parse_size(line, false), Ok(5));
        }
        for line in [" 5", "\t5", "5 ", "5\t", " 5 ;a=b"] {
            assert_eq!(parse_size(line, true), Err(Error::ChunkLenNotANumber));
            assert_eq!(parse_size(line, false), Ok(5));
        }
    }

    #[test]
    fn test_dechunk_size_malformed() {
        let lines = [
            "", " ", ";a", "+5", "-5", "0x5", "5 5", "\u{a0}5", "\n5", "5\n", "5;a\nb",
        ];
        for line in lines {
            for strict in [true, false] {
                assert_eq!(
                    parse_size(line, strict),
                    Err(Error::ChunkLenNotANumber),
                    "{line:?}"
                );
            }
        }
    }

    fn parse_size(line: &str, strict: bool) -> Result<usize, Error> {
        let mut d = Dechunker::new();
        let input = format!("{line}\r\n");
        assert_eq!(
            d.parse_input(input.as_bytes(), &mut [], strict)?,
            (input.len(), 0)
        );
        Ok(d.left())
    }

    /// A reader that ends the line at the bare LF sees the request inside of a chunk.
    #[test]
    fn test_dechunk_size_hidden_request() {
        let mut d = Dechunker::new();
        let input = b"2;\nxx\r\n24\r\n0\r\n\r\nGET /b HTTP/1.1\r\nhost: evil\r\n\r\n\r\n0\r\n\r\n";
        let result = d.parse_input(input, &mut [0; 1024], true);
        assert_eq!(result, Err(Error::ChunkLenNotANumber));
    }

    #[test]
    #[cfg(feature = "client")]
    fn test_dechunk_data() -> Result<(), Error> {
        let mut d = Dechunker::new();
        let mut b = [0; 1024];
        assert_eq!(d.parse_input(b"2\r\nOK", &mut b, true)?, (5, 2));
        assert_eq!(&b[..2], b"OK");
        assert_eq!(d.left(), 0);
        assert_eq!(d.parse_input(b"\r\n", &mut b, true)?, (2, 0));
        assert_eq!(d.left(), 0);
        assert!(!d.is_ended());
        assert!(!d.is_ending());
        assert_eq!(d.parse_input(b"0\r\n", &mut b, true)?, (3, 0));
        assert!(!d.is_ended());
        assert!(d.is_ending());
        assert_eq!(d.parse_input(b"\r\n", &mut b, true)?, (2, 0));
        assert!(d.is_ended());
        assert!(!d.is_ending());
        Ok(())
    }

    #[test]
    fn test_dechunk_one_chunk_at_a_time() -> Result<(), Error> {
        let mut d = Dechunker::new();
        let mut b = [0; 1024];
        const DATA: &[u8] = b"4\r\ndata\r\n4\r\nmoar\r\n";
        assert_eq!(d.parse_input(DATA, &mut b, true)?, (9, 4));

        // Stop reading on every chunk boundary.
        assert!(d.is_on_chunk_boundary());

        assert_eq!(String::from_utf8_lossy(&b[..4]), "data");
        Ok(())
    }
}
