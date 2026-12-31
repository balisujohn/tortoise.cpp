//! Copying matches.

use super::super::tables::MAX_MATCH_LEN;
use super::WORDBYTES;

/// Output bytes from the start of a match that copying it may touch: the
/// longest match, rounded up to whole chunks of 5 words.
const MATCH_SPAN: usize = MAX_MATCH_LEN + 5 * WORDBYTES - 1;

/// Copies the `length`-byte match at `offset` back to `output[dst..]`, a
/// word at a time, unconditionally copying 5 words first since that covers
/// most matches. It may write up to `5 * WORDBYTES - 1` bytes past the match.
#[inline(always)]
pub(super) fn copy_match(output: &mut [u8], dst: usize, offset: usize, length: usize) {
    // A no-op for valid lengths, but it tells the compiler how far the
    // copy can reach, so it needs no bounds checks within `w`.
    let length = length.min(MAX_MATCH_LEN);
    // The match's source followed by its destination.
    let w = &mut output[dst - offset..dst + MATCH_SPAN];
    let mut i = 0;
    macro_rules! copy_word {
        ($k:expr) => {
            let x = *w[i + $k..].first_chunk::<WORDBYTES>().unwrap();
            *w[offset + i + $k..].first_chunk_mut().unwrap() = x;
        };
    }
    if offset >= WORDBYTES {
        loop {
            for k in 0..5 {
                copy_word!(k * WORDBYTES);
            }
            i += 5 * WORDBYTES;
            if i >= length {
                break;
            }
        }
    } else if offset == 1 {
        // A run of the previous byte. Keep it a multiple of 16 bytes so
        // it vectorizes.
        let b = w[0];
        loop {
            w[1 + i..][..4 * WORDBYTES].fill(b);
            i += 4 * WORDBYTES;
            if i >= length {
                break;
            }
        }
    } else {
        // A pattern of 2 to 7 bytes. Copied word by word, each load would
        // wait for the store before it, and loading the pattern back from
        // the destination would wait on stores it can't be forwarded from.
        // So the pattern is built in a register from one load of the source:
        // its first `offset` bytes, repeated by a multiply with a one every
        // `offset` bytes (they don't overlap, so nothing carries). Then it is
        // stored on and on, as many whole periods further each time as fit
        // in its 16 bytes.
        let v = u64::from_le_bytes(*w.first_chunk().unwrap());
        let period = u128::from(v & (u64::MAX >> (64 - 8 * offset)));
        let pattern = period.wrapping_mul(REPEAT[offset & 7]).to_le_bytes();
        let step = usize::from(PATTERN_STEP[offset & 7]);
        // One array for all the stores, so that they need no bounds checks:
        // `i < length <= MAX_MATCH_LEN`.
        let out: &mut [u8; MAX_MATCH_LEN + 16] = w[offset..].first_chunk_mut().unwrap();
        loop {
            *out[i..].first_chunk_mut().unwrap() = pattern;
            i += step;
            if i >= length {
                break;
            }
        }
    }
}

/// For a period of `p` bytes (2 to 7), a one at every `p`-th byte of 16.
const REPEAT: [u128; 8] = {
    let mut r = [0; 8];
    let mut p = 2;
    while p < 8 {
        let mut k = 0;
        while k < 16 {
            r[p] |= 1 << (8 * k);
            k += p;
        }
        p += 1;
    }
    r
};

/// For a period of `p` bytes (2 to 7), the whole periods in 16 bytes:
/// `16 / p * p`, without a division.
const PATTERN_STEP: [u8; 8] = [16, 16, 16, 15, 16, 15, 12, 14];

/// Copies the `length`-byte match at `offset` back to `output[dst..]`, near
/// the end of `output`. It may write past the match, but not past the end.
#[inline(always)]
pub(super) fn copy_match_tail(output: &mut [u8], dst: usize, offset: usize, length: usize) {
    const SPAN: usize = 5 * WORDBYTES;
    // Most matches are short and from further back than a word.
    if length <= SPAN && offset >= WORDBYTES {
        if let Some(w) = output.get_mut(dst - offset..dst + SPAN) {
            for k in 0..5 {
                let x = *w[k * WORDBYTES..].first_chunk::<WORDBYTES>().unwrap();
                *w[offset + k * WORDBYTES..].first_chunk_mut().unwrap() = x;
            }
            return;
        }
    }
    copy_other_match(output, dst, offset, length);
}

/// [`copy_match_tail`] for what is long or close, which in a small stream is
/// rare enough that a call costs less than having this in the loop.
#[inline(never)]
fn copy_other_match(output: &mut [u8], dst: usize, offset: usize, length: usize) {
    if output.len() - dst >= MATCH_SPAN {
        copy_match(output, dst, offset, length);
    } else {
        copy_match_slow(output, dst, offset, length);
    }
}

/// Copies the `length`-byte match at `offset` back to `output[dst..]`
/// without writing past it.
#[inline(always)]
pub(super) fn copy_match_slow(output: &mut [u8], dst: usize, offset: usize, length: usize) {
    if length <= 16 {
        // Most matches are short, and a byte loop is cheaper than a
        // `memmove` call for them.
        for i in dst..dst + length {
            output[i] = output[i - offset];
        }
        return;
    }
    // The bytes from `src` repeat with period `offset`, so each pass can
    // copy everything written so far, which doubles the span each time.
    let src = dst - offset;
    let end = dst + length;
    let mut pos = dst;
    while pos < end {
        let n = (pos - src).min(end - pos);
        output.copy_within(src..src + n, pos);
        pos += n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    /// Checks `copy` against a byte-by-byte copy, at every offset where the
    /// copies work differently (a byte, a pattern of 2 to 7, words that
    /// overlap their source or not) and every length, with `room` bytes of
    /// buffer after the match. With `overruns`, `copy` may write into them.
    fn check_against_byte_copy(
        copy: fn(&mut [u8], usize, usize, usize),
        room: usize,
        overruns: bool,
    ) {
        let start: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
        for offset in 1..=70 {
            for length in 3..=MAX_MATCH_LEN {
                let dst = 100;
                let mut want = start.clone();
                want.resize(dst + length + room, 0);
                let mut got = want.clone();
                for i in dst..dst + length {
                    want[i] = want[i - offset];
                }
                copy(&mut got, dst, offset, length);
                let checked = if overruns { dst + length } else { want.len() };
                assert_eq!(
                    got[..checked],
                    want[..checked],
                    "offset {offset}, length {length}"
                );
            }
        }
    }

    #[test]
    fn copy_match_matches_byte_copy() {
        check_against_byte_copy(copy_match, MATCH_SPAN, true);
    }

    #[test]
    fn copy_match_tail_matches_byte_copy() {
        for room in [0, 1, 7, 8, 39, 40, 100] {
            check_against_byte_copy(copy_match_tail, room, true);
        }
    }

    #[test]
    fn copy_match_slow_matches_byte_copy() {
        check_against_byte_copy(copy_match_slow, 8, false);
    }
}
