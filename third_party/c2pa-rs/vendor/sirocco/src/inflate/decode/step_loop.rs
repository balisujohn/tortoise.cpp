//! The fastloop for blocks with a [step table](super::step_table), which decodes
//! whole steps with it.

use super::step_table::{
    Step, StepTable, LENGTH_ONLY as NOT_STEP, MAX_STEP_BITS, OTHER, STEP_TABLEBITS,
};
use super::*;

/// [`step_loop()`] without BMI2, shared like [`symbol_loop_default`].
#[inline(never)]
pub(super) fn step_loop_default<const WRITE: bool, const COPY: usize>(
    t: &Tables,
    s: &mut FastState<'_>,
) -> FastExit {
    step_loops::<WRITE, COPY>(t, s, touch_ahead, choose_default)
}

/// [`step_loop()`] compiled with BMI2, shared like [`symbol_loop_default`].
#[cfg(all(target_arch = "x86_64", not(target_feature = "bmi2"), feature = "std"))]
#[target_feature(enable = "bmi2,sse4.1")]
#[inline(never)]
pub(super) fn step_loop_bmi2<const WRITE: bool, const COPY: usize>(
    t: &Tables,
    s: &mut FastState<'_>,
) -> FastExit {
    #[cfg(sirocco_prefetch)]
    let load_ahead = |window: &[u8], pos| prefetch_ahead(window, pos);
    #[cfg(not(sirocco_prefetch))]
    let load_ahead = touch_ahead;
    step_loops::<WRITE, COPY>(t, s, load_ahead, |copied, step, second| {
        choose_sse(copied, step, second)
    })
}

/// What [`step_loop()`] copies at once of a match that isn't a step. Few
/// are longer, and so the branch for those is easy to predict.
const FIRST_COPY: usize = 96;
/// The farthest that a match can reach back.
const MAX_OFFSET: usize = 32768;
/// The size of the output window that [`step_loop()`] works in, if the
/// output is that big. It starts `MAX_OFFSET` before the output position, so
/// that every match starts in it. That needs no check then, and an index
/// masked to `WINDOW_MASK` no bounds check either.
const BIG_WINDOW: usize = WINDOW_MASK + 1 + WINDOW_ROOM;
const WINDOW_MASK: usize = (1 << 16) - 1;
/// Where in it iterations stop, so that not even the last one gets past what
/// the mask leaves as it is.
const WINDOW_END: usize = WINDOW_MASK + 1 - 2 * LONGEST_COPY;
/// How far from the end of the window iterations stop. An iteration makes far
/// less output, but this lets the compiler see that it fits.
const WINDOW_ROOM: usize = COPY_ROOM + TOUCH_AHEAD;
const COPY_ROOM: usize = 700;
/// How far ahead of the output to load from it, to have it in the cache when
/// it is written. Stores that miss the cache would soon fill the store buffer
/// and hold up the loop, as each step makes several.
const TOUCH_AHEAD: usize = 512;

/// Loads from the output ahead of `pos`, for [`step_loop()`].
#[inline(always)]
fn touch_ahead(window: &[u8], pos: usize) {
    core::hint::black_box(window[pos + TOUCH_AHEAD]);
}

/// The same with prefetches, which unlike a load don't hold up what comes
/// after them until they are done. So it can afford two cache lines.
#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "bmi2"),
    feature = "std",
    sirocco_prefetch
))]
#[target_feature(enable = "sse")]
#[inline]
fn prefetch_ahead(window: &[u8], pos: usize) {
    use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
    // These may be past the end: a prefetch never faults.
    let ahead = window.as_ptr().wrapping_add(pos + 768);
    _mm_prefetch::<_MM_HINT_T0>(ahead.cast());
    _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(64).cast());
}

/// What a step writes first: its literals, or else the copied bytes.
#[inline(always)]
fn choose_default(copied: (u64, u64), step: &Step, second: &u8) -> (u64, u64) {
    let literals = u16::from_le_bytes([step.word() as u8, *second]);
    let first = select_unpredictable(step.is_literals(), literals.into(), copied.0);
    (first, copied.1)
}

/// The same on both words at once. That takes fewer instructions, and none of
/// the registers that the rest of the loop is short of.
#[cfg(all(target_arch = "x86_64", not(target_feature = "bmi2"), feature = "std"))]
#[target_feature(enable = "sse4.1")]
#[allow(clippy::trivially_copy_pass_by_ref)] // Loaded as late as it is needed.
#[inline]
fn choose_sse(copied: (u64, u64), step: &Step, second: &u8) -> (u64, u64) {
    use core::arch::x86_64::{
        _mm_blendv_pd, _mm_castpd_si128, _mm_castsi128_pd, _mm_cvtsi128_si64, _mm_cvtsi32_si128,
        _mm_insert_epi8, _mm_set_epi64x, _mm_shuffle_epi32, _mm_unpackhi_epi64,
    };
    let copied = _mm_set_epi64x(copied.1 as i64, copied.0 as i64);
    let word = _mm_insert_epi8::<1>(_mm_cvtsi32_si128(step.word() as i32), i32::from(*second));
    // The highest bit of each half says which to take. For literals just the
    // first bytes count.
    let mask = _mm_shuffle_epi32::<0>(word);
    let chosen = _mm_castpd_si128(_mm_blendv_pd(
        _mm_castsi128_pd(word),
        _mm_castsi128_pd(copied),
        _mm_castsi128_pd(mask),
    ));
    let high = _mm_unpackhi_epi64(chosen, chosen);
    (
        _mm_cvtsi128_si64(chosen) as u64,
        _mm_cvtsi128_si64(high) as u64,
    )
}

/// Copies words of `$window` from `$from` on to `$pos` on: the first two through
/// `$first`, and one for each name and place that follow. A word stored between
/// the loads would hold up those that overlap it, so each has a variable, and
/// no array: that would be on the stack.
macro_rules! copy_words {
    ($window:ident, $COPY:ident, $FAR:ident, $from:ident, $pos:ident, $first:ident $(, $word:ident $at:literal)*) => {{
        let source: &[u8; $COPY] = $window[$from..].first_chunk().unwrap();
        let load = |at: usize| u64::from_le_bytes(*source[at..].first_chunk().unwrap());
        $(let $word = load($at);)*
        let (low, high) = $first((load(0), load(8)));
        // For all of the output, one check here does for all of the stores. A
        // window's size tells the compiler as much without.
        let (to, start) = if $FAR {
            (&mut *$window, $pos)
        } else {
            (&mut $window[$pos..][..FASTLOOP_MAX_BYTES_WRITTEN], 0)
        };
        to[start..][..8].copy_from_slice(&low.to_le_bytes());
        to[start + 8..][..8].copy_from_slice(&high.to_le_bytes());
        $(to[start + $at..][..8].copy_from_slice(&$word.to_le_bytes());)*
    }};
}

/// [`step_loop()`] for all of a block that is far enough from the ends of the
/// input and output.
#[inline(always)]
fn step_loops<const WRITE: bool, const COPY: usize>(
    t: &Tables,
    s: &mut FastState<'_>,
    load_ahead: impl Fn(&[u8], usize),
    choose: impl Fn((u64, u64), &Step, &u8) -> (u64, u64),
) -> FastExit {
    // Whether the window fits in the output, so that it can ever be `FAR`.
    let big = !WRITE || s.out_len >= BIG_WINDOW;
    let near_len = if big {
        s.out_len.min(MAX_OFFSET + FASTLOOP_MAX_BYTES_WRITTEN)
    } else {
        s.out_len
    };
    loop {
        let far = big && s.out_pos >= MAX_OFFSET;
        let exit = if far {
            step_loop::<WRITE, COPY, true>(t, s, s.out_len, &load_ahead, &choose)
        } else {
            step_loop::<WRITE, COPY, false>(t, s, near_len, &load_ahead, &choose)
        };
        match exit {
            FastExit::Margin if !far && big && s.out_pos >= MAX_OFFSET => {}
            // Here rather than in the loop, whose register allocation it would
            // get in the way of.
            FastExit::Other => {
                if let Some(exit) = other_symbol::<WRITE>(t.codes(), s) {
                    return exit;
                }
            }
            exit => return exit,
        }
    }
}

/// Decodes a symbol that the step table has as `OTHER`, for which
/// [`step_loop()`] left enough bits, and enough room in the output. Returns
/// how the block ended, if it did.
#[inline(never)]
fn other_symbol<const WRITE: bool>(codes: &Codes, s: &mut FastState<'_>) -> Option<FastExit> {
    let mut saved = s.bits.buf;
    let mut entry = codes.litlen[s.bits.peek(LITLEN_TABLEBITS)];
    s.bits.consume_entry(entry);
    if entry & (HUFFDEC_LITERAL | HUFFDEC_SUBTABLE_POINTER) == HUFFDEC_SUBTABLE_POINTER {
        entry = codes.litlen[s.bits.subtable_index(entry)];
        saved = s.bits.buf;
        s.bits.consume_entry(entry);
    }
    if entry & HUFFDEC_LITERAL != 0 {
        if WRITE {
            s.output[s.out_pos] = (entry >> 8) as u8;
        }
        s.out_pos += 1;
        return None;
    }
    if entry & HUFFDEC_EXCEPTIONAL != 0 {
        return Some(if entry & HUFFDEC_INVALID != 0 {
            FastExit::BadData
        } else {
            FastExit::EndOfBlock
        });
    }
    let length = entry_value(entry, saved);
    let offset = decode_offset(codes, &mut s.bits);
    if bad_offset::<WRITE>(offset, s.out_pos) {
        return Some(FastExit::BadData);
    }
    if WRITE {
        copy_match(s.output, s.out_pos, offset, length);
    }
    s.out_pos += length;
    None
}

/// The main fastloop for blocks with a [step table](super::step_table), which
/// `t` must have ready, for copies of `COPY` bytes in the first `len` bytes of
/// the output. It decodes whole steps, two for each refill, and lengths that
/// are not part of one. It stops where the main [`symbol_loop`] would or some way before.
///
/// The steps are a loop of their own, that leaves for anything else, so that
/// nothing else takes registers from it. Once the output is `FAR` enough, at
/// least `MAX_OFFSET` from its start, no offset can reach back too far, and the
/// loop works in a window of the output that slides along: as the compiler
/// knows its size, one check for a whole iteration does for all of its loads
/// and stores. Until then, and for outputs smaller than the window, each step
/// takes more checks.
///
/// Without `WRITE`, all it needs of a step is how much output it makes and,
/// until it is `FAR`, its offset.
#[inline(always)]
fn step_loop<const WRITE: bool, const COPY: usize, const FAR: bool>(
    t: &Tables,
    s: &mut FastState<'_>,
    len: usize,
    load_ahead: &impl Fn(&[u8], usize),
    choose: &impl Fn((u64, u64), &Step, &u8) -> (u64, u64),
) -> FastExit {
    let FastState {
        input,
        ref mut output,
        in_pos,
        out_pos,
        bits,
        ..
    } = *s;
    let Some((codes, step_table)) = t.steps() else {
        return FastExit::Margin;
    };
    // The window, or else all `len` bytes.
    let windowed = WRITE && FAR;
    let (size, room) = if windowed {
        (BIG_WINDOW, WINDOW_ROOM)
    } else {
        (len, FASTLOOP_MAX_BYTES_WRITTEN)
    };
    if len < size || size < room {
        return FastExit::Margin;
    }
    let mut rest = &input[in_pos..];
    let last = len - size;
    let mut base = 0;
    // The output position in the window.
    let mut pos = out_pos;
    // The bit buffer, and how many of its first `MAX_BITSLEFT` bits have been
    // consumed (in its low 6 bits; the rest is garbage).
    let mut buf = bits.buf;
    let mut used = !bits.left;
    macro_rules! refill {
        () => {
            let word = BitBuf::from_le_bytes(*rest.first_chunk().unwrap());
            buf |= word.wrapping_shl(!used);
            rest = &rest[(used >> 3) as usize & 7..];
            used &= 7;
        };
    }
    // The next step: its index and its bits. As its bits are looked up before
    // the refill, no step waits for one.
    let mut index;
    let mut next;
    macro_rules! look_up {
        () => {
            index = StepTable::index(buf);
            next = step_table.bits(index);
        };
    }

    let exit = 'done: loop {
        // Slide the window as far as it goes.
        if windowed {
            let out_pos = base + pos;
            base = out_pos.saturating_sub(MAX_OFFSET).min(last);
            pos = out_pos - base;
        }
        let window: &mut [u8] = if !WRITE {
            &mut []
        } else if FAR {
            output[base..].first_chunk_mut::<BIG_WINDOW>().unwrap()
        } else {
            &mut output[..len]
        };
        let end = if windowed { WINDOW_END } else { size - room };
        if rest.len() < FASTLOOP_IN_WINDOW || pos >= end {
            break FastExit::Margin;
        }
        refill!();
        look_up!();
        // Throughout, `used` has the next step's bits already. That also
        // keeps the compiler from carrying `next` in a byte: extending it
        // again would take each step a cycle longer.
        used += next;
        loop {
            // The steps. Here the bit buffer has just been refilled.
            while rest.len() >= FASTLOOP_IN_WINDOW && pos < end && next < NOT_STEP {
                macro_rules! step {
                    () => {
                        let (saved, taken) = (buf, next);
                        buf = buf.wrapping_shr(next);
                        let step = step_table.step(index);
                        look_up!();
                        if WRITE || !FAR {
                            let extra = step.extra(saved, taken);
                            // The start of a match. For literals, whose copy is
                            // of no use, anywhere that is in bounds.
                            let start = pos.wrapping_sub(step.value(extra));
                            let from = if FAR {
                                start & WINDOW_MASK
                            } else {
                                // An `if` might become a branch, which would
                                // often be mispredicted.
                                select_unpredictable(step.is_literals(), 0, start)
                            };
                            // Before the start of the output, it wrapped around.
                            if !FAR && from >= end {
                                break 'done FastExit::BadData;
                            }
                            if WRITE {
                                // Of a step of literals, those are the first words.
                                let first = |copied| choose(copied, step, step_table.second(extra));
                                match COPY {
                                    SHORT_COPY => copy_words!(window, COPY, FAR, from, pos, first),
                                    LONG_COPY => copy_words!(window, COPY, FAR, from, pos, first, a 16, b 24),
                                    _ => copy_words!(
                                        window, COPY, FAR, from, pos, first,
                                        a 16, b 24, c 32, d 40, e 48, f 56
                                    ),
                                }
                            }
                        }
                        pos += step.len();
                    };
                }
                const _: () = assert!(
                    !HAS_STEPS || can_consume_and_then_preload(2 * MAX_STEP_BITS, STEP_TABLEBITS)
                );
                step!();
                if next >= NOT_STEP || !FAR && pos >= end {
                    refill!();
                    used += next;
                    break;
                }
                used += next;
                step!();
                refill!();
                used += next;
                if windowed {
                    load_ahead(window, pos);
                }
            }
            if rest.len() < FASTLOOP_IN_WINDOW || pos >= end {
                used = used.wrapping_sub(next);
                break;
            }

            // A literal with a long codeword, a match that is long or close
            // or has long codewords, or the end of the block. One refill
            // lasts for all of it.
            let mut bits = Bits { buf, left: !used };
            if next >= OTHER {
                // Its bits are not known, and count as none.
                break 'done FastExit::Other;
            }
            bits.buf = buf.wrapping_shr(next);
            let step = step_table.step(index);
            let length = step.value(step.extra(buf, next));
            let offset = decode_offset(codes, &mut bits);
            if bad_offset::<WRITE>(offset, pos) {
                return FastExit::BadData;
            }
            (buf, used) = (bits.buf, !bits.left);
            look_up!();
            refill!();
            used += next;
            if WRITE {
                // Loaded before any of it is stored, so only a match that
                // overlaps itself needs the other way.
                if offset >= length {
                    let first: [u8; FIRST_COPY] = *window[pos - offset..].first_chunk().unwrap();
                    window[pos..][..FIRST_COPY].copy_from_slice(&first);
                    if length <= FIRST_COPY {
                        pos += length;
                        continue;
                    }
                }
                copy_match(window, pos, offset, length);
            }
            pos += length;
        }
    };
    let left = !used & MAX_BITSLEFT;
    (s.in_pos, s.out_pos, s.bits) = (input.len() - rest.len(), base + pos, Bits { buf, left });
    exit
}

/// Decodes the offset at the front of `bits`, or 0 for an invalid one.
#[inline(always)]
fn decode_offset(codes: &Codes, bits: &mut Bits) -> usize {
    let mut entry = codes.offset[bits.peek(OFFSET_TABLEBITS)];
    if entry & HUFFDEC_EXCEPTIONAL != 0 {
        bits.consume(OFFSET_TABLEBITS);
        entry = codes.offset[bits.subtable_index(entry)];
    }
    let saved = bits.buf;
    bits.consume_entry(entry);
    entry_value(entry, saved)
}
