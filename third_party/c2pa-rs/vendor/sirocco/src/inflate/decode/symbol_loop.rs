//! The fastloop that decodes one symbol at a time, for small blocks and the end
//! of the output, and for all blocks on 32-bit targets.

use super::*;

/// The one compiled copy of each variant of [`symbol_loop()`] without BMI2,
/// shared by the one-shot and resumable decode loops.
#[inline(never)]
pub(super) fn symbol_loop_default<C: CodeTables, const WRITE: bool, const TAIL: bool>(
    t: &C,
    s: &mut FastState<'_>,
) -> FastExit {
    symbol_loop::<C, WRITE, TAIL>(t, s)
}

/// [`symbol_loop()`] compiled with BMI2, shared like [`symbol_loop_default`].
#[cfg(all(target_arch = "x86_64", not(target_feature = "bmi2"), feature = "std"))]
#[target_feature(enable = "bmi2")]
#[inline(never)]
pub(super) fn symbol_loop_bmi2<C: CodeTables, const WRITE: bool, const TAIL: bool>(
    t: &C,
    s: &mut FastState<'_>,
) -> FastExit {
    symbol_loop::<C, WRITE, TAIL>(t, s)
}

/// Output bytes that the `TAIL` variant needs ahead of it to start an
/// iteration: room for the literals it may write, three or, of the static code,
/// four. It checks that each match fits as it comes up.
const fn tail_min_out_room<C: CodeTables>() -> usize {
    if C::STATIC {
        4
    } else {
        3
    }
}

/// Whether [`symbol_loop()`] decodes up to two extra literals per iteration.
/// True on 64-bit targets.
const EXTRA_LITERALS: bool =
    can_consume_and_then_preload(2 * WIDE_TABLEBITS + LENGTH_MAXBITS, OFFSET_TABLEBITS)
        && can_consume_and_then_preload(
            2 * WIDE_TABLEBITS + MAX_LITLEN_CODEWORD_LEN,
            WIDE_TABLEBITS,
        );

/// The longest offset that can need a refill before the next litlen preload.
const OFFSET_MAX_REFILL_BITS: u32 = if OFFSET_MAXBITS - OFFSET_TABLEBITS > OFFSET_MAXFASTBITS {
    OFFSET_MAXBITS - OFFSET_TABLEBITS
} else {
    OFFSET_MAXFASTBITS
};

/// Looks up and consumes the subtable entry that `pointer` leads to, for the
/// `TAIL` variant. Returns it, the bit buffer from before and what is left, or
/// `None` for a match that doesn't fit in `room`, and always on 32-bit, where
/// the rest of the symbol takes a refill, which can't be undone.
// Not inlined: for so rare a case, it would take registers from the loop.
#[cold]
#[inline(never)]
fn subtable_symbol<C: CodeTables>(
    t: &C,
    mut bits: Bits,
    pointer: u32,
    room: usize,
) -> Option<(u32, BitBuf, Bits)> {
    let entry = t.litlen(bits.subtable_index(pointer));
    let saved_bitbuf = bits.buf;
    bits.consume_entry(entry);
    let fits = entry & (HUFFDEC_LITERAL | HUFFDEC_END_OF_BLOCK) != 0
        || entry_value(entry, saved_bitbuf) <= room;
    (EXTRA_LITERALS && fits).then_some((entry, saved_bitbuf, bits))
}

/// Decodes the symbols of a Huffman block for as long as the input and
/// output are far enough from their ends that each iteration can work in
/// fixed-size windows of them, which spares it most bounds checks. This is
/// where nearly all the time goes, and it needs nothing from the callers'
/// variants: it never pauses, and it can't read past the end of the input.
/// The bit buffer is refilled and the next litlen entry preloaded before
/// each iteration to hide latency.
///
/// With `TAIL`, it runs to within a few bytes of the end of the output
/// instead of a whole match's worth, copies matches without overrunning
/// them, and stops before one that doesn't fit. That variant finishes the
/// output after the main one stops, and decodes small outputs (such as most
/// git objects) whole.
///
/// `t`'s litlen and offset tables must be built for the current block, or
/// the output is garbage.
#[inline(always)]
fn symbol_loop<C: CodeTables, const WRITE: bool, const TAIL: bool>(
    t: &C,
    s: &mut FastState<'_>,
) -> FastExit {
    let FastState {
        input,
        ref mut output,
        out_len,
        in_pos,
        mut out_pos,
        mut bits,
    } = *s;
    let mut saved_bitbuf: BitBuf;
    let mut entry: u32;
    // The main variant runs only on tables of the full width (see
    // `Tables::widen_litlen`), so its mask is a constant, which spares it a
    // register: without that, x86-64 spilled more in the loop. The tail
    // variant takes the table's own.
    let litlen_tablemask = if TAIL {
        t.litlen_mask()
    } else {
        bitmask(C::LITLEN_BITS) as usize
    };
    // Whether to look up two literals of the static code at once. Longer blocks
    // go to the main variant, where that is slower.
    let literal_pairs = TAIL && C::STATIC && EXTRA_LITERALS;
    // The input not yet refilled from.
    let mut rest = &input[in_pos..];

    macro_rules! refill {
        () => {
            let held = bits.refill(BitBuf::from_le_bytes(*rest.first_chunk().unwrap()));
            rest = &rest[WORDBYTES - 1 - held..];
        };
    }

    // Writes the literal of the literal entry `$e`.
    macro_rules! write_literal {
        ($e:expr) => {
            let e: u32 = $e;
            if WRITE {
                output[out_pos] = (e >> 8) as u8;
            }
            out_pos += 1;
        };
    }

    let exit = 'done: {
        // Taken from `output` itself when writing, so that the compiler can
        // see the stores are in bounds.
        let out_len = if WRITE { output.len() } else { out_len };
        let margin = if TAIL {
            tail_min_out_room::<C>() - 1
        } else {
            FASTLOOP_MAX_BYTES_WRITTEN
        };
        let Some(out_end) = out_len.checked_sub(margin) else {
            break 'done FastExit::Margin;
        };
        if rest.len() < FASTLOOP_IN_WINDOW || out_pos >= out_end {
            break 'done FastExit::Margin;
        }
        debug_assert!(
            TAIL || t.litlen_mask() == litlen_tablemask,
            "a narrow table in the main fastloop"
        );
        refill!();
        entry = t.litlen(bits.buf & litlen_tablemask);
        loop {
            // Room for all that an iteration reads and writes. Besides
            // keeping clear of the buffers' ends, this lets the compiler
            // drop the bounds checks on refills and literal stores.
            if rest.len() < FASTLOOP_IN_WINDOW || out_pos >= out_end {
                // The block mostly ends where the output does, after at most
                // two more literals. The bits for all of them are there.
                if TAIL && EXTRA_LITERALS {
                    for _ in 1..tail_min_out_room::<C>() {
                        if entry & HUFFDEC_LITERAL == 0 || out_pos >= out_len {
                            break;
                        }
                        bits.consume_entry(entry);
                        write_literal!(entry);
                        entry = t.litlen(bits.buf & litlen_tablemask);
                    }
                    if entry & (HUFFDEC_LITERAL | HUFFDEC_END_OF_BLOCK | HUFFDEC_INVALID)
                        == HUFFDEC_END_OF_BLOCK
                    {
                        bits.consume_entry(entry);
                        break 'done FastExit::EndOfBlock;
                    }
                }
                break 'done FastExit::Margin;
            }
            'next: {
                if literal_pairs && entry & HUFFDEC_LITERAL != 0 {
                    // A static literal's codeword has 8 or 9 bits, so look up
                    // what comes after either at once, not after its lookup.
                    // Adding its bits to those of the entry spares doing so
                    // later, and keeps the compiler from making a single load
                    // of the two, which would wait for `entry` again.
                    let after = |bits: Bits| {
                        [8, 9].map(|len| {
                            t.litlen((bits.buf >> len) & litlen_tablemask)
                                .wrapping_add(len)
                        })
                    };
                    let mut ahead = after(bits);
                    'run: loop {
                        macro_rules! pair {
                            () => {
                                let both = select_unpredictable(entry & 1 != 0, ahead[1], ahead[0]);
                                let run: &mut [u8; 2] =
                                    output[out_pos..].first_chunk_mut().unwrap();
                                run[0] = (entry >> 8) as u8;
                                if both & HUFFDEC_LITERAL == 0 {
                                    out_pos += 1;
                                    bits.consume_entry(entry);
                                    entry = both.wrapping_sub(entry & 0xFF);
                                    break 'run;
                                }
                                run[1] = (both >> 8) as u8;
                                out_pos += 2;
                                bits.consume_entry(both);
                                entry = t.litlen(bits.buf & litlen_tablemask);
                                if entry & HUFFDEC_LITERAL == 0 {
                                    break 'run;
                                }
                                ahead = after(bits);
                            };
                        }
                        pair!();
                        pair!();
                        // After the lookups, so that they don't wait for it.
                        refill!();
                        if rest.len() < FASTLOOP_IN_WINDOW || out_pos >= out_end {
                            break 'next;
                        }
                    }
                }
                // Consume the litlen entry, keeping the original bits
                // in case extra length bits must be extracted.
                saved_bitbuf = bits.buf;
                bits.consume_entry(entry);

                if !literal_pairs && entry & HUFFDEC_LITERAL != 0 {
                    // A literal that needed no subtable. On 64-bit,
                    // decode up to two more right away.
                    if EXTRA_LITERALS {
                        // Up to three literals, written to `run`.
                        // Without writes, a scratch array that the
                        // compiler removes.
                        let mut scratch = [0; 3];
                        let run: &mut [u8; 3] = if WRITE {
                            output[out_pos..].first_chunk_mut().unwrap()
                        } else {
                            &mut scratch
                        };
                        let mut n = 0;
                        macro_rules! write_literal {
                            ($e:expr) => {
                                let e: u32 = $e;
                                run[n] = (e >> 8) as u8;
                                n += 1;
                            };
                        }
                        let lit = entry;
                        entry = t.litlen(bits.buf & litlen_tablemask);
                        saved_bitbuf = bits.buf;
                        bits.consume_entry(entry);
                        write_literal!(lit);
                        if entry & HUFFDEC_LITERAL != 0 {
                            let lit = entry;
                            entry = t.litlen(bits.buf & litlen_tablemask);
                            saved_bitbuf = bits.buf;
                            bits.consume_entry(entry);
                            write_literal!(lit);
                            if entry & HUFFDEC_LITERAL != 0 {
                                // In lieu of the primary item, so it
                                // doesn't count as an extra.
                                let lit = entry;
                                entry = t.litlen(bits.buf & litlen_tablemask);
                                refill!();
                                write_literal!(lit);
                                out_pos += n;
                                break 'next;
                            }
                        }
                        out_pos += n;
                    } else {
                        const _: () =
                            assert!(can_consume_and_then_preload(WIDE_TABLEBITS, WIDE_TABLEBITS));
                        let lit = entry;
                        entry = t.litlen(bits.buf & litlen_tablemask);
                        refill!();
                        write_literal!(lit);
                        break 'next;
                    }
                }

                // Not a literal: a length, a subtable pointer, or end
                // of block.
                if TAIL
                    && entry & HUFFDEC_EXCEPTIONAL == 0
                    && entry_value(entry, saved_bitbuf) > out_len - out_pos
                {
                    // A match that doesn't fit goes to the generic loop, which
                    // can pause or fail cleanly before it. Nothing since the
                    // entry was consumed, so put its bits back.
                    bits.unconsume_entry(saved_bitbuf, entry);
                    break 'done FastExit::Margin;
                }
                if entry & HUFFDEC_EXCEPTIONAL != 0 {
                    if entry & HUFFDEC_END_OF_BLOCK != 0 {
                        // Or an invalid symbol, which only the static code
                        // and incomplete codes (of 1-bit codewords) have, so
                        // never from a subtable.
                        break 'done if entry & HUFFDEC_INVALID != 0 {
                            FastExit::BadData
                        } else {
                            FastExit::EndOfBlock
                        };
                    }

                    // Subtable pointer. The subtable entry may be a
                    // literal, a length or end of block.
                    if TAIL {
                        let room = out_len - out_pos;
                        let Some(found) = subtable_symbol(t, bits, entry, room) else {
                            // As above.
                            bits.unconsume_entry(saved_bitbuf, entry);
                            break 'done FastExit::Margin;
                        };
                        (entry, saved_bitbuf, bits) = found;
                    } else {
                        entry = t.litlen(bits.subtable_index(entry));
                        saved_bitbuf = bits.buf;
                        bits.consume_entry(entry);
                    }

                    if !can_consume_and_then_preload(MAX_LITLEN_CODEWORD_LEN, WIDE_TABLEBITS)
                        || !can_consume_and_then_preload(LENGTH_MAXBITS, OFFSET_TABLEBITS)
                    {
                        refill!();
                    }
                    if entry & HUFFDEC_LITERAL != 0 {
                        let lit = entry;
                        entry = t.litlen(bits.buf & litlen_tablemask);
                        refill!();
                        write_literal!(lit);
                        break 'next;
                    }
                    if entry & HUFFDEC_END_OF_BLOCK != 0 {
                        break 'done FastExit::EndOfBlock;
                    }
                }

                // Match length: base from the entry plus extra bits,
                // which were already consumed along with the entry.
                let length = entry_value(entry, saved_bitbuf);

                // Match offset. Enough bits are preloadable to look up
                // the offset entry; a refill may be needed before
                // consuming it.
                const _: () = assert!(can_consume_and_then_preload(
                    LENGTH_MAXFASTBITS,
                    OFFSET_TABLEBITS
                ));
                entry = t.offset(bits.peek(OFFSET_TABLEBITS));
                if can_consume_and_then_preload(OFFSET_MAXBITS, WIDE_TABLEBITS) {
                    // 64-bit: at most one refill, then the whole
                    // offset plus the next litlen preload fit.
                    if entry & HUFFDEC_EXCEPTIONAL != 0 {
                        if bits.avail() < OFFSET_MAXBITS + WIDE_TABLEBITS - PRELOAD_SLACK {
                            refill!();
                        }
                        bits.consume(OFFSET_TABLEBITS);
                        entry = t.offset(bits.subtable_index(entry));
                    } else if bits.avail() < OFFSET_MAXFASTBITS + WIDE_TABLEBITS - PRELOAD_SLACK {
                        refill!();
                    }
                } else {
                    // 32-bit.
                    refill!();
                    if entry & HUFFDEC_EXCEPTIONAL != 0 {
                        bits.consume(OFFSET_TABLEBITS);
                        entry = t.offset(bits.subtable_index(entry));
                        refill!();
                        const _: () = assert!(can_consume(OFFSET_MAXBITS - OFFSET_TABLEBITS));
                    } else {
                        const _: () = assert!(can_consume(OFFSET_MAXFASTBITS));
                    }
                }
                saved_bitbuf = bits.buf;
                bits.consume_entry(entry);
                let offset = entry_value(entry, saved_bitbuf);

                // Validate the offset; needed even in the fastloop.
                if bad_offset::<WRITE>(offset, out_pos) {
                    break 'done FastExit::BadData;
                }

                // Preload the next litlen entry before copying, so its latency
                // overlaps the copy.
                if !can_consume_and_then_preload(OFFSET_MAX_REFILL_BITS, WIDE_TABLEBITS)
                    && bits.avail() < WIDE_TABLEBITS - PRELOAD_SLACK
                {
                    refill!();
                }
                entry = t.litlen(bits.buf & litlen_tablemask);
                if WRITE {
                    if TAIL {
                        // It fits, as checked above, but maybe without room
                        // to spare.
                        copy_match_tail(output, out_pos, offset, length);
                    } else {
                        copy_match(output, out_pos, offset, length);
                    }
                }
                // Last, so that fewer values need a register across the copy.
                refill!();
                out_pos += length;
            }
        }
    };
    (s.in_pos, s.out_pos, s.bits) = (input.len() - rest.len(), out_pos, bits);
    exit
}
