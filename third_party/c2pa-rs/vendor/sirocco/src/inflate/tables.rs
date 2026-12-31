//! Huffman decode tables, ported from libdeflate's `deflate_decompress.c`.
//!
//! See libdeflate for the full rationale; the comments here cover the entry
//! formats and the parts that differ.

use super::decode::step_table::{StepTable, Steps, Worth, HAS_STEPS};

/// Number of symbols in each DEFLATE code.
pub(super) const NUM_PRECODE_SYMS: usize = 19;
pub(super) const NUM_LITLEN_SYMS: usize = 288;
pub(super) const NUM_OFFSET_SYMS: usize = 32;
/// The most symbols of any code: the litlen code's.
const MAX_NUM_SYMS: usize = NUM_LITLEN_SYMS;

pub(super) const MAX_PRE_CODEWORD_LEN: u32 = 7;
pub(super) const MAX_LITLEN_CODEWORD_LEN: u32 = 15;
const MAX_OFFSET_CODEWORD_LEN: u32 = 15;
pub(super) const MAX_CODEWORD_LEN: usize = 15;

const MAX_EXTRA_LENGTH_BITS: u32 = 5;
const MAX_EXTRA_OFFSET_BITS: u32 = 13;
pub(super) const MAX_MATCH_LEN: usize = 258;

/// The precode can repeat a zero `MAX_RUN` times when only one length is
/// left, so the lengths array has this much slack at the end.
const MAX_LENS_OVERRUN: usize = MAX_RUN - 1;
pub(super) const MAX_RUN: usize = 138;

/// Main table bits and worst-case table sizes (main table plus subtables),
/// computed with zlib's `enough` utility.
pub(super) const PRECODE_TABLEBITS: u32 = 7;
const PRECODE_ENOUGH: usize = 128;
/// The litlen main table's most bits: one fewer than libdeflate's, for a table
/// little more than half the size.
pub(super) const LITLEN_TABLEBITS: u32 = 10;
/// The most entries that any valid code needs, subtables included: zlib's
/// `enough 288 10 15`.
const LITLEN_ENOUGH: usize = 1334;
/// The same for the [wide](WideCodes) litlen table: `enough 288 11 15`. Targets
/// without a step table have no memory for it.
pub(super) const WIDE_TABLEBITS: u32 = if HAS_STEPS { 11 } else { LITLEN_TABLEBITS };
const WIDE_LITLEN_ENOUGH: usize = 2342;
pub(super) const OFFSET_TABLEBITS: u32 = 8;
const OFFSET_ENOUGH: usize = 402;

/// Set on literal entries in the litlen table. The high bit, so testing it is
/// a sign test on most CPUs.
pub(super) const HUFFDEC_LITERAL: u32 = 0x8000_0000;
/// Set when either `HUFFDEC_SUBTABLE_POINTER` or `HUFFDEC_END_OF_BLOCK` is.
pub(super) const HUFFDEC_EXCEPTIONAL: u32 = 0x0000_8000;
pub(super) const HUFFDEC_SUBTABLE_POINTER: u32 = 0x0000_4000;
pub(super) const HUFFDEC_END_OF_BLOCK: u32 = 0x0000_2000;
/// Set, along with `HUFFDEC_END_OF_BLOCK`, on the entries of the litlen
/// symbols 286 and 287, which RFC 1951 reserves, and of the codewords an
/// incomplete litlen code lacks. Decoding one ends the block
/// as an error, so the decode loops pay for the check once per block rather
/// than once per symbol.
pub(super) const HUFFDEC_INVALID: u32 = 0x0000_1000;

/// Most bits a match length can take: codeword plus extra bits.
pub(super) const LENGTH_MAXBITS: u32 = MAX_LITLEN_CODEWORD_LEN + MAX_EXTRA_LENGTH_BITS;
/// Most bits a match length can take when it doesn't need a subtable.
pub(super) const LENGTH_MAXFASTBITS: u32 = WIDE_TABLEBITS + MAX_EXTRA_LENGTH_BITS;
pub(super) const OFFSET_MAXBITS: u32 = MAX_OFFSET_CODEWORD_LEN + MAX_EXTRA_OFFSET_BITS;
pub(super) const OFFSET_MAXFASTBITS: u32 = OFFSET_TABLEBITS + MAX_EXTRA_OFFSET_BITS;

/// Precode entries, for a run of codeword lengths each:
///
/// ```text
/// Bit 30:     1 for a run of the previous length (PRECODE_REPEAT)
/// Bit 27-24:  the length, or 0 for a run of the previous one
/// Bit 23-16:  run length base value
/// Bit 11-8:   codeword length
/// Bit 4-0:    codeword length + number of extra bits
/// ```
static PRECODE_DECODE_RESULTS: [u32; NUM_PRECODE_SYMS] = {
    let mut t = [0; NUM_PRECODE_SYMS];
    let mut i = 0;
    while i < 16 {
        t[i] = (i as u32) << 24 | 1 << 16;
        i += 1;
    }
    t[16] = PRECODE_REPEAT | 3 << 16 | 2;
    t[17] = 3 << 16 | 3;
    t[18] = 11 << 16 | 7;
    t
};

pub(super) const PRECODE_REPEAT: u32 = 1 << 30;

/// Litlen entries:
///
/// ```text
/// Literals:
///     Bit 31:     1 (HUFFDEC_LITERAL)
///     Bit 15-8:   literal value
///     Bit 3-0:    remaining codeword length
/// Lengths:
///     Bit 31:     0
///     Bit 24-16:  length base value
///     Bit 15-13:  0
///     Bit 11-8:   remaining codeword length
///     Bit 4-0:    remaining codeword length + number of extra bits
/// End of block, or an invalid symbol:
///     Bit 31:     0
///     Bit 15:     1 (HUFFDEC_EXCEPTIONAL)
///     Bit 14:     0
///     Bit 13:     1 (HUFFDEC_END_OF_BLOCK)
///     Bit 12:     1 for an invalid symbol (HUFFDEC_INVALID)
///     Bit 11-8:   remaining codeword length [not used]
///     Bit 3-0:    remaining codeword length
/// Subtable pointer:
///     Bit 31:     0
///     Bit 30-16:  index of start of subtable
///     Bit 15:     1 (HUFFDEC_EXCEPTIONAL)
///     Bit 14:     1 (HUFFDEC_SUBTABLE_POINTER)
///     Bit 13:     0
///     Bit 11-8:   number of subtable bits
///     Bit 3-0:    number of main table bits
/// ```
///
/// The low byte is always the number of bits to consume, so the decoder can
/// do `bitsleft -= entry`; the high bits of `bitsleft` are allowed to hold
/// garbage.
pub(super) static LITLEN_DECODE_RESULTS: [u32; NUM_LITLEN_SYMS] = {
    // Base and extra bits of length symbols 257 - 285.
    const BASE: [u32; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    let mut t = [0; NUM_LITLEN_SYMS];
    let mut i = 0;
    while i < 256 {
        t[i] = HUFFDEC_LITERAL | ((i as u32) << 8);
        i += 1;
    }
    t[256] = HUFFDEC_EXCEPTIONAL | HUFFDEC_END_OF_BLOCK;
    let mut j = 0;
    while j < BASE.len() {
        t[257 + j] = (BASE[j] << 16) | EXTRA[j];
        j += 1;
    }
    // 286 and 287 are invalid. Only the static code has codewords for them
    // (a dynamic block header that declares them is rejected), and an
    // incomplete code's missing codeword decodes to 286. Like zlib, but
    // unlike libdeflate (which decodes them as 285), decoding one is an
    // error.
    t[286] = HUFFDEC_EXCEPTIONAL | HUFFDEC_END_OF_BLOCK | HUFFDEC_INVALID;
    t[287] = t[286];
    t
};

/// Offset entries:
///
/// ```text
/// Offsets:
///     Bit 31-16:  offset base value
///     Bit 15-14:  0
///     Bit 11-8:   remaining codeword length
///     Bit 4-0:    remaining codeword length + number of extra bits
/// Subtable pointer:
///     Bit 31-16:  index of start of subtable
///     Bit 15:     1 (HUFFDEC_EXCEPTIONAL)
///     Bit 14:     1 (HUFFDEC_SUBTABLE_POINTER)
///     Bit 11-8:   number of subtable bits
///     Bit 3-0:    number of main table bits
/// ```
pub(super) static OFFSET_DECODE_RESULTS: [u32; NUM_OFFSET_SYMS] = {
    // Base and extra bits of offset symbols 0 - 31. 30 and 31 are invalid.
    // Only the static code has codewords for them, and an incomplete code's
    // missing codewords decode to 30 (as for litlen 286 and 287). Like zlib,
    // but unlike libdeflate (which decodes them as 29),
    // decoding one is an error: they decode to offset 0, which the decode
    // loops reject along with every other offset that reaches back before
    // the start of the output, at no extra cost.
    const BASE: [u32; NUM_OFFSET_SYMS] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577, 0, 0,
    ];
    const EXTRA: [u32; NUM_OFFSET_SYMS] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13, 0, 0,
    ];
    let mut t = [0; NUM_OFFSET_SYMS];
    let mut i = 0;
    while i < NUM_OFFSET_SYMS {
        t[i] = (BASE[i] << 16) | EXTRA[i];
        i += 1;
    }
    t
};

/// Combines the static part of an entry with the remaining codeword length,
/// which goes into both of the two low bytes (just the lowest for literals,
/// whose second byte holds the literal).
#[inline(always)]
const fn make_decode_table_entry(decode_results: &[u32], sym: usize, len: u32) -> u32 {
    let r = decode_results[sym];
    let hi = if r & HUFFDEC_LITERAL != 0 {
        0
    } else {
        len << 8
    };
    r + hi + len
}

/// Builds a decode table for the canonical Huffman code given by `lens`,
/// indexed by bit-reversed codewords (DEFLATE sends the first bit of a
/// codeword in the lowest bit).
///
/// Returns the main table's bits, `table_bits` or with `shrink` maybe fewer,
/// or `None` if `lens` isn't a valid code.
///
/// Every value in `lens` must be at most `max_codeword_len`, and `len_counts`
/// must count them (but for the zeros). `missing` is
/// the invalid symbol that the codewords an incomplete code lacks decode to,
/// or `None` if the code must be complete.
///
/// With `shrink`, a
/// complete code whose longest codeword is shorter than `table_bits` gets a
/// main table only that wide, which the caller must then index with as many
/// bits.
// One more argument than clippy likes, but a const generic for `shrink`
// would compile a copy of this for the litlen table alone.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn build_decode_table<E: Entry>(
    decode_table: &mut [E],
    lens: &[u8],
    len_counts: &LenCounts,
    decode_results: &[u32],
    mut table_bits: u32,
    mut max_codeword_len: u32,
    sorted_syms: &mut [u16; MAX_NUM_SYMS],
    missing: Option<usize>,
    shrink: bool,
) -> Option<u32> {
    let mut offsets = [0u32; MAX_CODEWORD_LEN + 1];
    // Codes for small inputs leave most symbols unused, in long runs, so skip
    // eight unused symbols at a time.
    let (chunks, rest) = lens.as_chunks::<8>();

    while max_codeword_len > 1 && len_counts[max_codeword_len as usize] == 0 {
        max_codeword_len -= 1;
    }

    // Sort symbols by codeword length then symbol value, i.e. by codeword,
    // and total up the codespace used on the way. The unused symbols that
    // weren't skipped go after the used ones, out of the way.
    let mut codespace_used: u32 = 0;
    let mut len = 1;
    while len < max_codeword_len {
        offsets[len as usize + 1] = offsets[len as usize] + len_counts[len as usize];
        codespace_used = (codespace_used << 1) + len_counts[len as usize];
        len += 1;
    }
    codespace_used = (codespace_used << 1) + len_counts[len as usize];
    offsets[0] = offsets[len as usize] + len_counts[len as usize];

    // Lengths are at most `MAX_CODEWORD_LEN` (15), so masking them changes
    // nothing but spares this its bounds checks.
    const _: () = assert!(MAX_CODEWORD_LEN == 15);
    let mut sort = |sym: usize, l: u8| {
        let l = l as usize & 15;
        sorted_syms[offsets[l] as usize] = sym as u16;
        offsets[l] += 1;
    };
    for (i, chunk) in chunks.iter().enumerate() {
        if u64::from_ne_bytes(*chunk) != 0 {
            for (j, &l) in chunk.iter().enumerate() {
                sort(i * 8 + j, l);
            }
        }
    }
    for (j, &l) in rest.iter().enumerate() {
        sort(chunks.len() * 8 + j, l);
    }

    // Overfull code.
    if codespace_used > (1 << max_codeword_len) {
        return None;
    }

    // Incomplete code. Like zlib, accept the empty code and a code with a
    // single codeword of length 1, except as the precode, and decode the
    // codewords they lack to an invalid symbol, which the decode loops reject
    // (libdeflate decodes them as the one symbol, or as symbol 0).
    if codespace_used < (1 << max_codeword_len) {
        let Some(missing) = missing else {
            // As zlib, an empty precode decodes every codeword length as 0
            // from 1 bit, so the block is bad (without end of block) or
            // truncated, whichever comes first.
            if codespace_used == 0 {
                let entry = make_decode_table_entry(decode_results, 0, 1);
                decode_table[..1 << table_bits].fill(E::new(entry));
                return Some(table_bits);
            }
            return None;
        };
        let missing = make_decode_table_entry(decode_results, missing, 1);
        let used = if codespace_used == 0 {
            missing
        } else {
            if codespace_used != (1 << (max_codeword_len - 1)) || len_counts[1] != 1 {
                return None;
            }
            make_decode_table_entry(decode_results, sorted_syms[0] as usize, 1)
        };
        // Indexed by the bit-reversed codeword, so the first bit is the
        // lowest: the codeword 0 is the used one, 1 the missing one.
        for pair in decode_table[..1 << table_bits].as_chunks_mut::<2>().0 {
            *pair = [E::new(used), E::new(missing)];
        }
        return Some(table_bits);
    }

    // The code is complete. With `shrink`, a main table as wide as the
    // longest codeword is enough, and needs no subtables: a small input's
    // code has few symbols and short codewords, and doubling the table up to
    // `table_bits` would mostly copy entries.
    if shrink && max_codeword_len < table_bits {
        table_bits = max_codeword_len;
    }
    fill_decode_table(
        decode_table,
        sorted_syms,
        len_counts,
        decode_results,
        table_bits,
    )
}

/// The last part of [`build_decode_table`], for a complete code whose symbols
/// are sorted.
#[inline(always)]
fn fill_decode_table<E: Entry>(
    decode_table: &mut [E],
    sorted_syms: &[u16; MAX_NUM_SYMS],
    len_counts: &LenCounts,
    decode_results: &[u32],
    table_bits: u32,
) -> Option<u32> {
    // Fill main table entries for codewords of at most `table_bits` bits,
    // growing the table by doubling so that each codeword only needs a single
    // store per length (bit-reversed codewords would otherwise need strided
    // stores).
    //
    // The next codeword as a number, and bit-reversed. Going to the next one
    // flips a number's trailing ones and the zero above them, which reversed
    // are the first bits from the top.
    let mut number: u32 = 0;
    let mut codeword: u32 = 0;
    let mut sorted = &sorted_syms[..];
    let mut len: u32 = 0;
    let mut cur_table_end: u32 = 1;
    while len < table_bits {
        if codeword != 0 {
            double(decode_table, cur_table_end as usize);
        }
        len += 1;
        cur_table_end <<= 1;
        number <<= 1;
        let (syms, rest) = sorted.split_at(len_counts[len as usize] as usize);
        sorted = rest;
        // What an entry gets for its length (see `make_decode_table_entry`):
        // for a literal, which has the highest bit set, the second.
        let lens = [len << 8 | len, len];
        for &sym in syms {
            let result = decode_results[sym as usize];
            let entry = result + lens[(result >> 31) as usize];
            decode_table[codeword as usize] = E::new(entry);
            number += 1;
            let all = cur_table_end - 1;
            codeword ^= all ^ (all >> 1 >> number.trailing_zeros());
        }
        if number == cur_table_end {
            // That was the last codeword (all ones).
            while len < table_bits {
                double(decode_table, cur_table_end as usize);
                cur_table_end <<= 1;
                len += 1;
            }
            return Some(table_bits);
        }
    }
    // The next length that there are codewords of.
    let mut count;
    loop {
        len += 1;
        count = len_counts[len as usize];
        if count != 0 {
            break;
        }
    }
    let mut syms = sorted.iter();

    // Codewords longer than `table_bits` go into subtables.
    let table_mask = (1u32 << table_bits) - 1;
    cur_table_end = 1 << table_bits;
    let mut subtable_prefix: u32 = u32::MAX;
    let mut subtable_start: u32 = 0;
    loop {
        if codeword & table_mask != subtable_prefix {
            subtable_prefix = codeword & table_mask;
            subtable_start = cur_table_end;
            // The subtable needs 2^n entries for a codeword of length
            // `table_bits + n`, or more if fewer than 2^n codewords of that
            // length remain.
            let mut subtable_bits = len - table_bits;
            let mut used = count;
            while used < (1 << subtable_bits) {
                subtable_bits += 1;
                used = (used << 1) + len_counts[(table_bits + subtable_bits) as usize];
            }
            cur_table_end = subtable_start + (1 << subtable_bits);

            decode_table[subtable_prefix as usize] = E::new(
                (subtable_start << 16)
                    | HUFFDEC_EXCEPTIONAL
                    | HUFFDEC_SUBTABLE_POINTER
                    | (subtable_bits << 8)
                    | table_bits,
            );
        }

        // As many as there are codewords, of which this isn't past the last.
        let &sym = syms.next()?;
        let entry = make_decode_table_entry(decode_results, sym as usize, len - table_bits);
        let stride = 1usize << (len - table_bits);
        let mut i = (subtable_start + (codeword >> table_bits)) as usize;
        let end = cur_table_end as usize;
        loop {
            decode_table[i] = E::new(entry);
            i += stride;
            if i >= end {
                break;
            }
        }

        if codeword == (1 << len) - 1 {
            return Some(table_bits);
        }
        let bit = 1 << bsr32(codeword ^ ((1 << len) - 1));
        codeword &= bit - 1;
        codeword |= bit;
        count -= 1;
        while count == 0 {
            len += 1;
            count = len_counts[len as usize];
        }
    }
}

/// How many codeword lengths there are of each value.
pub(super) type LenCounts = [u32; MAX_CODEWORD_LEN + 1];

pub(super) fn count_lens(lens: &[u8]) -> LenCounts {
    let mut counts = [0; MAX_CODEWORD_LEN + 1];
    for &l in lens {
        counts[l as usize & 15] += 1;
    }
    counts
}

/// Copies the first `half` entries of `table`, a power of two, to the next
/// `half`. Short copies overrun, but never the end of a table of 32 or more.
#[inline(always)]
pub(super) fn double<T: Copy>(table: &mut [T], half: usize) {
    const SHORT: usize = 16;
    if half <= SHORT {
        // The size of a `memmove` this short is hard to predict.
        let entries: [T; SHORT] = *table.first_chunk().unwrap();
        table[half..half + SHORT].copy_from_slice(&entries);
    } else {
        table.copy_within(..half, half);
    }
}

// `ilog2` would add a zero check; callers never pass zero.
#[allow(clippy::manual_ilog2)]
#[inline(always)]
fn bsr32(v: u32) -> u32 {
    31 - v.leading_zeros()
}

/// An entry of a decode table, as it is stored.
pub(super) trait Entry: Copy {
    fn new(entry: u32) -> Self;
    fn get(self) -> u32;
}

impl Entry for u32 {
    #[inline(always)]
    fn new(entry: u32) -> Self {
        entry
    }
    #[inline(always)]
    fn get(self) -> u32 {
        self
    }
}

/// The decode tables for a block's two codes, for the loops that read them.
pub(super) trait CodeTables {
    /// The litlen main table's bits when it is of the full width.
    const LITLEN_BITS: u32;
    /// Whether this is the static code, whose literals have codewords of 8 or 9
    /// bits and which has no subtables.
    const STATIC: bool = false;
    /// The litlen table's entry at `index`.
    fn litlen(&self, index: usize) -> u32;
    /// The offset table's entry at `index`.
    fn offset(&self, index: usize) -> u32;
    /// The litlen main table's index mask.
    fn litlen_mask(&self) -> usize;
}

/// The memory of the [`StepTable`], which holds tables like [`Codes`] while the
/// block doesn't use it for steps: the litlen table, and from
/// `WIDE_LITLEN_ENOUGH` on the offset table, close by so that one register is
/// enough for both. The litlen main table has one bit more. That spares a
/// block with many long codewords most of its subtable lookups, each of which
/// is a branch that is hard to predict.
pub(super) type WideCodes = Steps;

impl CodeTables for WideCodes {
    const LITLEN_BITS: u32 = WIDE_TABLEBITS;
    #[inline(always)]
    fn litlen(&self, index: usize) -> u32 {
        self[index].get()
    }
    #[inline(always)]
    fn offset(&self, index: usize) -> u32 {
        self[WIDE_LITLEN_ENOUGH + index].get()
    }
    #[inline(always)]
    fn litlen_mask(&self) -> usize {
        (1 << WIDE_TABLEBITS) - 1
    }
}

impl CodeTables for Codes {
    const LITLEN_BITS: u32 = LITLEN_TABLEBITS;
    #[inline(always)]
    fn litlen(&self, index: usize) -> u32 {
        self.litlen[index]
    }
    #[inline(always)]
    fn offset(&self, index: usize) -> u32 {
        self.offset[index]
    }
    /// Its bits never exceed the widest table's, and saying so lets the
    /// compiler drop the bounds check on each lookup.
    #[inline(always)]
    fn litlen_mask(&self) -> usize {
        ((1 << self.litlen_bits) - 1) & ((1 << LITLEN_TABLEBITS) - 1)
    }
}

/// The static codes' tables.
pub(super) struct StaticCodes;

impl CodeTables for StaticCodes {
    const LITLEN_BITS: u32 = LITLEN_TABLEBITS;
    const STATIC: bool = true;
    #[inline(always)]
    fn litlen(&self, index: usize) -> u32 {
        STATIC_CODES.litlen[index]
    }
    #[inline(always)]
    fn offset(&self, index: usize) -> u32 {
        STATIC_CODES.offset[index]
    }
    #[inline(always)]
    fn litlen_mask(&self) -> usize {
        (1 << LITLEN_TABLEBITS) - 1
    }
}

/// The decode tables for a block's two codes.
#[derive(Clone)]
pub(super) struct Codes {
    pub(super) litlen: [u32; LITLEN_ENOUGH],
    pub(super) offset: [u32; OFFSET_ENOUGH],
    /// The bits that index the litlen main table: `LITLEN_TABLEBITS`, or
    /// fewer for a code with only shorter codewords until
    /// [`widen_litlen`](Self::widen_litlen).
    litlen_bits: u32,
}

/// The tables of a dynamic block, and the scratch space to build them.
#[derive(Clone)]
pub(super) struct Dynamic {
    /// The precode codeword lengths in the block's header.
    pub(super) precode_lens: [u8; NUM_PRECODE_SYMS],
    pub(super) precode: [u32; PRECODE_ENOUGH],
    /// The litlen then offset codeword lengths, with room for the precode to
    /// overrun them.
    pub(super) lens: [u8; NUM_LITLEN_SYMS + NUM_OFFSET_SYMS + MAX_LENS_OVERRUN],
    codes: Codes,
    sorted_syms: [u16; MAX_NUM_SYMS],
    /// How many of `lens` are litlen lengths, and how many after those are
    /// offset lengths.
    num_litlen_syms: usize,
    num_offset_syms: usize,
}

/// The decode tables for the current block: about 9.5 KiB, and 20 KiB more for
/// the step table on 64-bit targets.
///
/// Each part is `None` until a block needs it. Clearing them would be most of
/// what a new decoder takes, and more than a tiny stream does.
#[derive(Clone)]
pub(super) struct Tables {
    /// The last dynamic block's.
    dynamic: Option<Dynamic>,
    /// Whether the current block uses the static codes, not `dynamic`.
    pub(super) is_static: bool,
    /// Whether the step table is for the static codes. It stays so until the
    /// next dynamic block.
    static_steps: bool,
    /// Whether the last dynamic block's codes are in the step table's memory,
    /// as [`WideCodes`], not in `dynamic`.
    wide: bool,
    /// Whether the last dynamic block is worth a step table.
    worth: Worth,
    /// The input that the fastloops decoded of the current dynamic block, in
    /// the calls so far that ran out of it.
    pub(super) block_input: usize,
    /// Decodes whole steps of the current block, once
    /// [`use_steps`](Self::use_steps) has built it.
    pub(super) step_table: Option<StepTable>,
}

impl Codes {
    /// Widens the litlen main table to `LITLEN_TABLEBITS` bits, as the main
    /// fastloop needs, by doubling. Only shrunk tables (of complete codes,
    /// see `build_decode_table`) are narrower, and they have no subtables to
    /// overwrite.
    #[inline(always)]
    fn widen_litlen(&mut self) {
        while self.litlen_bits < LITLEN_TABLEBITS {
            let n = 1 << self.litlen_bits;
            self.litlen.copy_within(..n, n);
            self.litlen_bits += 1;
        }
    }
}

impl Dynamic {
    const fn new() -> Self {
        Dynamic {
            precode_lens: [0; NUM_PRECODE_SYMS],
            precode: [0; PRECODE_ENOUGH],
            lens: [0; NUM_LITLEN_SYMS + NUM_OFFSET_SYMS + MAX_LENS_OVERRUN],
            codes: Codes {
                litlen: [0; LITLEN_ENOUGH],
                offset: [0; OFFSET_ENOUGH],
                litlen_bits: LITLEN_TABLEBITS,
            },
            sorted_syms: [0; MAX_NUM_SYMS],
            num_litlen_syms: 0,
            num_offset_syms: 0,
        }
    }

    /// Builds the precode table from `precode_lens`. Returns whether they
    /// make a valid code.
    #[inline(always)]
    pub(super) fn build_precode(&mut self) -> bool {
        build_precode_table(&mut self.precode, &self.precode_lens, &mut self.sorted_syms)
    }

    /// Builds the litlen table of `codes` when the current block has only a
    /// wide one so far. `sorted_syms` is still that one's.
    #[cold]
    #[inline(never)]
    fn build_narrow(&mut self) {
        let counts = count_lens(self.split_lens().0);
        let Dynamic {
            codes, sorted_syms, ..
        } = self;
        let bits = fill_decode_table(
            &mut codes.litlen,
            sorted_syms,
            &counts,
            &LITLEN_DECODE_RESULTS,
            LITLEN_TABLEBITS,
        );
        codes.litlen_bits = bits.unwrap_or(LITLEN_TABLEBITS);
    }

    /// The litlen lengths and the offset lengths.
    #[inline(always)]
    fn split_lens(&self) -> (&[u8], &[u8]) {
        self.lens[..self.num_litlen_syms + self.num_offset_syms].split_at(self.num_litlen_syms)
    }
}

/// The table in `slot`, a `new` one the first time.
#[inline(always)]
fn cleared<T>(slot: &mut Option<T>, new: impl Fn() -> T) -> &mut T {
    // Not inlined, or it would get room on the stack of the decode loop too.
    #[cold]
    #[inline(never)]
    fn clear<T>(slot: &mut Option<T>, new: impl Fn() -> T) {
        *slot = Some(new());
    }
    if slot.is_none() {
        clear(slot, &new);
    }
    slot.get_or_insert_with(new)
}

impl Tables {
    // Inlined, as the constructors around it, so that a new one is written in
    // place, without what is `None`.
    #[inline(always)]
    pub(super) const fn new() -> Self {
        Tables {
            dynamic: None,
            is_static: false,
            static_steps: false,
            wide: false,
            worth: Worth::NONE,
            block_input: 0,
            step_table: None,
        }
    }

    /// Where a dynamic block's header goes, for
    /// [`build_dynamic`](Self::build_dynamic).
    #[inline(always)]
    pub(super) fn dynamic(&mut self) -> &mut Dynamic {
        cleared(&mut self.dynamic, Dynamic::new)
    }

    /// The current block's codes, if they are wide ones.
    #[inline(always)]
    pub(super) fn wide_codes(&self) -> Option<&WideCodes> {
        match &self.step_table {
            Some(table) if HAS_STEPS && self.wide && !self.is_static => Some(&table.steps),
            _ => None,
        }
    }

    /// Whether the litlen main table is of the full width.
    #[inline(always)]
    pub(super) fn litlen_is_full(&self) -> bool {
        self.wide_codes().is_some() || self.codes().litlen_bits == LITLEN_TABLEBITS
    }

    /// The current block's codes, if they aren't [wide](Self::wide_codes).
    #[inline(always)]
    pub(super) fn codes(&self) -> &Codes {
        match &self.dynamic {
            Some(dynamic) if !self.is_static => &dynamic.codes,
            _ => &STATIC_CODES,
        }
    }

    /// The step table and the codes that go with it, if there are any. Both
    /// are at fixed places in `self`, so using them takes no more registers.
    #[inline(always)]
    pub(super) fn steps(&self) -> Option<(&Codes, &StepTable)> {
        match (&self.dynamic, &self.step_table) {
            (Some(dynamic), Some(table)) => Some((&dynamic.codes, table)),
            _ => None,
        }
    }

    /// Widens the current block's litlen main table for the main fastloop. The
    /// static one is wide already.
    #[inline(always)]
    pub(super) fn widen_litlen(&mut self) {
        if let (false, false, Some(dynamic)) = (self.is_static, self.wide, &mut self.dynamic) {
            dynamic.codes.widen_litlen();
        }
    }

    /// Whether to decode the next `input` bytes of the current block with the
    /// step table, which is built then. `cut_off` is as for `Worth::pays_off`.
    #[inline(always)]
    pub(super) fn use_steps(&mut self, input: usize, cut_off: bool) -> bool {
        if !HAS_STEPS {
            return false;
        }
        if self.is_static {
            if !self.static_steps {
                if !Worth::STATIC.pays_off(input, self.block_input, cut_off) {
                    return false;
                }
                self.build_static_steps();
            }
            return true;
        }
        let Some(dynamic) = &mut self.dynamic else {
            return false;
        };
        if !self.step_table.as_ref().is_some_and(|table| table.ready) {
            if !self.worth.pays_off(input, self.block_input, cut_off) {
                return false;
            }
            if self.wide {
                // The steps go where the codes were.
                self.wide = false;
                dynamic.build_narrow();
            }
            let (litlen_lens, offset_lens) = dynamic.split_lens();
            // The litlen table is the last that `build_dynamic` builds, so
            // `sorted_syms` is still its.
            cleared(&mut self.step_table, StepTable::new).build(
                &dynamic.sorted_syms,
                litlen_lens,
                offset_lens,
            );
        }
        self.step_table.as_ref().is_some_and(|table| table.useful)
    }

    /// Builds the step table for the static codes, which go to `dynamic` for
    /// [`steps`](Self::steps).
    #[inline(never)]
    fn build_static_steps(&mut self) {
        let dynamic = cleared(&mut self.dynamic, Dynamic::new);
        dynamic.codes.clone_from(&STATIC_CODES);
        // By length: of 7, 8 and 9 bits.
        let sorted = (256..280).chain(0..144).chain(280..288).chain(144..256);
        for (to, sym) in dynamic.sorted_syms.iter_mut().zip(sorted) {
            *to = sym;
        }
        let (litlen_lens, offset_lens) = STATIC_LENS.split_at(NUM_LITLEN_SYMS);
        cleared(&mut self.step_table, StepTable::new).build(
            &dynamic.sorted_syms,
            litlen_lens,
            offset_lens,
        );
        self.static_steps = true;
    }

    /// Starts a block with the static codes.
    #[inline(always)]
    pub(super) fn start_static(&mut self) {
        self.is_static = true;
        self.block_input = 0;
    }

    /// Builds the litlen and offset tables from the first `num_litlen_syms`
    /// and the next `num_offset_syms` of `lens`, which `len_counts` counts.
    /// Returns whether they make valid codes. `expected` is about how many
    /// bytes of input the block may have, and `may_widen` whether its codes may
    /// be [wide](Self::wide_codes), if that is too few for the step table.
    #[inline(always)]
    pub(super) fn build_dynamic(
        &mut self,
        num_litlen_syms: usize,
        num_offset_syms: usize,
        mut len_counts: LenCounts,
        expected: usize,
        may_widen: bool,
    ) -> bool {
        self.is_static = false;
        self.static_steps = false;
        self.wide = false;
        self.block_input = 0;
        if let Some(table) = &mut self.step_table {
            table.ready = false;
        }
        let dynamic = cleared(&mut self.dynamic, Dynamic::new);
        (dynamic.num_litlen_syms, dynamic.num_offset_syms) = (num_litlen_syms, num_offset_syms);
        let Dynamic {
            lens,
            codes,
            sorted_syms,
            ..
        } = dynamic;
        let (litlen_lens, offset_lens) =
            lens[..num_litlen_syms + num_offset_syms].split_at(num_litlen_syms);
        let offset_counts = count_lens(offset_lens);
        if !build_offset_table(&mut codes.offset, offset_lens, &offset_counts, sorted_syms) {
            return false;
        }
        for (all, offset) in len_counts.iter_mut().zip(offset_counts) {
            *all -= offset;
        }
        if HAS_STEPS {
            self.worth = Worth::new(litlen_lens, len_counts[1..].iter().sum());
        }
        // Codewords that fit in the narrow table gain nothing from a wide one.
        let long = len_counts[LITLEN_TABLEBITS as usize + 1..]
            .iter()
            .any(|&n| n != 0);
        if HAS_STEPS && may_widen && long && !self.worth.pays_off(expected, 0, false) {
            self.wide = true;
            let steps = &mut cleared(&mut self.step_table, StepTable::new).steps;
            for (to, &from) in steps[WIDE_LITLEN_ENOUGH..].iter_mut().zip(&codes.offset) {
                *to = Entry::new(from);
            }
            return build_wide_table(steps, litlen_lens, &len_counts, sorted_syms);
        }
        let Some(bits) =
            build_litlen_table(&mut codes.litlen, litlen_lens, &len_counts, sorted_syms)
        else {
            return false;
        };
        codes.litlen_bits = bits;
        true
    }
}

// Once per block: keep it out of the decode loop's register allocation.
#[inline(never)]
fn build_precode_table(
    table: &mut [u32; PRECODE_ENOUGH],
    lens: &[u8; NUM_PRECODE_SYMS],
    sorted_syms: &mut [u16; MAX_NUM_SYMS],
) -> bool {
    build_decode_table(
        table,
        lens,
        &count_lens(lens),
        &PRECODE_DECODE_RESULTS,
        PRECODE_TABLEBITS,
        MAX_PRE_CODEWORD_LEN,
        sorted_syms,
        None,
        false,
    )
    .is_some()
}

/// Builds the litlen table, returning its main table's bits:
/// `LITLEN_TABLEBITS`, or as many as the longest codeword needs.
#[inline(never)]
fn build_litlen_table(
    table: &mut [u32; LITLEN_ENOUGH],
    lens: &[u8],
    len_counts: &LenCounts,
    sorted_syms: &mut [u16; MAX_NUM_SYMS],
) -> Option<u32> {
    build_decode_table(
        table,
        lens,
        len_counts,
        &LITLEN_DECODE_RESULTS,
        LITLEN_TABLEBITS,
        MAX_LITLEN_CODEWORD_LEN,
        sorted_syms,
        Some(286),
        true,
    )
}

/// Builds the litlen table of [`WideCodes`], for a code with codewords of more
/// than `LITLEN_TABLEBITS` bits.
#[inline(never)]
fn build_wide_table(
    table: &mut WideCodes,
    lens: &[u8],
    len_counts: &LenCounts,
    sorted_syms: &mut [u16; MAX_NUM_SYMS],
) -> bool {
    build_decode_table(
        table,
        lens,
        len_counts,
        &LITLEN_DECODE_RESULTS,
        WIDE_TABLEBITS,
        MAX_LITLEN_CODEWORD_LEN,
        sorted_syms,
        Some(286),
        true,
    )
    .is_some()
}

#[inline(never)]
fn build_offset_table(
    table: &mut [u32; OFFSET_ENOUGH],
    lens: &[u8],
    len_counts: &LenCounts,
    sorted_syms: &mut [u16; MAX_NUM_SYMS],
) -> bool {
    build_decode_table(
        table,
        lens,
        len_counts,
        &OFFSET_DECODE_RESULTS,
        OFFSET_TABLEBITS,
        MAX_OFFSET_CODEWORD_LEN,
        sorted_syms,
        Some(30),
        false,
    )
    .is_some()
}

/// The main table of `table_bits` bits for a code with no codeword longer
/// than that, built at compile time: what [`build_decode_table`] makes of
/// the same lengths.
const fn build_short_code_table<const N: usize>(
    lens: &[u8],
    decode_results: &[u32],
    table_bits: u32,
) -> [u32; N] {
    let mut table = [0; N];
    let mut len_counts = [0u32; MAX_CODEWORD_LEN + 1];
    let mut i = 0;
    while i < lens.len() {
        len_counts[lens[i] as usize] += 1;
        i += 1;
    }
    // The first canonical codeword of each length.
    let mut next_code = [0u32; MAX_CODEWORD_LEN + 1];
    let mut code = 0;
    let mut len = 1;
    while len <= MAX_CODEWORD_LEN {
        code = (code + len_counts[len - 1]) << 1;
        next_code[len] = code;
        len += 1;
    }
    let mut sym = 0;
    while sym < lens.len() {
        let len = lens[sym] as u32;
        if len != 0 {
            assert!(len <= table_bits);
            let codeword = next_code[len as usize];
            next_code[len as usize] += 1;
            let reversed = codeword.reverse_bits() >> (32 - len);
            let entry = make_decode_table_entry(decode_results, sym, len);
            let mut j = reversed as usize;
            while j < 1 << table_bits {
                table[j] = entry;
                j += 1 << len;
            }
        }
        sym += 1;
    }
    table
}

/// The codeword lengths of the static Huffman codes: litlen, then offset.
pub(super) const STATIC_LENS: [u8; NUM_LITLEN_SYMS + NUM_OFFSET_SYMS] = {
    let mut lens = [0; NUM_LITLEN_SYMS + NUM_OFFSET_SYMS];
    let mut i = 0;
    while i < lens.len() {
        lens[i] = match i {
            0..144 | 280..288 => 8,
            144..256 => 9,
            256..280 => 7,
            _ => 5,
        };
        i += 1;
    }
    lens
};

/// The static Huffman codes, built at compile time: streams of small blocks
/// (such as git objects) switch between static and dynamic codes often. Their
/// longest codewords, of 9 and 5 bits, need no subtables.
static STATIC_CODES: Codes = Codes {
    litlen: build_short_code_table(
        STATIC_LENS.split_at(NUM_LITLEN_SYMS).0,
        &LITLEN_DECODE_RESULTS,
        LITLEN_TABLEBITS,
    ),
    offset: build_short_code_table(
        STATIC_LENS.split_at(NUM_LITLEN_SYMS).1,
        &OFFSET_DECODE_RESULTS,
        OFFSET_TABLEBITS,
    ),
    litlen_bits: LITLEN_TABLEBITS,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_tables_match_built_tables() {
        let mut t = Tables::new();
        t.dynamic().lens[..STATIC_LENS.len()].copy_from_slice(&STATIC_LENS);
        assert!(t.build_dynamic(
            NUM_LITLEN_SYMS,
            NUM_OFFSET_SYMS,
            count_lens(&STATIC_LENS),
            0,
            false
        ));
        t.widen_litlen();
        assert_eq!(t.codes().litlen, STATIC_CODES.litlen);
        assert_eq!(t.codes().offset, STATIC_CODES.offset);
    }
}
