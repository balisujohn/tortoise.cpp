//! A table whose entries are steps: a literal, a pair of them, or a short
//! match along with its offset.
//!
//! Every step runs the same instructions, whichever it is: load a fixed
//! number of bytes from earlier in the output, put the literals in place of the
//! first of them if it has any, store them all, and move on by the bytes that
//! count. So the fastloop needs no branch between literals and matches, which
//! on most data is hard to predict.
//!
//! What the next step waits for is only how many bits this one takes, not
//! what they stand for. So a second literal needs to show no more of its
//! codeword than tells its length. The step then takes all of it, and the
//! literal is looked up on the side, as the first one of the entry that its
//! codeword leads to.
//!
//! Building it takes a microsecond or more, so it's only for blocks with much
//! to decode, and only on 64-bit targets, whose bit buffer has room for two
//! steps between refills.

use super::super::tables::{
    count_lens, double, Entry, LITLEN_DECODE_RESULTS, MAX_CODEWORD_LEN, NUM_LITLEN_SYMS,
    NUM_OFFSET_SYMS, OFFSET_DECODE_RESULTS,
};

/// Whether this target uses the table. Without it, it has no entries.
pub(in crate::inflate) const HAS_STEPS: bool = usize::BITS == 64;

/// The table's index bits. More make steps of more symbols, but take more of
/// the L1 cache from the output: 13 are about 2% slower on whole files with
/// 48 KiB of it (an Intel Xeon), and 4% faster with 128 KiB (an Apple M4).
pub(super) const STEP_TABLEBITS: u32 = 12;
/// A block is nearly all literals if fewer than one in this many of its
/// symbols are lengths.
const FEW_LENGTHS: u32 = 64;
const SIZE: usize = if HAS_STEPS { 1 << STEP_TABLEBITS } else { 0 };
const MASK: usize = (1 << STEP_TABLEBITS) - 1;

/// The longest match that is a step, and what each step copies.
pub(super) const SHORT_COPY: usize = 16;
/// The same for blocks where many matches are a little longer. The bigger
/// copy costs every step a little.
pub(super) const LONG_COPY: usize = 32;
/// And for blocks where many are longer still.
pub(super) const LONGEST_COPY: usize = 64;

/// Added to the bits of a length that isn't part of a step. The offset has to
/// be decoded with the offset table then.
pub(super) const LENGTH_ONLY: u32 = 0x40;
/// What has to be decoded with the other tables.
pub(super) const OTHER: u32 = 0x80;

/// The most bits a step takes, so that two and the next index fit in what a
/// refill leaves. With 12 index bits that is any: 13 are an offset's extra.
pub(super) const MAX_STEP_BITS: u32 = (63 - STEP_TABLEBITS) / 2;
const _: () = assert!(2 * STEP_TABLEBITS - 1 <= MAX_STEP_BITS, "two literals fit");

/// One step, as its fields are laid out in memory:
///
/// ```text
/// Byte 0-1:  the first literal and 1, or a match offset's base value
/// Byte 2:    output bytes
/// Byte 3:    where in the bit buffer the extra bits start, which are the
///            last that the step takes, plus 128 for matches
/// ```
///
/// For two literals, the extra bits are the codeword of the second. For a
/// length alone they are as for an offset, but of the length.
#[derive(Clone, Copy)]
pub(in crate::inflate) struct Step([u8; 4]);

// `&self`, though it would fit in a register: the loop seldom wants all of a
// step at once, and loads are cheaper here than shifts and masks.
#[allow(clippy::trivially_copy_pass_by_ref)]
impl Step {
    /// A step of `count` literals of which the first takes `bits` bits, but
    /// for that literal itself. The second byte is 1, which as a distance is
    /// far enough back that loading from there doesn't wait on recent stores.
    #[inline(always)]
    const fn literal_word(count: u32, bits: usize) -> u32 {
        1 << 8 | count << 16 | (bits as u32) << 24
    }

    /// An offset or a length whose extra bits start at bit `shift`, for a
    /// step that makes `len` bytes. `base` is its base value.
    #[inline(always)]
    const fn value_word(base: u32, shift: usize, len: usize) -> u32 {
        base | (len as u32) << 16 | (shift as u32) << 24 | 1 << 31
    }

    /// The first literal and 1, or a match offset's base value.
    #[inline(always)]
    pub(super) fn first_bytes(&self) -> [u8; 2] {
        [self.0[0], self.0[1]]
    }

    /// The offset of a match, or a length alone, whose extra bits are `extra`.
    /// For literals it is any value from 256 to about 4,600.
    #[inline(always)]
    pub(super) fn value(&self, extra: usize) -> usize {
        usize::from(u16::from_le_bytes(self.first_bytes())) + extra
    }

    /// The value of the extra bits. For two literals, the codeword of the
    /// second.
    #[inline(always)]
    pub(super) fn extra(&self, buf: usize, bits: u32) -> usize {
        let taken = buf & (1usize.wrapping_shl(bits)).wrapping_sub(1);
        taken.wrapping_shr(self.0[3].into())
    }

    #[inline(always)]
    pub(super) fn is_literals(&self) -> bool {
        self.0[3] < 128
    }

    /// All of it. The highest bit is set for all but literals.
    #[inline(always)]
    pub(super) fn word(&self) -> u32 {
        u32::from_le_bytes(self.0)
    }

    /// The output bytes of the step.
    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.0[2].into()
    }
}

impl Entry for Step {
    #[inline(always)]
    fn new(entry: u32) -> Self {
        Step(entry.to_ne_bytes())
    }
    #[inline(always)]
    fn get(self) -> u32 {
        u32::from_ne_bytes(self.0)
    }
}

/// What tells whether a block is worth a [`StepTable`].
#[derive(Clone, Copy)]
pub(in crate::inflate) struct Worth {
    /// What a byte of input saves with the table.
    saves: u32,
    /// What building the table takes, in the same unit.
    cost: u32,
}

impl Worth {
    pub(in crate::inflate) const NONE: Self = Worth { saves: 0, cost: 0 };
    /// Of a static block, by timing streams of 1 to 8 KB: it takes 2,800 bytes
    /// of input.
    pub(in crate::inflate) const STATIC: Self = Worth {
        saves: 1,
        cost: 2_800,
    };

    /// What a step saves is mostly a branch per match that is hard to predict,
    /// so it depends on the codespace that lengths have. A fifth is for what
    /// else it saves. The table takes longer to build the more of the litlen
    /// symbols are in use, of which there are `used`. The numbers are the best
    /// fit to 2,600 blocks of 1 to 32 KB.
    #[inline(always)]
    pub(in crate::inflate) fn new(litlen_lens: &[u8], used: u32) -> Self {
        Worth {
            saves: share(litlen_lens, 257..286) + SHARE_ALL / 5,
            cost: (550 + 3 * used) * SHARE_ALL,
        }
    }

    /// Whether building the table for `input` bytes of the block, after the
    /// `seen` ones before them, takes less time than it saves. `cut_off` is
    /// whether that is all of the input so far, but not the end of it.
    #[inline(always)]
    pub(in crate::inflate) fn pays_off(self, input: usize, seen: usize, cut_off: bool) -> bool {
        if cfg!(test) {
            // Mostly, so that tests cover all there is.
            return input >= 64 && !input.is_multiple_of(3);
        }
        let input = if seen == 0 {
            // The block may go on, which in a long piece is likely.
            input << u32::from(cut_off && input >= 7 << 9)
        } else {
            // A block that didn't end in one piece of the input likely goes on
            // after this one too, the more so the longer it is already. But
            // tiny pieces say little.
            let input = input + seen / 5;
            if input < 1 << 10 {
                return false;
            }
            3 * input
        };
        input as u64 * u64::from(self.saves) >= u64::from(self.cost)
    }
}

/// The steps of a [`StepTable`].
pub(in crate::inflate) type Steps = [Step; SIZE];

/// The table, indexed by the next `STEP_TABLEBITS` bits: 20 KiB.
#[derive(Clone)]
pub(in crate::inflate) struct StepTable {
    /// The bits each step takes, or a length's plus `LENGTH_ONLY`, or `OTHER`
    /// for what has to be decoded with the other tables. Apart from the steps
    /// because each lookup waits only for this, and it alone takes little of
    /// the cache.
    bits: [u8; SIZE],
    /// Or, while it is unused, a block's [`WideCodes`].
    pub(in crate::inflate) steps: Steps,
    /// The longest match that is a step: `SHORT_COPY`, `LONG_COPY` or
    /// `LONGEST_COPY`.
    pub(super) copy: usize,
    /// Whether it is up to date for the current block.
    pub(in crate::inflate) ready: bool,
    /// Whether it was built, as it speeds up the current block.
    pub(in crate::inflate) useful: bool,
}

impl StepTable {
    pub(in crate::inflate) const fn new() -> Self {
        StepTable {
            bits: [0; SIZE],
            steps: [Step([0; 4]); SIZE],
            copy: SHORT_COPY,
            ready: false,
            useful: false,
        }
    }

    /// The index of the entry for the front of `buf`.
    #[inline(always)]
    pub(super) fn index(buf: usize) -> usize {
        buf & MASK
    }

    /// The bits of the step at `index`. For a length alone it is its bits
    /// plus `LENGTH_ONLY`, and for anything else `OTHER`.
    #[inline(always)]
    pub(super) fn bits(&self, index: usize) -> u32 {
        self.bits[index].into()
    }

    /// The step at `index`. Meaningless if there is none.
    #[inline(always)]
    pub(super) fn step(&self, index: usize) -> &Step {
        &self.steps[index]
    }

    /// The second literal of a step of two, for what `extra` returns for it,
    /// and any byte for other steps.
    #[inline(always)]
    pub(super) fn second(&self, extra: usize) -> &u8 {
        &self.steps[Self::index(extra)].0[0]
    }

    /// Builds the table for a block's litlen and offset codes, given the
    /// codeword lengths of their symbols, and the litlen symbols in the order of
    /// their codewords, with those in use first.
    ///
    /// Like the other tables (see `build_decode_table`), it starts with one
    /// slot and doubles once per bit. What takes fewer bits than there are so
    /// far is then in all of its slots already, and just what takes all of
    /// them is left to store. That is any symbol alone, and the steps of two
    /// symbols: a head, a literal or a length with its extra bits, and a tail,
    /// a literal or an offset, whose bits add up.
    // Once per block: keep it out of the decode loop's register allocation.
    #[inline(never)]
    pub(in crate::inflate) fn build(
        &mut self,
        litlen_syms: &[u16],
        litlen_lens: &[u8],
        offset_lens: &[u8],
    ) {
        // Matches of over 66 bytes (symbols 277 up) are never steps. Where
        // they are most of what there is, the other loop is faster.
        self.ready = true;
        self.useful = share(litlen_lens, 277..286) < SHARE_ALL / 4
            && share(litlen_lens, 257..286) >= SHARE_ALL / FEW_LENGTHS;
        if !self.useful {
            return;
        }
        // A bigger copy pays if the lengths that only it can do come up once
        // in 32 or more: 35 to 66 for the biggest, 17 to 34 for the next. The
        // static code has codewords too long for a step of any of those.
        self.copy = if litlen_lens.len() == NUM_LITLEN_SYMS {
            SHORT_COPY
        } else if share(litlen_lens, 273..277) >= SHARE_ALL / 32 {
            LONGEST_COPY
        } else if share(litlen_lens, 268..273) >= SHARE_ALL / 32 {
            LONG_COPY
        } else {
            SHORT_COPY
        };
        let longest = self.copy;

        // Offsets by codeword length and then by base, each a codeword and its
        // `OFFSET_DECODE_RESULTS`. `next` has where the next of each length
        // goes and its codeword; those not in use go at the end.
        let mut offsets = [(0, 0); NUM_OFFSET_SYMS];
        let mut offsets_to = [0; MAX_BITS + 1];
        let counts = count_lens(offset_lens);
        let mut next = [(NUM_OFFSET_SYMS - 1, 0); MAX_CODEWORD_LEN + 1];
        let (mut n, mut code) = (0, 0u16);
        for len in 1..=MAX_CODEWORD_LEN {
            code <<= 1;
            next[len] = (n, code);
            n += counts[len] as usize;
            code += counts[len] as u16;
            if len <= MAX_BITS {
                offsets_to[len] = n;
            }
        }
        for (&l, &result) in offset_lens.iter().zip(&OFFSET_DECODE_RESULTS) {
            let len = usize::from(l) & MAX_CODEWORD_LEN;
            let (to, code) = &mut next[len];
            offsets[*to % NUM_OFFSET_SYMS] = (reverse(*code, len.max(1)), result);
            *to += usize::from(len != 0);
            *code += 1;
        }

        // What has been in the table for shorter codewords, as heads: literals
        // by codeword length, and lengths by the bits they take in all.
        // Each is a codeword, and in the high half the byte or the length. As
        // tuples, whose padding stays as it is, they would be slow to clear.
        let mut literals = [0u32; 256];
        let mut literals_to = [0; MAX_BITS + 1];
        let mut lengths = [[0u32; LONGEST_COPY]; MAX_BITS];
        let mut num_lengths = [0; MAX_BITS];
        let mut num_literals = 0;
        // Up to this length there are no codewords for literals or offsets.
        let mut no_literal = 0;
        let no_offset = offsets_to.iter().take_while(|&&n| n == 0).count() - 1;
        let used = litlen_lens.iter().filter(|&&l| l != 0).count();
        let mut syms = litlen_syms[..used].iter();
        let mut next = syms.next();
        let mut code = 0;
        // The first codeword of each length. Those of literals come first.
        let mut first = [0; MAX_BITS + 1];

        // Not `bits[0]`, which 32-bit targets don't have, so that it wouldn't
        // compile there.
        self.bits[..1].fill(OTHER as u8);
        self.steps[..1].fill(Step([0; 4]));
        for total in 1..=MAX_BITS {
            let half = 1 << (total - 1);
            double(&mut self.bits, half);
            double(&mut self.steps, half);

            // Every symbol alone.
            code <<= 1;
            first[total] = usize::from(code);
            while let Some(&sym) = next {
                let sym = usize::from(sym);
                if usize::from(litlen_lens[sym]) != total {
                    break;
                }
                let codeword = reverse(code, total);
                code += 1;
                let head = codeword as u32;
                match sym {
                    0..=255 => {
                        let word = Step::literal_word(1, total) | sym as u32;
                        self.put(codeword, total as u8, word);
                        literals[num_literals & 255] = head | (sym as u32) << 16;
                        num_literals += 1;
                    }
                    257..=285 => {
                        let result = LITLEN_DECODE_RESULTS[sym];
                        let used = total + (result & 0xFF) as usize;
                        let word = Step::value_word(result >> 16, total, 0);
                        self.put(codeword, LENGTH_ONLY as u8 + used as u8, word);
                        if used < MAX_BITS {
                            let (group, n) = (&mut lengths[used], &mut num_lengths[used]);
                            let base = (result >> 16) as usize;
                            let end = (base + (1 << (result & 0xFF))).min(longest + 1);
                            for length in base..end {
                                group[*n % LONGEST_COPY] =
                                    head | (length << 16 | (length - base) << total) as u32;
                                *n += 1;
                            }
                        }
                    }
                    // The end of the block, or an invalid symbol.
                    _ => self.put(codeword, OTHER as u8, 0),
                }
                next = syms.next();
            }
            literals_to[total] = num_literals;
            if num_literals == 0 {
                no_literal = total;
            }

            for len in no_literal + 1..total.saturating_sub(no_literal) {
                let heads = &literals[literals_to[len - 1]..literals_to[len]];
                let tails = &literals[literals_to[total - len - 1]..literals_to[total - len]];
                let word = Step::literal_word(2, len);
                for &tail in tails {
                    for &head in heads {
                        let slot = head as usize | (tail as usize & MASK) << len;
                        self.put(slot, total as u8, word | head >> 16);
                    }
                }
            }
            for used in 1..total.saturating_sub(no_offset) {
                let heads = &lengths[used][..num_lengths[used].min(LONGEST_COPY)];
                if heads.is_empty() {
                    continue;
                }
                for &(tail, result) in
                    &offsets[offsets_to[total - used - 1]..offsets_to[total - used]]
                {
                    let (base, bits) = (result >> 16, total as u32 + (result & 0xFF));
                    if bits > MAX_STEP_BITS {
                        continue;
                    }
                    let word = Step::value_word(base, total, 0);
                    for &head in heads {
                        // A match that overlaps itself, which a single copy
                        // gets wrong, is not a step. Nor is one with an invalid
                        // offset, whose base is 0.
                        if head >> 16 <= base {
                            let slot = head as usize | tail << used;
                            self.put(slot, bits as u8, word | head & 0xFFFF_0000);
                        }
                    }
                }
            }
        }

        // Steps of two literals of which the second has more bits than are left
        // of the index. Those only have to tell how many it has: they are the
        // first ones of nothing but literals of that length.
        for len in no_literal + 1..MAX_BITS {
            let heads = &literals[literals_to[len - 1]..literals_to[len]];
            if heads.is_empty() {
                continue;
            }
            let left = MAX_BITS - len;
            for second in left + 1..=MAX_BITS {
                let count = literals_to[second] - literals_to[second - 1];
                let cut = second - left;
                let from = (first[second] + (1 << cut) - 1) >> cut;
                let to = (first[second] + count) >> cut;
                let total = len + second;
                let word = Step::literal_word(2, len);
                for start in from..to {
                    let tail = reverse(start as u16, left) << len;
                    for &head in heads {
                        self.put(head as usize & MASK | tail, total as u8, word | head >> 16);
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn put(&mut self, slot: usize, bits: u8, word: u32) {
        self.bits[slot & MASK] = bits;
        self.steps[slot & MASK] = Step(word.to_le_bytes());
    }
}

/// `STEP_TABLEBITS`, for indexing.
const MAX_BITS: usize = STEP_TABLEBITS as usize;

/// The `len`-bit codeword `code`, bit-reversed as in the tables.
#[inline(always)]
fn reverse(code: u16, len: usize) -> usize {
    (code.reverse_bits() >> (16 - len)).into()
}

/// What [`share`] returns for the whole of a complete code.
const SHARE_ALL: u32 = 1 << MAX_CODEWORD_LEN;

/// The share of all codewords that these symbols have, by the bits it leaves
/// them: about how often they come up.
fn share(lens: &[u8], syms: core::ops::Range<usize>) -> u32 {
    let lens = lens.iter().take(syms.end).skip(syms.start);
    lens.map(|&l| if l == 0 { 0 } else { SHARE_ALL >> l }).sum()
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::super::super::tables::*;
    use super::*;
    use std::vec::Vec;

    /// A complete code of at most 15 bits for `n` of the symbols below
    /// `syms`, from splitting random codewords.
    fn random_lens(rng: &mut impl FnMut() -> usize, syms: usize, n: usize) -> Vec<u8> {
        let mut widths = std::vec![1u8, 1];
        while widths.len() < n {
            // Splitting the newest ones gives skewed codes.
            let recent = if rng().is_multiple_of(2) {
                widths.len()
            } else {
                widths.len().min(4)
            };
            let i = widths.len() - 1 - rng() % recent;
            if widths[i] < 15 {
                widths[i] += 1;
                widths.push(widths[i]);
            }
        }
        let mut lens = std::vec![0; syms];
        // The end of the block always has a codeword.
        let mut sym = 256.min(syms - 1);
        for w in widths {
            while lens[sym] != 0 {
                sym = rng() % syms;
            }
            lens[sym] = w;
        }
        lens
    }

    /// Every entry decodes to what the other tables do, one symbol at a time.
    #[test]
    #[allow(clippy::many_single_char_names)]
    fn steps_match_single_symbols() {
        if !HAS_STEPS {
            return;
        }
        let mut state = 1u64;
        let mut rng = || {
            state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
            (state >> 33) as usize
        };
        let (mut pairs, mut longer, mut matches) = (0, 0, 0);
        let (mut alone, mut other) = (0, 0);
        let mut long = 0;
        // One for all, to see that nothing is left over from the block before.
        let mut t = Tables::new();
        for round in 0..if cfg!(miri) { 2 } else { 400 } {
            let (n, m) = (2 + rng() % 284, 2 + rng() % 28);
            let mut lens = random_lens(&mut rng, 286, n);
            if rng().is_multiple_of(2) {
                // Groups of eight symbols that are all in use or none. Sorting
                // skips the latter, and then nothing follows those in use.
                let used = 8 * (2 + rng() % 8);
                lens = random_lens(&mut rng, used, used);
                while lens.len() < 264 {
                    let at = 8 * (rng() % (lens.len() / 8));
                    lens.splice(at..at, [0; 8]);
                }
            }
            let num_litlen_syms = 1 + lens.iter().rposition(|&l| l != 0).unwrap();
            lens.truncate(num_litlen_syms);
            lens.extend(random_lens(&mut rng, 30, m));
            t.dynamic().lens[..lens.len()].copy_from_slice(&lens);
            assert!(t.build_dynamic(num_litlen_syms, 30, count_lens(&lens), 0, rng() % 2 == 0));
            if round % 100 == 1 {
                // The static codes, after others.
                t.start_static();
            }
            t.widen_litlen();
            assert_eq!(
                t.use_steps(1 << 20, false),
                t.step_table.as_ref().unwrap().useful
            );
            let c = t.step_table.as_ref().unwrap();
            if !c.useful {
                continue;
            }
            let longest = c.copy;
            long += usize::from(longest > SHORT_COPY);
            // A symbol's entry in the other tables, and the bits before it
            // (those of the main table if it is in a subtable).
            let look_up = |table: &[u32], table_bits: u32, buf: usize| {
                let e = table[buf & ((1 << table_bits) - 1)];
                if e & HUFFDEC_LITERAL != 0 || e & HUFFDEC_SUBTABLE_POINTER == 0 {
                    return (e, 0);
                }
                let index = buf >> table_bits & ((1 << (e >> 8 & 0x3F)) - 1);
                (table[(e >> 16) as usize + index], table_bits)
            };
            // The value of an entry's symbol, and the bits of its codeword and
            // of all of it.
            let value = |(e, before): (u32, u32), buf: usize| {
                let all = buf >> before & ((1 << (e & 0xFF)) - 1);
                let value = (e >> 16) as usize + (all >> (e >> 8 & 15));
                (value, before + (e >> 8 & 15), before + (e & 0xFF))
            };
            // For each number of bits up to 15, how long the codeword is that
            // starts with them, if it is of a literal and they tell.
            let mut told = std::vec![Vec::new(); 16];
            told[15] = (0..1 << 15)
                .map(|buf| {
                    let (e, before) = look_up(&t.codes().litlen, LITLEN_TABLEBITS, buf);
                    u32::from(e & HUFFDEC_LITERAL != 0) * (before + (e & 0xFF))
                })
                .collect();
            for left in (0..15).rev() {
                let (zero, one) = told[left + 1].split_at(1 << left);
                let same = |(&a, &b): (&u32, &u32)| if a == b { a } else { 0 };
                told[left] = zero.iter().zip(one).map(same).collect();
            }
            for i in 0..1 << STEP_TABLEBITS {
                // Random bits past the index, for extra bits.
                let buf = i | rng() << STEP_TABLEBITS;
                let (bits, step) = (c.bits(i), c.step(i));
                let (e, before) = look_up(&t.codes().litlen, LITLEN_TABLEBITS, buf);
                if e & HUFFDEC_LITERAL != 0 {
                    let used = before + (e & 0xFF);
                    if used > STEP_TABLEBITS {
                        assert_eq!(bits, OTHER);
                        other += 1;
                        continue;
                    }
                    let (next, before) = look_up(&t.codes().litlen, LITLEN_TABLEBITS, buf >> used);
                    let both = used + before + (next & 0xFF);
                    let second = told[(STEP_TABLEBITS - used) as usize][i >> used];
                    let two = (1..=STEP_TABLEBITS).contains(&second);
                    assert_eq!(step.first_bytes()[0], (e >> 8) as u8);
                    assert!(step.is_literals());
                    assert_eq!(step.len(), 1 + usize::from(two));
                    assert_eq!(bits, if two { both } else { used });
                    if two {
                        assert_eq!(*c.second(step.extra(buf, bits)), (next >> 8) as u8);
                        pairs += 1;
                        longer += u32::from(both > STEP_TABLEBITS);
                    }
                } else if e & HUFFDEC_EXCEPTIONAL != 0 {
                    assert_eq!(bits, OTHER);
                } else {
                    let (length, codeword_bits, used) = value((e, before), buf);
                    if codeword_bits > STEP_TABLEBITS {
                        assert_eq!(bits, OTHER);
                        other += 1;
                        continue;
                    }
                    let o = look_up(&t.codes().offset, OFFSET_TABLEBITS, buf >> used);
                    let (offset, codeword_bits, offset_bits) = value(o, buf >> used);
                    let whole = o.0 & HUFFDEC_EXCEPTIONAL == 0
                        && used + codeword_bits <= STEP_TABLEBITS
                        && used + offset_bits <= MAX_STEP_BITS
                        && length <= longest
                        && (o.0 >> 16) as usize >= length;
                    if whole {
                        assert_eq!(bits, used + offset_bits);
                        assert_eq!((step.is_literals(), step.len()), (false, length));
                        assert_eq!(step.value(step.extra(buf, bits)), offset);
                        matches += 1;
                    } else {
                        assert_eq!(bits, used + LENGTH_ONLY);
                        assert_eq!(step.value(step.extra(buf, bits)), length);
                        alone += 1;
                    }
                }
            }
        }
        let seen = [pairs, longer, matches, alone, other];
        assert!(
            cfg!(miri) || seen.iter().all(|&n| n > 1000) && long > 10,
            "{seen:?} {long}"
        );
    }
}
