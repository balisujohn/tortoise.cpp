/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

// Fixed point, one integer digit followed by n-1 fractional digits.
// Keep the current power-series term and the signed sum side by side.
#[derive(Default, Copy, Clone)]
struct Digit {
    sum: i64,
    term: u64,
}

/// Replace the term by floor(term * p / d) and add it with the given
/// sign (0 to skip). Long division works on unnormalized digits too.
///
/// For R=256 each output digit is < R + input * p/d. At the start
/// of a step in [add] the digit is < 4R if shift=0 (q <= 1/2, plus < R
/// for the next divisor), < 6R otherwise. A nonzero shift brings it
/// below 4R before multiplication. Thus t < 7R*2^53 < 2^64 since
/// p < 2^53 and d < 3*2^53. The shift divisors are <= 2^53 and
/// k < 2^52, so those steps fit too.
#[cold]
#[inline(never)]
fn scale(v: &mut [Digit], p: u64, d: u64, sign: i64) -> bool {
    let mut any = 0;
    let mut rem = 0;
    for b in v.iter_mut() {
        let t = (rem << 8) + b.term * p;
        // As the terms shrink, more leading digits vanish. Since p > 0
        // both the digit and the remainder are already zero here.
        if t == 0 {
            continue;
        }
        b.term = t / d;
        rem = t % d;
        any |= b.term;
        b.sum += sign * b.term as i64;
    }
    any != 0
}

/// Shift right, in chunks that keep the division inside u64. All
/// truncations together lose less than a single fixed-point unit.
#[cold]
#[inline(never)]
fn shr(v: &mut [Digit], mut shift: u64) {
    while shift != 0 {
        let bits = shift.min(53);
        scale(v, 1, 1 << bits, 0);
        shift -= bits;
    }
}

/// Add w * 2^-s * atan(p/d * 2^-shift). For p=d=1 add w * 2^-s itself.
#[cold]
#[inline(never)]
fn add(v: &mut [Digit], w: i64, s: usize, p: u64, d: u64, shift: u64) {
    if w == 0 || p == 0 {
        return;
    }
    // At entry term is zero. |w| <= 2^56 and the extra shift is <= 7.
    let mut init = w.unsigned_abs() << (s.wrapping_neg() & 7);
    for b in v[..=s.div_ceil(8)].iter_mut().rev() {
        if init == 0 {
            break;
        }
        b.term = init & 255;
        init >>= 8;
    }
    let mut sign = if w < 0 { -1i64 } else { 1 };
    // At odd k add the term |w| 2^-s q^k / k, q = p/d * 2^-shift.
    // After even powers replace the old divisor k-1 by k+1. At q <=
    // 1/2 every term vanishes by k = 8n, even for |w| 2^-s = 16.
    let mut k = 1;
    loop {
        shr(v, shift);
        let part = if k & 1 == 1 { sign } else { 0 };
        if !scale(v, p, d, part) || p == d {
            return;
        }
        if k & 1 == 1 {
            sign = -sign;
        } else {
            scale(v, k - 1, k + 1, 0);
        }
        k += 1;
    }
}

// The asin and acos comparisons use up to 1592 fractional bits.
const MAX_DIGITS: usize = 200;

#[inline]
fn sig(v: f64) -> u64 {
    (v.to_bits() & ((1 << 52) - 1)) | (1 << 52)
}

/// 2^-54 <= a < 2^54. Decide between lower and its upper neighbour.
#[inline]
pub(super) fn atan_round(a: f64, lower: f64, pi: bool) -> f64 {
    atan2_round(a, 1.0, lower, pi)
}

/// Normal inputs and a positive normal lower candidate. The tiny-angle
/// paths handle smaller midpoints separately, so s is at most 166.
#[cold]
#[inline(never)]
pub(super) fn atan2_round(y: f64, x: f64, lower: f64, pi: bool) -> f64 {
    let m = 2 * sig(lower) + 1;
    let s = 1076 - (lower.to_bits() >> 52) as usize;
    let up = above(y, x, m, s, pi);
    f64::from_bits(lower.to_bits() + u64::from(up)).copysign(y)
}

/// Finite, nonzero y and x, lower the smaller candidate magnitude.
#[cold]
#[inline(never)]
pub(super) fn atan2f_round(y: f32, x: f32, lower: f32, pi: bool) -> f32 {
    // Exact midpoint m * 2^-s works also for zero and subnormal lower.
    let bits = lower.abs().to_bits();
    let e = (bits >> 23).saturating_sub(1);
    let m = 2 * (bits - (e << 23)) + 1;
    let s = 150 - e;
    let up = above(y as f64, x as f64, m as u64, s as usize, pi);
    f32::from_bits(bits + up as u32).copysign(y)
}

/// Is |atan2(y,x)| (optionally divided by pi) above m * 2^-s?
#[cold]
#[inline(never)]
fn above(y: f64, x: f64, m: u64, s: usize, pi: bool) -> bool {
    // Positive normal magnitudes, even when the binary32 inputs were
    // subnormal. The angle is offset*pi/4 +/- atan(q), q <= 1/2.
    let swap = y.abs() > x.abs();
    let (n, d) = if swap {
        (x.abs(), y.abs())
    } else {
        (y.abs(), x.abs())
    };
    let gap = (d.to_bits() >> 52) - (n.to_bits() >> 52);
    let num = sig(n);
    let den = sig(d) << (gap != 0) as u32;
    let shift = gap.saturating_sub(1);
    // n/d = num/den * 2^-shift. For n/d > 1/2 the shift is zero.
    let close = n + n > d;
    // In the close case den < 2*num, so den - num < 2^53 and
    // den + num < 3*2^53. Use pi/4 - atan((d - n)/(d + n)).
    let (p, d, offset) = if close {
        (den - num, den + num, 1i64)
    } else {
        (num, den, 2 * swap as i64)
    };
    // Swapping reflects the angle about pi/4, then a negative x
    // reflects it about pi/2. Each reflection reverses the reduced term.
    let negative = swap ^ close ^ x.is_sign_negative();
    let offset = if x.is_sign_negative() {
        4 - offset
    } else {
        offset
    };
    // Sign of (midpoint * (pi or 1) - |atan2(y,x)|) / 4, using
    // pi/4 = 4 atan(1/5) - atan(1/239). Its multiplier delta * 2^-ds
    // is midpoint - offset/4 for atanpi and -offset/4 for atan.
    let (delta, ds) = if pi {
        let base = if offset == 0 { 0 } else { offset << (s - 2) };
        (m as i64 - base, s)
    } else {
        (-(offset << 52), 54)
    };
    // For nonzero rational y/x the angle is transcendental, and a
    // rational multiple of pi only when |y| = |x|, giving 1/4 or 3/4
    // for atan2pi. Thus a rounding midpoint is impossible.
    // Retain at least 64 bits below the midpoint unit on the first
    // pass. Double the workspace for unresolved signs, up to 3192 bits.
    const MAX_ATAN_DIGITS: usize = 400;
    let mut n = if s > 128 { 50 } else { 25 };
    loop {
        let mut small = [Digit::default(); 25];
        let mut large;
        let mem = if n == 25 {
            &mut small[..]
        } else {
            large = [Digit::default(); MAX_ATAN_DIGITS];
            &mut large[..n]
        };
        add(
            mem,
            if negative { 1 << 52 } else { -(1 << 52) },
            54,
            p,
            d,
            shift,
        );
        add(mem, 4 * delta, ds, 1, 5, 0);
        add(mem, -delta, ds, 1, 239, 0);
        if !pi {
            add(mem, m as i64, s + 2, 1, 1, 0);
        }
        // At most three floors per power lose < 3 units of 2^(-8(n-1)).
        // Propagation by q <= 1/2 bounds each term error by 6 units.
        // Each series adds <= 4n terms and its first zero bounds the
        // alternating remainder by 6 more. Carry both bounds to the top.
        // Signed sums fit i64 with <= 12n digits of magnitude < 5*256 each.
        let mut hi = 128 * n as i64;
        let mut lo = -hi;
        for b in mem.iter().rev() {
            hi = (hi + b.sum) >> 8;
            lo = (lo + b.sum) >> 8;
        }
        if lo == hi || n == MAX_ATAN_DIGITS {
            return lo < 0;
        }
        n *= 2;
    }
}

/// Multiply the term by t (base 256), rounding down. Iterate backwards
/// so the input digits for each column are still available. Omitting
/// the low columns costs < 256n last-place units since each contains
/// at most n products and 255^2 * sum(256^-i, i>=1) = 255.
#[cold]
#[inline(never)]
fn mul(v: &mut [Digit], t: &[Digit]) {
    let mut carry = 0;
    for i in (0..v.len()).rev() {
        for (a, b) in v[..=i].iter().rev().zip(t) {
            if a.term != 0 {
                carry += a.term * b.term;
            }
        }
        v[i].term = carry & 255;
        carry >>= 8;
    }
}

/// Decide between adjacent candidates for 2^-54 <= x < 1.
#[inline]
pub(crate) fn asin_round(x: f64, lower: f64, pi: bool) -> f64 {
    asin_acos_round(x, lower, pi, false)
}

/// Decide between adjacent candidates for 2^-55 <= |x| < 1.
#[inline]
pub(crate) fn acos_round(x: f64, lower: f64, pi: bool) -> f64 {
    asin_acos_round(x, lower, pi, true)
}

/// The midpoint is in (0, pi/2) for sine and (0, pi) for cosine, where
/// the respective functions are strictly monotone. At a nonzero rational
/// angle both are transcendental. At a rational multiple of pi the only
/// possible nonzero rational values with |x| < 1 are +/-1/2, attained
/// here at 1/6, 1/3 or 2/3 of pi, never at a dyadic midpoint.
#[cold]
#[inline(never)]
fn asin_acos_round(x: f64, lower: f64, pi: bool, cos: bool) -> f64 {
    let m = (2 * sig(lower) + 1) as i64;
    let s = 1076 - (lower.to_bits() >> 52) as usize;
    let mut n = 25;
    loop {
        let mut small = [Digit::default(); 50];
        let mut large;
        let mem = if n == 25 {
            &mut small[..]
        } else {
            large = [Digit::default(); 2 * MAX_DIGITS];
            &mut large[..2 * n]
        };
        let (v, t) = mem.split_at_mut(mem.len() / 2);

        // Exact midpoint m * 2^-s, scaled using Machin's formula if
        // needed. As in above(), the absolute error is < 128n units.
        if pi {
            add(t, 4 * m, s - 2, 1, 5, 0);
            add(t, -m, s - 2, 1, 239, 0);
        } else {
            add(t, m, s, 1, 1, 0);
        }
        let mut carry = 0;
        for b in t.iter_mut().rev() {
            carry += b.sum;
            b.term = carry as u64 & 255;
            carry >>= 8;
        }

        // Accumulate sin(t) or cos(t) by shifting the sign pattern
        // one place. For t < 3.2 the powers t^k/k! stay below 6, so
        // even the products before division fit in one integer digit.
        // The first term is exact for this t. Each subsequent step
        // adds < 257n units of error, amplifying the previous error
        // by t/k (< 1.1 at k = 3 and < 0.8 for k >= 4). Thus every
        // term error is < 1300n. From k = 7 the terms at least halve
        // and one vanishes by k = 8n. Its error bounds the alternating
        // tail. Both derivatives have magnitude <= 1.
        v[0].term = 1;
        v[0].sum = cos as i64;
        let mut k = 1;
        loop {
            mul(v, t);
            let phase = k + cos as u64;
            let sign = if phase & 1 == 0 {
                0
            } else {
                1 - (phase as i64 & 2)
            };
            if !scale(v, 1, k, sign) {
                break;
            }
            k += 1;
        }
        // Subtract the signed x exactly, reversing the decision for
        // cosine because it decreases with the angle.
        let a = sig(x) as i64;
        let s = 1075 - (x.abs().to_bits() >> 52) as usize;
        add(v, if x.is_sign_negative() { a } else { -a }, s, 1, 1, 0);
        let sign = negative(v);
        if sign.is_some() || n == MAX_DIGITS {
            let below = sign.unwrap_or(false);
            return f64::from_bits(lower.to_bits() + (below ^ cos) as u64);
        }
        n *= 2;
    }
}

// Read the signed sum from its most significant digit. At each
// position the remaining digits contribute <= 4n+1 in these units.
// The full radius covers them and all errors.
#[cold]
#[inline(never)]
fn negative(v: &[Digit]) -> Option<bool> {
    let radius = 65536 * v.len() as i64 * v.len() as i64;
    let mut sum = 0;
    for b in v {
        sum = (sum << 8) + b.sum;
        if sum.abs() > radius {
            return Some(sum < 0);
        }
    }
    None
}
