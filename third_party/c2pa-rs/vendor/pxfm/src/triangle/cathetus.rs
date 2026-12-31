/*
 * // Copyright (c) Radzivon Bartoshyk 9/2025. All rights reserved.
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
use crate::common::f_fmla;
use crate::double_double::DoubleDouble;

const EXP_MASK_F64: u64 = 0x7FF0_0000_0000_0000;

/// Returns `(r, h, hl)`: `r` = sqrt(x^2 - y^2) correctly rounded and `h + hl` = x^2 - y^2
/// exactly (normalized).
///
/// Requires `x > y >= 0`, `x^2` not overflowing, and the parts of `x^2`, `y^2`
/// and of the result square that matter not underflowing (callers scale).
#[inline(always)]
fn cathetus_core(x: f64, y: f64) -> (f64, f64, f64) {
    let x2 = DoubleDouble::from_exact_mult(x, x);
    let y2 = DoubleDouble::from_exact_mult(y, y);
    // x2.hi >= y2.hi, so this is an exact Fast2Sum
    let s0 = x2.hi - y2.hi;
    let t = (x2.hi - s0) - y2.hi;
    // When y >= x/2 both s0 and x2.lo - y2.lo are exact (Sterbenz), so l is exact.
    // Otherwise, x^2 - y^2 >= 3/4 x^2 and the rounding error of l is below 2^-104 of it.
    let l = t + (x2.lo - y2.lo);
    // x^2 - y^2 = h + hl, renormalized with Fast2Sum. It is exact when the
    // exponent of s0 is at least that of l, or s0 = 0. For y < x/2, s0 >= x^2/2
    // and |l| < 2 ulp(x^2). Otherwise s0 is a nonzero multiple of w = ulp(y2.hi)
    // or zero, and |l| <= |x2.lo| + |y2.lo| <= 1.5 w: x2.hi is at most one binade
    // above y2.hi when s0 < 2^ex(y2.hi).
    let h = s0 + l;
    let hl = l - (h - s0);
    let s = h.sqrt();
    // e = (h + hl) - s^2, with h - s^2 exact: it is representable because
    // s = RN(sqrt(h)), and Sterbenz makes h - s2.hi exact without FMA.
    #[cfg(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "fma"
        ),
        target_arch = "aarch64"
    ))]
    let e = f_fmla(-s, s, h) + hl;
    #[cfg(not(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "fma"
        ),
        target_arch = "aarch64"
    )))]
    let e = {
        let s2 = DoubleDouble::from_exact_mult(s, s);
        ((h - s2.hi) - s2.lo) + hl
    };
    // One Newton step, with the reciprocal computed in parallel with e.
    // With N = h + hl, |sqrt(h) - s| <= 2^-53 s and |hl| <= 2^-53 h give
    // |sqrt(N) - s| <= 1.5 * 2^-53 s, and sqrt(N) - s = (N - s^2) / (2s (1 + t/2))
    // with |t| <= 1.5 * 2^-53. The roundings of e, of 1/(2s) and of the product
    // and the dropped t/2 give |c - (sqrt(N) - s)| <= 2^-103.5 s for c = e rcp,
    // and the rounding of c +- eps adds 2^-105.4 s, together below eps / 2. So
    // s + RN(c - eps) <= sqrt(N) <= s + RN(c + eps) for eps = 2^-102 s,
    // and if both round to the same double it is RN(sqrt(N)).
    let rcp = 0.5 / s;
    let eps = s * f64::from_bits(0x3990000000000000); // 2^-102
    let r_hi = s + f_fmla(e, rcp, eps);
    let r_lo = s + f_fmla(e, rcp, -eps);
    if r_hi == r_lo {
        return (r_hi, h, hl);
    }
    (cathetus_round(s, h, hl), h, hl)
}

/// sqrt(h + hl) is within one ulp of `s`: return its correct rounding.
#[cold]
#[inline(never)]
fn cathetus_round(s: f64, h: f64, hl: f64) -> f64 {
    let b = s.to_bits();
    if sqrt_exceeds_mid(h, hl, s) {
        f64::from_bits(b + 1)
    } else if sqrt_exceeds_mid(h, hl, f64::from_bits(b - 1)) {
        s
    } else {
        f64::from_bits(b - 1)
    }
}

/// Decides sqrt(h + hl) > the midpoint of the normal `v` and its successor.
#[inline(always)]
fn sqrt_exceeds_mid(h: f64, hl: f64, v: f64) -> bool {
    let b = v.to_bits();
    let k = (b & ((1u64 << 52) - 1)) | (1u64 << 52);
    let er = ((b >> 52) & 0x7ff) as i32 - 1075;
    // the midpoint is (2k + 1) 2^(er - 1), with 54 significant bits
    sqrt_exceeds(h, hl, 2 * k + 1, er - 1)
}

/// Splits a finite `v != 0` into `(m, e)` with `|v| = m 2^e`.
#[inline(always)]
fn split(v: f64) -> (u64, i32) {
    let b = v.to_bits() & 0x7fff_ffff_ffff_ffff;
    let be = (b >> 52) as i32;
    let f = b & ((1u64 << 52) - 1);
    if be == 0 {
        (f, -1074)
    } else {
        (f | (1u64 << 52), be - 1075)
    }
}

/// Exactly decides `h + hl > (m 2^em)^2` for an odd `m < 2^54`, `h > 0` with
/// `|hl| <= ulp(h) / 2`, and `h` within a factor of 16 of the square.
///
/// When `h + hl = x^2 - y^2` for doubles `x` and `y`, it is never equal to the
/// square of a midpoint, so the answer is never a tie. A normal-range midpoint
/// has 54 significant bits, and by 2-adic valuations x^2 = y^2 + m^2 then needs
/// x >= 2^54. A subnormal midpoint is an odd multiple of 2^-1075, and its
/// square is not a multiple of 2^-2148, unlike x^2 - y^2.
fn sqrt_exceeds(h: f64, hl: f64, m: u64, em: i32) -> bool {
    let (hm, he) = split(h);
    let c = m as u128 * m as u128;
    let ce = 2 * em;
    // h has 53 bits and c at most 108 bits, and they are within a factor of 16,
    // so both fit in 112 bits above 2^base.
    let base = he.min(ce);
    let mut d = ((hm as u128) << (he - base)) as i128 - (c << (ce - base)) as i128;
    if hl == 0.0 {
        return d > 0;
    }
    let (lm, le) = split(hl);
    if le >= base {
        // |hl| <= ulp(h)/2 < 2^(he - 52), so this shift is small
        let v = ((lm as u128) << (le - base)) as i128;
        d += if hl > 0.0 { v } else { -v };
        return d > 0;
    }
    // hl = sign * (q + f) in units of 2^base, with an integer q and 0 <= f < 1
    let sh = (base - le) as u32;
    let (q, f) = if sh >= 64 {
        (0i128, true)
    } else {
        ((lm >> sh) as i128, lm & ((1u64 << sh) - 1) != 0)
    };
    if hl > 0.0 {
        d += q;
        d > 0 || (d == 0 && f)
    } else {
        d -= q;
        d > 0
    }
}

/// Computes the missing leg of a right triangle
///
/// Given a hypotenuse `x` and a known leg `y`, returns
/// `sqrt(x^2 - y^2)` = the length of the other leg.
///
/// Domain: requires `|x| >= |y|`. Returns NaN if the input
/// is outside this range.
///
/// Max ULP 0.5
pub fn f_cathetus(x: f64, y: f64) -> f64 {
    let x_bits = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    let y_bits = y.to_bits() & 0x7fff_ffff_ffff_ffff;

    const LO: u64 = (1023 - 400) << 52; // 2^-400
    const HI: u64 = (1023 + 510) << 52; // 2^510
    // fast path: 2^-400 <= |x| < 2^510 and |y| < |x|, no scaling needed
    if x_bits.wrapping_sub(LO) < HI - LO && x_bits > y_bits {
        // A subnormal y makes y^2 inexact, but its error is below 2^-1074 while
        // x^2 >= 2^-800, far below the rounding test margin, and the result is |x|.
        return cathetus_core(f64::from_bits(x_bits), f64::from_bits(y_bits)).0;
    }
    if x_bits < y_bits && y_bits < EXP_MASK_F64 {
        // |x| < |y| would yield sqrt(negative), undefined
        return f64::NAN;
    }
    cathetus_rare(x_bits, y_bits)
}

// Out of line, so that the fast path needs no stack frame.
#[inline(never)]
fn cathetus_rare(x_bits: u64, y_bits: u64) -> f64 {
    if x_bits.max(y_bits) >= EXP_MASK_F64 {
        // x or y is inf or nan
        let x_abs = f64::from_bits(x_bits);
        let y_abs = f64::from_bits(y_bits);
        if x_abs.is_nan() || y_abs.is_nan() {
            return f64::NAN;
        }
        if x_abs.is_infinite() && y_abs.is_infinite() {
            // ∞² - ∞² is undefined
            return f64::NAN;
        }
        return f64::INFINITY;
    }
    if x_bits <= y_bits {
        // |x| == |y|: sqrt(c² - c²) = 0
        return 0.0;
    }
    let x_abs = f64::from_bits(x_bits);
    let y_abs = f64::from_bits(y_bits);
    const P700: f64 = f64::from_bits(0x6bb0000000000000); // 2^700
    const M700: f64 = f64::from_bits(0x1430000000000000); // 2^-700
    if x_bits >= (1023 + 510) << 52 {
        // |x| >= 2^510: scale down; y * 2^-700 can only underflow where y is negligible
        let r = cathetus_core(x_abs * M700, y_abs * M700).0;
        return r * P700;
    }
    // here |x| < 2^-400
    if y_bits < (1u64 << 52) && x_bits >= (53u64 << 52) {
        // y is subnormal or zero and |x| >= 2^-970: y^2 / x^2 < 2^-104, the result is |x|
        return x_abs;
    }
    // scale up, the result may be subnormal
    let (r, h, hl) = cathetus_core(x_abs * P700, y_abs * P700);
    let z = r * M700;
    if z < f64::MIN_POSITIVE {
        return cathetus_subnormal(z, h, hl);
    }
    z
}

/// The result is subnormal, so `z = r * 2^-700` was rounded twice.
/// Decide the rounding again on the 2^-374 grid of the scaled domain, using the exact
/// x^2 - y^2 = h + hl: the correct result is z, or one of its neighbors.
#[cold]
#[inline(never)]
fn cathetus_subnormal(z: f64, h: f64, hl: f64) -> f64 {
    // z = k 2^-1074, the scaled midpoints are (2k +- 1) 2^-375
    let k = z.to_bits();
    let tiny = f64::from_bits(1);
    if sqrt_exceeds(h, hl, 2 * k + 1, -375) {
        z + tiny
    } else if !sqrt_exceeds(h, hl, 2 * k - 1, -375) {
        z - tiny
    } else {
        z
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cathethus() {
        assert_eq!(
            f_cathetus(0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000002248996583584318,
                       0.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000002842248694776204),
            0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000002248996583584318
        );
        assert_eq!(
            f_cathetus(0.00003241747618121237, 0.00003241747618121195),
            5.219099637789996e-12
        );
        assert_eq!(f_cathetus(0.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003382112264930946,
                              -0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000005284550413954603),
                   0.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003381699384228079);
        // subnormal result, was double rounded
        assert_eq!(
            f_cathetus(3.1398886084118702e-308, 3.13988843248184e-308).to_bits(),
            0x1ef55576b4f
        );
        assert_eq!(f_cathetus(1.5e-323, 5e-324), 1.5e-323);
        // 0.996 * 2^-1075 below 2^-1022, just above the midpoint with its predecessor
        assert_eq!(
            f_cathetus(f64::MIN_POSITIVE, f64::from_bits(0x3fe0000)),
            f64::MIN_POSITIVE
        );
        assert_eq!(f_cathetus(1e300, 0.0), 1e300);
        assert_eq!(f_cathetus(1e-300, 5e-324), 1e-300);
        assert_eq!(f_cathetus(5e300, 3e300), 4e300);
        assert_eq!(f_cathetus(5e-300, -3e-300), 3.9999999999999994e-300);
        assert!(f_cathetus(3e-300, 5e-300).is_nan());
        assert_eq!(f_cathetus(5., 3.), 4.);
        assert_eq!(f_cathetus(5., 4.), 3.);
        assert_eq!(f_cathetus(13., 12.), 5.);
        assert_eq!(f_cathetus(65., 16.), 63.);
        assert_eq!(f_cathetus(25., 24.), 7.);
        assert!(f_cathetus(24., 25.).is_nan());
    }

    #[test]
    fn test_cathetus_near_midpoints() {
        // x^2 - y^2 = (M^2 -+ d) / 4^q for an odd 54-bit M: the result is within
        // d 2^-56 ulp of a midpoint, below it for d = 1 and above it for d = 7
        let cases: [(u64, u64, u64); 6] = [
            (0x530f4461c55471a4, 0xd30f3d53725cd1c0, 0x52c50044e9deefff),
            (0x10c91a724c5aad04, 0x90c90076bfde98e0, 0x10920a68cb26fbff),
            (0x4327f780c1e65ee2, 0x4327f6e0792d52e0, 0x42c5e9a12847bfff),
            (0x4337b53f0fa1b977, 0x4337b0d57f3c737a, 0x42ecec61f9653ba6),
            (0x4324fb3da2a98cb8, 0x4324f1b964b3fafe, 0x42e3f9857562d3a6),
            (0x432bf95e6599cb3a, 0x432becf9704333e8, 0x42ea526812f5cba6),
        ];
        for (x, y, r) in cases {
            let (x, y) = (f64::from_bits(x), f64::from_bits(y));
            assert_eq!(f_cathetus(x, y).to_bits(), r, "x = {x:e}, y = {y:e}");
        }
    }

    #[test]
    fn test_cathetus_edge_cases() {
        assert_eq!(f_cathetus(0.0, 0.0), 0.0);
        assert_eq!(f_cathetus(f64::INFINITY, 0.0), f64::INFINITY);
        assert_eq!(f_cathetus(0.0, f64::INFINITY), f64::INFINITY);
        assert!(f_cathetus(f64::INFINITY, f64::INFINITY).is_nan());
        assert_eq!(f_cathetus(f64::NEG_INFINITY, 0.0), f64::INFINITY);
        assert_eq!(f_cathetus(0.0, f64::NEG_INFINITY), f64::INFINITY);
        assert!(f_cathetus(f64::NEG_INFINITY, f64::NEG_INFINITY).is_nan());
        assert!(f_cathetus(f64::NAN, 1.0).is_nan());
        assert!(f_cathetus(1.0, f64::NAN).is_nan());
    }
}
