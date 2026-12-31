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

use crate::double_double::DoubleDouble;
use crate::exponents::{ExpfBackend, GenericExpfBackend};
use crate::hyperbolic::hyp_core::odd_series;
use crate::hyperbolic::tanh_table::TANH_TABLE;

// Retry the midpoint comparison with 192 fractional bits. The products
// before rescaling need 384 bits. Work backwards through the series for
// 1 - exp(-z) so only division by a single word is needed.
#[cold]
#[inline(never)]
fn refine(x: f64, lo: f64) -> f64 {
    use crate::bigint::Big;
    type Fixed = Big<6>;
    fn scaled(x: f64, midpoint: bool) -> Fixed {
        let bits = x.to_bits();
        let sig = (1 << 52) | (bits & ((1 << 52) - 1));
        Fixed::from_u64(2 * sig + midpoint as u64).shl((bits >> 52) as usize + 192 - 1023 - 53)
    }
    let z = scaled(x, false).shr(8);
    let mut u = Fixed::ZERO;
    for k in (1..=27).rev() {
        u = z.sub(&z.mul(&u).shr(192)).div_word(k);
    }
    for _ in 0..9 {
        u = u.add(&u).sub(&u.mul(&u).shr(192));
    }
    let m = scaled(lo, true);
    let above = u.add(&u.mul(&m).shr(192)).cmp(&m.add(&m)).is_gt();
    f64::from_bits(lo.to_bits() + above as u64)
}

// Round both ends of the error interval. A disagreement leaves exactly
// one midpoint to test. The small series works on signed arguments.
#[inline(always)]
fn finish_small(x: f64, lo: f64, hi: f64) -> f64 {
    if lo == hi {
        return lo;
    }
    resolve_signed(x, lo, hi)
}

#[cold]
#[inline(never)]
fn resolve_signed(x: f64, lo: f64, hi: f64) -> f64 {
    debug_assert_eq!(lo.to_bits().abs_diff(hi.to_bits()), 1);
    resolve(x.abs(), lo.abs().min(hi.abs())).copysign(x)
}

// For u = 1 - exp(-2x) and m the midpoint above lo, tanh(x) > m
// exactly when (1 + m)*u > 2m. Work with 128 fractional bits throughout.
// Compute u first at z = x/256 < 0.075, then double the argument nine times.
#[inline(always)]
fn resolve(x: f64, lo: f64) -> f64 {
    use crate::dyadic_float::mulhi_u128 as mul;
    // Both arguments are normal. Appending one bit to the significand
    // represents the midpoint exactly, including at a binade boundary.
    fn frac(v: f64, mid: bool) -> u128 {
        let b = v.to_bits();
        let m = (1 << 52) | (b & ((1 << 52) - 1));
        ((2 * m + mid as u64) as u128) << ((b >> 52) + 128 - 1023 - 53)
    }
    let z = frac(x * (1. / 256.), false);
    let mut u = crate::exponents::one_minus_exp_neg_q128(z);
    for _ in 0..9 {
        u += u - mul(u, u);
    }
    let m = frac(lo, true);
    // Rearrange to avoid an integer bit. If u < m the comparison
    // already favors lo. See notes/tanh_bounds.py for the error budget.
    let a = u.saturating_sub(m);
    let b = m - mul(m, u);
    if a.abs_diff(b) <= 4096 {
        return refine(x, lo);
    }
    f64::from_bits(lo.to_bits() + (a > b) as u64)
}

/// (tanh(x)/x - 1 + x^2/3 - 2x^4/15)/x^6 in y = x^2 for y <= 1/16, relative error
/// 2^-54.2 (Sollya).
static TANH_Q3: crate::common::Opq<[f64; 8]> = crate::common::Opq([
    f64::from_bits(0xbfaba1ba1ba1ba1c),
    f64::from_bits(0x3f9664f4882c1247),
    f64::from_bits(0xbf8226e355e7c410),
    f64::from_bits(0x3f6d6d3d0e088f06),
    f64::from_bits(0xbf57da35ae09005b),
    f64::from_bits(0x3f4355411b6868f3),
    f64::from_bits(0xbf2f3f53a79e24aa),
    f64::from_bits(0x3f17316ac5b1a8f8),
]);

const M_THIRD: DoubleDouble = DoubleDouble::from_bit_pair((0xbc75555555555555, 0xbfd5555555555555));

/// For 2^-27 <= |x| < 2^-9, compute x - x*y*P(y) in binary64.
/// Here y = x^2 and P = 1/3 - 2y/15 + 17y^2/315. The first omitted
/// term is at most (62/2835)*2^-54. Including rounding of the endpoints,
/// the error stays below 2^-51.5 * |x|^3.
#[inline(always)]
fn tanh_tiny<B: ExpfBackend>(x: f64, bk: &B) -> f64 {
    static OPQ_T: crate::common::Opq<[f64; 4]> = crate::common::Opq([
        f64::from_bits(0x3faba1ba1ba1ba1c), // 17/315
        f64::from_bits(0xbfc1111111111111), // -2/15
        f64::from_bits(0x3fd5555555555555), // 1/3
        f64::from_bits(0x3cb6a09e667f3bcd), // 2^-51.5
    ]);
    let k = crate::common::opaque_consts(&OPQ_T);
    let y = x * x;
    let p = bk.fma(y, bk.fma(y, k[0], k[1]), k[2]);
    let xy = x * y;
    let l = xy * p;
    let e = xy.abs() * k[3];
    let ub = x - (l - e);
    let lb = x - (l + e);
    finish_small(x, lb, ub)
}

#[inline(always)]
fn small<B: ExpfBackend>(x: f64, bk: &B) -> f64 {
    if x.abs().to_bits() < 0.001953125f64.to_bits() {
        return tanh_tiny(x, bk);
    }
    let x2 = bk.exact_mult(x, x);
    let y = x2.hi;
    let y2 = y * y;
    let y4 = y2 * y2;
    // 2^-9 <= |x| < 1/4: x + x^3*(-1/3 + 2y/15 + y^2*Q3(y))
    let k = crate::common::opaque_consts(&TANH_Q3);
    let q = bk.fma(
        y4,
        bk.fma(y2, bk.fma(y, k[7], k[6]), bk.fma(y, k[5], k[4])),
        bk.fma(y2, bk.fma(y, k[3], k[2]), bk.fma(y, k[1], k[0])),
    );

    let q = bk.fma(y, q, f64::from_bits(0x3fc1_1111_1111_1111));
    let (h, l) = if B::HAS_FMA {
        // Fold the cubic term into x and recover its residual with an FMA.
        let c = bk.exact_mult(y, M_THIRD.hi);
        let h = bk.fma(x, c.hi, x);
        let e = bk.fma(x, c.hi, x - h);
        let cl = c.lo + bk.fma(y, M_THIRD.lo, x2.lo * M_THIRD.hi);
        (h, bk.fma(x, bk.fma(y2, q, cl), e))
    } else {
        let (h, l, _) = odd_series(x, x2, M_THIRD, q, bk);
        (h, l)
    };
    // The cubic term is compensated. Allow 2 unit roundoffs on |x|^5
    // for the remaining terms and 2^-100 on |x| for the low parts.
    let e = x.abs()
        * bk.fma(
            y2,
            f64::from_bits(0x3cb0_0000_0000_0000), // 2^-52
            f64::from_bits(0x39b0_0000_0000_0000), // 2^-100
        );
    finish_small(x, h + (l - e), h + (l + e))
}

// For t = tanh(center), a = 1 - t^2 and d = x - center, the addition
// formula gives tanh(x) = t + a*d/(1+q), where q = t*d + d*coth(d) - 1.
// Split off the linear term so the division only affects the O(d^2) tail.
#[inline(always)]
fn direct<B: ExpfBackend>(value: f64, b: &B) -> f64 {
    let x = value.abs();
    // Keep five fraction bits and round to the nearest center. The
    // subtraction is exact, with |d| <= 1/8 below 15.875 and <= 1/4 above.
    const SHIFT: u32 = 47;
    let r = x.to_bits() + (1 << (SHIFT - 1));
    let index = ((r >> SHIFT) - (0.25f64.to_bits() >> SHIFT)) as usize;
    let center = f64::from_bits((r >> SHIFT) << SHIFT);
    let d = x - center;
    let (lo, hi, bl, bh) = TANH_TABLE.0[index];
    let t = f64::from_bits(hi);
    let l = f64::from_bits(lo);
    let a = f64::from_bits(bh);
    let al = f64::from_bits(bl);
    // t and h are within a factor of two, so t - h is exact.
    let (h, e) = if B::HAS_FMA {
        let h = b.fma(a, d, t);
        (h, b.fma(a, d, t - h))
    } else {
        let p = b.exact_mult(a, d);
        let h = t + p.hi;
        (h, ((t - h) + p.hi) + p.lo)
    };
    let low = e + b.fma(al, d, l);

    // v approximates (d*coth(d) - 1)/d^2 through d^8.
    static COEFFS: crate::common::Opq<[f64; 7]> = crate::common::Opq([
        2.0 / 93555.0,
        -1.0 / 4725.0,
        2.0 / 945.0,
        -1.0 / 45.0,
        1.0 / 3.0,
        f64::from_bits(0x3ce0_0000_0000_0000), // 2^-48
        f64::from_bits(0x3a80_0000_0000_0000), // 2^-87
    ]);
    let k = crate::common::opaque_consts(&COEFFS);
    let z = d * d;
    let w = z * z;
    let v = b.fma(w, b.fma(z, k[0], k[1]), b.fma(z, k[2], k[3]));
    let v = b.fma(z, v, k[4]);
    let q = d * b.fma(d, v, t);
    let c = q / (1. + q);
    let tail = b.fma(-a * d, c, low);

    // Allow 32 unit roundoffs on the tail scale, plus 2^-87*x for
    // the split linear term and truncation in the widest intervals.
    let bound = (t + d.abs()) * z * a * k[5] + x * k[6];
    let lower = h + (tail - bound);
    let upper = h + (tail + bound);
    if lower == upper {
        return lower.copysign(value);
    }
    resolve_signed(value, lower, upper)
}

#[inline(always)]
fn tanh_gen<B: ExpfBackend>(x: f64, b: &B) -> f64 {
    if x.abs().to_bits() < 0.25f64.to_bits() {
        return small(x, b);
    }
    direct(x, b)
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn tanh_fma_impl(x: f64) -> f64 {
    use crate::exponents::FmaBackend;
    tanh_gen(x, &FmaBackend {})
}

/// Hyperbolic tangent
///
/// Correctly rounded (to nearest).
pub fn f_tanh(x: f64) -> f64 {
    // Below 2^-27, |x - tanh(x)| <= |x|^3/3 is below half an ulp.
    // SAT is the first binary64 argument with tanh(x) above 1 - 2^-54.
    const MIN: f64 = f64::from_bits(0x3e40_0000_0000_0000);
    const SAT: f64 = f64::from_bits(0x4033_0fc1_931f_09ca);
    if x.abs().to_bits() < MIN.to_bits() {
        return x;
    }
    if x.abs().to_bits() >= SAT.to_bits() {
        return if x.is_nan() {
            x + x
        } else {
            1.0f64.copysign(x)
        };
    }

    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        tanh_gen(x, &GenericExpfBackend {})
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                tanh_fma_impl
            } else {
                fn def_tanh(x: f64) -> f64 {
                    tanh_gen(x, &GenericExpfBackend {})
                }
                def_tanh
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tanh() {
        assert_eq!(f_tanh(1.), 0.7615941559557649);
        assert_eq!(f_tanh(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_tanh(0.1), 0.09966799462495582);
        assert_eq!(f_tanh(0.2), 0.197375320224904);
        assert_eq!(f_tanh(0.3), 0.2913126124515909);
        assert_eq!(f_tanh(-3.0), -0.9950547536867305);
        assert_eq!(f_tanh(20.0), 1.0);
        assert!(f_tanh(f64::NAN).is_nan());
    }

    #[test]
    fn rounding_boundaries() {
        for (input, expected) in [
            (0, 0),
            (1, 1),
            (0x3e40_0000_0000_0000, 0x3e40_0000_0000_0000),
            (0x3e4d_12ed_0af1_a27f, 0x3e4d_12ed_0af1_a27f),
            (0x3e4d_12ed_0af1_a280, 0x3e4d_12ed_0af1_a27f),
            (0x3f5f_ffff_ffff_ffff, 0x3f5f_fffd_5555_9999),
            (0x3f60_0000_0000_0000, 0x3f5f_fffd_5555_999a),
            (0x3f60_0000_0000_0001, 0x3f5f_fffd_5555_999c),
            (0x3fcf_ffff_ffff_ffff, 0x3fcf_597e_a69a_1c85),
            (0x3fd0_0000_0000_0000, 0x3fcf_597e_a69a_1c86),
            (0x3fd0_0000_0000_0001, 0x3fcf_597e_a69a_1c88),
            (0x3fef_c000_0000_0000, 0x3fe8_43f0_cdb5_9a51),
            (0x402f_c000_0000_0000, 0x3fef_ffff_ffff_fedb),
            (0x4033_0fc1_931f_09c9, 0x3fef_ffff_ffff_ffff),
            (0x4033_0fc1_931f_09ca, 0x3ff0_0000_0000_0000),
            (0x7ff0_0000_0000_0000, 0x3ff0_0000_0000_0000),
        ] {
            for sign in [0, 1 << 63] {
                let x = f64::from_bits(input | sign);
                assert_eq!(f_tanh(x).to_bits(), expected | sign, "tanh({x:e})");
            }
        }
    }

    #[test]
    fn near_midpoints() {
        // MPFR results. The first is within 1.2e-24 ulp of a midpoint.
        for (input, expected, rounded_up) in [
            (0x3e9e_0000_0000_00e1, 0x3e9d_ffff_ffff_feaf, true),
            (0x3e9e_1229_55a0_ed8e, 0x3e9e_1229_55a0_eb57, false),
            (0x3fbf_9d47_3a2e_c428, 0x3fbf_7462_90a7_1bb4, true),
            (0x3fe8_ae38_5f57_a774, 0x3fe4_b9ad_50ef_9657, false),
            (0x4007_5c19_4f03_3b8b, 0x3fef_d07a_1794_294a, true),
            (0x402d_d3c9_b972_acd7, 0x3fef_ffff_ffff_f82d, true),
            (0x402f_09f3_495d_b4e9, 0x3fef_ffff_ffff_fdab, false),
        ] {
            let x = f64::from_bits(input);
            let lo = f64::from_bits(expected - rounded_up as u64);
            assert_eq!(resolve(x, lo).to_bits(), expected);
            assert_eq!(refine(x, lo).to_bits(), expected);
            assert_eq!(f_tanh(x).to_bits(), expected);
            assert_eq!(f_tanh(-x).to_bits(), expected | (1 << 63));
        }
    }
}
