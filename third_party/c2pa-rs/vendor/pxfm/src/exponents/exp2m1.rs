/*
 * // Copyright (c) Radzivon Bartoshyk 7/2025. All rights reserved.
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
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::exponents::exp2::exp2_reduce;
use crate::exponents::expf::{ExpfBackend, GenericExpfBackend};
use crate::exponents::expm1::{expm1_small_f, expm1_taylor128};
use crate::exponents::rational128_exp2;

const LN2H: f64 = f64::from_bits(0x3fe62e42fefa39ef);
const LN2L: f64 = f64::from_bits(0x3c7abc9e3b39803f);

/// ln(2) in 128 bits.
pub(crate) const LN2_F128: DyadicFloat128 = DyadicFloat128 {
    sign: DyadicSign::Pos,
    exponent: -128,
    mantissa: 0xb172_17f7_d1cf_79ab_c9e3_b398_03f2_f6af_u128,
};

/// a / n for 2 <= n < 2^32, within 2^-127 relative.
#[inline]
pub(crate) fn dyadic_div_small(a: DyadicFloat128, n: u64) -> DyadicFloat128 {
    let a = DyadicFloat128::new(a.sign, a.exponent, a.mantissa);
    if a.mantissa == 0 {
        return a;
    }
    let n = n as u128;
    let q = a.mantissa / n;
    let r = a.mantissa % n;
    // 64 more quotient bits; r < n < 2^32
    let q2 = (r << 64) / n;
    let s = q.leading_zeros(); // below 32 as a.mantissa >= 2^127
    let mantissa = if s == 0 {
        q
    } else {
        (q << s) | (q2 >> (64 - s))
    };
    DyadicFloat128 {
        sign: a.sign,
        exponent: a.exponent - s as i16,
        mantissa,
    }
}

/// 2^(j/128), j = -16..16, as double-doubles (lo, hi) (mpmath at 400 bits:
/// hi = RN(2^(j/128)), lo = RN(2^(j/128) - hi)).
static EXP2M1_E128: crate::common::Al16<[(u64, u64); 33]> = crate::common::Al16([
    (0x3c72ed02d75b3707, 0x3fed5818dcfba487),
    (0xbc811ec18beddfe8, 0x3fed80e316c98398),
    (0x3c8c2300696db532, 0x3feda9e603db3285),
    (0x3c82da5778f018c3, 0x3fedd321f301b460),
    (0xbc81a5cd4f184b5c, 0x3fedfc97337b9b5f),
    (0xbc87b627817a1496, 0x3fee264614f5a129),
    (0x3c739e8980a9cc8f, 0x3fee502ee78b3ff6),
    (0x3c82d522ca0c8de2, 0x3fee7a51fbc74c83),
    (0xbc8e9c23179c2893, 0x3feea4afa2a490da),
    (0xbc8c93f3b411ad8c, 0x3feecf482d8e67f1),
    (0x3c8dc7f486a4b6b0, 0x3feefa1bee615a27),
    (0x3c83a1a5bf0d8e43, 0x3fef252b376bba97),
    (0x3c89d3e12dd8a18b, 0x3fef50765b6e4540),
    (0xbc8dbb12d006350a, 0x3fef7bfdad9cbe14),
    (0x3c774853f3a5931e, 0x3fefa7c1819e90d8),
    (0x3c52eb74966579e7, 0x3fefd3c22b8f71f1),
    (0x0000000000000000, 0x3ff0000000000000),
    (0x3c9b61299ab8cdb7, 0x3ff0163da9fb3335),
    (0xbc719083535b085d, 0x3ff02c9a3e778061),
    (0xbc90a31c1977c96e, 0x3ff04315e86e7f85),
    (0x3c8d73e2a475b465, 0x3ff059b0d3158574),
    (0xbc8c91dfe2b13c27, 0x3ff0706b29ddf6de),
    (0x3c6186be4bb284ff, 0x3ff0874518759bc8),
    (0x3c91487818316136, 0x3ff09e3ecac6f383),
    (0x3c98a62e4adc610b, 0x3ff0b5586cf9890f),
    (0x3c901edc16e24f71, 0x3ff0cc922b7247f7),
    (0x3c403a1727c57b53, 0x3ff0e3ec32d3d1a2),
    (0xbc6b9bedc44ebd7b, 0x3ff0fb66affed31b),
    (0xbc96c51039449b3a, 0x3ff11301d0125b51),
    (0xbc51b514b36ca5c7, 0x3ff12abdc06c31cc),
    (0xbc932fbf9af1369e, 0x3ff1429aaea92de0),
    (0x3c82406ab9eeab0a, 0x3ff15a98c8a58e51),
    (0xbc819041b9d78a76, 0x3ff172b83c7d517b),
]);

/// 0 < |x| <= 2^-54: 2^x - 1 = log(2)*x + log(2)^2*x^2/2 within 2^-108 relative, computed as a double-double within 2^-104.4 (x*LN2H exact, the
/// roundings of the fma with LN2L and of the one adding the x^2 term), with x scaled by
/// 2^106 below 2^-104, where the low part would underflow. Products with log(2) have
/// hard cases in every binade, so this needs a rounding test.
#[cold]
#[inline(never)]
fn exp2m1_tiny(x: f64) -> f64 {
    let bk = GenericExpfBackend {};
    if x == 0. {
        return x;
    }
    // 2^-102 bounds the error relative to |z.hi|, the result being above 0.69|x|
    const E: f64 = f64::from_bits(0x3990000000000000);
    let ax = x.abs();
    static OPQ_K: crate::common::Opq<[f64; 3]> = crate::common::Opq([
        f64::from_bits(0x3c7abc9e3b39803f),
        f64::from_bits(0x3fe62e42fefa39ef),
        f64::from_bits(0x3fcebfbdff82c58f),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    if ax <= f64::from_bits(0x3970000000000000) {
        // |x| <= 2^-104: scale x by 2^106
        let xs = x * f64::from_bits(0x4690000000000000);
        let z = bk.quick_mult_f64(DoubleDouble::new(opq_k[0], opq_k[1]), xs);
        if ax >= f64::from_bits(0x0030000000000000) {
            // |x| >= 2^-1020: the result is normal, so scaling it back is exact
            let ub = z.hi + (z.lo + z.hi.abs() * E);
            let lb = z.hi + (z.lo - z.hi.abs() * E);
            if ub != lb {
                return exp2m1_accurate(x);
            }
            return lb * f64::from_bits(0x3950000000000000);
        }
        // subnormal or nearly subnormal result, rounded at an ulp of at least 2^-50
        // relative: round, then scale back, and add the correction z - h2*2^106.
        let h2 = z.to_f64() * f64::from_bits(0x3950000000000000);
        let h = bk.dd_fma(-h2, f64::from_bits(0x4690000000000000), z.hi) + z.lo;
        return bk.dyad_fma(h, f64::from_bits(0x3950000000000000), h2);
    }
    let mut z = bk.exact_mult(opq_k[1], x);
    z.lo = bk.dyad_fma(opq_k[0], x, z.lo);
    z.lo = bk.fma(opq_k[2], x * x, z.lo);
    let ub = z.hi + (z.lo + z.hi.abs() * E);
    let lb = z.hi + (z.lo - z.hi.abs() * E);
    if ub != lb {
        return exp2m1_accurate(x);
    }
    lb
}

/// Hard cases: 2^x - 1 to within 2^-116 relative, rounded once. For |x| < 1/8, the Taylor
/// series of expm1 at x*log(2) (|x*log(2)| < 0.087, remainder 2^-119); otherwise
/// 2^x - 1 from `rational128_exp2` (2^-121), where the subtraction loses at most
/// 2^x/|2^x - 1| < 12.1, so 3.6 bits. The hardest case of exp2m1 lies 2^-59.92 ulp
/// from a rounding boundary.
#[cold]
#[inline(never)]
fn exp2m1_accurate(x: f64) -> f64 {
    if x.abs() < 0.125 {
        let u = DyadicFloat128::new_from_f64(x) * LN2_F128;
        return expm1_taylor128(u).fast_as_f64();
    }
    (rational128_exp2(x) - DyadicFloat128::new_from_f64(1.0)).fast_as_f64()
}

/// x > 1022, +infinity and NaN.
#[cold]
#[inline(never)]
fn exp2m1_special(x: f64) -> f64 {
    if x.is_nan() {
        return x + x;
    }
    // 2^x > 2^1022: subtracting 1 cannot move 2^x across a rounding boundary, its hard
    // cases being 2^-113 (relative) away at the closest.
    crate::f_exp2(x)
}

/// Error bound of the path for |x| < 0.125 below, relative to |x|, in units of 2^-68: as
/// SMALL_ERR for expm1, with y = r*log(2) (|y| <= 2^-8.53, |y| <= 0.7|x|) for r, and
/// E < 1.09, |V| > 0.69|x|: f within 0.88|y|, times E: 1.05|y|; the roundings of w, of
/// lo and of lo -+ e (|w| < 1.6*2^-18.6|y|): 0.4|y|; the split of y (log(2) within
/// 2^-110), the table and the sums before w: 2^-102|V|. Without FMA the products in pp,
/// u and w add 0.7|y|. Total 2.15|y| < 1.5|x|, so 4*2^-68. For |x| < 2^-12, where f is
/// the result, only the error of f (0.88|y|, and 0.4|y| more without FMA), the split of
/// y and the rounding of fl -+ e remain: 0.9|x|.
const SMALL2_ERR: f64 = f64::from_bits(0x3bd0000000000000);

/// Absolute error bound of the path for |x| >= 0.125 below, in units of 2^-68: as
/// EXP2_ERR, without z.lo*q, which is included, plus the roundings of lo and zl as for
/// expm1 (FAR_ERR): 1.23 + 1.0 + 1.41 + 2.0 = 5.64, so 6*2^-68, plus 2^-105|s.hi|.
const FAR2_ERR: f64 = f64::from_bits(0x3bd8000000000000);

#[cold]
#[inline(always)]
pub(crate) fn unlikely() {}

/// x = j/N + r with j = round(N*x) and |r| <= 1/(2N), both exact, and
/// y = r*log(b) ~ y.hi + yl, where LH + LL is log(b) within 2^-106 (relative), for
/// |x| < 1/8 and the constants used here: LH/N in [2^-8, 2^-7) and |y| <= 2^-8.5.
/// The error is below 2^-105|y| + 2^-104|x|.
///
/// With FMA, y.hi = x*LH - j*(LH/N), rounded once, is exact: j*LH/N is a multiple of
/// ulp(LH/N) = 2^-60, and so is RN(x*LH) for j != 0 (where |x*LH| >= |LH|/(2N) >= 2^-9)
/// up to a factor 1/2, while their difference, below 2^-8.5 + 2^-62, needs at most 53
/// bits of 2^-61. Then y - y.hi = (x*LH - RN(x*LH)) + r*LL: the first term is exact by
/// one fma, and yl = RN(xl + (N*r)*(LL/N)) is within 2^-53*(2^-53|x*LH| + |r*LL|).
/// x*LH is computed in parallel with j, which shortens the dependency chain. Without
/// FMA, y.hi + y.lo = (N*r)*(LH/N) is an exact product, and yl adds (N*r)*(LL/N).
#[inline(always)]
pub(crate) fn small_reduce<B: ExpfBackend, const N: i32>(
    x: f64,
    lh: f64,
    ll: f64,
    bk: &B,
) -> (f64, f64, i64) {
    let n = N as f64;
    // rs = N*r = N*x - j, exact
    #[cfg(target_arch = "aarch64")]
    let (fx, rs, j) = {
        // one rounding instruction: a shorter dependency chain than the shift
        let sx = n * x;
        let fx = sx.round_ties_even();
        (fx, sx - fx, fx as i64)
    };
    #[cfg(not(target_arch = "aarch64"))]
    let (fx, rs, j) = {
        const SHIFT: f64 = f64::from_bits(0x4338000000000000);
        let kd = bk.fma(x, n, SHIFT);
        let fx = kd - SHIFT;
        let j = kd.to_bits().wrapping_sub(SHIFT.to_bits()) as i64;
        (fx, bk.fma(fx, -1.0, n * x), j)
    };
    if B::HAS_FMA {
        let xh = x * lh;
        let xl = bk.fma(x, lh, -xh);
        let yh = bk.fma(-fx, lh / n, xh);
        (yh, bk.fma(rs, ll / n, xl), j)
    } else {
        let y = bk.exact_mult(rs, lh / n);
        (y.hi, bk.fma(rs, ll / n, y.lo), j)
    }
}

#[inline(always)]
fn exp2m1_gen<B: ExpfBackend>(x: f64, bk: B) -> f64 {
    let ix = x.to_bits();
    if ix >= 0xc04b000000000000 {
        // x <= -54, -infinity or a negative NaN
        crate::common::cold_path();
        if ix > 0xfff0000000000000 {
            return x + x;
        }
        // 2^x <= 2^-54: 2^x - 1 rounds to -1 (-1 + 2^-54 is a midpoint, rounding to even)
        return -1.0 + f64::from_bits(0x3c90000000000000);
    }
    let aix = ix & 0x7fff_ffff_ffff_ffff;
    if aix < 0x3fc0000000000000 {
        // |x| < 0.125
        if aix < 0x3ef0000000000000 {
            // |x| < 2^-16: j = 0 below, so 2^x - 1 = f = expm1(y), without the table,
            // with y = x*log(2) = y.hi + y.lo directly (within 2^-105|y|).
            if aix <= 0x3c90000000000000 {
                // |x| <= 2^-54
                return exp2m1_tiny(x);
            }
            unlikely();
            let y = bk.exact_mult(x, LN2H);
            let yl = bk.fma(x, LN2L, y.lo);
            let (f, fl) = expm1_small_f::<B, true>(y.hi, yl, &bk);
            // See SMALL2_ERR; the sign of e does not matter.
            let e = x * SMALL2_ERR;
            let ub = f.hi + (fl + e);
            let lb = f.hi + (fl - e);
            if ub != lb {
                return exp2m1_accurate(x);
            }
            return lb;
        }
        // x = j/128 + r with j = round(128x) (|j| <= 16) and |r| <= 2^-8, both exact.
        // Then 2^x - 1 = T + E*f with E = 2^(j/128) from the table, T = E - 1 and
        // f = 2^r - 1 = expm1(y), y = r*log(2). As for expm1, every term above 2^-15|x|
        // is kept exact: y = y.hi + y.lo, f = f.hi + fl with f.hi + f.lo = y.hi + y.hi^2/2
        // exactly, E.hi - 1 is exact (Sterbenz), and E.hi*f.hi is an exact product.
        // y = y.hi + y.lo within 2^-105|y| (see small_reduce).
        let (yh, yl, j) = small_reduce::<B, 128>(x, LN2H, LN2L, &bk);
        let ee = DoubleDouble::from_bit_pair(EXP2M1_E128.0[(j + 16) as usize]);
        let th = ee.hi - 1.0;
        let (f, fl) = expm1_small_f::<B, true>(yh, yl, &bk);
        // For j != 0, |E.hi - 1| >= 2^-7.53 > |E.hi*f.hi|; for j = 0, E = 1.
        let m = bk.exact_mult(ee.hi, f.hi);
        let v = DoubleDouble::from_exact_add(th, m.hi);
        let w = bk.fma(ee.hi, fl, bk.fma(ee.lo, f.hi, ee.lo));
        let lo = (m.lo + v.lo) + w;
        // See SMALL2_ERR; the sign of e does not matter.
        let e = x * SMALL2_ERR;
        let ub = v.hi + (lo + e);
        let lb = v.hi + (lo - e);
        if ub != lb {
            return exp2m1_accurate(x);
        }
        return lb;
    }
    if (ix as i64) > 0x408ff00000000000 {
        // x > 1022, +infinity or a positive NaN
        return exp2m1_special(x);
    }
    // 2^x = 2^ie * z * 2^dx (see exp2_reduce), so 2^x - 1 = 2^ie * V with
    // V = z*2^dx - c, c = 2^-ie. Here |V| >= 0.09 and -54 <= ie <= 1022.
    // With s = z.hi - c exactly, V = s.hi + (z.hi*q + (z.lo*(1 + q) + s.lo)).
    let (z, q, ie) = exp2_reduce(x, &bk);
    let c = f64::from_bits(((1023 - ie) as u64) << 52);
    let scale = f64::from_bits(((1023 + ie) as u64) << 52);
    let s = DoubleDouble::from_full_exact_add(z.hi, -c);
    let zl = bk.fma(z.lo, q, z.lo) + s.lo;
    let e = bk.fma(s.hi.abs(), f64::from_bits(0x3960000000000000), FAR2_ERR);
    let ub = s.hi + bk.fma(z.hi, q, zl + e);
    let lb = s.hi + bk.fma(z.hi, q, zl - e);
    if ub != lb {
        return exp2m1_accurate(x);
    }
    lb * scale
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn exp2m1_fma_impl(x: f64) -> f64 {
    use crate::exponents::expf::FmaBackend;
    exp2m1_gen(x, FmaBackend {})
}

/// Computes 2^x - 1
///
/// Correctly rounded (to nearest).
pub fn f_exp2m1(d: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        exp2m1_gen(d, GenericExpfBackend {})
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                exp2m1_fma_impl
            } else {
                fn def_exp2m1(x: f64) -> f64 {
                    exp2m1_gen(x, GenericExpfBackend {})
                }
                def_exp2m1
            }
        });
        unsafe { q(d) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exp2m1() {
        // hard cases from the CORE-MATH worst-case list (checked against MPFR)
        for (x, expected) in [
            (0xbbef1bc3ef3e6f36, 0xbbe5900fbf46981d),
            (0x3b16102ff22f3431, 0x3b0e960cd938fc71),
            (0x3c131677c77b4d02, 0x3c0a7615378454e9),
        ] {
            assert_eq!(
                f_exp2m1(f64::from_bits(x)).to_bits(),
                expected,
                "x = {x:#x}"
            );
        }
        assert_eq!(f_exp2m1(5.4172231599824623E-312), 3.75493295981e-312);
        assert_eq!(f_exp2m1( 0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000017800593653177087), 0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000012338431302992956);
        assert_eq!(3., f_exp2m1(2.0));
        assert_eq!(4.656854249492381, f_exp2m1(2.5));
        assert_eq!(-0.30801352040368324, f_exp2m1(-0.5311842449009418));
        // exact, and 2^54 - 1, a midpoint rounding to even
        assert_eq!(f_exp2m1(53.0), 9007199254740991.0);
        assert_eq!(f_exp2m1(54.0), 18014398509481984.0);
        assert_eq!(f_exp2m1(-54.0), -1.0);
        assert_eq!(f_exp2m1(-53.0), -1.0 + f64::EPSILON / 2.0);
    }

    #[test]
    fn test_exp2m1_paths() {
        // (x, exp2m1(x)) from MPFR, through every path
        for (x, expected) in [
            (0x3ddb7cdfd9d7bdbbu64, 0x3dd30d96f4242212u64), // 1e-10
            (0xbe94cdc26b1f07d8, 0xbe8cd711ca8c5ce6),       // -3.1e-7
            (0x3fb1eb851eb851ec, 0x3fa9747714740bd4),       // 0.07
            (0xbfb999999999999a, 0xbfb124bff742a770),       // -0.1
            (0x3fd3333333333333, 0x3fcd9623dffc1947),       // 0.3
            (0xc01d000000000000, 0xbfefca2ec0cd4a59),       // -7.25
            (0x4059200000000000, 0x4636a09e667f3bcd),       // 100.5
            (0xc04af33333333333, 0xbfefffffffffffff),       // -53.9
            (0x408fffffcb923a2a, 0x7fefff6ea43bd988),       // 1023.9999
            (0x408ffffffffea867, 0x7feffffffc475853),       // 1023.99999999
        ] {
            let x = f64::from_bits(x);
            assert_eq!(f_exp2m1(x).to_bits(), expected, "x = {x}");
            assert_eq!(exp2m1_gen(x, GenericExpfBackend {}).to_bits(), expected);
            assert_eq!(exp2m1_accurate(x).to_bits(), expected);
        }
        // the largest double below 1024, finite
        assert_eq!(
            f_exp2m1(f64::from_bits(0x408fffffffffffff)).to_bits(),
            0x7feffffffffffd3a
        );
        assert_eq!(f_exp2m1(1024.0), f64::INFINITY);
    }
}
