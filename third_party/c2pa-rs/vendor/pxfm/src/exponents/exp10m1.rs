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
use crate::exponents::exp2m1::{small_reduce, unlikely};
use crate::exponents::exp10::exp10_reduce;
use crate::exponents::expf::{ExpfBackend, GenericExpfBackend};
use crate::exponents::expm1::{expm1_small_f, expm1_taylor128};
use crate::exponents::rational128_exp10;

const LN10H: f64 = f64::from_bits(0x40026bb1bbb55516);
const LN10L: f64 = f64::from_bits(0xbcaf48ad494ea3e9);

/// 10^(j/512), j = -32..32, as double-doubles (lo, hi) (mpmath at 400 bits:
/// hi = RN(10^(j/512)), lo = RN(10^(j/512) - hi)).
static EXP10M1_E512: crate::common::Al16<[(u64, u64); 65]> = crate::common::Al16([
    (0x3c5a1cecee7dcb25, 0x3febb5fad00ab22c),
    (0x3c6d2d3dd62bfe84, 0x3febd5f473846d02),
    (0xbc74ed5865f374cb, 0x3febf612fc47c884),
    (0x3c738d74b1c68931, 0x3fec165694e78bdf),
    (0x3c8bf840751882d1, 0x3fec36bf68279e32),
    (0xbc838c480be5fd29, 0x3fec574da0fd3f3c),
    (0x3c746ab9ef93aa41, 0x3fec78016a8f4049),
    (0xbc89eca8e3e946c2, 0x3fec98daf0363d6c),
    (0xbc8a2c983b39f615, 0x3fecb9da5d7cd6eb),
    (0x3c74594c116c79e1, 0x3fecdaffde1feafb),
    (0xbc64ab7d984b34a9, 0x3fecfc4b9e0ecfb9),
    (0x3c77a29e903f82f6, 0x3fed1dbdc96b8d62),
    (0x3c7ea2d0e09c830e, 0x3fed3f568c8b18d7),
    (0x3c6dfbcbd3d8864a, 0x3fed611613f58e5d),
    (0x3c776696a96c67f2, 0x3fed82fc8c666ca4),
    (0xbc76b36b827f8922, 0x3feda50a22ccd013),
    (0xbc8cc5334529fc9a, 0x3fedc73f044bae55),
    (0xbc74b4ec88756639, 0x3fede99b5e3a122e),
    (0xbc43e9922973b141, 0x3fee0c1f5e235795),
    (0x3c837b5e40548132, 0x3fee2ecb31c76810),
    (0x3c52b8105ea30eab, 0x3fee519f071af75a),
    (0x3c72477e726edddc, 0x3fee749b0c47c04a),
    (0x3c8d1231082537be, 0x3fee97bf6facc206),
    (0x3c897020f9a50dfb, 0x3feebb0c5fde7d79),
    (0xbc8696cb728e2951, 0x3feede820ba73310),
    (0x3c441ca5a32d8384, 0x3fef0220a20720bd),
    (0xbc619b71ae7c2688, 0x3fef25e85234c049),
    (0xbc80a8522fb54f3e, 0x3fef49d94b9d05e3),
    (0x3c830612e13e8f24, 0x3fef6df3bde39efe),
    (0x3c530d124fb27ec1, 0x3fef9237d8e33179),
    (0xbc63953c7d6e2b6d, 0x3fefb6a5ccad9b08),
    (0xbc8a3e4fcca26441, 0x3fefdb3dc98c30ef),
    (0x0000000000000000, 0x3ff0000000000000),
    (0x3c9ea8ec6aadabad, 0x3ff0127650610674),
    (0x3c99c793e93e2af8, 0x3ff02501ee61ca62),
    (0x3c9454e44a88e72a, 0x3ff037a2f29726fe),
    (0xbc946fe20f42a6ea, 0x3ff04a5975b254b9),
    (0x3c9f5e63c373a6c2, 0x3ff05d25908109f8),
    (0xbc945714b3852fd6, 0x3ff070075bed9bfc),
    (0x3c9d9ebc37abb339, 0x3ff082fef0ff1fdd),
    (0xbc90347f75b98551, 0x3ff0960c68d98bc3),
    (0xbc7ff9e1f034ae11, 0x3ff0a92fdcbdd82d),
    (0xbc8bbc6769c15868, 0x3ff0bc69660a2173),
    (0xbc8a4ce14dfc8904, 0x3ff0cfb91e39c961),
    (0x3c8af3bc3f881e15, 0x3ff0e31f1ee598ff),
    (0xbc7f97013e3f623d, 0x3ff0f69b81c3e280),
    (0xbc7aed62e421423c, 0x3ff10a2e60a8a353),
    (0xbc958a395598f764, 0x3ff11dd7d585a663),
    (0x3c9ac9e24f18a452, 0x3ff13197fa6aa677),
    (0x3c9d3b6031e19a81, 0x3ff1456ee98570c2),
    (0x3c8bcae10e12e8c3, 0x3ff1595cbd220791),
    (0x3c99ca64a7dbf8ee, 0x3ff16d618faac528),
    (0x3c94aa8d3746256a, 0x3ff1817d7ba87ec7),
    (0xbc977a33ad3294d0, 0x3ff195b09bc2a7d4),
    (0xbc9590941d0bda3e, 0x3ff1a9fb0abf752e),
    (0xbc9f96c53179450c, 0x3ff1be5ce38400ae),
    (0x3c7021d824b4be07, 0x3ff1d2d641146cc9),
    (0x3c8b692881b9e44a, 0x3ff1e7673e940863),
    (0x3c945dac6162a550, 0x3ff1fc0ff74572c4),
    (0x3c8b2bc0a689e72b, 0x3ff210d0868abfbc),
    (0xbc77e426a887e90d, 0x3ff225a907e59bee),
    (0x3c8496385be7fa3f, 0x3ff23a9996f77145),
    (0x3c807b605943c801, 0x3ff24fa24f818b96),
    (0x3c90e6dce06efcd6, 0x3ff264c34d653d67),
    (0xbc94cd2ad9836925, 0x3ff279fcaca404e6),
]);

/// ln(10) in 128 bits.
const LN10_F128: DyadicFloat128 = DyadicFloat128 {
    sign: DyadicSign::Pos,
    exponent: -126,
    mantissa: 0x935d_8ddd_aaa8_ac16_ea56_d62b_82d3_0a29_u128,
};

/// Hard cases: 10^x - 1 to within 2^-117 relative, rounded once. For |x| < 1/32, the
/// Taylor series of expm1 at x*log(10) (|x*log(10)| < 0.072, remainder 2^-125);
/// otherwise 10^x - 1 from `rational128_exp10` (2^-121), where the subtraction loses at
/// most 10^x/|10^x - 1| < 14.4, so 3.9 bits. The hardest case of exp10m1 lies 2^-62.88
/// ulp from a rounding boundary.
#[cold]
#[inline(never)]
fn exp10m1_accurate(x: f64) -> f64 {
    if x.abs() < 0.03125 {
        let u = DyadicFloat128::new_from_f64(x) * LN10_F128;
        return expm1_taylor128(u).fast_as_f64();
    }
    // 10^16 - 1, odd and between 2^53 and 2^54, is the only midpoint among the values of
    // 10^x - 1 (10^x is a dyadic number only for integers x >= 0, and 10^x - 1 is exact
    // up to x = 15): it rounds to even, which no approximation can decide.
    if x == 16.0 {
        return f64::from_bits(0x4341c37937e08000);
    }
    (rational128_exp10(x) - DyadicFloat128::new_from_f64(1.0)).fast_as_f64()
}

/// 0 < |x| <= 2^-54: 10^x - 1 = log(10)*x + log(10)^2*x^2/2 within 2^-107 relative,
/// computed as a double-double within 2^-104.5, with x scaled by 2^106 below 2^-104,
/// where the low part would underflow. Products with log(10) have hard cases in every
/// binade, so this needs a rounding test.
#[cold]
#[inline(never)]
fn exp10m1_tiny(x: f64) -> f64 {
    let bk = GenericExpfBackend {};
    if x == 0. {
        return x;
    }
    // 2^-102 bounds the error relative to |z.hi|, the result being above 2.3|x|
    const E: f64 = f64::from_bits(0x3990000000000000);
    let ax = x.abs();
    static OPQ_K: crate::common::Opq<[f64; 7]> = crate::common::Opq([
        f64::from_bits(0x000086c73059343c),
        f64::from_bits(0x000136568740cb56),
        f64::from_bits(0x00013a7b70d0248c),
        f64::from_bits(0x0002d41f3b972fc7),
        f64::from_bits(0x40026bb1bbb55516),
        f64::from_bits(0xbcaf48ad494ea3e9),
        f64::from_bits(0x40053524c73cea69),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    if ax <= f64::from_bits(0x3970000000000000) {
        // |x| <= 2^-104
        if ax == opq_k[0] {
            return bk.dd_fma(
                -f64::copysign(f64::from_bits(0x1e60010000000000), x),
                f64::from_bits(0x1e50000000000000),
                f64::copysign(opq_k[1], x),
            );
        }
        if ax == opq_k[2] {
            return bk.dd_fma(
                f64::copysign(f64::from_bits(0x1e5ffe0000000000), x),
                f64::from_bits(0x1e50000000000000),
                f64::copysign(opq_k[3], x),
            );
        }
        // scale x by 2^106
        let xs = x * f64::from_bits(0x4690000000000000);
        let mut z = bk.exact_mult(opq_k[4], xs);
        z.lo = bk.dd_fma(opq_k[5], xs, z.lo);
        if ax >= f64::from_bits(0x0030000000000000) {
            // |x| >= 2^-1020: the result is normal, so scaling it back is exact
            let ub = z.hi + (z.lo + z.hi.abs() * E);
            let lb = z.hi + (z.lo - z.hi.abs() * E);
            if ub != lb {
                return exp10m1_accurate(x);
            }
            return lb * f64::from_bits(0x3950000000000000);
        }
        // subnormal or nearly subnormal result: round, then scale back, and add the
        // correction z - h2*2^106
        let h2 = z.to_f64() * f64::from_bits(0x3950000000000000);
        let h = bk.dd_fma(-h2, f64::from_bits(0x4690000000000000), z.hi) + z.lo;
        return bk.dyad_fma(h, f64::from_bits(0x3950000000000000), h2);
    }
    let mut z = bk.quick_mult_f64(DoubleDouble::new(opq_k[5], opq_k[4]), x);
    z.lo = bk.dd_fma(opq_k[6] * x, x, z.lo);
    let ub = z.hi + (z.lo + z.hi.abs() * E);
    let lb = z.hi + (z.lo - z.hi.abs() * E);
    if ub != lb {
        return exp10m1_accurate(x);
    }
    lb
}

/// x > 307.65, +infinity and NaN.
#[cold]
#[inline(never)]
fn exp10m1_special(x: f64) -> f64 {
    if x.is_nan() {
        return x + x;
    }
    // 10^x > 2^1022: subtracting 1 cannot move 10^x across a rounding boundary, its
    // hard cases being 2^-114 (relative) away at the closest.
    crate::f_exp10(x)
}

/// Error bound of the path for |x| < 1/16 below, relative to |x|, in units of 2^-68: as
/// SMALL_ERR for expm1, with y = r*log(10) (|y| <= 2^-8.8, |y| <= 2.31|x|) for r, and
/// E < 1.16: f within 0.88|y|, times E: 1.02|y|; the roundings of w, of lo and of lo -+ e
/// (|w| < 1.5*2^-18.6|y|): 0.4|y|; the split of y (log(10) within 2^-106), the table
/// and the sums before w: 2^-102|V|. Without FMA the products in pp, u and w add 0.7|y|.
/// Total 2.12|y| < 4.9|x|, so 6*2^-68. For |x| < 2^-12, where f is the result, only the
/// error of f (0.88|y|, and 0.4|y| more without FMA), the split of y and the rounding of
/// fl -+ e remain: 3.0|x|.
const SMALL10_ERR: f64 = f64::from_bits(0x3bd8000000000000);

/// Absolute error bound of the path for |x| >= 1/16 below, in units of 2^-68: as
/// EXP10_ERR, without z.lo*q, which is included, plus the roundings of lo and zl as for
/// expm1 (FAR_ERR): 1.23 + 1.0 + 1.15 + 1.41 + 2.0 = 6.79, so 7*2^-68, plus
/// 2^-105|s.hi|.
const FAR10_ERR: f64 = f64::from_bits(0x3bdc000000000000);

#[inline(always)]
fn exp10m1_gen<B: ExpfBackend>(x: f64, bk: B) -> f64 {
    let ix = x.to_bits();
    if ix >= 0xc03041704c068ef0 {
        // x <= -54*log10(2) (below the double nearest to it), -infinity or a negative NaN
        crate::common::cold_path();
        if ix > 0xfff0000000000000 {
            return x + x;
        }
        // 10^x < 2^-54: 10^x - 1 rounds to -1
        return -1.0 + f64::from_bits(0x3c90000000000000);
    }
    let aix = ix & 0x7fff_ffff_ffff_ffff;
    if aix < 0x3fb0000000000000 {
        // |x| < 1/16
        if aix < 0x3f30000000000000 {
            // |x| < 2^-12: j = 0 below, so 10^x - 1 = f = expm1(y), without the table,
            // with y = x*log(10) = y.hi + y.lo directly (within 2^-105|y|).
            if aix <= 0x3c90000000000000 {
                // |x| <= 2^-54
                return exp10m1_tiny(x);
            }
            unlikely();
            let y = bk.exact_mult(x, LN10H);
            let yl = bk.fma(x, LN10L, y.lo);
            let (f, fl) = expm1_small_f::<B, true>(y.hi, yl, &bk);
            // See SMALL10_ERR; the sign of e does not matter.
            let e = x * SMALL10_ERR;
            let ub = f.hi + (fl + e);
            let lb = f.hi + (fl - e);
            if ub != lb {
                return exp10m1_accurate(x);
            }
            return lb;
        }
        // x = j/512 + r with j = round(512x) and |r| <= 2^-10, both exact. Then
        // 10^x - 1 = T + E*f with E = 10^(j/512) from the table, T = E - 1 and
        // f = 10^r - 1 = expm1(y), y = r*log(10). As for expm1, every term above
        // 2^-15|x| is kept exact: y = y.hi + y.lo, f = f.hi + fl with
        // f.hi + f.lo = y.hi + y.hi^2/2 exactly, E.hi - 1 is exact (Sterbenz), and
        // E.hi*f.hi is an exact product; y = y.hi + y.lo comes from small_reduce.
        let (yh, yl, j) = small_reduce::<B, 512>(x, LN10H, LN10L, &bk);
        let ee = DoubleDouble::from_bit_pair(EXP10M1_E512.0[(j + 32) as usize]);
        let th = ee.hi - 1.0;
        let (f, fl) = expm1_small_f::<B, true>(yh, yl, &bk);
        // For j != 0, |E.hi - 1| >= 2^-7.8 > |E.hi*f.hi|; for j = 0, E = 1.
        let m = bk.exact_mult(ee.hi, f.hi);
        let v = DoubleDouble::from_exact_add(th, m.hi);
        let w = bk.fma(ee.hi, fl, bk.fma(ee.lo, f.hi, ee.lo));
        let lo = (m.lo + v.lo) + w;
        // See SMALL10_ERR; the sign of e does not matter.
        let e = x * SMALL10_ERR;
        let ub = v.hi + (lo + e);
        let lb = v.hi + (lo - e);
        if ub != lb {
            return exp10m1_accurate(x);
        }
        return lb;
    }
    if (ix as i64) > 0x40733a7146f72a41 {
        // x > 307.65, +infinity or a positive NaN
        return exp10m1_special(x);
    }
    // 10^x = 2^ie * z * 10^dx (see exp10_reduce), so 10^x - 1 = 2^ie * V with
    // V = z*10^dx - c, c = 2^-ie. Here |V| >= 0.15 and -54 <= ie <= 1022.
    // With s = z.hi - c exactly, V = s.hi + (z.hi*q + (z.lo*(1 + q) + s.lo)).
    let (z, q, ie) = exp10_reduce(x, &bk);
    let c = f64::from_bits(((1023 - ie) as u64) << 52);
    let scale = f64::from_bits(((1023 + ie) as u64) << 52);
    let s = DoubleDouble::from_full_exact_add(z.hi, -c);
    let zl = bk.fma(z.lo, q, z.lo) + s.lo;
    let e = bk.fma(s.hi.abs(), f64::from_bits(0x3960000000000000), FAR10_ERR);
    let ub = s.hi + bk.fma(z.hi, q, zl + e);
    let lb = s.hi + bk.fma(z.hi, q, zl - e);
    if ub != lb {
        return exp10m1_accurate(x);
    }
    lb * scale
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn exp10m1_fma_impl(x: f64) -> f64 {
    use crate::exponents::expf::FmaBackend;
    exp10m1_gen(x, FmaBackend {})
}

/// Computes 10^x - 1
///
/// Correctly rounded (to nearest).
pub fn f_exp10m1(d: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        exp10m1_gen(d, GenericExpfBackend {})
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                exp10m1_fma_impl
            } else {
                fn def_exp10m1(x: f64) -> f64 {
                    exp10m1_gen(x, GenericExpfBackend {})
                }
                def_exp10m1
            }
        });
        unsafe { q(d) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exp10m1() {
        // hard cases from the CORE-MATH worst-case list (checked against MPFR)
        for (x, expected) in [
            (0xbc5685c1eb39c333, 0xbc69ee12d961d365),
            (0xbbbe9d5413b9429c, 0xbbd19f87660814a5),
            (0xbae82ffc34ee47de, 0xbafbd8c950c70705),
        ] {
            assert_eq!(
                f_exp10m1(f64::from_bits(x)).to_bits(),
                expected,
                "x = {x:#x}"
            );
        }
        assert_eq!(f_exp10m1(0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000002364140972981833),
                   0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000005443635762124408);
        assert_eq!(99., f_exp10m1(2.0));
        assert_eq!(315.22776601683796, f_exp10m1(2.5));
        assert_eq!(-0.7056827241416722, f_exp10m1(-0.5311842449009418));
        // hard cases with 0.0625 < |x| <= 0.125
        for (x, expected) in [
            (0xbfbfd5e8f253dae0u64, 0xbfcfdf19f01dac8cu64),
            (0x3fbff23900f7487e, 0x3fd54dd77b0bb0cd),
            (0xbfbf5b5aa4642ef7, 0xbfcf74e86ed45d46),
            (0xbfbe1db797bfb5a2, 0xbfce5f8a839b6159),
            (0xbfbc634be69a59cd, 0xbfccd80403aefcd6),
            (0xbfbf13f2b6cd816e, 0xbfcf36d303343e7f),
        ] {
            assert_eq!(f_exp10m1(f64::from_bits(x)).to_bits(), expected);
            assert_eq!(
                exp10m1_gen(f64::from_bits(x), GenericExpfBackend {}).to_bits(),
                expected
            );
        }
        // 10^x - 1 for integers: 10^16 - 1 is a midpoint rounding to even
        let p10 = [1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22];
        for (i, p) in p10.iter().enumerate() {
            assert_eq!(f_exp10m1(16.0 + i as f64), p - 1.0);
        }
        assert_eq!(f_exp10m1(16.0), 1e16);
        assert_eq!(f_exp10m1(15.0), 999999999999999.0);
    }

    #[test]
    fn test_exp10m1_paths() {
        // (x, exp10m1(x)) from MPFR, through every path
        for (x, expected) in [
            (0x3ddb7cdfd9d7bdbbu64, 0x3defa580460a872du64), // 1e-10
            (0xbe22e5d9e5c45270, 0xbe35c1c82f2fcc0a),       // -2.2e-9
            (0x3fa999999999999a, 0x3fbf3c99f6bc4367),       // 0.05
            (0xbfa999999999999a, 0xbfbbd6fa802fadab),       // -0.05
            (0x3fe6666666666666, 0x40100c28430012e6),       // 0.7
            (0xc00a666666666666, 0xbfeffbe4ef271de3),       // -3.3
            (0x402f000000000000, 0x43267826493b2175),       // 15.5
            (0x4072c1999999999a, 0x7e3e13e2af95fa83),       // 300.1
            (0x4073440000000000, 0x7fefa788589d81d3),       // 308.25
            (0x40734413509f79fe, 0x7feffffffffffba1),       // largest finite
        ] {
            let x = f64::from_bits(x);
            assert_eq!(f_exp10m1(x).to_bits(), expected, "x = {x}");
            assert_eq!(exp10m1_gen(x, GenericExpfBackend {}).to_bits(), expected);
            assert_eq!(exp10m1_accurate(x).to_bits(), expected);
        }
        assert_eq!(f_exp10m1(f64::from_bits(0x40734413509f79ff)), f64::INFINITY);
    }
}
