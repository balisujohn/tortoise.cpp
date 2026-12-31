/*
 * // Copyright (c) Radzivon Bartoshyk 8/2025. All rights reserved.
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
use crate::bits::{EXP_MASK, get_exponent_f64};
use crate::common::f_fmla;
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::exponents::dyadic_div_small;
use crate::logs::log1p::log1p_dyadic;
use crate::logs::log1p::{LOG_R1_DD, R1};
use crate::logs::log1p_dd;
use crate::polyeval::{f_estrin_polyeval8, f_polyeval4, f_polyeval5};

fn log1pmx_big(x: f64) -> f64 {
    let mut x_u = x.to_bits();

    let mut x_dd = DoubleDouble::default();

    let x_exp: u16 = ((x_u >> 52) & 0x7ff) as u16;

    const EXP_BIAS: u16 = (1u16 << (11 - 1u16)) - 1u16;

    if x_exp >= EXP_BIAS {
        // |x| >= 1
        if x_u >= 0x4650_0000_0000_0000u64 {
            x_dd.hi = x;
        } else {
            x_dd = DoubleDouble::from_exact_add(x, 1.0);
        }
    } else {
        // |x| < 1
        x_dd = DoubleDouble::from_exact_add(1.0, x);
    }

    // At this point, x_dd is the exact sum of 1 + x:
    //   x_dd.hi + x_dd.lo = x + 1.0 exactly.
    //   |x_dd.hi| >= 2^-54
    //   |x_dd.lo| < ulp(x_dd.hi)

    let xhi_bits = x_dd.hi.to_bits();
    let xhi_frac = xhi_bits & ((1u64 << 52) - 1);
    x_u = xhi_bits;
    // Range reduction:
    // Find k such that |x_hi - k * 2^-7| <= 2^-8.
    let idx: i32 = ((xhi_frac.wrapping_add(1u64 << (52 - 8))) >> (52 - 7)) as i32;
    let x_e = (get_exponent_f64(f64::from_bits(xhi_bits)) as i32).wrapping_add(idx >> 7);
    let e_x = x_e as f64;

    // hi is exact
    // ulp(hi) = ulp(LOG_2_HI) = ulp(LOG_R1_DD[idx].hi) = 2^-43

    let r_dd = LOG_R1_DD.0[idx as usize];
    static OPQ_K: crate::common::Opq<[f64; 7]> = crate::common::Opq([
        f64::from_bits(0x3fe62e42fefa3800),
        f64::from_bits(0x3d2ef35793c76730),
        f64::from_bits(0x3fd5555555555166),
        f64::from_bits(0x3fc99999a8718a60),
        f64::from_bits(0xbfcfffffffdb7746),
        f64::from_bits(0x3fc24335555ddbe5),
        f64::from_bits(0xbfc555874ce8ce22),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    let hi = f_fmla(e_x, opq_k[0], f64::from_bits(r_dd.1));
    // lo errors < |e_x| * ulp(LOG_2_LO) + ulp(LOG_R1[idx].lo)
    //           <= 2^11 * 2^(-43-53) = 2^-85
    let lo = f_fmla(e_x, opq_k[1], f64::from_bits(r_dd.0));

    // Scale x_dd by 2^(-xh_bits.get_exponent()).
    let s_u: i64 = (x_u & EXP_MASK) as i64 - (EXP_BIAS as i64).wrapping_shl(52);
    // Normalize arguments:
    //   1 <= m_dd.hi < 2
    //   |m_dd.lo| < 2^-52.
    // This is exact.
    let m_hi = 1f64.to_bits() | xhi_frac;

    let m_lo = if x_dd.lo.abs() > x_dd.hi * f64::from_bits(0x3800000000000000) {
        (x_dd.lo.to_bits() as i64).wrapping_sub(s_u)
    } else {
        0
    };

    let m_dd = DoubleDouble::new(f64::from_bits(m_lo as u64), f64::from_bits(m_hi));

    // Perform range reduction:
    //   r * m - 1 = r * (m_dd.hi + m_dd.lo) - 1
    //             = (r * m_dd.hi - 1) + r * m_dd.lo
    //             = v_hi + (v_lo.hi + v_lo.lo)
    // where:
    //   v_hi = r * m_dd.hi - 1          (exact)
    //   v_lo.hi + v_lo.lo = r * m_dd.lo (exact)
    // Bounds on the values:
    //   -0x1.69000000000edp-8 < r * m - 1 < 0x1.7f00000000081p-8
    //   |v_lo.hi| <= |r| * |m_dd.lo| < 2^-52
    //   |v_lo.lo| < ulp(v_lo.hi) <= 2^(-52 - 53) = 2^(-105)
    let r = R1[idx as usize];
    let v_hi;
    let v_lo = DoubleDouble::from_exact_mult(m_dd.lo, f64::from_bits(r));

    #[cfg(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "fma"
        ),
        target_arch = "aarch64"
    ))]
    {
        v_hi = f_fmla(f64::from_bits(r), m_dd.hi, -1.0); // Exact.
    }

    #[cfg(not(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "fma"
        ),
        target_arch = "aarch64"
    )))]
    {
        use crate::logs::log1p::RCM1;
        let c = f64::from_bits(
            (idx as u64)
                .wrapping_shl(52 - 7)
                .wrapping_add(0x3FF0_0000_0000_0000u64),
        );
        v_hi = f_fmla(
            f64::from_bits(r),
            m_dd.hi - c,
            f64::from_bits(RCM1[idx as usize]),
        ); // Exact
    }

    // Range reduction output:
    //   -0x1.69000000000edp-8 < v_hi + v_lo < 0x1.7f00000000081p-8
    //   |v_dd.lo| < ulp(v_dd.hi) <= 2^(-7 - 53) = 2^-60
    let mut v_dd = DoubleDouble::from_exact_add(v_hi, v_lo.hi);
    v_dd.lo += v_lo.lo;

    // Exact sum:
    //   r1.hi + r1.lo = e_x * log(2)_hi - log(r)_hi + u
    let mut r1 = DoubleDouble::from_exact_add(hi, v_dd.hi);

    // Degree-7 minimax polynomial log(1 + v) ~ v - v^2 / 2 + ...
    // generated by Sollya with:
    // > P = fpminimax(log(1 + x)/x, 6, [|1, 1, D...|],
    //                 [-0x1.69000000000edp-8, 0x1.7f00000000081p-8]);

    //   C * ulp(v_sq) + err_hi
    let v_sq = v_dd.hi * v_dd.hi;
    let p0 = f_fmla(v_dd.hi, opq_k[2], -0.5);
    let p1 = f_fmla(v_dd.hi, opq_k[3], opq_k[4]);
    let p2 = f_fmla(v_dd.hi, opq_k[5], opq_k[6]);
    let p = f_polyeval4(v_sq, (v_dd.lo + r1.lo) + lo, p0, p1, p2);

    const ERR_HI: [f64; 2] = [f64::from_bits(0x3aa0000000000000), 0.0];
    let err_hi = ERR_HI[if hi == 0.0 { 1 } else { 0 }];

    let err = f_fmla(v_sq, f64::from_bits(0x3ce0000000000000), err_hi);

    r1.lo = p;
    r1 = DoubleDouble::from_exact_add(r1.hi, r1.lo);
    r1 = DoubleDouble::full_add_f64(r1, -x);

    let left = r1.hi + (r1.lo - err);
    let right = r1.hi + (r1.lo + err);
    // Ziv's test to see if fast pass is accurate enough.
    if left == right {
        return left;
    }
    log1pmx_mid(x)
}

/// Second stage for |x| > 2^-6: log1p in double-double minus x. Its relative error,
/// measured against MPFR, is below 2^-91.8 (at |x| near 2^-6, where log1p(x) - x
/// cancels most), 2^-95.5 above 2^-4 and 2^-101 above 1/2; 2^-86 leaves a factor 50.
#[cold]
#[inline(never)]
fn log1pmx_mid(x: f64) -> f64 {
    let r = DoubleDouble::full_add_f64(log1p_dd(x), -x);
    let err = r.hi * f64::from_bits(0x3a90000000000000); // 2^-86
    let ub = r.hi + (r.lo + err);
    let lb = r.hi + (r.lo - err);
    if ub == lb {
        return lb;
    }
    log1pmx_hard(x)
}

/// log1p(x) - x for finite x > -1, 2^-107 <= |x|, in 128-bit dyadic arithmetic,
/// rounded to nearest once.
///
/// - |x| < 1/8: the series -x^2*(1/2 - x/3 + x^2/4 - ...), truncated below 2^-130
///   relative.
/// - -1/2 <= x <= 1: log1p(x) = 2*atanh(z), z = x/(2 + x), |z| <= 1/3, so that
///   log1p(x) - x = z*(2*S - x) with S = sum_{k>=1} z^2k/(2k+1), and no cancellation
///   (|2S| < x^2/4 is small against |x|); 1/(2 + x) by two Newton steps on the exact
///   2 + x.
/// - otherwise `log1p_dyadic` minus x, where log1p(x) is at most 3.6 times
///   |log1p(x) - x| (at x = -1/2; 2.3 at x = 1, less beyond).
///
/// Measured against MPFR, the relative error is below 2^-123 in every band (2^-123.2
/// for -1 < x < -1/2, 2^-123.9 for 1 <= x < 2^10, 2^-124.7 or less elsewhere). No
/// worst-case list exists for log1p(x) - x, so the final rounding is not proven: it can
/// be wrong only for a result within about 2^-69 ulp of a rounding boundary.
#[cold]
#[inline(never)]
fn log1pmx_hard(x: f64) -> f64 {
    log1pmx_hard_dy(x).fast_as_f64()
}

fn log1pmx_hard_dy(x: f64) -> DyadicFloat128 {
    const ONE: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0x8000_0000_0000_0000_0000_0000_0000_0000_u128,
    };
    let ax = x.abs();
    if ax < 0.125 {
        // |x| < 2^-k with k = -exponent(x) >= 3: N - 2 >= 130/k terms after x^2
        let k = 1023 - ((ax.to_bits() >> 52) as i32) - 1;
        let n = 2 + (130 + k - 1) / k + 1;
        let dx = DyadicFloat128::new_from_f64(x);
        let mut p = dyadic_div_small(ONE, n as u64);
        for j in (2..n as u64).rev() {
            p = dyadic_div_small(ONE, j) - dx * p;
        }
        let mut r = dx * dx * p;
        r.sign = r.sign.negate();
        return r;
    }
    if (-0.5..=1.0).contains(&x) {
        const TWO: DyadicFloat128 = DyadicFloat128 {
            sign: DyadicSign::Pos,
            exponent: -126,
            mantissa: 0x8000_0000_0000_0000_0000_0000_0000_0000_u128,
        };
        let dx = DyadicFloat128::new_from_f64(x);
        // exact: x is a multiple of 2^-56 and 2 + x < 4
        let den = TWO + dx;
        let mut rc = DyadicFloat128::accurate_reciprocal(2.0 + x);
        for _ in 0..2 {
            let mut q = den * rc;
            q.sign = q.sign.negate();
            rc = rc + rc * (ONE + q);
        }
        let z = dx * rc;
        let w = z * z;
        // w < 2^-kw: the remainder after N terms is below 16 w^N relative
        let zf = x / (2.0 + x);
        let kw = 1022 - (((zf * zf).to_bits() >> 52) as i32);
        let n = (132 + kw - 1) / kw + 1;
        let mut p = dyadic_div_small(ONE, (2 * n + 1) as u64);
        for k in (1..n as u64).rev() {
            p = dyadic_div_small(ONE, 2 * k + 1) + w * p;
        }
        let mut s2 = w * p;
        s2.exponent += 1;
        return z * (s2 - dx);
    }
    log1p_dyadic(x) - DyadicFloat128::new_from_f64(x)
}

/// log1p(x) - x = RN(-x^2/2 + x^3/3 - ...) for 0 < |x| < 2^-107, exactly.
///
/// x = m*2^e and x^2/2 = m^2*2^(2e-1), m^2 an integer of at most 106 bits. The other
/// terms are below 2^(2e-1)/3 (|x|^3/3 < m^2 |x| 2^(2e-1)/3 < 2^(2e-1)/6), less than one
/// unit of m^2, so they only decide exact ties of m^2*2^(2e-1), toward zero for x > 0
/// (where x^3/3 > 0) and away from zero for x < 0. This includes subnormal results
/// and the underflow to -0.
#[cold]
#[inline(never)]
fn log1pmx_tiny(x: f64) -> f64 {
    let b = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    let be = (b >> 52) as i32;
    let (m, e) = if be == 0 {
        (b, -1074)
    } else {
        ((b & 0x000f_ffff_ffff_ffff) | (1u64 << 52), be - 1075)
    };
    let n = (m as u128) * (m as u128);
    let ex = 2 * e - 1;
    let top = 127 - n.leading_zeros() as i32 + ex; // floor(log2(x^2/2))
    let lsb = (top - 52).max(-1074);
    let shift = lsb - ex; // >= 1 since |x^2/2| needs more than 53 bits or is subnormal
    if shift >= 128 {
        return -0.0;
    }
    let q = n >> shift;
    let rem = n & ((1u128 << shift) - 1);
    let half = 1u128 << (shift - 1);
    let q = if rem > half || (rem == half && x < 0.) {
        q + 1
    } else {
        q
    };
    // q <= 2^53 and -1074 <= lsb < -160: q*2^(lsb+1074) and its product with 2^-1074
    // are exact
    let scale = f64::from_bits(((lsb + 1074 + 1023) as u64) << 52);
    -((q as f64) * scale * f64::from_bits(1))
}

/// Computes log(1+x) - x
///
/// Correctly rounded (to nearest) in every test, including exact ties of x^2/2 and
/// subnormal results; with no worst-case list for this function, the last stage is not
/// proven correct for results within about 2^-69 ulp of a rounding boundary.
pub fn f_log1pmx(x: f64) -> f64 {
    let ax = x.to_bits() & 0x7fff_ffff_ffff_ffffu64;

    let x_e = (x.to_bits() >> 52) & 0x7ff;

    if !x.is_normal() {
        if x.is_nan() {
            return x + x;
        }
        if x.is_infinite() {
            // log1p(x) - x tends to -inf at +inf; -inf is below -1
            return if x > 0. { f64::NEG_INFINITY } else { f64::NAN };
        }
        if x == 0. {
            return x;
        }
    }

    if ax > 0x3f90000000000000u64 {
        // |x| > 2^-6
        if x <= -1. {
            if x == -1. {
                return f64::NEG_INFINITY;
            }
            return f64::NAN;
        }
        return log1pmx_big(x);
    }

    const E_BIAS: u64 = (1u64 << (11 - 1u64)) - 1u64;
    static OPQ_K: crate::common::Opq<[f64; 12]> = crate::common::Opq([
        f64::from_bits(0x3fc999999999999a),
        f64::from_bits(0xbfc55555555546ef),
        f64::from_bits(0x3fc24924923d3abf),
        f64::from_bits(0xbfc000018af7f637),
        f64::from_bits(0x3fbc72984db24b6a),
        f64::from_bits(0x3fc9999999999997),
        f64::from_bits(0xbfc5555555555552),
        f64::from_bits(0x3fc249249249fb64),
        f64::from_bits(0x3fbc71c6e2591149),
        f64::from_bits(0xbfb999995cf14d86),
        f64::from_bits(0x3fb7494eb6c2c544),
        f64::from_bits(0xbfb558bf05690e85),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    // log(1+x) is expected to be used near zero

    if x_e < E_BIAS - 10 {
        if x_e < E_BIAS - 107 {
            // |x| < 2^-107
            return log1pmx_tiny(x);
        }

        // Polynomial generated by Sollya in form log(1+x) - x = x^2 * R(x):
        // d = [-2^-10; 2^-10];
        // f_log1pf = (log(1+x) - x)/x^2;
        // Q = fpminimax(f_log1pf, 7, [|0, 107, 107, D...|], d);
        // See ./notes/log1pmx_at_zero.sollya

        let p = f_polyeval5(x, opq_k[0], opq_k[1], opq_k[2], opq_k[3], opq_k[4]);

        let x2 = DoubleDouble::from_exact_mult(x, x);

        let mut r = DoubleDouble::f64_mul_f64_add(
            x,
            p,
            DoubleDouble::from_bit_pair((0xbbd3330899095800, 0xbfd0000000000000)),
        );
        r = DoubleDouble::mul_f64_add(
            r,
            x,
            DoubleDouble::from_bit_pair((0x3c75555538509407, 0x3fd5555555555555)),
        );
        r = DoubleDouble::mul_f64_add_f64(r, x, f64::from_bits(0xbfe0000000000000));
        r = DoubleDouble::quick_mult(r, x2);
        // |r - (log1p(x) - x)| is below 2^-85.9 x^2 for 2^-107 <= |x| < 2^-10 (measured
        // against MPFR; the polynomial itself is within 2^-89.7 x^2); 2^-82 x^2 bounds it
        let err = x2.hi * f64::from_bits(0x3ad0000000000000);
        let ub = r.hi + (r.lo + err);
        let lb = r.hi + (r.lo - err);
        if lb == ub {
            return lb;
        }
        return log1pmx_hard(x);
    }

    // Polynomial generated by Sollya in form log(1+x) - x = x^2 * R(x):
    // d = [-2^-6; 2^-6];
    // f_log1pf = (log(1+x) - x)/x^2;
    // Q = fpminimax(f_log1pf, 10, [|0, 107, 107, D...|], d);
    // See ./notes/log1pmx.sollya

    let p = f_estrin_polyeval8(
        x,
        opq_k[5],
        opq_k[6],
        opq_k[7],
        f64::from_bits(0xbfc000000000f450),
        opq_k[8],
        opq_k[9],
        opq_k[10],
        opq_k[11],
    );

    let x2 = DoubleDouble::from_exact_mult(x, x);

    let mut r = DoubleDouble::f64_mul_f64_add(
        x,
        p,
        DoubleDouble::from_bit_pair((0xbb9d89dc15a38000, 0xbfd0000000000000)),
    );
    r = DoubleDouble::mul_f64_add(
        r,
        x,
        DoubleDouble::from_bit_pair((0x3c7555a15a94e505, 0x3fd5555555555555)),
    );
    r = DoubleDouble::mul_f64_add_f64(r, x, f64::from_bits(0xbfe0000000000000));
    r = DoubleDouble::quick_mult(r, x2);
    // |r - (log1p(x) - x)| for 2^-10 <= |x| <= 2^-6, measured against MPFR: below
    // 2^-54.4 |x|^5 for |x| >= 2^-7 (the rounding of the double tail p, scaled by
    // |x|^3) and 2^-78 x^2 for |x| < 2^-8 (the polynomial is within 2^-79.1 x^2).
    // x^2*(2^-52 |x|^3 + 2^-76) bounds both by a factor of 4 or more, and is below
    // 2^-69 x^2 for |x| <= 2^-6.
    let err = x2.hi * f64::from_bits(0x3ba0000000000000);
    let ub = r.hi + (r.lo + err);
    let lb = r.hi + (r.lo - err);
    if lb == ub {
        return lb;
    }
    log1pmx_hard(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log1pmx() {
        assert_eq!(
            f_log1pmx(0.00000000000000005076835735015165),
            -0.0000000000000000000000000000000012887130540163486
        );
        assert_eq!(f_log1pmx(5.), -3.208240530771945);
        assert_eq!(f_log1pmx(-0.99), -3.6151701859880907);
        assert_eq!(f_log1pmx(-1.), f64::NEG_INFINITY);
        assert_eq!(
            f_log1pmx(1.0000000000008708e-13),
            -0.0000000000000000000000000050000000000083744
        );
        assert_eq!(
            f_log1pmx(1.0000000000008708e-26),
            -0.00000000000000000000000000000000000000000000000000005000000000008707
        );
        assert_eq!(f_log1pmx(0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000012890176556069385),
                   -0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000830783258233204);
    }

    /// Correctly rounded results from MPFR: CORE-MATH worst cases, subnormal and
    /// path-boundary inputs.
    #[test]
    fn f_log1pmx_correctly_rounded() {
        const CASES: [(u64, u64); 6] = [
            (0x1fb38237bb55480c, 0x800002f92d04ea1b),
            (0x9f2f6d8aa1ccdeb3, 0x8000000001eddb39),
            (0x9e60000000000000, 0x8000000000000001),
            (0x7ff0000000000000, 0xfff0000000000000),
            (0x3f90000000000000, 0xbf1faba781fe0e18),
            (0xbfb4a9b7a3a4b8c1, 0xbf6c36b606f4a136),
        ];
        for (x, r) in CASES {
            let v = f_log1pmx(f64::from_bits(x));
            assert_eq!(v.to_bits(), r, "x = {x:#018x}: got {v:e}");
        }
    }
}
