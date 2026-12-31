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
use crate::common::*;
use crate::compound::bigint::{Offset, dyadic_to_f32};
use crate::compound::compound_core::{f32_round_ulps, f32_round_ulps_normal};
use crate::compound::compound_m1f::compoundf_expf_poly;
use crate::compound::compoundf::{
    COMPOUNDF_EXP2_T, COMPOUNDF_EXP2_U, LOG2P1_COMPOUNDF_INV, LOG2P1_COMPOUNDF_LOG2_INV,
    log2p1_reduce,
};
use crate::compound::powm1::{expm1_dyadic, pow_exact_dyadic};
use crate::dyadic_float::DyadicFloat128;
use crate::logs::log_dyadic;
use crate::pow_exec::exp_dyadic;
use crate::rounding::CpuRoundTiesEven;

#[inline]
fn powm1f_log2_fast(x: f64) -> f64 {
    /* for x > 0, 1+x is exact when 2^-29 <=  x < 2^53
    for x < 0, 1+x is exact when -1 < x <= 2^-30 */

    //  double u = (x >= 0x1p53) ? x : 1.0 + x;
    /* For x < 0x1p53, x + 1 is exact thus u = x+1.
    For x >= 2^53, we estimate log2(x) instead of log2(1+x),
    since log2(1+x) = log2(x) + log2(1+1/x),
    log2(x) >= 53 and |log2(1+1/x)| < 2^-52.471, the additional relative
    error is bounded by 2^-52.471/53 < 2^-58.198 */

    let mut v = x.to_bits();
    let m: u64 = v & 0xfffffffffffffu64;
    let e: i64 = (v >> 52) as i64 - 0x3ff + (m >= 0x6a09e667f3bcdu64) as i64;
    // 2^e/sqrt(2) < u < 2^e*sqrt(2), with -29 <= e <= 128
    v = v.wrapping_sub((e << 52) as u64);
    let t = f64::from_bits(v);
    // u = 2^e*t with 1/sqrt(2) < t < sqrt(2)
    // thus log2(u) = e + log2(t)
    v = (f64::from_bits(v) + 2.0).to_bits(); // add 2 so that v.f is always in the binade [2, 4)
    let i = (v >> 45) as i32 - 0x2002d; // 0 <= i <= 45
    let r = f64::from_bits(LOG2P1_COMPOUNDF_INV[i as usize]);
    let z = log2p1_reduce(r, t); // exact, -1/64 <= z <= 1/64
    // we approximates log2(t) by -log2(r) + log2(r*t)
    let p = crate::compound::compoundf::log2p1_polyeval_1(z);
    // p approximates log2(r*t) with rel. error < 2^-49.642, and |p| < 2^-5.459
    e as f64 + (f64::from_bits(LOG2P1_COMPOUNDF_LOG2_INV[i as usize].1) + p)
}

/// The fast path has relative error below 1.5 * 2^-41 (see
/// notes/compound_bounds.py), that is below 6144 units of the binade of the
/// result, and the rounding test allows for 6400.
pub(crate) const POWM1F_ULPS: u64 = 6400;

/// Computes x^y - 1
///
/// Correctly rounded. Special cases follow [crate::f_powm1].
pub fn f_powm1f(x: f32, y: f32) -> f32 {
    let ax: u32 = x.to_bits().wrapping_shl(1);
    let ay: u32 = y.to_bits().wrapping_shl(1);

    // x or y is zero, infinite or NaN.
    if (ax.wrapping_sub(1) >= (0xffu32 << 24) - 1) | (ay.wrapping_sub(1) >= (0xffu32 << 24) - 1) {
        return powm1f_special(x, y);
    }

    // x^y = -|x|^y for negative x and odd integer y.
    let mut negate = false;
    if x < 0.0 {
        if !is_integerf(y) {
            return f32::NAN;
        }
        negate = is_odd_integerf(y);
    }

    let xd = x.abs() as f64;
    let yd = y as f64;
    // l approximates log2(|x|) with relative error < 2^-47.997 (l = 0 for
    // |x| = 1), and t approximates y log2(|x|) with relative error
    // < 2^-47.909, without underflow.
    let l = powm1f_log2_fast(xd);
    let t = l * yd;

    // One branch for 2^-100 <= |t| < 128: |x^y - 1| > 2^-101, far from the
    // binary32 subnormal range.
    const T_MIN: u64 = 0x39b0_0000_0000_0000; // 2^-100
    const T_MAX: u64 = 0x4060_0000_0000_0000; // 128
    if (t.to_bits() << 1).wrapping_sub(T_MIN << 1) >= (T_MAX << 1) - (T_MIN << 1) {
        return powm1f_edge(xd, yd, t, negate);
    }

    let v = powm1_exp2m1_fast(t);
    let w = if negate { -v - 2.0 } else { v };
    if let Some(r) = f32_round_ulps_normal::<POWM1F_ULPS>(w) {
        return r;
    }
    powm1f_slow(xd, yd, negate)
}

/// f_powm1f for |t| < 2^-100 or |t| >= 128.
#[cold]
#[inline(never)]
fn powm1f_edge(x: f64, y: f64, t: f64, negate: bool) -> f32 {
    if t.abs() >= 128.0 {
        if t > 0.0 {
            // |x|^y >= 2^128 (1 - 2^-40) overflows.
            return if negate {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
        }
        // |x|^y < 2^-127.9: x^y - 1 rounds to -1.
        return -1.0;
    }
    if t == 0.0 {
        // |x| = 1
        return if negate { -2.0 } else { 0.0 };
    }
    let v = powm1_exp2m1_fast(t);
    let w = if negate { -v - 2.0 } else { v };
    if let Some(r) = f32_round_ulps::<POWM1F_ULPS>(w) {
        return r;
    }
    powm1f_slow(x, y, negate)
}

#[cold]
#[inline(never)]
fn powm1f_special(x: f32, y: f32) -> f32 {
    crate::f_powm1(x as f64, y as f64) as f32
}

#[cold]
#[inline(never)]
fn powm1f_slow(x: f64, y: f64, negate: bool) -> f32 {
    let offset = if negate {
        Offset::NegPlusOne
    } else {
        Offset::MinusOne
    };
    if let Some(d) = pow_exact_dyadic(x, y, offset) {
        return dyadic_to_f32(d);
    }
    // |y log(x)| < 128 log(2).
    let l = log_dyadic(x) * DyadicFloat128::new_from_f64(y);
    let d = if negate {
        (exp_dyadic(l) + DyadicFloat128::new_from_f64(1.0)).negated()
    } else {
        expm1_dyadic(l)
    };
    dyadic_to_f32(d)
}

#[inline]
pub(crate) fn powm1_exp2m1_fast(t: f64) -> f64 {
    let k = t.cpu_round_ties_even(); // 0 <= |k| <= 150
    let mut r = t - k; // |r| <= 1/2, exact
    let v: f64 = 3.015625 + r; // 2.5 <= v <= 3.5015625
    // we add 2^-6 so that i is rounded to nearest
    let i: i32 = (v.to_bits() >> 46) as i32 - 0x10010; // 0 <= i <= 32
    r -= f64::from_bits(COMPOUNDF_EXP2_T[i as usize]); // exact
    // now |r| <= 2^-6
    // 2^t = 2^k * exp2_U[i][0] * 2^r
    let mut s = f64::from_bits(COMPOUNDF_EXP2_U[i as usize].1);
    let su = (k as i64).wrapping_shl(52);
    s = f64::from_bits(s.to_bits().wrapping_add(su as u64));
    let q_poly = compoundf_expf_poly(r);
    // Without FMA, the rounding of q s adds below 2^-53 |q s|, with
    // |q| < 0.011, to the error (see notes/compound_bounds.py).
    f_fmla(q_poly, s, s - 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_powm1f() {
        assert_eq!(f_powm1f(1.83329e-40, 2.4645883e-32), -2.2550315e-30);
        assert_eq!(f_powm1f(f32::INFINITY, f32::INFINITY), f32::INFINITY);
        assert_eq!(f_powm1f(-3.375, -9671689000000000000000000.), -1.);
        assert_eq!(f_powm1f(3., 2.), 8.);
        assert_eq!(f_powm1f(3., 3.), 26.);
        assert_eq!(f_powm1f(5., 2.), 24.);
        assert_eq!(f_powm1f(5., -2.), 1. / 25. - 1.);
        assert_eq!(f_powm1f(-5., 2.), 24.);
        assert_eq!(f_powm1f(-5., 3.), -126.);
        assert_eq!(
            f_powm1f(196560., 0.000000000000000000000000000000000000001193773),
            1.455057e-38
        );
        assert!(f_powm1f(f32::NAN, f32::INFINITY).is_nan());
        assert!(f_powm1f(f32::INFINITY, f32::NAN).is_nan());
        assert_eq!(f_powm1f(1., 3.5), 0.);
        assert_eq!(f_powm1f(-1., 3.), -2.);
        assert_eq!(f_powm1f(-1., 4.), 0.);
        // y odd above 2^31
        assert_eq!(f_powm1f(-2.160937e27, 4.0188344e25), f32::INFINITY);
    }
}
