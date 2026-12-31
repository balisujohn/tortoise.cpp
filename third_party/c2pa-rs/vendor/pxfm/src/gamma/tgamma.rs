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
use crate::common::{dd_fmla, f_fmla};
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::gamma::lgamma::{lgamma_poly, lgamma_stirling_parts};
use crate::gamma::tgamma_tables::{
    TGAMMA_LN_SQRT_2PI, TGAMMA_POLY, TGAMMA_SINC, TGAMMA_SINC_TAYLOR, TGAMMA_STIRLING,
};
use crate::logs::log_dyadic;
use crate::pow_exec::{exp_dd_split, exp_dyadic};
use crate::rounding::CpuFloor;

/// Relative error bound of the table polynomial with double-double head.
///
/// Rounding of c3 (stored as double) dominates: 2^-53 * |c3 * t^3| / |c0|,
/// everything else is below 2^-70.
#[inline(always)]
fn tgamma_poly_err(t: f64, c: &[u64; 15]) -> f64 {
    let c3 = f64::from_bits(c[6] & 0x7fff_ffff_ffff_ffff);
    let t3 = (t * t) * f64::from_bits(t.to_bits() & 0x7fff_ffff_ffff_ffff);
    f_fmla(
        t3 * c3,
        f64::from_bits(0x3ce0000000000000) / f64::from_bits(c[0]), // 2^-49
        f64::from_bits(0x3bb0000000000000),                        // 2^-68
    )
}

/// a / b where b is double-double
#[inline(always)]
fn dd_div(a: DoubleDouble, b: DoubleDouble) -> DoubleDouble {
    let qh = a.hi / b.hi;
    let rem = dd_fmla(-qh, b.hi, a.hi);
    let ql = (f_fmla(-qh, b.lo, rem) + a.lo) / b.hi;
    DoubleDouble::new(ql, qh)
}

/// Fraction part folded to [0, 1/2]: sin(pi*a) = +-sin(pi*f)
#[inline(always)]
fn folded_fraction(a: f64, fl: f64) -> f64 {
    let f = a - fl;
    if f > 0.5 { (fl + 1.) - a } else { f }
}

/// sin(pi*f)/(pi*f) for f in [0, 1/2]
#[inline(always)]
fn sinc_poly(f: f64) -> (DoubleDouble, f64) {
    let j = (f * 32. + 0.5) as usize;
    let t = f - j as f64 * 0.03125;
    let c = &TGAMMA_SINC.0[j];
    (lgamma_poly(t, c), tgamma_poly_err(t, c))
}

/// Relative error of exp(e) where e comes from the Stirling series for 12 <= x < 172.
///
/// Truncation of the series (which is close to the first omitted term, so it is doubled),
/// 2^-76 * |e| for the logarithm (observed below 2^-78.5 * |e| on this range)
/// and 2^-70 for the exponent and the rest.
#[inline(always)]
fn stirling_err(e: DoubleDouble, trunc: f64) -> f64 {
    f_fmla(
        e.hi.abs(),
        f64::from_bits(0x3b30000000000000), // 2^-76
        f_fmla(trunc, 2., f64::from_bits(0x3b90000000000000)),
    )
}

/// Computes gamma(x) = (hi + lo) * 2^k with relative error bound.
///
/// x is not zero, not negative integer, 2^-112 <= |x|, x < overflow threshold, x > -170.5
#[inline(always)]
fn tgamma_fast(x: f64) -> (DoubleDouble, f64, i64) {
    let ax = f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff);
    if x > 0. {
        if x >= 12. {
            let (e, trunc) = lgamma_stirling_parts(x, -0.5);
            let (r, k) = exp_dd_split(e);
            return (r, stirling_err(e, trunc), k);
        }
        if x >= 1. {
            let i = (x * 16. - 15.5) as usize;
            let t = x - (1. + i as f64 * 0.0625);
            let c = &TGAMMA_POLY.0[i];
            return (lgamma_poly(t, c), tgamma_poly_err(t, c), 0);
        }
        // gamma(x) = gamma(1 + x) / x
        let i = (x * 16. + 0.5) as usize;
        let t = x - i as f64 * 0.0625;
        let c = &TGAMMA_POLY.0[i];
        let p = lgamma_poly(t, c);
        let qh = p.hi / x;
        let ql = (dd_fmla(-qh, x, p.hi) + p.lo) / x;
        return (
            DoubleDouble::new(ql, qh),
            tgamma_poly_err(t, c) + f64::from_bits(0x3b90000000000000),
            0,
        );
    }
    if ax < 1. {
        // gamma(x) = gamma(2 + x) / (x * (1 + x))
        let i = ((2. + x) * 16. - 15.5) as usize;
        let t = x + (16 - i as i64) as f64 * 0.0625;
        let c = &TGAMMA_POLY.0[i];
        let p = lgamma_poly(t, c);
        let s = DoubleDouble::from_exact_add(1., x);
        let dh = x * s.hi;
        let dl = f_fmla(x, s.lo, dd_fmla(x, s.hi, -dh));
        let r = dd_div(p, DoubleDouble::new(dl, dh));
        return (
            r,
            tgamma_poly_err(t, c) + f64::from_bits(0x3b90000000000000),
            0,
        );
    }
    // reflection: |gamma(-a)| = 1 / (a * f * sinc(f) * gamma(a))
    let fl = ax.cpu_floor();
    let f = folded_fraction(ax, fl);
    let (hs, s_err) = sinc_poly(f);
    // gamma(x) is negative on (-n-1, -n) for even n
    let sign = if (fl as i64 & 1) == 0 { -1. } else { 1. };
    if ax < 12. {
        let i = (ax * 16. - 15.5) as usize;
        let t = ax - (1. + i as f64 * 0.0625);
        let c = &TGAMMA_POLY.0[i];
        let g = lgamma_poly(t, c);
        let af = DoubleDouble::from_exact_mult(ax, f);
        let d = DoubleDouble::quick_mult(DoubleDouble::quick_mult(hs, g), af);
        let r = dd_div(DoubleDouble::new(0., sign), d);
        return (
            r,
            s_err + tgamma_poly_err(t, c) + f64::from_bits(0x3b90000000000000),
            0,
        );
    }
    // a * gamma(a) = exp((a + 1/2) * log(a) - a + log(sqrt(2*pi)) + stirling series)
    let (e, trunc) = lgamma_stirling_parts(ax, 0.5);
    let (m, k) = exp_dd_split(DoubleDouble::new(-e.lo, -e.hi));
    let dh = hs.hi * f;
    let dl = f_fmla(hs.lo, f, dd_fmla(hs.hi, f, -dh));
    let r = dd_div(
        DoubleDouble::new(m.lo * sign, m.hi * sign),
        DoubleDouble::new(dl, dh),
    );
    (r, stirling_err(e, trunc) + s_err, k)
}

const DYADIC_ONE_HALF: DyadicFloat128 = DyadicFloat128 {
    sign: DyadicSign::Pos,
    exponent: -128,
    mantissa: 0x8000_0000_0000_0000_0000_0000_0000_0000_u128,
};

/// 1/d without going out of the binary64 exponent range inside
#[inline]
pub(crate) fn dyadic_recip(mut d: DyadicFloat128) -> DyadicFloat128 {
    let e = d.exponent + 127;
    d.exponent = -127;
    let mut r = d.reciprocal();
    r.exponent -= e;
    r
}

/// Gamma in 128 bits: Stirling series on argument shifted to [32, inf), reflection
/// for negatives.
#[cold]
#[inline(never)]
pub(crate) fn tgamma_dyadic(x: f64) -> DyadicFloat128 {
    let a = f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff);
    let da = DyadicFloat128::new_from_f64(a);
    let fl = a.cpu_floor();
    // gamma(a) = gamma(a + k) / (a * (a + 1) * ... * (a + k - 1))
    let k = if a < 32. { 32 - fl as i64 } else { 0 };
    let mut p = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0x8000_0000_0000_0000_0000_0000_0000_0000_u128,
    };
    for j in 0..k {
        p = p * (da + DyadicFloat128::new_from_f64(j as f64));
    }
    // y = a + k = yh + yl exactly
    let kf = k as f64;
    let yh = a + kf;
    let bv = yh - a;
    let yl = (a - (yh - bv)) + (kf - bv);
    let y = DyadicFloat128::new_from_f64(yh) + DyadicFloat128::new_from_f64(yl);
    // log(y) = log(yh) + log1p(yl/yh), |yl/yh| < 2^-53
    let mut l = log_dyadic(yh);
    if yl != 0. {
        let q = DyadicFloat128::from_div_f64(yl, yh);
        let mut q2 = q * q;
        q2.exponent -= 1;
        l = (l + q) - q2;
    }
    let yi = dyadic_recip(y);
    let yi2 = yi * yi;
    let mut s = DyadicFloat128::horner(yi2, &TGAMMA_STIRLING);
    s = s * yi;
    // log(gamma(y)) = (y - 1/2) * log(y) - y + log(sqrt(2*pi)) + s
    let e = (((y - DYADIC_ONE_HALF) * l - y) + TGAMMA_LN_SQRT_2PI) + s;
    let g = exp_dyadic(e);
    if x > 0. {
        return g * dyadic_recip(p);
    }
    // gamma(-a) = -pi / (a * sin(pi * a) * gamma(a))
    let f = DyadicFloat128::new_from_f64(folded_fraction(a, fl));
    let z = f * f;
    let sn = DyadicFloat128::horner(z, &TGAMMA_SINC_TAYLOR);
    let mut r = p * dyadic_recip(((da * f) * sn) * g);
    if (fl as i64 & 1) == 0 {
        r.sign = DyadicSign::Neg;
    }
    r
}

/// Computes gamma(x) correctly rounded and the sign of the rounding error:
/// second value is positive when the exact result is above the returned one.
///
/// x is finite, not zero, not negative integer
#[inline]
pub(crate) fn tgamma_core(x: f64) -> (f64, f64) {
    let ax = f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff);
    // gamma(x) = 1/x - euler + O(x), 1/x is never closer than 2^-108/x to a rounding boundary
    if ax < f64::from_bits(0x38f0000000000000) {
        let r = 1. / x;
        return (r, dd_fmla(-r, x, 1.) * x.signum() - f64::MIN_POSITIVE);
    }
    // The first binary64 input whose positive gamma overflows.
    const OVERFLOW_THRESHOLD: f64 = 171.62437695630274;
    if x >= OVERFLOW_THRESHOLD {
        return (f64::INFINITY, 0.);
    }
    if x > -170.5 {
        let (r, eps, k) = tgamma_fast(x);
        let e = r.hi.abs() * eps;
        let lb = r.hi + (r.lo - e);
        let ub = r.hi + (r.lo + e);
        if lb == ub {
            let rem = (r.hi - lb) + r.lo;
            if k == 0 {
                return (lb, rem);
            }
            let k0 = k >> 1;
            let s0 = f64::from_bits(((k0 + 1023) as u64) << 52);
            let s1 = f64::from_bits(((k - k0 + 1023) as u64) << 52);
            let v = (lb * s0) * s1;
            if v.abs() >= f64::MIN_POSITIVE {
                return (v, rem);
            }
        }
    }
    let r = tgamma_dyadic(x);
    let v = r.fast_as_f64();
    let d = r - DyadicFloat128::new_from_f64(v);
    let rem = if d.mantissa == 0 || !v.is_finite() {
        0.
    } else if d.sign == DyadicSign::Pos {
        1.
    } else {
        -1.
    };
    (v, rem)
}

/// Computes gamma(x)
///
/// ulp 0.5
pub fn f_tgamma(x: f64) -> f64 {
    let ax = x.to_bits() << 1;
    if ax >= 0x7ffu64 << 53 || ax == 0 {
        if ax == 0 {
            return f64::INFINITY.copysign(x);
        }
        if x.is_nan() {
            return x + x;
        }
        return if x.is_sign_negative() { f64::NAN } else { x };
    }
    if x < 0. {
        let fl = x.cpu_floor();
        if fl == x {
            return f64::NAN;
        }
        if x <= -184. {
            // |gamma(x)| < 2^-1078, negative when floor(x) is odd
            let tiny = f64::from_bits(0x0010000000000000);
            return if (fl as i64 & 1) == 0 { tiny } else { -tiny } * tiny;
        }
    }
    tgamma_core(x).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tgamma() {
        assert_eq!(f_tgamma(6.757812502211891), 459.5492441920956);
        assert_eq!(f_tgamma(-1.70000000042915), 2.513923520668069);
        assert_eq!(f_tgamma(5.), 24.);
        assert_eq!(f_tgamma(24.), 25852016738884980000000.);
        assert_eq!(f_tgamma(6.4324324), 255.1369211339094);
        assert_eq!(f_tgamma(f64::INFINITY), f64::INFINITY);
        assert_eq!(f_tgamma(0.), f64::INFINITY);
        assert_eq!(f_tgamma(-0.), f64::NEG_INFINITY);
        assert!(f_tgamma(f64::NAN).is_nan());
        assert!(f_tgamma(f64::NEG_INFINITY).is_nan());
        assert!(f_tgamma(-3.).is_nan());
        assert!(f_tgamma(-1e300).is_nan());
    }

    #[test]
    fn test_tgamma_rounding() {
        // inputs misrounded by the previous implementation
        assert_eq!(f_tgamma(1.9543947431017553e-6), 511666.7835022169);
        assert_eq!(f_tgamma(0.9960452519487053), 1.002298267764352);
        assert_eq!(f_tgamma(1.9649858735456647), 0.9856980973515026);
        assert_eq!(f_tgamma(2.9885929654216232), 1.979108875357509);
        assert_eq!(f_tgamma(12.149570958697074), 57576610.45134207);
        assert_eq!(f_tgamma(-0.9977918512976527), -453.29395574857426);
        assert_eq!(f_tgamma(-2.975211023744201), -6.94247424313175);
        assert_eq!(f_tgamma(-7.999999999782816), 114196.40712636481);
        assert_eq!(f_tgamma(-12.19780944046763), -6.824329362832096e-9);
    }

    #[test]
    fn test_tgamma_underflow() {
        assert_eq!(f_tgamma(-170.38084206220523), -6.567753736387767e-308);
        // subnormal results
        assert_eq!(f_tgamma(-171.0917261135289), 5.55654925863327e-309);
        assert_eq!(f_tgamma(-175.3), 7.32586e-319);
        assert_eq!(f_tgamma(-183.5), 0.);
        assert!(f_tgamma(-183.5).is_sign_positive());
        assert!(f_tgamma(-184.5).is_sign_negative());
        assert!(f_tgamma(-185.5).is_sign_positive());
        assert_eq!(f_tgamma(1e-310), f64::INFINITY);
        assert_eq!(f_tgamma(-1e-310), f64::NEG_INFINITY);
        assert_eq!(f_tgamma(1e-300), 9.999999999999999e299);
    }

    #[test]
    fn test_tgamma_overflow_boundary() {
        assert_eq!(f_tgamma(171.624), 1.7942117599248104e308);
        assert_eq!(f_tgamma(171.6243769563027), 1.7976931348622299e308);
        assert_eq!(f_tgamma(171.62437695630274), f64::INFINITY);
    }
}
