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
use crate::gamma::digamma_tables::{
    DIGAMMA_ASYMPTOTIC, DIGAMMA_COS_TAYLOR, DIGAMMA_COT, DIGAMMA_POLY, DIGAMMA_ROOT,
    DIGAMMA_ROOT_POLY,
};
use crate::gamma::lgamma::lgamma_poly;
use crate::gamma::tgamma::dyadic_recip;
use crate::gamma::tgamma_tables::TGAMMA_SINC_TAYLOR;
use crate::logs::{fast_log_d_to_dd, log_dyadic};
use crate::polyeval::f_polyeval5;
use crate::rounding::CpuFloor;

/// Absolute error bound of the table polynomial with double-double head.
///
/// `fit` bounds the approximation error of (f(c + t) - f(c)) / t on the row, the
/// other term covers rounding of c3 (stored as double) and of the tail evaluated in double.
#[inline(always)]
fn digamma_poly_err(t: f64, c: &[u64; 15], fit: f64) -> f64 {
    let c3 = f64::from_bits(c[6] & 0x7fff_ffff_ffff_ffff);
    let at = f64::from_bits(t.to_bits() & 0x7fff_ffff_ffff_ffff);
    let t3 = (t * t) * at;
    f_fmla(
        t3 * c3,
        f64::from_bits(0x3ce0000000000000), // 2^-49
        f_fmla(at, fit, f64::from_bits(0x3b10000000000000)), // 2^-78
    )
}

// Approximation errors of the table rows, see notes/digamma_tables.py:
// 2^-64.9 on [1, 4), 2^-68.8 on [4, 8), 2^-70.5 on [8, 16), 2^-72 on [16, 32]
const FIT_1: f64 = f64::from_bits(0x3bf0000000000000); // 2^-64
const FIT_4: f64 = f64::from_bits(0x3bb0000000000000); // 2^-68
const FIT_8: f64 = f64::from_bits(0x3b90000000000000); // 2^-70
const FIT_16: f64 = f64::from_bits(0x3b80000000000000); // 2^-71
// 2^-62.9 for pi*cot(pi*x) - 1/x
const FIT_COT: f64 = f64::from_bits(0x3c10000000000000); // 2^-62

/// Table row and offset for digamma(x), 1 <= x < 32
#[inline(always)]
pub(crate) fn digamma_row(x: f64) -> (&'static [u64; 15], f64, f64) {
    if x < 4. {
        let i = (x * 16. - 15.5) as usize;
        (&DIGAMMA_POLY.0[i], x - (1. + i as f64 * 0.0625), FIT_1)
    } else if x < 8. {
        let i = (x * 4. - 15.5) as usize;
        (&DIGAMMA_POLY.0[49 + i], x - (4. + i as f64 * 0.25), FIT_4)
    } else if x < 16. {
        let i = (x * 2. - 15.5) as usize;
        (&DIGAMMA_POLY.0[65 + i], x - (8. + i as f64 * 0.5), FIT_8)
    } else {
        let i = (x - 15.5) as usize;
        (&DIGAMMA_POLY.0[81 + i], x - (16. + i as f64), FIT_16)
    }
}

/// Table row and offset for digamma(1 + a), 0 <= a < 31; 1 + a is never computed
#[inline(always)]
pub(crate) fn digamma_row_1p(a: f64) -> (&'static [u64; 15], f64, f64) {
    if a < 3. {
        let i = (a * 16. + 0.5) as usize;
        (&DIGAMMA_POLY.0[i], a - i as f64 * 0.0625, FIT_1)
    } else if a < 7. {
        let i = (a * 4. - 11.5) as usize;
        (&DIGAMMA_POLY.0[49 + i], a - (3. + i as f64 * 0.25), FIT_4)
    } else if a < 15. {
        let i = (a * 2. - 13.5) as usize;
        (&DIGAMMA_POLY.0[65 + i], a - (7. + i as f64 * 0.5), FIT_8)
    } else {
        let i = (a - 14.5) as usize;
        (&DIGAMMA_POLY.0[81 + i], a - (15. + i as f64), FIT_16)
    }
}

/// Asymptotic expansion for x >= 31 with absolute error bound:
///
/// digamma(x) = log(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - 1/(252x^6) + ...
///
/// With `half = 0.5` computes digamma(x) + 1/x = digamma(1 + x) instead.
#[inline(always)]
fn digamma_asymptotic(x: f64, half: f64) -> (DoubleDouble, f64) {
    let d_log = fast_log_d_to_dd(x);
    // y = 1/x in double-double
    let yh = 1. / x;
    let yl = dd_fmla(-x, yh, 1.) * yh;
    let y2h = yh * yh;
    let y2l = f_fmla(yh + yh, yl, dd_fmla(yh, yh, -y2h));
    static OPQ_K: crate::common::Opq<[f64; 7]> = crate::common::Opq([
        f64::from_bits(0x3fb5555555555555),
        f64::from_bits(0x3c55555555555555),
        f64::from_bits(0x3f81111111111111),
        f64::from_bits(0xbf70410410410410),
        f64::from_bits(0x3f71111111111111),
        f64::from_bits(0xbf7f07c1f07c1f08),
        f64::from_bits(0x3f95995995995996),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    // y^2 / 12
    let ch = y2h * opq_k[0];
    let cl = f_fmla(
        y2l,
        opq_k[0],
        f_fmla(y2h, opq_k[1], dd_fmla(y2h, opq_k[0], -ch)),
    );
    // B(2n)/(2n), n = 2..=6
    let tail = f_polyeval5(y2h, opq_k[2], opq_k[3], opq_k[4], opq_k[5], opq_k[6]) * (y2h * y2h);
    // log(x) > 3.4, so every addend is below the running sum
    let s1 = DoubleDouble::from_exact_add(d_log.hi, yh * half);
    let s2 = DoubleDouble::from_exact_sub(s1.hi, ch);
    let lo = (d_log.lo + s1.lo) + (s2.lo + (f_fmla(yl, half, tail) - cl));
    let r = DoubleDouble::from_exact_add(s2.hi, lo);
    // truncation error is bounded by the first omitted term y^14/12,
    // fast_log_d_to_dd relative error is 2^-73.5
    let y4 = y2h * y2h;
    let y12 = (y4 * y4) * y4;
    let err = f_fmla(
        r.hi.abs(),
        f64::from_bits(0x3b70000000000000), // 2^-72
        (y12 * y2h) * 0.09,
    );
    (r, err)
}

/// Computes digamma(x) with absolute error bound.
///
/// x is finite, not zero, not negative integer
#[inline(always)]
fn digamma_fast(x: f64) -> (DoubleDouble, f64) {
    const ULP2: f64 = f64::from_bits(0x39b0000000000000); // 2^-100
    if x > 0. {
        if x >= 32. {
            return digamma_asymptotic(x, -0.5);
        }
        if x >= 1. {
            // x - x0 is exact, x0 = 1.4616321449683623 is the positive zero
            let th = x - f64::from_bits(DIGAMMA_ROOT[0]);
            if th.abs() < 0.015625 {
                // digamma(x0 + t) = t * q(t) to keep relative accuracy around the zero
                let t = DoubleDouble::from_full_exact_add(th, -f64::from_bits(DIGAMMA_ROOT[1]));
                let tl = t.lo - f64::from_bits(DIGAMMA_ROOT[2]);
                let q = lgamma_poly(t.hi, &DIGAMMA_ROOT_POLY);
                // q is evaluated at t.hi, q(t.hi + tl) = q(t.hi) + tl * q'(t.hi),
                // q'(t) = c1 + 2 * c2 * t + O(t^2)
                let dq = f_fmla(
                    t.hi + t.hi,
                    f64::from_bits(DIGAMMA_ROOT_POLY[4]),
                    f64::from_bits(DIGAMMA_ROOT_POLY[2]),
                );
                let ql = f_fmla(tl, dq, q.lo);
                let rh = t.hi * q.hi;
                let rl = f_fmla(t.hi, ql, f_fmla(tl, q.hi, dd_fmla(t.hi, q.hi, -rh)));
                return (
                    DoubleDouble::new(rl, rh),
                    rh.abs() * f64::from_bits(0x3b90000000000000), // 2^-70
                );
            }
            let (c, t, fit) = digamma_row(x);
            return (lgamma_poly(t, c), digamma_poly_err(t, c, fit));
        }
        // digamma(x) = digamma(1 + x) - 1/x
        let i = (x * 16. + 0.5) as usize;
        let t = x - i as f64 * 0.0625;
        let c = &DIGAMMA_POLY.0[i];
        let p = lgamma_poly(t, c);
        let yh = 1. / x;
        let yl = dd_fmla(-x, yh, 1.) * yh;
        // 1/x > 1 > |digamma(1 + x)|
        let s = DoubleDouble::from_exact_add(-yh, p.hi);
        let r = DoubleDouble::from_exact_add(s.hi, s.lo + (p.lo - yl));
        return (r, f_fmla(yh, ULP2, digamma_poly_err(t, c, FIT_1)));
    }
    // reflection: digamma(-a) = digamma(1 + a) + pi * cot(pi * a),
    // pi * cot(pi * a) = +-(1/f + h(f)) where f is distance to the nearest integer
    let ax = -x;
    let fl = ax.cpu_floor();
    let f0 = ax - fl;
    let (f, sign) = if f0 > 0.5 {
        ((fl + 1.) - ax, -1.)
    } else {
        (f0, 1.)
    };
    let j = (f * 32. + 0.5) as usize;
    let tc = f - j as f64 * 0.03125;
    let cc = &DIGAMMA_COT.0[j];
    let h = lgamma_poly(tc, cc);
    let yh = 1. / f;
    let yl = dd_fmla(-f, yh, 1.) * yh;
    let (b, b_err) = if ax < 31. {
        let (c, t, fit) = digamma_row_1p(ax);
        (lgamma_poly(t, c), digamma_poly_err(t, c, fit))
    } else {
        digamma_asymptotic(ax, 0.5)
    };
    let s1 = DoubleDouble::from_full_exact_add(b.hi, sign * yh);
    let s2 = DoubleDouble::from_full_exact_add(s1.hi, sign * h.hi);
    let lo = (s1.lo + s2.lo) + f_fmla(sign, yl + h.lo, b.lo);
    let r = DoubleDouble::from_exact_add(s2.hi, lo);
    let err = f_fmla(yh, ULP2, b_err + digamma_poly_err(tc, cc, FIT_COT));
    (r, err)
}

/// digamma(a) in 128 bits, a > 0: recurrence up to [40, inf) and asymptotic expansion
#[inline]
fn digamma_dyadic_positive(a: f64) -> DyadicFloat128 {
    let da = DyadicFloat128::new_from_f64(a);
    // digamma(a) = digamma(a + k) - (1/a + 1/(a + 1) + ... + 1/(a + k - 1))
    let k = if a < 40. {
        40 - a.cpu_floor() as i64
    } else {
        0
    };
    let mut sum = DyadicFloat128::zero();
    for j in 0..k {
        sum = sum + dyadic_recip(da + DyadicFloat128::new_from_f64(j as f64));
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
    let mut s = DyadicFloat128::horner(yi2, &DIGAMMA_ASYMPTOTIC);
    s = s * yi2;
    let mut half = yi;
    half.exponent -= 1;
    ((l - half) - s) - sum
}

/// digamma in 128 bits
#[cold]
#[inline(never)]
fn digamma_dyadic(x: f64) -> DyadicFloat128 {
    if x > 0. {
        return digamma_dyadic_positive(x);
    }
    let a = -x;
    // digamma(-a) = digamma(a) + 1/a + pi * cos(pi * a) / sin(pi * a)
    let b = digamma_dyadic_positive(a) + dyadic_recip(DyadicFloat128::new_from_f64(a));
    let fl = a.cpu_floor();
    let f0 = a - fl;
    let (f, neg) = if f0 > 0.5 {
        ((fl + 1.) - a, true)
    } else {
        (f0, false)
    };
    let df = DyadicFloat128::new_from_f64(f);
    let z = df * df;
    let sn = DyadicFloat128::horner(z, &TGAMMA_SINC_TAYLOR);
    let cs = DyadicFloat128::horner(z, &DIGAMMA_COS_TAYLOR);
    let mut cot = cs * dyadic_recip(df * sn);
    if neg {
        cot.sign = cot.sign.negate();
    }
    b + cot
}

/// Computes digamma(x) correctly rounded and the sign of the rounding error:
/// second value is positive when the exact result is above the returned one.
///
/// x is finite, not zero, not negative integer
#[inline]
pub(crate) fn digamma_core(x: f64) -> (f64, f64) {
    let (r, err) = digamma_fast(x);
    let lb = r.hi + (r.lo - err);
    let ub = r.hi + (r.lo + err);
    if lb == ub {
        return (lb, (r.hi - lb) + r.lo);
    }
    let r = digamma_dyadic(x);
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

/// Computes digamma(x)
///
/// ulp 0.5
pub fn f_digamma(x: f64) -> f64 {
    let ax = x.to_bits() << 1;
    if ax >= 0x7ffu64 << 53 || ax == 0 {
        if ax == 0 {
            // digamma(x) ~ -1/x
            return f64::NEG_INFINITY.copysign(-x);
        }
        if x.is_nan() {
            return x + x;
        }
        return if x.is_sign_negative() { f64::NAN } else { x };
    }
    if x < 0. && x.cpu_floor() == x {
        // poles at negative integers
        return f64::NAN;
    }
    digamma_core(x).0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_digamma() {
        assert_eq!(f_digamma(0.0019531200000040207), -512.5753182109892);
        assert_eq!(f_digamma(-13.999000000012591), -997.3224450000563);
        assert_eq!(f_digamma(13.999000000453323), 2.602844047257257);
        assert_eq!(f_digamma(0.), f64::NEG_INFINITY);
        assert_eq!(f_digamma(-0.), f64::INFINITY);
        assert_eq!(f_digamma(f64::INFINITY), f64::INFINITY);
        assert!(f_digamma(f64::NEG_INFINITY).is_nan());
        assert!(f_digamma(-5.).is_nan());
        assert!(f_digamma(f64::NAN).is_nan());
    }

    #[test]
    fn test_digamma_rounding() {
        // inputs misrounded by the previous implementation
        assert_eq!(f_digamma(1.9810422384889866e-16), -5047847948778400.0);
        assert_eq!(f_digamma(15.649153165716339), 2.718126052215209);
        assert_eq!(f_digamma(-1.5686864635445122e-16), 6374760178273346.0);
        // around zeros of digamma
        assert_eq!(f_digamma(1.4616321437811215), -1.1488600156267726e-9);
        assert_eq!(f_digamma(1.4616321449683622), -9.241265521729427e-17);
        assert_eq!(f_digamma(1.474517334112341), 0.01239567731286407);
        assert_eq!(f_digamma(-11.7140779184916), 0.0008850366857186945);
        assert_eq!(f_digamma(-22.750277508777728), -0.0006811172542386982);
        assert_eq!(f_digamma(-363.8442148696526), -0.00011070100060118037);
        // extremes
        assert_eq!(f_digamma(1e-310), f64::NEG_INFINITY);
        assert_eq!(f_digamma(-1e-310), f64::INFINITY);
        assert_eq!(f_digamma(1e300), 690.7755278982137);
    }
}
