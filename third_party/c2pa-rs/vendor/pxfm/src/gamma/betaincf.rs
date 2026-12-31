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
mod accurate;
mod central;

use super::lgamma::gamma_grid;
use super::lgamma_rf::lgamma_polyf;
use crate::common::f_fmla;
use crate::exponents::core_expdf;
use crate::f_powf;
use crate::logs::simple_fast_log as log;
use accurate::refine;
use central::central;

const INV_SQRT_2PI: f64 = 0.39894228040143267794;

// Stirling remainder for z >= 12, in powers of r = 1/z.
const CORR: [f64; 6] = [
    1. / 12.,
    -1. / 360.,
    1. / 1260.,
    -1. / 1680.,
    1. / 1188.,
    -691. / 360360.,
];

#[inline]
fn corr(r: f64) -> f64 {
    r * CORR.iter().rev().fold(0., |p, &c| f_fmla(p, r * r, c))
}

#[inline]
fn log_gamma_small(z: f64) -> f64 {
    if z < 0.5 {
        let i = (z * 16. + 0.5) as usize;
        let c = &super::lgamma_tables::LGAMMA_POLY.0[i];
        let t = z - (i as f64) * 0.0625;
        lgamma_polyf(t, c) - log(z)
    } else {
        let (c, t) = gamma_grid(z);
        lgamma_polyf(t, c)
    }
}

// a * (z - log(1+z)), where z = d/a. Supply the numerator of 1+z
// separately to retain very small tail probabilities.
#[inline]
fn deviance(a: f64, d: f64, sx: f64) -> f64 {
    let z = d / a;
    if z.abs() >= 0.25 {
        return d - a * log(sx / a);
    }
    // log(1+z) = 2 atanh(t). Here |t| <= 1/7 and z-2t = z*t.
    let t = z / (2. + z);
    let v = t * t;
    let mut p = 1. / 19.;
    for k in (1..9).rev() {
        p = f_fmla(p, v, 1. / (2 * k + 1) as f64);
    }
    a * t * f_fmla(-2. * v, p, z)
}

#[inline]
fn exp(x: f64) -> f64 {
    // The power factor can underflow binary32 before division by a.
    // Keep it scaled within the input range of core_expdf.
    if x < -104. {
        if x < -208. {
            return 0.;
        }
        let e = core_expdf(x * 0.5);
        return e * e;
    }
    core_expdf(x)
}

#[inline]
fn expm1(x: f64) -> f64 {
    if x.abs() >= 0.0625 {
        return exp(x) - 1.;
    }
    let mut p = 1. / 3628800.;
    for c in [
        1. / 362880.,
        1. / 40320.,
        1. / 5040.,
        1. / 720.,
        1. / 120.,
        1. / 24.,
        1. / 6.,
        0.5,
        1.,
    ] {
        p = f_fmla(p, x, c);
    }
    x * p
}

// log Gamma(1+b+a) - log Gamma(1+b) for 0 < a < 1/128.
// Divided differences retain a even if b+a rounds to b.
fn gamma_delta(b: f64, a: f64) -> f64 {
    if b < 11. {
        let (c, t) = gamma_grid(b + 1.);
        let mut p = f64::from_bits(c[14]);
        let mut q = p;
        for k in (1..11).rev() {
            p = f_fmla(p, t, f64::from_bits(c[if k <= 2 { k * 2 } else { k + 3 }]));
            q = f_fmla(q, t + a, p);
        }
        return a * q;
    }
    let r = 1. / b;
    let u = 1. / (b + a);
    let mut p = CORR[5];
    let mut q = p;
    for k in (1..5).rev() {
        p = f_fmla(p, r * r, CORR[k]);
        q = f_fmla(q, u * u, p);
    }
    // For C(r)=r*P(r^2), (C(u)-C(r))/(u-r) = P(r^2) + u*(u+r)*P[u^2,r^2].
    let dc = f_fmla(p, r * r, CORR[0]) + u * (u + r) * q;
    let w = a * r;
    let log1p = w * (1. + w * (-0.5 + w * (1. / 3. + w * (-0.25 + w * (0.2 - w / 6.)))));
    a * (log(b) - 1.) + (b + a + 0.5) * log1p - a * u * r * dc
}

// Evaluate 1-I_x(a,b) without subtracting a number near one.
// Here a < 1/128 and bx <= 1+a. Expand (1-t)^(b-1) under the integral.
// I_x = b/(a+b) * (1+w) * (1+a*sum), with
// 1+w = x^a * Gamma(1+a+b)/(Gamma(1+b)*Gamma(1+a)).
fn small_complement(a: f64, b: f64, x: f64) -> f64 {
    let mut term = (1. - b) * x;
    let mut sum = term / (a + 1.);
    for n in 2..=64 {
        let k = n as f64;
        term *= x * (k - b) / k;
        let t = term / (k + a);
        sum += t;
        if t.abs() <= sum.abs() * 1e-16 {
            break;
        }
    }
    let p = lgamma_polyf(a, &super::lgamma_tables::LGAMMA_POLY.0[0]);
    let w = expm1(a * log(x) + gamma_delta(b, a) - p);
    (a - b * f_fmla(1. + w, a * sum, w)) / (a + b)
}

// Contract successive pairs in the incomplete beta continued fraction.
// The scaled denominator starts with 1 + lambda, where lambda=a*y-b*x.
// For n>=1, write r=a+2n and w=n(b-n)x/(r-1). The next denominator
// is 1+lambda+2n+2w and the numerator is w*(r+1)/r times the preceding
// factor (a+n-1)(a+b+n-1)x/(r-2). Track both convergents so only
// one reciprocal is needed per pair, including the convergence test.
#[inline]
fn fraction(a: f64, b: f64, x: f64, lambda: f64) -> f64 {
    let s = a + b;
    let mut p0 = 0.;
    let mut q0 = 1.;
    let mut p = 1.;
    let mut q = lambda + 1.;

    let mut factor = s * x;
    for i in 1..=512 {
        let n = i as f64;
        let an = a + 2. * n;
        let inv = 1. / (an * (an - 1.));
        let w = n * ((b - n) * x) * inv;
        let den = (lambda + 1. + 2. * n) + 2. * w * an;
        let num = w * factor * (an + 1.);
        let pn = f_fmla(den, p, num * p0);
        let qn = f_fmla(den, q, num * q0);
        let cross = pn * q;
        if f_fmla(-qn, p, cross).abs() <= 2e-15 * cross {
            p = pn;
            q = qn;
            break;
        }
        p0 = p;
        q0 = q;
        p = pn;
        q = qn;
        if q > 1e100 {
            p *= 1e-100;
            q *= 1e-100;
            p0 *= 1e-100;
            q0 *= 1e-100;
        }
        factor = (s + n) * x * ((a + n) * (an - 1.) * inv);
    }
    (p * (a + 1.)) / (q * a)
}

// In the limit b >> a with t=b*x bounded, the regularized
// incomplete gamma series avoids the slow reflected fraction.
// On b >= 2^60, a,t < 12 the relative correction is O((1+a+t)^2/b).
// Sum two positive terms at a time over their common denominator.
fn skewed(a: f64, t: f64) -> f64 {
    let mut p = 1.;
    let mut q = 1.;
    let mut term = 1.;
    for k in 1..=32 {
        let v = a + (2 * k) as f64;
        let pair = (v - 1.) * v;
        p = f_fmla(p, pair, (term * t) * (v + t));
        q *= pair;
        term *= t * t;
        if term <= p * 1e-16 {
            break;
        }
    }
    let lg1 = if a < 11. {
        log_gamma_small(1. + a)
    } else {
        log_gamma_small(a) + log(a)
    };
    exp(f_fmla(a, log(t), -t) - lg1) * (p / q)
}

// Compute the power factor x^a*y^b/B(a,b) in terms of s=a+b and
// D = -a*log(s*x/a) - b*log(s*y/b). The two linear terms in D
// cancel exactly. Stirling then gives sqrt(ab/(2*pi*s))*exp(c-D).
// Apply Stirling only to shapes >= 12, leaving smaller gamma factors intact.
fn regular(a: f64, b: f64, x: f64, y: f64, lambda: f64) -> f64 {
    let s = a + b;
    let front = if a >= 12. && b >= 12. {
        let d = deviance(a, -lambda, s * x) + deviance(b, lambda, s * y);
        if d > 104. {
            return 0.;
        }
        let c = corr(1. / s) - corr(1. / a) - corr(1. / b);
        let h = (a * b / s).sqrt();
        if a.min(b) >= 512. && d <= a.min(b) / 96. {
            let z = (2. * d).sqrt().copysign(-lambda);
            return central(a, b, h, z, c, d);
        }
        INV_SQRT_2PI * h * exp(c - d)
    } else if a >= 12. || b >= 12. {
        let (small, big, sx, sy, dl) = if b >= 12. {
            (a, b, s * x, s * y, lambda)
        } else {
            (b, a, s * y, s * x, -lambda)
        };
        let w = f_fmla(small, log(sx), -sx) - log_gamma_small(small) - deviance(big, dl, sy);
        (big / s).sqrt() * exp(w + (corr(1. / s) - corr(1. / big)))
    } else {
        let ls = if s >= 12. {
            super::lgamma_rf::lgamma_stirlingf(s, -0.5)
        } else {
            log_gamma_small(s)
        };
        let w = (ls - log_gamma_small(a) - log_gamma_small(b)) + f_fmla(a, log(x), b * log(y));
        exp(w)
    };
    front * fraction(a, b, x, lambda)
}

#[cold]
fn special(a: f32, b: f32, x: f32) -> f32 {
    if a.is_nan() || b.is_nan() || !(0.0..=1.0).contains(&x) || a < 0. || b < 0. {
        return f32::NAN;
    }
    if x == 1. || a == 0. {
        return 1.;
    }
    if x == 0. || b == 0. || a.is_infinite() {
        return 0.;
    }
    // Only b = +infinity remains.
    1.
}

/// Regularized incomplete beta I_x(a,b).
///
/// For positive finite shapes the result increases from 0 to 1 on [0,1].
/// Negative shapes, out-of-range x and NaNs produce NaN.
pub fn f_betainc_regf(a: f32, b: f32, x: f32) -> f32 {
    if a.to_bits().wrapping_sub(1) >= 0x7f7fffff
        || b.to_bits().wrapping_sub(1) >= 0x7f7fffff
        || x.to_bits().wrapping_sub(1) >= 0x3f7fffff
    {
        return special(a, b, x);
    }
    if b == 1. {
        return f_powf(x, a);
    }
    if a == b && x == 0.5 {
        return 0.5;
    }
    let (a, b, x) = (a as f64, b as f64, x as f64);
    let y = 1. - x;
    if a == 1. {
        // 1-(1-x)^b = -expm1(b*log1p(-x)).
        let bx = b * x;
        if bx < 1e-15 && x < 1e-15 {
            // The product is exact. The next binomial term decides midpoint ties.
            return f64::from_bits(if b > 1. {
                bx.to_bits() - 1
            } else {
                bx.to_bits() + 1
            }) as f32;
        }
        let t = if x < 0.25 {
            -x - deviance(1., -x, y)
        } else {
            log(y)
        };
        let r = -expm1(b * t);
        if (r - r * 1e-14) as f32 == (r + r * 1e-14) as f32 {
            return r as f32;
        }
        return refine(a, b, x, false);
    }
    // lambda = a - (a+b)*x. Products of two binary32 inputs are exact
    // in binary64. Preserve the small difference even when 1-x rounds to 1.
    let lambda = if x < 0.5 {
        (a - b * x) - a * x
    } else {
        a * y - b * x
    };
    // The smaller tail on the far side of the mean is bounded by exp(-D)
    // (Chernoff bound for the ratio of independent gamma variates).
    // For lambda>0, D >= lambda^2/(2*min(a,b+lambda)). Reflect for lambda<0.
    if lambda > 0. {
        if lambda * lambda > 210. * a.min(b + lambda) {
            return 0.;
        }
    } else if lambda * lambda > 36. * b.min(a - lambda) {
        return 1.;
    }
    // Reflect at (a+1)/(a+b+2) without rounding the quotient.
    let reflect = lambda + y < x;
    let result = if b >= f64::from_bits(0x43b0_0000_0000_0000) && a < 12. && b * x < 12. {
        skewed(a, b * x)
    } else if reflect {
        if b < 0.0078125 {
            small_complement(b, a, y)
        } else {
            1. - regular(b, a, y, x, -lambda)
        }
    } else {
        regular(a, b, x, y, lambda)
    };
    // Empirical rounding guard. Allow for absolute error when subtracting
    // the reflected tail. The small-shape series computes it directly.
    let err = if reflect && b >= 0.0078125 {
        1e-12
    } else {
        result * 1e-12
    };
    if (result - err) as f32 == (result + err) as f32 {
        return result as f32;
    }
    refine(a, b, x, reflect)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_betaincf() {
        assert_eq!(f_betainc_regf(0.5, 2.5, 0.5), 0.9244131815783875);
        assert_eq!(f_betainc_regf(2.5, 1.0, 0.5), 0.1767766952966368811);
        assert_eq!(f_betainc_regf(0.5, 0.5, 0.5), 0.5);
        assert_eq!(f_betainc_regf(54221., 23124., 0.64534), 0.0);
        assert_eq!(f_betainc_regf(5., 1.4324, 0.1312), 8.8725814e-5);
        assert_eq!(f_betainc_regf(7., 42., 0.4324), 0.99999547);
        assert_eq!(f_betainc_regf(0.5, 0., 1.), 1.);
        assert_eq!(f_betainc_regf(5., 2., 1.), 1.);
        assert_eq!(f_betainc_regf(5., 2., 0.), 0.);
        assert_eq!(f_betainc_regf(5., 2., 0.5), 0.109375);
        assert!(f_betainc_regf(5., 2., -1.).is_nan());
        assert!(f_betainc_regf(5., 2., 1.1).is_nan());
        assert!(f_betainc_regf(5., 2., f32::INFINITY).is_nan());
        assert!(f_betainc_regf(5., 2., f32::NEG_INFINITY).is_nan());
        assert!(f_betainc_regf(5., 2., f32::NAN).is_nan());
        assert!(f_betainc_regf(-5., 2., 0.432).is_nan());
        assert!(f_betainc_regf(5., -2., 0.432).is_nan());
        assert!(f_betainc_regf(5., 2., -0.432).is_nan());
    }

    #[test]
    fn domain_and_limits() {
        assert_eq!(f_betainc_regf(1., 2., -0.).to_bits(), 0);
        assert_eq!(f_betainc_regf(0., 3., 0.25), 1.);
        assert_eq!(f_betainc_regf(3., 0., 0.75), 0.);
        assert_eq!(f_betainc_regf(f32::INFINITY, 3., 0.25), 0.);
        assert_eq!(f_betainc_regf(3., f32::INFINITY, 0.75), 1.);
        for x in [0., 0.5, 1.] {
            assert!(f_betainc_regf(f32::NAN, 3., x).is_nan());
            assert!(f_betainc_regf(3., f32::NAN, x).is_nan());
        }
        for x in [f32::from_bits(1), 1e-22, 0.7, 1.] {
            assert_eq!(f_betainc_regf(1., 1., x), x);
        }
        for a in [f32::from_bits(1), 0.5, 1e6, 1e18, f32::MAX] {
            assert_eq!(f_betainc_regf(a, a, 0.5), 0.5);
        }
    }

    #[test]
    fn rounding_boundaries() {
        // Reference values for the binary32 inputs, rounded once from MPFR.
        for (a, b, x, bits) in [
            (3.7, 20.9, 0.13, 0x3edf_de89),
            (15.2, 99.7, 0.11, 0x3e80_4a5c),
            (0.5, 1e-25, 0.8, 0x16b2_b6a3),
            (1e5, 1e-35, 0.999999, 0x05c0_941a),
            (1., 1e30, 1e-30, 0x3f21_d2a7),
            (2., 1e30, 8e-30, 0x3f7f_3a23),
            (100., 2e15, 5e-14, 0x3f03_678b),
            (1e6, 1e6, 0.50001, 0x3f02_e466),
            (9894.199, 37877.38, 0.20701472, 0x3ef5_6eb5),
            (10.740323, 0.011217093, 0.95629376, 0x3be2_d002),
            // Exact halfway results from terminating fractions.
            (3., 8., 0.125, 0x3df4_bd8c),
            (11., 2., 0.1875, 0x33d6_e472),
            // The leading term is a midpoint. The next term breaks the tie.
            (1., 0.5, f32::from_bits(1), 1),
            (1., 1.5, f32::from_bits(1), 1),
            (2., 2., f32::from_bits(0x1a00_0000), 1),
            (0.5, 13., f32::from_bits(2), 0x1b80_f1b7),
        ] {
            assert_eq!(f_betainc_regf(a, b, x).to_bits(), bits, "{a} {b} {x}");
        }
    }
}
