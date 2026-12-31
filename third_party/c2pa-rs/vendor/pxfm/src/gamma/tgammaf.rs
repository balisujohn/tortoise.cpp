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
use crate::gamma::lgamma_rf::{lgamma_polyf, lgamma_stirlingf};
use crate::gamma::tgamma::tgamma_core;
use crate::gamma::tgamma_tables::{TGAMMA_POLY, TGAMMA_SINC};
use crate::pow_exec::exp_d_fast;
use crate::rounding::CpuFloor;

/// Computes gamma(x) in double precision and its relative error bound
///
/// x is finite, not zero, not negative integer, -42 < x < 35.05
#[inline(always)]
fn tgammaf_fast(x: f32) -> (f64, f64) {
    // errors of table polynomials are below 2^-50, Stirling series with exponent below 2^-44
    const ERR_POLY: f64 = f64::from_bits(0x3d00000000000000); // 2^-47
    const ERR_EXP: f64 = f64::from_bits(0x3d50000000000000); // 2^-42
    let dx = x as f64;
    if x > 0. {
        if x >= 12. {
            return (exp_d_fast(lgamma_stirlingf(dx, -0.5)), ERR_EXP);
        }
        if x >= 1. {
            let i = (dx * 16. - 15.5) as usize;
            let t = dx - (1. + i as f64 * 0.0625);
            return (lgamma_polyf(t, &TGAMMA_POLY.0[i]), ERR_POLY);
        }
        // gamma(x) = gamma(1 + x) / x
        let i = (dx * 16. + 0.5) as usize;
        let t = dx - i as f64 * 0.0625;
        return (lgamma_polyf(t, &TGAMMA_POLY.0[i]) / dx, ERR_POLY);
    }
    let ax = -dx;
    if ax < 1. {
        // gamma(x) = gamma(2 + x) / (x * (1 + x))
        let i = ((2. + dx) * 16. - 15.5) as usize;
        let t = dx + (16 - i as i64) as f64 * 0.0625;
        let p = lgamma_polyf(t, &TGAMMA_POLY.0[i]);
        return (p / (dx * (1. + dx)), ERR_POLY);
    }
    // reflection: |gamma(-a)| = 1 / (a * f * sinc(f) * gamma(a))
    let fl = ax.cpu_floor();
    let f0 = ax - fl;
    let f = if f0 > 0.5 { (fl + 1.) - ax } else { f0 };
    let j = (f * 32. + 0.5) as usize;
    let hs = lgamma_polyf(f - j as f64 * 0.03125, &TGAMMA_SINC.0[j]);
    // gamma(x) is negative on (-n-1, -n) for even n
    let sign = if (fl as i64 & 1) == 0 { -1. } else { 1. };
    if ax < 12. {
        let i = (ax * 16. - 15.5) as usize;
        let t = ax - (1. + i as f64 * 0.0625);
        let g = lgamma_polyf(t, &TGAMMA_POLY.0[i]);
        return (sign / ((ax * f) * (hs * g)), ERR_POLY);
    }
    // a * gamma(a) = exp((a + 1/2) * log(a) - a + log(sqrt(2*pi)) + stirling series)
    let e = exp_d_fast(-lgamma_stirlingf(ax, 0.5));
    ((sign * e) / (f * hs), ERR_EXP)
}

/// Rounds to f32 a correctly rounded binary64 value `v` of some exact result, where
/// `rem` has the sign of (exact - v), without double rounding.
#[inline]
pub(crate) fn round_f64_to_f32(v: f64, rem: f64) -> f32 {
    let r = v as f32;
    if !r.is_finite() {
        return r;
    }
    let d = v - r as f64;
    if d == 0. || rem == 0. {
        return r;
    }
    // v is exactly in the middle of two floats when the next one is at the same distance
    let n = if (d > 0.) == r.is_sign_positive() {
        f32::from_bits(r.to_bits() + 1)
    } else {
        f32::from_bits(r.to_bits() - 1)
    };
    if n as f64 - v == d && (rem > 0.) == (d > 0.) {
        return n;
    }
    r
}

#[cold]
#[inline(never)]
fn tgammaf_accurate(x: f32) -> f32 {
    let (v, rem) = tgamma_core(x as f64);
    round_f64_to_f32(v, rem)
}

/// True gamma function
///
/// ulp 0.5
pub fn f_tgammaf(x: f32) -> f32 {
    let xb = x.to_bits();
    let ax = xb & 0x7fff_ffff;
    // filter out exceptional cases
    if x.is_sign_positive() {
        // zero, x >= 35.0401, inf, NaN
        if xb.wrapping_sub(1) >= 0x420c2910u32 - 1 {
            return if xb > 0x7f80_0000 {
                x + x
            } else {
                f32::INFINITY
            };
        }
    } else {
        // zero, x <= -42, -inf, NaN
        if ax.wrapping_sub(1) >= 0x42280000u32 - 1 {
            if ax == 0 {
                return f32::NEG_INFINITY;
            }
            if ax > 0x7f80_0000 {
                return x + x;
            }
            let fl = x.cpu_floor();
            if fl == x {
                // negative integer or -inf
                return f32::NAN;
            }
            // |gamma(x)| < 2^-150, negative when floor(x) is odd
            return if (fl as i64 & 1) == 0 { 0. } else { -0. };
        }
        if x.cpu_floor() == x {
            // integer where x < 0
            return f32::NAN;
        }
    }
    let (r, err) = tgammaf_fast(x);
    let e = r * err;
    let lb = (r - e) as f32;
    let ub = (r + e) as f32;
    if lb == ub {
        return lb;
    }
    tgammaf_accurate(x)
}

#[cfg(test)]
mod tests {
    use crate::f_tgammaf;

    #[test]
    fn test_gammaf() {
        assert!(f_tgammaf(-3.).is_nan());
        assert_eq!(f_tgammaf(12.58038769), 167149000.0);
        assert_eq!(f_tgammaf(4.566854e-7), 2189690.8);
        assert_eq!(f_tgammaf(4.9587783e-8), 20166258.0);
        assert_eq!(f_tgammaf(-46.1837), -0.0);
        assert_eq!(f_tgammaf(1.1502532e-19), 8.6937384e18);
        assert_eq!(f_tgammaf(0.04038769), 24.221333);
        assert_eq!(f_tgammaf(2.58038769), 1.4088479);
        assert_eq!(f_tgammaf(-1.3559477), 2.892815);
        assert_eq!(f_tgammaf(-2.3559477), -1.2278775);
        assert_eq!(f_tgammaf(0.0), f32::INFINITY);
        assert_eq!(f_tgammaf(-0.0), f32::NEG_INFINITY);
        assert_eq!(f_tgammaf(f32::INFINITY), f32::INFINITY);
        assert!(f_tgammaf(f32::NEG_INFINITY).is_nan());
        assert!(f_tgammaf(f32::NAN).is_nan());
        // previously misrounded
        assert_eq!(f_tgammaf(6.1763377e-15), 1.6190824e14);
        // subnormal results
        assert_eq!(f_tgammaf(-3.8899155e1), -1e-45);
        assert_eq!(f_tgammaf(-3.9002632e1), 1.8e-44);
        assert_eq!(f_tgammaf(-4.1000008e1), 4e-45);
        assert!(f_tgammaf(-42.5).is_sign_negative());
        assert!(f_tgammaf(-43.5).is_sign_positive());
    }
}
