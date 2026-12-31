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
use crate::gamma::lgamma::lgamma_core;
use crate::logs::{log_dd, log1p_dd};

/// Special inputs with non-negative signs: zeros, infinities and NaNs.
/// Out of line so that the main path does not carry this case.
#[cold]
#[inline(never)]
fn lnbeta_special(a: f64, b: f64) -> f64 {
    let ax = a.to_bits();
    let bx = b.to_bits();
    if ax.wrapping_shl(1) == 0 || bx.wrapping_shl(1) == 0 {
        // |a| == 0 || |b| == 0
        if ax == 0 || bx == 0 {
            // |a| == 0 || |b| == 0
            if ax.wrapping_shl(1) != 0 || bx.wrapping_shl(1) != 0 {
                return f64::INFINITY;
            }
            return f64::NAN;
        }
        return f64::NAN;
    }
    if a.is_infinite() || b.is_infinite() {
        // |a| == inf or |b| == inf
        return f64::NEG_INFINITY;
    }
    a + f64::NAN // nan
}

/// Computes log(beta(x)) function
pub fn f_lnbeta(a: f64, b: f64) -> f64 {
    let ax = a.to_bits();
    let bx = b.to_bits();

    if ax >= 0x7ffu64 << 52 || ax == 0 || bx >= 0x7ffu64 << 52 || bx == 0 {
        if ((ax | bx) >> 63) != 0 {
            // a < 0 or b < 0
            return f64::NAN;
        }
        return lnbeta_special(a, b);
    }

    // a, b > 0: max(a, b) >= LNBETA_LARGE compares as bits
    if ax.max(bx) >= LNBETA_LARGE.to_bits() {
        return lnbeta_large_f64(a, b);
    }
    lnbeta_lgamma(a, b).to_f64()
}

/// [`lnbeta_large`] rounded, as a tail call that keeps the main path free of its frame.
#[cold]
#[inline(never)]
fn lnbeta_large_f64(a: f64, b: f64) -> f64 {
    lnbeta_large(a.max(b), a.min(b)).to_f64()
}

/// log(beta(a, b)) for finite a, b > 0.
pub(crate) fn lnbeta_core(a: f64, b: f64) -> DoubleDouble {
    let (big, small) = if a >= b { (a, b) } else { (b, a) };
    if big >= LNBETA_LARGE {
        return lnbeta_large(big, small);
    }
    lnbeta_lgamma(a, b)
}

/// From this max(a, b) on, lgamma(a + b) - lgamma(a) loses the accuracy of lgamma(a)
/// (about 2^-60 relative) to cancellation when a >> b, and it overflows for huge a:
/// [lnbeta_large] is used instead.
pub(crate) const LNBETA_LARGE: f64 = f64::from_bits(0x4130000000000000); // 2^20

/// log(beta(a, b)) = lgamma(a) + lgamma(b) - lgamma(a + b) for max(a, b) < [LNBETA_LARGE].
#[inline(always)]
pub(crate) fn lnbeta_lgamma(a: f64, b: f64) -> DoubleDouble {
    let (mut y, _) = lgamma_core(DoubleDouble::from_full_exact_add(a, b).to_f64());
    let (y1, _) = lgamma_core(b);
    y = DoubleDouble::quick_dd_sub(y1, y);
    let (y1, _) = lgamma_core(a);
    DoubleDouble::quick_dd_add(y1, y)
}

/// log(beta(a, b)) for a >= 2^20 and b <= a, from Stirling's formula
/// lgamma(x) = (x - 1/2) log(x) - x + log(2 pi)/2 + C(x) for a and a + b (and b when
/// b >= 2^20), where log(a / (a + b)) = -log1p(b / a) avoids the cancellation.
#[cold]
#[inline(never)]
pub(crate) fn lnbeta_large(a: f64, b: f64) -> DoubleDouble {
    // C(x) = 1/(12 x) - 1/(360 x^3) + O(x^-5), the O(x^-5) term is below 2^-100 x^-1
    // for x >= 2^20.
    #[inline(always)]
    fn stirling_c(x: f64) -> f64 {
        let r = 1. / x;
        r * f_fmla(r * r, -1. / 360., 1. / 12.)
    }
    // (x - 1/2) * y, scaled so that the product split without FMA stays finite for x near
    // the overflow threshold; the result is at most |x| here.
    #[inline(always)]
    fn mul_x_half(x: f64, y: DoubleDouble) -> DoubleDouble {
        const SCALE: f64 = f64::from_bits(0x37f0000000000000); // 2^-128
        const UNSCALE: f64 = f64::from_bits(0x47f0000000000000); // 2^128
        let xs = DoubleDouble::from_full_exact_add(x * SCALE, -0.5 * SCALE);
        let p = DoubleDouble::quick_mult(xs, y);
        DoubleDouble::new(p.lo * UNSCALE, p.hi * UNSCALE)
    }
    // r = b / a in double-double: log1p(r_hi + r_lo) = log1p(r_hi) + r_lo / (1 + r_hi)
    let r = b / a;
    // the exact r * a, from scaled factors for the same reason
    let ra = DoubleDouble::from_exact_mult(
        r * f64::from_bits(0x43f0000000000000), // 2^64
        a * f64::from_bits(0x3bf0000000000000), // 2^-64
    );
    let r_lo = ((b - ra.hi) - ra.lo) / a;
    let l1p = DoubleDouble::add_f64(log1p_dd(r), r_lo / (1. + r));
    let mut s = DoubleDouble::from_full_exact_add(a, b);
    let ls = if s.hi.is_infinite() {
        // a + b overflows: log(a + b) = log(a/2 + b/2) + log(2)
        const LN2: DoubleDouble =
            DoubleDouble::from_bit_pair((0x3c7abc9e3b39803f, 0x3fe62e42fefa39ef));
        s = DoubleDouble::from_full_exact_add(a * 0.5, b * 0.5);
        let l = DoubleDouble::add_f64(log_dd(s.hi), s.lo / s.hi);
        s.hi = f64::INFINITY; // C(a + b) = 0
        DoubleDouble::full_dd_add(l, LN2)
    } else {
        DoubleDouble::add_f64(log_dd(s.hi), s.lo / s.hi) // log(a + b)
    };
    // (a - 1/2) log1p(b / a)
    let t1 = mul_x_half(a, l1p);
    if b >= f64::from_bits(0x4130000000000000) {
        // 2^20: Stirling's formula for b as well
        // log(beta) = -(a - 1/2) log1p(b/a) + (b - 1/2) (log(b) - log(a + b))
        //             - log(a + b) / 2 + log(2 pi) / 2 + C(a) + C(b) - C(a + b)
        const HALF_LOG_2PI: DoubleDouble =
            DoubleDouble::from_bit_pair((0xbc865b5a1b7ff5df, 0x3fed67f1c864beb5));
        let t2 = mul_x_half(b, DoubleDouble::full_dd_sub(log_dd(b), ls));
        if (t2.hi - t1.hi).is_infinite() {
            // log(beta) < -2^1024
            return DoubleDouble::new(0., f64::NEG_INFINITY);
        }
        let mut y = DoubleDouble::full_dd_sub(t2, t1);
        y = DoubleDouble::full_dd_sub(y, DoubleDouble::new(0.5 * ls.lo, 0.5 * ls.hi));
        y = DoubleDouble::full_dd_add(y, HALF_LOG_2PI);
        return DoubleDouble::add_f64(y, stirling_c(a) + stirling_c(b) - stirling_c(s.hi));
    }
    // log(beta) = lgamma(b) + b - (a - 1/2) log1p(b/a) - b log(a + b) + C(a) - C(a + b)
    let (lgb, _) = lgamma_core(b);
    let c = stirling_c(a) - stirling_c(s.hi);
    let mut y = DoubleDouble::full_dd_sub(DoubleDouble::from_full_exact_add(b, c), t1);
    y = DoubleDouble::full_dd_sub(y, DoubleDouble::quick_mult_f64(ls, b));
    DoubleDouble::full_dd_add(lgb, y)
}

#[cfg(test)]
mod tests {
    use crate::f_lnbeta;

    #[test]
    fn test_beta() {
        // large arguments, a + b overflow
        assert_eq!(f_lnbeta(1e300, 1.), -690.7755278982137);
        assert_eq!(f_lnbeta(3e305, 1.), -703.387065651852);
        assert_eq!(f_lnbeta(2.5e307, 0.5), -353.3325921975984);
        assert_eq!(f_lnbeta(1e300, 1e299), -3.350997070841619e299);
        assert_eq!(f_lnbeta(5e7, 2e7), -4.187887851941477e7);
        assert_eq!(f_lnbeta(1.7e308, 1.7e308), f64::NEG_INFINITY);
        assert_eq!(f_lnbeta(f64::INFINITY, 0.), f64::INFINITY);
        assert!(f_lnbeta(0., 0.).is_nan());
        assert_eq!(f_lnbeta(0., f64::INFINITY), f64::INFINITY);
        assert!(f_lnbeta(-5., 15.).is_nan());
        assert!(f_lnbeta(5., -15.).is_nan());
        assert!(f_lnbeta(f64::NAN, 15.).is_nan());
        assert!(f_lnbeta(15., f64::NAN).is_nan());
        assert_eq!(f_lnbeta(f64::INFINITY, 1.), f64::NEG_INFINITY);
        assert_eq!(f_lnbeta(1., f64::INFINITY), f64::NEG_INFINITY);
        assert_eq!(f_lnbeta(5., 3.), -4.653960350157523);
        assert_eq!(f_lnbeta(3., 5.), -4.653960350157523);
        assert_eq!(f_lnbeta(12., 23.), -22.607338344488568);
    }
}
