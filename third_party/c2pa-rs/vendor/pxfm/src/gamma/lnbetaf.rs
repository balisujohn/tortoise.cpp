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
use crate::gamma::lgamma_rf::lgamma_coref;
use crate::{f_log, f_log1p};

/// Special inputs with non-negative signs: zeros, infinities and NaNs.
/// Out of line so that the main path does not carry this case.
#[cold]
#[inline(never)]
fn lnbetaf_special(a: f32, b: f32) -> f32 {
    let ax = a.to_bits();
    let bx = b.to_bits();
    if ax.wrapping_shl(1) == 0 || bx.wrapping_shl(1) == 0 {
        // |a| == 0 || |b| == 0
        if ax.wrapping_shl(1) != 0 || bx.wrapping_shl(1) != 0 {
            return f32::INFINITY;
        }
        return f32::NAN;
    }
    if a.is_infinite() || b.is_infinite() {
        // |a| == inf or |b| == inf
        return f32::NEG_INFINITY;
    }
    a + f32::NAN // nan
}

/// Computes log(beta(x)) function
pub fn f_lnbetaf(a: f32, b: f32) -> f32 {
    let ax = a.to_bits();
    let bx = b.to_bits();

    if ax >= 0xffu32 << 23 || ax == 0 || bx >= 0xffu32 << 23 || bx == 0 {
        if ((ax | bx) >> 31) != 0 {
            // a < 0 or b < 0
            return f32::NAN;
        }
        return lnbetaf_special(a, b);
    }

    lnbetaf_core(a, b) as f32
}

/// log(beta(a, b)) for finite a, b > 0.
pub(crate) fn lnbetaf_core(a: f32, b: f32) -> f64 {
    // lgamma(a + b) - lgamma(a) loses the accuracy of lgamma(a) (2^-45 relative) to
    // cancellation when a >> b, and a + b overflows for huge a. a, b > 0: max(a, b) >= 2^12
    // compares as bits.
    if a.to_bits().max(b.to_bits()) >= 0x4580_0000 {
        return lnbetaf_large(a.max(b), a.min(b));
    }
    let (mut y, _) = lgamma_coref(a + b);
    let (y1, _) = lgamma_coref(b);
    y = y1 - y;
    let (y1, _) = lgamma_coref(a);
    y += y1;
    y
}

/// log(beta(a, b)) for a >= 2^12 and b <= a, from Stirling's formula
/// lgamma(x) = (x - 1/2) log(x) - x + log(2 pi)/2 + C(x) for a and a + b (and b when
/// b >= 2^12), where log(a / (a + b)) = -log1p(b / a) avoids the cancellation.
#[cold]
#[inline(never)]
fn lnbetaf_large(a: f32, b: f32) -> f64 {
    // C(x) = 1/(12 x) - 1/(360 x^3) + O(x^-5), the O(x^-5) term is below 2^-60 x^-1
    // for x >= 2^12.
    #[inline(always)]
    fn stirling_c(x: f64) -> f64 {
        let r = 1. / x;
        r * f_fmla(r * r, -1. / 360., 1. / 12.)
    }
    let (da, db) = (a as f64, b as f64);
    let s = da + db; // no overflow in f64
    let ls = f_log(s);
    // (a - 1/2) log1p(b / a)
    let t1 = (da - 0.5) * f_log1p(db / da);
    if b >= 4096. {
        // log(beta) = -(a - 1/2) log1p(b/a) + (b - 1/2) (log(b) - log(a + b))
        //             - log(a + b) / 2 + log(2 pi) / 2 + C(a) + C(b) - C(a + b)
        const HALF_LOG_2PI: f64 = f64::from_bits(0x3fed67f1c864beb5);
        let t2 = (db - 0.5) * (f_log(db) - ls);
        return (t2 - t1)
            + (f_fmla(-0.5, ls, HALF_LOG_2PI) + (stirling_c(da) + stirling_c(db) - stirling_c(s)));
    }
    // log(beta) = lgamma(b) + b - (a - 1/2) log1p(b/a) - b log(a + b) + C(a) - C(a + b)
    let (lgb, _) = lgamma_coref(b);
    lgb + (((db - t1) + (stirling_c(da) - stirling_c(s))) - db * ls)
}

#[cfg(test)]
mod tests {
    use crate::f_lnbetaf;

    #[test]
    fn test_betaf() {
        // large arguments, a + b overflow
        assert_eq!(f_lnbetaf(3e38, 1.), -88.59685);
        assert_eq!(f_lnbetaf(2e38, 2e38), -2.7725886e38);
        assert_eq!(f_lnbetaf(1e6, 2.5), -34.254097);
        assert_eq!(f_lnbetaf(7e4, 5e3), -18373.057);
        assert_eq!(f_lnbetaf(2.824632e38, 2.1608538e38), f32::NEG_INFINITY);
        assert_eq!(f_lnbetaf(1., f32::INFINITY), f32::NEG_INFINITY);
        assert_eq!(f_lnbetaf(f32::INFINITY, 0.), f32::INFINITY);
        assert!(f_lnbetaf(0., 0.).is_nan());
        assert_eq!(f_lnbetaf(0., f32::INFINITY), f32::INFINITY);
        assert!(f_lnbetaf(-5., 15.).is_nan());
        assert!(f_lnbetaf(5., -15.).is_nan());
        assert!(f_lnbetaf(f32::NAN, 15.).is_nan());
        assert!(f_lnbetaf(15., f32::NAN).is_nan());
        assert_eq!(f_lnbetaf(f32::INFINITY, 1.), f32::NEG_INFINITY);
        assert_eq!(f_lnbetaf(5., 3.), -4.65396);
        assert_eq!(f_lnbetaf(3., 5.), -4.65396);
        assert_eq!(f_lnbetaf(12., 23.), -22.607338);
    }
}
