/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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
use crate::exponents::{ExpfBackend, GenericExpfBackend};
use crate::hyperbolic::asinh_dyadic;
use crate::hyperbolic::hyp_core::{
    asinh_dyadic_small, div_residual, log_w, log_w_fast, odd_series2,
};
use crate::logs::log_fast;

/// (asinh(x)/x - 1 + x^2/6 - 3x^4/40)/x^6 in y = x^2 for y <= 1/16, relative error
/// 2^-49.9 (Sollya); the value is below 0.0447 in magnitude.
static ASINH_Q3: crate::common::Opq<[f64; 8]> = crate::common::Opq([
    f64::from_bits(0xbfa6db6db6db6db1),
    f64::from_bits(0x3f9f1c71c71c1246),
    f64::from_bits(0xbf96e8ba2e0d72f5),
    f64::from_bits(0x3f91c4ec0f428088),
    f64::from_bits(0xbf8c997a244799e0),
    f64::from_bits(0x3f87a438beaedd48),
    f64::from_bits(0xbf83abca313ca8db),
    f64::from_bits(0x3f7bc519720a2e49),
]);

/// asinh for |x| < 2^-7, zero and subnormals included.
#[inline(always)]
fn asinh_tiny<B: ExpfBackend>(x: f64, bk: &B) -> f64 {
    // x - x*y*P(y), P = 1/6 - 3y/40 + 5y^2/112 - 35y^3/1152, all in double: the five
    // roundings and 1/6 give below 5.3*2^-53 of |x*y*P| <= 0.1667*|x*y|, the rounding
    // of l -+ e 0.17*2^-53|x*y| and the truncation 2^-61|x*y|: below 2^-53|x*y|. The
    // subtraction keeps -0.
    static OPQ_T: crate::common::Opq<[f64; 5]> = crate::common::Opq([
        f64::from_bits(0xbf9f1c71c71c71c7), // -35/1152
        f64::from_bits(0x3fa6db6db6db6db7), // 5/112
        f64::from_bits(0xbfb3333333333333), // -3/40
        f64::from_bits(0x3fc5555555555555), // 1/6
        f64::from_bits(0x3ca6a09e667f3bcd), // 2^-52.5
    ]);
    let k = crate::common::opaque_consts(&OPQ_T);
    let y = x * x;
    let y2 = y * y;
    let xy = x * y;
    // l = x*y*P as xy*y2*(k0*y + k1) + xy*(k2*y + k3), for a shorter dependency chain
    let l = bk.fma(xy * y2, bk.fma(y, k[0], k[1]), xy * bk.fma(y, k[2], k[3]));
    let e = xy.abs() * k[4];
    let lb = x - (l + e);
    let ub = x - (l - e);
    if ub == lb {
        return lb;
    }
    asinh_dyadic_small(x)
}

/// asinh for 2^-7 <= |x| < 1/4: x + x^3*(-1/6 + 3y/40 + y^2*Q3(y)) with y = x^2.
#[inline(always)]
fn asinh_small<B: ExpfBackend>(x: f64, ax: f64, bk: &B) -> f64 {
    let k = crate::common::opaque_consts(&ASINH_Q3);
    let x2 = bk.exact_mult(x, x);
    let y = x2.hi;
    let y2 = y * y;
    let y4 = y2 * y2;
    let q = bk.fma(
        y4,
        bk.fma(y2, bk.fma(y, k[7], k[6]), bk.fma(y, k[5], k[4])),
        bk.fma(y2, bk.fma(y, k[3], k[2]), bk.fma(y, k[1], k[0])),
    );
    const C1: DoubleDouble = DoubleDouble::from_bit_pair((0xbc65555555555555, 0xbfc5555555555555));
    const C2: DoubleDouble = DoubleDouble::from_bit_pair((0x3c4999999999999a, 0x3fb3333333333333));
    let (h, l, y3) = odd_series2(x, x2, C1, C2, q, bk);
    // odd_series2: 7*2^-53|x*y^3*Q3| with |Q3| < 0.0447, and the error of q, its
    // approximation 8.6*2^-53 and evaluation 1.5*2^-53 relative: below
    // 0.77*2^-53|x|*y^3, plus 2^-102|x|
    let e = ax
        * bk.fma(
            y3,
            f64::from_bits(0x3cb6a09e667f3bcd), // 2^-52.5
            f64::from_bits(0x39b0000000000000), // 2^-100
        );
    let ub = h + (l + e);
    let lb = h + (l - e);
    if ub == lb {
        return lb;
    }
    asinh_dyadic_small(x)
}

/// asinh(ax) = log(w), w = ax + sqrt(s), s = x^2 + 1 = sh + sl, as w = wh*(1 + c) for
/// 1/4 <= ax < 2^26. s comes from a two-sum (either term can be the larger one) and
/// the low part of x^2; sqrt(s) = rh + d/(2rh) with d = s - rh^2, the next term below
/// 2^-105 rh; w = wh + werr + d/(2rh) with rh > ax (a fast two-sum), so
/// c = (2rh*werr + d)/(2rh*wh), |c| < 2^-51.7, within 2^-101.
#[inline(always)]
fn asinh_arg<B: ExpfBackend>(ax: f64, bk: &B) -> (f64, f64) {
    let x2 = bk.exact_mult(ax, ax);
    let sh = x2.hi + 1.0;
    let bb = sh - x2.hi;
    let serr = (x2.hi - (sh - bb)) + (1.0 - bb);
    let sl = serr + x2.lo;
    let rh = sh.sqrt();
    let d = div_residual(sh, rh, rh, bk) + sl;
    let wh = rh + ax;
    let werr = (rh - wh) + ax;
    let t = 2.0 * rh;
    (wh, bk.fma(t, werr, d) / (t * wh))
}

/// Second stage for |x| >= 1/4: `log_core` (2^-72 instead of 2^-64), then the dyadic
/// evaluation.
#[cold]
#[inline(never)]
fn asinh_accurate(x: f64) -> f64 {
    let bk = GenericExpfBackend {};
    let ax = x.abs();
    let (h, l, e) = if ax < f64::from_bits(0x4190000000000000) {
        let (wh, c) = asinh_arg(ax, &bk);
        log_w(wh, c, 1023, &bk)
    } else {
        // |x| >= 2^26: asinh(|x|) = log(2|x|) + 1/(4x^2) - 3/(32x^4) + ..., the third
        // term below 2^-107; c = 1/(4x^2) < 2^-54 within 2^-105, as log_w wants
        let c = 0.5 / ax;
        log_w(ax, c * c, 1022, &bk)
    };
    let ub = h + (l + e);
    let lb = h + (l - e);
    if ub == lb {
        return f64::copysign(lb, x);
    }
    f64::copysign(asinh_dyadic(ax), x)
}

#[inline(always)]
fn asinh_gen<B: ExpfBackend>(x: f64, bk: &B) -> f64 {
    let ax = x.abs();
    let aix = ax.to_bits();
    if aix < 0x3fd0000000000000 {
        if aix < 0x3f80000000000000 {
            return asinh_tiny(x, bk);
        }
        return asinh_small(x, ax, bk);
    }
    let (h, l, e) = if aix < 0x4060000000000000 {
        // 1/4 <= |x| < 128
        let (wh, c) = asinh_arg(ax, bk);
        log_w_fast(wh, c, 1023, bk)
    } else if aix < 0x4220000000000000 {
        // 128 <= |x| < 2^35: asinh(|x|) = log(2|x|) + c, c = u/4 - 3u^2/32 + 5u^3/96 -
        // 35u^4/1024 with u = 1/x^2 <= 2^-14, the next term below 2^-75. u is within
        // 2^-52 relative and c < 2^-16 within 2^-51 relative; with the rounding of p + c,
        // within 2^-66.3.
        static OPQ_S: crate::common::Opq<[f64; 2]> = crate::common::Opq([
            f64::from_bits(0xbfa1800000000000), // -35/1024
            f64::from_bits(0x3faaaaaaaaaaaaab), // 5/96
        ]);
        let k = crate::common::opaque_consts(&OPQ_S);
        let u = 1.0 / (ax * ax);
        let c = u * bk.fma(u, bk.fma(u, bk.fma(u, k[0], k[1]), -0.09375), 0.25);
        let (h, p, u2) = log_fast(aix, 1022, bk);
        let e = bk.fma(
            u2,
            f64::from_bits(0x3cd6a09e667f3bcd), // 2^-49.5
            f64::from_bits(0x3bd0000000000000), // 2^-66
        );
        (h, p + c, e)
    } else {
        if aix >= 0x7ff0000000000000 {
            return x + x; // inf, nan
        }
        // |x| >= 2^35: asinh(|x|) = log(2|x|) + 1/(4x^2) - ..., the second term below
        // 2^-72 is left out
        let (h, p, u2) = log_fast(aix, 1022, bk);
        let e = bk.fma(
            u2,
            f64::from_bits(0x3cd6a09e667f3bcd), // 2^-49.5
            f64::from_bits(0x3b80000000000000), // 2^-71
        );
        (h, p, e)
    };
    let ub = h + (l + e);
    let lb = h + (l - e);
    if ub == lb {
        return f64::copysign(lb, x);
    }
    asinh_accurate(x)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn asinh_fma_impl(x: f64) -> f64 {
    use crate::exponents::FmaBackend;
    asinh_gen(x, &FmaBackend {})
}

/// Hyperbolic arc sine
///
/// Correctly rounded (to nearest).
pub fn f_asinh(x: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        asinh_gen(x, &GenericExpfBackend {})
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                asinh_fma_impl
            } else {
                fn def_asinh(x: f64) -> f64 {
                    asinh_gen(x, &GenericExpfBackend {})
                }
                def_asinh
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f_asinh() {
        assert_eq!(f_asinh(-0.05268859863273256), -0.05266425100170862);
        assert_eq!(f_asinh(1.05268859863273256), 0.9181436936151385);
        assert_eq!(f_asinh(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_asinh(f64::INFINITY), f64::INFINITY);
        assert_eq!(f_asinh(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert!(f_asinh(f64::NAN).is_nan());
    }
}
