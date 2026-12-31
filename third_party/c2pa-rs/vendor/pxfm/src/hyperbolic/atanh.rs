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
use crate::hyperbolic::atanh_dyadic;
use crate::hyperbolic::hyp_core::{
    atanh_dyadic_small, div_residual, log_w, log_w_fast, odd_series2,
};

/// (atanh(x)/x - 1 - x^2/3 - x^4/5)/x^6 in y = x^2 for y <= 1/16, relative error
/// 2^-53.7 (Sollya); the value is below 0.1502.
static ATANH_Q3: crate::common::Opq<[f64; 9]> = crate::common::Opq([
    f64::from_bits(0x3fc2492492492492),
    f64::from_bits(0x3fbc71c71c71c5db),
    f64::from_bits(0x3fb745d174618551),
    f64::from_bits(0x3fb3b13b1037f4cd),
    f64::from_bits(0x3fb111124a6ed787),
    f64::from_bits(0x3fae1da74eec1621),
    f64::from_bits(0x3faaff6ef1dd22a4),
    f64::from_bits(0x3fa794b0ed921932),
    f64::from_bits(0x3face46302e26ff9),
]);

/// atanh for |x| < 2^-7, zero and subnormals included (-0 comes out of lb).
#[inline(always)]
fn atanh_tiny<B: ExpfBackend>(x: f64, bk: &B) -> f64 {
    // x + x*y*P(y), P = 1/3 + y/5 + y^2/7 + y^3/9, all in double: the four roundings
    // and 1/3 give below 4.3*2^-53 of |x*y*P| <= 0.3334*|x*y|, the rounding of l -+ e
    // 0.34*2^-53|x*y| and the truncation 2^-59|x*y|: below 2^-52|x*y|.
    static OPQ_T: crate::common::Opq<[f64; 5]> = crate::common::Opq([
        f64::from_bits(0x3fbc71c71c71c71c), // 1/9
        f64::from_bits(0x3fc2492492492492), // 1/7
        f64::from_bits(0x3fc999999999999a), // 1/5
        f64::from_bits(0x3fd5555555555555), // 1/3
        f64::from_bits(0x3cb0000000000000), // 2^-52
    ]);
    let k = crate::common::opaque_consts(&OPQ_T);
    let y = x * x;
    let y2 = y * y;
    let p = bk.fma(y2, bk.fma(y, k[0], k[1]), bk.fma(y, k[2], k[3]));
    let xy = x * y;
    let l = xy * p;
    let e = xy.abs() * k[4];
    let lb = x + (l - e);
    let ub = x + (l + e);
    if ub == lb {
        return lb;
    }
    atanh_dyadic_small(x)
}

/// atanh for 2^-7 <= |x| < 1/4: x + x^3*(1/3 + y/5 + y^2*Q3(y)) with y = x^2.
#[inline(always)]
fn atanh_small<B: ExpfBackend>(x: f64, ax: f64, bk: &B) -> f64 {
    let k = crate::common::opaque_consts(&ATANH_Q3);
    let x2 = bk.exact_mult(x, x);
    let y = x2.hi;
    let y2 = y * y;
    let y4 = y2 * y2;
    let q = bk.fma(
        y4,
        bk.fma(
            y4,
            k[8],
            bk.fma(y2, bk.fma(y, k[7], k[6]), bk.fma(y, k[5], k[4])),
        ),
        bk.fma(y2, bk.fma(y, k[3], k[2]), bk.fma(y, k[1], k[0])),
    );
    const C1: DoubleDouble = DoubleDouble::from_bit_pair((0x3c75555555555555, 0x3fd5555555555555));
    const C2: DoubleDouble = DoubleDouble::from_bit_pair((0xbc6999999999999a, 0x3fc999999999999a));
    let (h, l, y3) = odd_series2(x, x2, C1, C2, q, bk);
    // odd_series2: 7*2^-53|x*y^3*Q3| with Q3 < 0.1502, and the error of q, its
    // approximation 0.6*2^-53 and evaluation 1.5*2^-53 relative: below 1.4*2^-53|x|*y^3,
    // plus 2^-102|x|
    let e = ax
        * bk.fma(
            y3,
            f64::from_bits(0x3cb0000000000000), // 2^-52
            f64::from_bits(0x39b0000000000000), // 2^-100
        );
    let ub = h + (l + e);
    let lb = h + (l - e);
    if ub == lb {
        return lb;
    }
    atanh_dyadic_small(x)
}

/// q = (1 + ax)/(1 - ax) = n/d in [5/3, 2^54) for 1/4 <= ax < 1, with n = nh + nl and
/// d = dh + dl exactly (fast two-sums with 1 >= ax), as qh*(1 + c): r = n - qh*d with
/// roundings below 2^-104 nh, q = qh*(1 + r/(n - r)), and c = r/nh, |c| < 2^-51.9, is
/// within 2^-102 of log(q) - log(qh).
#[inline(always)]
fn atanh_arg<B: ExpfBackend>(ax: f64, bk: &B) -> (f64, f64) {
    let nh = 1.0 + ax;
    let nl = (1.0 - nh) + ax;
    let dh = 1.0 - ax;
    let dl = (1.0 - dh) - ax;
    let qh = nh / dh;
    let r = bk.fma(-qh, dl, div_residual(nh, qh, dh, bk) + nl);
    (qh, r / nh)
}

/// Second stage for 1/4 <= |x| < 1: `log_core` (2^-72 instead of 2^-64), then the
/// dyadic evaluation.
#[cold]
#[inline(never)]
fn atanh_accurate(x: f64) -> f64 {
    let bk = GenericExpfBackend {};
    let ax = x.abs();
    let (qh, c) = atanh_arg(ax, &bk);
    let (h, l, e) = log_w(qh, c, 1023, &bk);
    let ub = h + (l + e);
    let lb = h + (l - e);
    if ub == lb {
        return f64::copysign(lb * 0.5, x);
    }
    f64::copysign(atanh_dyadic(ax), x)
}

/// |x| >= 1 and NaN.
#[cold]
#[inline(never)]
fn atanh_special(x: f64) -> f64 {
    let ax = x.abs();
    if ax == 1.0 {
        return f64::copysign(f64::INFINITY, x);
    }
    if x.is_nan() {
        return x + x;
    }
    f64::NAN
}

#[inline(always)]
fn atanh_gen<B: ExpfBackend>(x: f64, bk: &B) -> f64 {
    let ax = x.abs();
    let aix = ax.to_bits();
    if aix < 0x3fd0000000000000 {
        if aix < 0x3f80000000000000 {
            return atanh_tiny(x, bk);
        }
        return atanh_small(x, ax, bk);
    }
    if aix >= 0x3ff0000000000000 {
        return atanh_special(x);
    }
    // 1/4 <= |x| < 1: atanh(|x|) = log(q)/2
    let (qh, c) = atanh_arg(ax, bk);
    let (h, l, e) = log_w_fast(qh, c, 1023, bk);
    let ub = h + (l + e);
    let lb = h + (l - e);
    if ub == lb {
        return f64::copysign(lb * 0.5, x);
    }
    atanh_accurate(x)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn atanh_fma_impl(x: f64) -> f64 {
    use crate::exponents::FmaBackend;
    atanh_gen(x, &FmaBackend {})
}

/// Hyperbolic arc tangent
///
/// Correctly rounded (to nearest).
pub fn f_atanh(x: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        atanh_gen(x, &GenericExpfBackend {})
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                atanh_fma_impl
            } else {
                fn def_atanh(x: f64) -> f64 {
                    atanh_gen(x, &GenericExpfBackend {})
                }
                def_atanh
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f_atanh() {
        assert_eq!(f_atanh(-0.5000824928283691), -0.5494161408216048);
        assert_eq!(f_atanh(-0.24218760943040252), -0.24709672810738792);
        assert_eq!(f_atanh(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_atanh(1.0), f64::INFINITY);
        assert_eq!(f_atanh(-1.0), f64::NEG_INFINITY);
        assert!(f_atanh(1.5).is_nan());
        assert!(f_atanh(f64::NAN).is_nan());
    }
}
