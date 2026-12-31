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

use crate::exponents::{ExpfBackend, GenericExpfBackend};
use crate::hyperbolic::hyp_core::{exp_arg, exp_lo, exp2_dd, neg_kd, pow2i};
use crate::hyperbolic::sinh_cosh_dyadic;

/// (cosh(x) - 1 - x^2/2)/x^4 in y = x^2 for y <= 1/64, relative error 2^-54 (Sollya).
static COSH_Q: crate::common::Opq<[f64; 4]> = crate::common::Opq([
    f64::from_bits(0x3fa5555555555555),
    f64::from_bits(0x3f56c16c16c19c53),
    f64::from_bits(0x3efa01a00d404fd1),
    f64::from_bits(0x3e927f7cce5539d7),
]);

/// lb*2^1024, for 1024.5*log(2) < |x| below overflow, where the scale 2^1024 is not a
/// double.
#[cold]
#[inline(never)]
fn cosh_top(lb: f64) -> f64 {
    lb * pow2i(1023) * 2.0
}

#[cold]
#[inline(never)]
fn cosh_hard(ax: f64) -> f64 {
    sinh_cosh_dyadic(ax, false)
}

/// cosh for |x| < 2^-7, zero and subnormals included: 1 + y*P(y) with y = x^2 and
/// P = 1/2 + y/24 + y^2/720, all in double. The roundings of y, P, l and l -+ e give
/// below 2.01*2^-53*y absolute, the truncation y^4/8! below 2^-57.3*y.
#[inline(always)]
fn cosh_tiny<B: ExpfBackend>(x: f64, bk: &B) -> f64 {
    static OPQ_T: crate::common::Opq<[f64; 3]> = crate::common::Opq([
        f64::from_bits(0x3f56c16c16c16c17), // 1/720
        f64::from_bits(0x3fa5555555555555), // 1/24
        f64::from_bits(0x3cb6a09e667f3bcd), // 2^-51.5
    ]);
    let k = crate::common::opaque_consts(&OPQ_T);
    let y = x * x;
    let p = bk.fma(y, bk.fma(y, k[0], k[1]), 0.5);
    let l = y * p;
    let e = y * k[2];
    let ub = 1.0 + (l + e);
    let lb = 1.0 + (l - e);
    if ub == lb {
        return lb;
    }
    cosh_hard(x.abs())
}

#[inline(always)]
fn cosh_gen<B: ExpfBackend>(x: f64, bk: &B) -> f64 {
    let ax = x.abs();
    let aix = ax.to_bits();
    if aix < 0x3f80000000000000 {
        return cosh_tiny(x, bk);
    }
    if aix < 0x3fc0000000000000 {
        // 2^-7 <= |x| < 1/8: 1 + y/2 + y^2*Q(y) with y = x^2 = x2.hi + x2.lo exactly
        let k = crate::common::opaque_consts(&COSH_Q);
        let x2 = bk.exact_mult(x, x);
        let y = x2.hi;
        let y2 = y * y;
        let q = bk.fma(y2, bk.fma(y, k[3], k[2]), bk.fma(y, k[1], k[0]));
        let h0 = 0.5 * y;
        let s = 1.0 + h0;
        let serr = (1.0 - s) + h0;
        let lo = serr + bk.fma(y2, q, 0.5 * x2.lo);
        // y^2 against x2.hi^2, q and the roundings of the small terms: below
        // 2^-50.5*y^2*Q, Q < 0.042, plus 2^-104
        let e = bk.fma(
            y2,
            f64::from_bits(0x3c96a09e667f3bcd), // 2^-54.5
            f64::from_bits(0x3970000000000000), // 2^-104
        );
        let ub = s + (lo + e);
        let lb = s + (lo - e);
        if ub == lb {
            return lb;
        }
        return cosh_hard(ax);
    }
    if aix >= 0x4039000000000000 {
        // |x| >= 25: e^-|x| < 2^-72 e^|x| is left out, cosh(|x|) = e^|x|/2
        if aix > 0x408633ce8fb9f87d {
            // |x| > 0x1.633ce8fb9f87dp+9: overflow, or inf, nan
            if aix >= 0x7ff0000000000000 {
                return ax + ax;
            }
            return f64::from_bits(0x7fe0000000000000) * 2.0;
        }
        let a = exp_arg(ax, bk);
        let (ie, zh, zl) = exp2_dd(a.kd, bk);
        let lo = exp_lo(zh, zl, &a, bk);
        // Absolute error of zh + lo (zh in [1, 2)), in units of 2^-68: the roundings in
        // exp_lo 2 and of lo -+ e 1, the small products and the table 0.12, e^-|x| left
        // out 0.13: 3.3 against e = 2^-65.5 (5.6). Without FMA also the product zh*dxh
        // 1 and rp 0.7: 5 against 2^-65 (8).
        let e = if B::HAS_FMA {
            f64::from_bits(0x3bd6a09e667f3bcd) // 2^-65.5
        } else {
            f64::from_bits(0x3be0000000000000) // 2^-65
        };
        let ub = zh + (lo + e);
        let lb = zh + (lo - e);
        if ub == lb {
            if ie > 1024 {
                return cosh_top(lb);
            }
            return lb * pow2i(ie - 1);
        }
        return cosh_hard(ax);
    }
    // 1/8 <= |x| < 25: 2 cosh(|x|) = A + B, A = e^|x| = 2^ie*z*(1 + dxh + rp),
    // B = e^-|x| = 2^ie2*z2*(1 - dxh + rm).
    let a = exp_arg(ax, bk);
    let (ie, zh, zl) = exp2_dd(a.kd, bk);
    let (ie2, z2h, z2l) = exp2_dd(neg_kd(a.kd), bk);
    // the halving folded into the scales
    let sp = pow2i(ie - 1);
    let sm = pow2i(ie2 - 1);
    let ah = zh * sp;
    let bh = z2h * sm;
    // ah > bh: fast two-sum
    let rh = ah + bh;
    let rerr = (ah - rh) + bh;
    // the low table parts times e^(+-dx) ~ 1 +- dxh
    let spd = bk.fma(sp, a.dxh, sp);
    let smd = bk.fma(sm, -a.dxh, sm);
    let g3 = bk.fma(zl, spd, z2l * smd);
    let g1 = bk.fma(ah, a.rp, bh * a.rm);
    let inner = bk.fma(ah, a.dxh, bk.fma(-bh, a.dxh, g1));
    let rl = inner + (rerr + g3);
    // Error of rh + rl against (A -+ B)/2, in units of 2^-68*2^(ie-1) <= 2^-68*ah: the
    // roundings of the inner fma (a value below 2^(ie-15)) 1, of the outer one (below
    // 2^(ie-14)) 2, of the last sum 2 and of rl -+ e 2; g1, g3 and the table parts
    // below 0.1: 7.1 against 8. Without FMA also the products bh*dxh and ah*dxh 1 + 1
    // and rp, rm 0.6: 9.7 against 11.3.
    let e = ah
        * if B::HAS_FMA {
            f64::from_bits(0x3be0000000000000) // 2^-65
        } else {
            f64::from_bits(0x3be6a09e667f3bcd) // 2^-64.5
        };
    let ub = rh + (rl + e);
    let lb = rh + (rl - e);
    if ub == lb {
        return lb;
    }
    cosh_hard(ax)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn cosh_fma_impl(x: f64) -> f64 {
    use crate::exponents::FmaBackend;
    cosh_gen(x, &FmaBackend {})
}

/// Hyperbolic cosine function
///
/// Correctly rounded (to nearest).
pub fn f_cosh(x: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        cosh_gen(x, &GenericExpfBackend {})
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                cosh_fma_impl
            } else {
                fn def_cosh(x: f64) -> f64 {
                    cosh_gen(x, &GenericExpfBackend {})
                }
                def_cosh
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f_cosh() {
        assert_eq!(f_cosh(1.), 1.5430806348152437);
        assert_eq!(f_cosh(-0.0), 1.0);
        assert_eq!(f_cosh(0.1), 1.0050041680558035);
        assert_eq!(f_cosh(30.0), 5343237290762.231);
        assert_eq!(f_cosh(-710.0), 1.1169973830808555e308);
        assert_eq!(f_cosh(711.0), f64::INFINITY);
        assert_eq!(f_cosh(f64::NEG_INFINITY), f64::INFINITY);
        assert!(f_cosh(f64::NAN).is_nan());
    }
}
