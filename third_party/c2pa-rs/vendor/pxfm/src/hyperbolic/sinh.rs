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
use crate::hyperbolic::hyp_core::{
    exp_arg, exp_lo, exp2_dd, neg_kd, odd_series, pow2i, sinh_dyadic_small,
};
use crate::hyperbolic::sinh_cosh_dyadic;

/// (sinh(x)/x - 1 - x^2/6)/x^4 in y = x^2 for y <= 1/16, relative error 2^-56 (Sollya).
static SINH_Q: crate::common::Opq<[f64; 5]> = crate::common::Opq([
    f64::from_bits(0x3f81111111111111),
    f64::from_bits(0x3f2a01a01a01a38a),
    f64::from_bits(0x3ec71de3a52826f3),
    f64::from_bits(0x3e5ae6471bbce232),
    f64::from_bits(0x3de60eca3b25b680),
]);

/// sinh for |x| < 2^-7, zero and subnormals included (-0 comes out of lb).
#[inline(always)]
fn sinh_tiny<B: ExpfBackend>(x: f64, bk: &B) -> f64 {
    // |x| < 2^-7: x + x*y*P(y), P = 1/6 + y/120 + y^2/5040, all in double: the
    // four roundings and 1/6 give below 4.3*2^-53 of |x*y*P| <= 0.1668*|x*y|,
    // the rounding of l -+ e 0.17*2^-53|x*y| and the truncation 2^-60.5|x*y|:
    // below 2^-53|x*y|.
    static OPQ_T: crate::common::Opq<[f64; 4]> = crate::common::Opq([
        f64::from_bits(0x3f2a01a01a01a01a), // 1/5040
        f64::from_bits(0x3f81111111111111), // 1/120
        f64::from_bits(0x3fc5555555555555), // 1/6
        f64::from_bits(0x3ca6a09e667f3bcd), // 2^-52.5
    ]);
    let k = crate::common::opaque_consts(&OPQ_T);
    let y = x * x;
    let p = bk.fma(y, bk.fma(y, k[0], k[1]), k[2]);
    let xy = x * y;
    let l = xy * p;
    let e = xy.abs() * k[3];
    let lb = x + (l - e);
    let ub = x + (l + e);
    if ub == lb {
        return lb;
    }
    sinh_dyadic_small(x)
}

/// sinh for 2^-7 <= |x| < 1/4: x + x^3*(1/6 + y*Q(y)) with y = x^2.
#[inline(always)]
fn sinh_small<B: ExpfBackend>(x: f64, ax: f64, bk: &B) -> f64 {
    let k = crate::common::opaque_consts(&SINH_Q);
    let x2 = bk.exact_mult(x, x);
    let y = x2.hi;
    let y2 = y * y;
    let q = bk.fma(
        y2,
        bk.fma(y2, k[4], bk.fma(y, k[3], k[2])),
        bk.fma(y, k[1], k[0]),
    );
    const C1: DoubleDouble = DoubleDouble::from_bit_pair((0x3c65555555555555, 0x3fc5555555555555));
    let (h, l, x4) = odd_series(x, x2, C1, q, bk);
    // odd_series: 2^-50.6|x*x^4*Q| with Q < 0.0085, and the error of q (2^-56
    // approximation, 1.5*2^-53 evaluation): below 0.06*2^-53|x|*x^4, plus 2^-102|x|.
    let e = ax
        * bk.fma(
            x4,
            f64::from_bits(0x3c76a09e667f3bcd), // 2^-55.5
            f64::from_bits(0x39b0000000000000), // 2^-100
        );
    let ub = h + (l + e);
    let lb = h + (l - e);
    if ub == lb {
        return lb;
    }
    sinh_dyadic_small(x)
}

/// Without FMA the double-double products of `sinh_small` are expensive: try first
/// x + x*y*P(y), P = 1/6 + y*Q(y), all in double, as `sinh_tiny`: P <= 0.1672, and
/// the roundings in Q and of y*Q are scaled down by y*Q/P < 2^-10.5, so the bound of
/// `sinh_tiny` holds. It fails for about 5% of uniform inputs (12% near 1/4).
#[inline(always)]
fn sinh_small_nofma<B: ExpfBackend>(x: f64, ax: f64, bk: &B) -> f64 {
    static OPQ_N: crate::common::Opq<[f64; 2]> = crate::common::Opq([
        f64::from_bits(0x3fc5555555555555), // 1/6
        f64::from_bits(0x3ca6a09e667f3bcd), // 2^-52.5
    ]);
    let k = crate::common::opaque_consts(&SINH_Q);
    let c = crate::common::opaque_consts(&OPQ_N);
    let y = x * x;
    let y2 = y * y;
    let q = bk.fma(
        y2,
        bk.fma(y2, k[4], bk.fma(y, k[3], k[2])),
        bk.fma(y, k[1], k[0]),
    );
    let p = bk.fma(y, q, c[0]);
    let xy = x * y;
    let l = xy * p;
    let e = xy.abs() * c[1];
    let lb = x + (l - e);
    let ub = x + (l + e);
    if ub == lb {
        return lb;
    }
    sinh_small(x, ax, bk)
}

/// lb*2^1024 with the sign of x, for 1024.5*log(2) < |x| below overflow, where the
/// scale 2^1024 is not a double.
#[cold]
#[inline(never)]
fn sinh_top(lb: f64, x: f64) -> f64 {
    f64::copysign(lb * pow2i(1023) * 2.0, x)
}

#[cold]
#[inline(never)]
fn sinh_hard(x: f64) -> f64 {
    f64::copysign(sinh_cosh_dyadic(x.abs(), true), x)
}

#[inline(always)]
fn sinh_gen<B: ExpfBackend>(x: f64, bk: &B) -> f64 {
    let ax = x.abs();
    let aix = ax.to_bits();
    if aix < 0x3f80000000000000 {
        return sinh_tiny(x, bk);
    }
    if aix < 0x3fd0000000000000 {
        if !B::HAS_FMA {
            return sinh_small_nofma(x, ax, bk);
        }
        return sinh_small(x, ax, bk);
    }
    if aix >= 0x4039000000000000 {
        // |x| >= 25: e^-|x| < 2^-72 e^|x| is left out, sinh(|x|) = e^|x|/2
        if aix > 0x408633ce8fb9f87d {
            // |x| > 0x1.633ce8fb9f87dp+9: overflow, or inf, nan
            if aix >= 0x7ff0000000000000 {
                return x + x;
            }
            return f64::copysign(f64::from_bits(0x7fe0000000000000), x) * 2.0;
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
                return sinh_top(lb, x);
            }
            return f64::copysign(lb * pow2i(ie - 1), x);
        }
        return sinh_hard(x);
    }
    // 1/4 <= |x| < 25: 2 sinh(|x|) = A - B, A = e^|x| = 2^ie*z*(1 + dxh + rp),
    // B = e^-|x| = 2^ie2*z2*(1 - dxh + rm), -37 <= ie2 < ie <= 36.
    let a = exp_arg(ax, bk);
    let (ie, zh, zl) = exp2_dd(a.kd, bk);
    let (ie2, z2h, z2l) = exp2_dd(neg_kd(a.kd), bk);
    // the halving folded into the scales
    let sp = pow2i(ie - 1);
    let sm = pow2i(ie2 - 1);
    let ah = zh * sp;
    let bh = z2h * sm;
    // ah > bh: fast two-sum
    let rh = ah - bh;
    let rerr = (ah - rh) - bh;
    // the low table parts times e^(+-dx) ~ 1 +- dxh
    let spd = bk.fma(sp, a.dxh, sp);
    let smd = bk.fma(sm, -a.dxh, sm);
    let g3 = bk.fma(zl, spd, -z2l * smd);
    let g1 = bk.fma(ah, a.rp, -bh * a.rm);
    let inner = bk.fma(ah, a.dxh, bk.fma(bh, a.dxh, g1));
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
        return f64::copysign(lb, x);
    }
    sinh_hard(x)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn sinh_fma_impl(x: f64) -> f64 {
    use crate::exponents::FmaBackend;
    sinh_gen(x, &FmaBackend {})
}

/// Hyperbolic sine function
///
/// Correctly rounded (to nearest).
pub fn f_sinh(x: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        sinh_gen(x, &GenericExpfBackend {})
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                sinh_fma_impl
            } else {
                fn def_sinh(x: f64) -> f64 {
                    sinh_gen(x, &GenericExpfBackend {})
                }
                def_sinh
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f_sinh() {
        assert_eq!(f_sinh(1.), 1.1752011936438014);
        assert_eq!(f_sinh(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_sinh(0.1), 0.10016675001984403);
        assert_eq!(f_sinh(30.0), 5343237290762.231);
        assert_eq!(f_sinh(-710.0), -1.1169973830808555e308);
        assert_eq!(f_sinh(711.0), f64::INFINITY);
        assert!(f_sinh(f64::NAN).is_nan());
    }
}
