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

use crate::exponents::{ExpfBackend, GenericExpfBackend};

/// Computes 1/sqrt(x)
///
/// Correctly rounded.
pub fn f_rsqrt(x: f64) -> f64 {
    let ix = x.to_bits();
    let r: f64 = if ix < 1u64 << 52 {
        // 0 <= x < 0x1p-1022
        if ix != 0 {
            // x <> +0
            x.sqrt() / x
        } else {
            return f64::INFINITY; // case x = +0
        }
    } else if ix >= 0x7ffu64 << 52 {
        // NaN, Inf, x <= 0
        if ix.wrapping_shl(1) == 0 {
            return f64::NEG_INFINITY; // x=-0
        }
        if ix > 0xfff0000000000000u64 {
            return x + x;
        } // -NaN
        if (ix >> 63) != 0 {
            // x < 0
            return f64::NAN;
        }
        if ix.wrapping_shl(12) == 0 {
            return 0.0;
        } // +/-Inf
        return x + x; // +NaN
    } else {
        // 0x1p-1022 <= x < 2^1024
        if ix > 0x7fd000000000000u64 {
            // x > 2^1022
            // avoid spurious underflow in 1/x. LLVM computes both sides and selects, which
            // measured faster than branching to an out-of-line huge-x path.
            (4.0 / x) * (0.25 * x.sqrt())
        } else {
            (1.0 / x) * x.sqrt()
        }
    };

    rsqrt_newton(x, r)
}

/// The Newton step and rounding. x86 builds without FMA dispatch it at run time to an FMA
/// version when the CPU has one.
#[inline(always)]
fn rsqrt_newton(x: f64, r: f64) -> f64 {
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        rsqrt_step(x, r, &GenericExpfBackend {})
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64, f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                rsqrt_step_fma
            } else {
                fn def_rsqrt_step(x: f64, r: f64) -> f64 {
                    rsqrt_step(x, r, &GenericExpfBackend {})
                }
                def_rsqrt_step
            }
        });
        unsafe { q(x, r) }
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn rsqrt_step_fma(x: f64, r: f64) -> f64 {
    rsqrt_step(x, r, &crate::exponents::FmaBackend {})
}

/// One Newton step r' = r - r/2*(r^2*x - 1), as in CORE-MATH, then its test for the results
/// that may lie too close to a rounding midpoint.
#[inline(always)]
fn rsqrt_step<B: ExpfBackend>(x: f64, r: f64, b: &B) -> f64 {
    if B::HAS_FMA {
        let rx = r * x;
        // rx + drx is r*x exactly
        let drx = b.fma(r, x, -rx);
        // h approximates r^2*x - 1, with one rounding fewer than CORE-MATH's
        // fma(r, rx, -1) + r*drx, and a shorter dependency chain
        let h = b.fma(r, drx, b.fma(r, rx, -1.0));
        let dr = (r * 0.5) * h;
        rsqrt_round(x, r, dr)
    } else {
        use crate::double_double::{DoubleDouble, two_product_compatible};
        if !two_product_compatible(x) {
            // the splitting in the exact products would overflow: refine r exactly
            return rsqrt_refine(r, x);
        }
        // The same step with the fused operations emulated, at least as accurate.
        let d2x = DoubleDouble::from_exact_mult(r, x);
        let DoubleDouble { hi: h, lo: pr } = DoubleDouble::quick_mult_f64(d2x, r);
        let DoubleDouble { hi: p, lo: q } = DoubleDouble::from_full_exact_add(-1.0, h);
        let h = DoubleDouble::from_exact_add(p, pr + q);
        let dr = DoubleDouble::quick_mult_f64(h, r * 0.5);
        rsqrt_round(x, r, dr.hi + dr.lo)
    }
}

/// r - dr, or the exact refinement when the correction may round the wrong way (CORE-MATH):
/// when dr lies within a few units of its last place of 2^k or 1.5*2^k (its low 51 bits),
/// which puts r - dr near a midpoint of the grid around r, and when dr is negligible.
#[inline(always)]
fn rsqrt_round(x: f64, r: f64, dr: f64) -> f64 {
    let rf = r - dr;
    let d = dr.to_bits().wrapping_add(18) & (u64::MAX >> 13);
    // CORE-MATH also refines when dr is negligible (exponent of r minus that of dr > 100).
    // That is needed only for directed rounding: in round-to-nearest, |dr| < 2^-99 * r puts
    // 1/sqrt(x) within 2^-98 * r of r (dr itself errs by about 2^-105 * r), far inside half
    // an ulp, so r - dr = r is correct. dr = 0 has d = 18 and is refined anyway.
    if d <= 23 {
        return rsqrt_refine(rf, x);
    }
    rf
}

/// The correctly rounded 1/sqrt(a) from an approximation rf within a few ulp: steps rf
/// until r^2*a - 1 changes sign, then rounds by the sign at the midpoint, all in integer
/// arithmetic (CORE-MATH's as_rsqrt_refine, round to nearest).
#[cold]
#[inline(never)]
fn rsqrt_refine(rf: f64, a: f64) -> f64 {
    let mut ir = rf.to_bits();
    let mut ia = a.to_bits();
    if ia < 1u64 << 52 {
        // subnormal: normalize, keeping the parity of the exponent in bit 52
        let nz = ia.leading_zeros() as i64;
        ia <<= nz - 11;
        ia &= u64::MAX >> 12;
        let e = nz - 12;
        ia |= (e as u64) << 52;
    }
    if ia << 11 == 1u64 << 63 {
        // a is a power of 4: rf is exact
        return rf;
    }
    let e = (ia >> 52) & 1;
    let rm = (ir << 11 | 1u64 << 63) >> 11;
    let am = ((ia & (u64::MAX >> 12)) | 1u64 << 52) << (5 - e);
    let rt = rm as u128 * am as u128;
    let rth = (rt >> 64) as u64;
    let rtl = rt as u64;
    // r^2*a - 1, scaled, modulo 2^128
    let rrt = rtl as u128 * rm as u128;
    let t0 = rrt as u64;
    let t1 = ((rrt >> 64) as u64).wrapping_add(rth.wrapping_mul(rm));
    let mut rrt = (t1 as u128) << 64 | t0 as u128;
    let s = (rrt >> 127) as u64;
    let dd = 1u64.wrapping_sub(2 * s);
    let rts = ((rt << 1) ^ 0u128.wrapping_sub(s as u128)).wrapping_add(s as u128);
    let am2 = am << 1;
    let mut am20 = am.wrapping_neg();
    let mut prrt;
    loop {
        ir = ir.wrapping_sub(dd);
        prrt = rrt;
        am20 = am20.wrapping_add(am2);
        let tt = rts.wrapping_sub(am20 as u128);
        rrt = rrt.wrapping_sub(tt);
        if (prrt ^ rrt) >> 127 != 0 {
            break;
        }
    }
    if rrt >> 127 == 0 {
        ir = ir.wrapping_add(dd);
    } else {
        prrt = rrt;
    }
    // round to nearest: the sign of r^2*a - 1 at the midpoint r + ulp/2
    let rm = (ir << 11 | 1u64 << 63) >> 11;
    let rt = rm as u128 * am as u128;
    let rrt = prrt.wrapping_add((am >> 2) as u128).wrapping_add(rt);
    ir += (rrt >> 127) as u64;
    f64::from_bits(ir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rsqrt() {
        assert_eq!(f_rsqrt(7518001163502890000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.),
                   0.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000011533172976634968);
        assert_eq!(f_rsqrt(0.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001984274103353),
                   709903255474595300000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.);
        assert_eq!(f_rsqrt(0.0), f64::INFINITY);
        assert_eq!(f_rsqrt(4.0), 0.5);
        assert_eq!(f_rsqrt(9.0), 1. / 3.);
        assert_eq!(f_rsqrt(-0.0), f64::NEG_INFINITY);
        assert!(f_rsqrt(f64::NAN).is_nan());
        // CORE-MATH worst cases, misrounded before the refinement
        for (x, r) in [
            (0x3feffffffffffffe, 0x3ff0000000000001),
            (0x400ffffffffffffe, 0x3fe0000000000001),
            (0x400c562b857453dd, 0x3fe100b926df6e73),
            (0x400826dca556295a, 0x3fe26ac41b3c27bf),
            (0x000fffffffffffff, 0x5fe0000000000001),
            (0x000c136e52ab14ad, 0x5fe26ac41b3c27bf),
            (0x3fe826dca556295a, 0x3ff26ac41b3c27bf),
            (0x3fec562b857453dd, 0x3ff100b926df6e73),
        ] {
            assert_eq!(f_rsqrt(f64::from_bits(x)).to_bits(), r, "x={x:#x}");
        }
    }
}
