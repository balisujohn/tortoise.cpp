/*
 * // Copyright (c) Radzivon Bartoshyk 7/2025. All rights reserved.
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
use crate::exponents::auxiliary::fast_ldexp;
use crate::exponents::exp::to_denormal;
use crate::exponents::expf::{ExpfBackend, GenericExpfBackend};
use crate::exponents::{EXP_SHIFT, exp2_table, rational128_exp2};

/// 2^x = 2^ie * z * 2^dx (see exp2_table) ~ 2^ie * (z.hi + z.hi*q + z.lo) with
/// q ~ 2^dx - 1, |q| < 2^-15.5.
#[inline(always)]
pub(crate) fn exp2_reduce<B: ExpfBackend>(x: f64, bk: &B) -> (DoubleDouble, f64, i64) {
    // x*2^14 is exact, so k = round(x*2^14) and dx = x - k/2^14, |dx| <= 2^-15, are
    // exact too, with or without FMA.
    let kd = bk.fma(x, 16384.0, EXP_SHIFT);
    let (ie, z) = exp2_table(kd, bk);
    let dx = bk.fma(kd - EXP_SHIFT, -1.0 / 16384.0, x);
    static OPQ_K: crate::common::Opq<[f64; 4]> = crate::common::Opq([
        f64::from_bits(0x3fac6b08d7075bd0),
        f64::from_bits(0x3fcebfbdff853be4),
        f64::from_bits(0x3c7abc9e3b39803f),
        f64::from_bits(0x3fe62e42fefa39ef),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    // 2^dx - 1 = (C1HI + C1LO)*dx + dx^2*(C2 + C3*dx) within 2^-67.7 for |dx| <= 2^-15,
    // where C1HI + C1LO is log(2) within 2^-110 (Sollya).
    let r = bk.fma(dx, opq_k[0], opq_k[1]);
    let w = bk.fma(dx * dx, r, dx * opq_k[2]);
    (z, bk.fma(dx, opq_k[3], w), ie)
}

/// As EXP_ERR for exp: bounds |z.hi + z.hi*q + z.lo - 2^x/2^ie| plus the rounding of
/// lo = z.hi*q + (z.lo -+ EXP2_ERR). In units of 2^-68 (z.hi < 2, |dx|, |q| < 2^-15.5,
/// |z.lo| < 2^-51.08): polynomial 2*2^-67.7 = 1.23; rounding of q times z.hi: 1.0;
/// z.lo*q, which is left out: 2.62; rounding of lo: 1.0; without FMA, the rounded
/// products dx*C1HI and z.hi*q: 2.0. The rounding of w (|w| < 2^-32), log(2) and the
/// tables stay below 2^-85. Total 7.86, so EXP2_ERR = 8*2^-68.
const EXP2_ERR: f64 = f64::from_bits(0x3be0000000000000);

#[cold]
#[inline(never)]
fn exp2_accurate(x: f64) -> f64 {
    rational128_exp2(x).fast_as_f64()
}

/// |x| <= 2^-60, |x| > 1022 (subnormal results, results near overflow,
/// over/underflow), infinities and NaN.
#[inline(always)]
fn exp2_special<B: ExpfBackend>(x: f64, bk: B) -> f64 {
    let ix = x.to_bits();
    if ix.wrapping_sub(0xc08ff00000000001) < 0xc090cc0000000000 - 0xc08ff00000000001 {
        // -1075 < x < -1022: subnormal result, as for exp. With c = 2^(-1022-ie), which
        // scales to 2^-1022, c + 2^x/2^ie rounds at the subnormal ulp, and clearing the
        // exponent of the sum leaves the subnormal result. Here 2^x/2^ie < c, and for
        // the double closest to -1022 the result is still 355 subnormal ulps below
        // 2^-1022.
        let (z, q, ie) = exp2_reduce(x, &bk);
        let c = f64::from_bits(((1 - ie) as u64) << 52);
        let s = DoubleDouble::from_exact_add(c, z.hi);
        // s.lo + lo is rounded within 2^-53*(c*2^-53 + 2^-14): add that to the bound.
        let e = bk.fma(
            c,
            f64::from_bits(0x3950000000000000),
            EXP2_ERR + f64::from_bits(0x3bc0000000000000),
        );
        let ub = s.hi + (s.lo + bk.fma(z.hi, q, z.lo + e));
        let lb = s.hi + (s.lo + bk.fma(z.hi, q, z.lo - e));
        if ub != lb {
            return exp2_accurate(x);
        }
        return to_denormal(lb);
    }
    let aix = ix & 0x7fff_ffff_ffff_ffff;
    // 2^x rounds to 1 to nearest for |x| <= 2^-60
    if aix <= 0x3c30000000000000 {
        return 1.0 + x;
    }
    if aix >= 0x7ff0000000000000 {
        if aix > 0x7ff0000000000000 {
            return x + x; // NaN
        }
        return if (ix >> 63) != 0 { 0.0 } else { x };
    }
    if (ix >> 63) != 0 {
        // x <= -1075: 2^x <= 2^-1075 rounds to 0
        return f64::from_bits(0x18000000000000) * f64::from_bits(0x3c80000000000000);
    }
    if aix >= 0x4090000000000000 {
        // x >= 1024
        let z = std::hint::black_box(f64::from_bits(0x7fe0000000000000));
        return z * z;
    }
    // 1022 < x < 1024: ie can reach 1024, so scale through the exponent bits; the
    // result stays finite.
    let (z, q, ie) = exp2_reduce(x, &bk);
    let ub = z.hi + bk.fma(z.hi, q, z.lo + EXP2_ERR);
    let lb = z.hi + bk.fma(z.hi, q, z.lo - EXP2_ERR);
    if ub != lb {
        return exp2_accurate(x);
    }
    fast_ldexp(lb, ie as i32)
}

#[inline(always)]
fn exp2_gen<B: ExpfBackend>(x: f64, bk: B, special: fn(f64) -> f64) -> f64 {
    let aix = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    // 2^-60 < |x| <= 1022: the result is normal and -1022 <= ie <= 1022, so 2^ie is a
    // normal double. Integers x give exact results, which pass the rounding test.
    if aix.wrapping_sub(0x3c30000000000001) >= 0x408ff00000000000 - 0x3c30000000000000 {
        return special(x);
    }
    let (z, q, ie) = exp2_reduce(x, &bk);
    let ub = z.hi + bk.fma(z.hi, q, z.lo + EXP2_ERR);
    let lb = z.hi + bk.fma(z.hi, q, z.lo - EXP2_ERR);
    if ub != lb {
        return exp2_accurate(x);
    }
    lb * f64::from_bits(((ie + 1023) as u64) << 52)
}

#[cold]
#[inline(never)]
fn exp2_special_gen(x: f64) -> f64 {
    exp2_special(x, GenericExpfBackend {})
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn exp2_special_fma(x: f64) -> f64 {
    use crate::exponents::expf::FmaBackend;
    exp2_special(x, FmaBackend {})
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn exp2_fma_impl(x: f64) -> f64 {
    use crate::exponents::expf::FmaBackend;
    exp2_gen(x, FmaBackend {}, |x| unsafe { exp2_special_fma(x) })
}

/// Computes exp2
///
/// Correctly rounded (to nearest).
pub fn f_exp2(x: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        exp2_gen(x, GenericExpfBackend {}, exp2_special_gen)
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                exp2_fma_impl
            } else {
                fn def_exp2(x: f64) -> f64 {
                    exp2_gen(x, GenericExpfBackend {}, exp2_special_gen)
                }
                def_exp2
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exp2d() {
        // hard cases from the CORE-MATH worst-case list (checked against MPFR)
        for (x, expected) in [
            (0xbfecef4c143b5adf, 0x3fe11930594f1671),
            (0xbf6d5e2e9aa11727, 0x3fefebab433a3ebb),
            (0xbf395a914543eab7, 0x3feffdcdb5e85f4f),
        ] {
            assert_eq!(f_exp2(f64::from_bits(x)).to_bits(), expected, "x = {x:#x}");
        }
        assert_eq!(f_exp2(2.0), 4.0);
        assert_eq!(f_exp2(3.0), 8.0);
        assert_eq!(f_exp2(4.0), 16.0);
        assert_eq!(f_exp2(0.35f64), 1.2745606273192622);
        assert_eq!(f_exp2(-0.6f64), 0.6597539553864471);
        assert_eq!(f_exp2(f64::INFINITY), f64::INFINITY);
        assert_eq!(f_exp2(f64::NEG_INFINITY), 0.);
        assert!(f_exp2(f64::NAN).is_nan());
    }
}
