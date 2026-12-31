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
use crate::exponents::{EXP_SHIFT, exp2_table, rational128_exp10};

/// 10^x = 2^ie * z * 10^dx (see exp2_table) ~ 2^ie * (z.hi + z.hi*q + z.lo) with
/// q ~ 10^dx - 1, |q| < 2^-15.5.
#[inline(always)]
pub(crate) fn exp10_reduce<B: ExpfBackend>(x: f64, bk: &B) -> (DoubleDouble, f64, i64) {
    static OPQ_K: crate::common::Opq<[f64; 7]> = crate::common::Opq([
        f64::from_bits(0x40ea934f0979a371),
        f64::from_bits(0x3ef3441350000000),
        f64::from_bits(0x3d23ef3fde623e25),
        f64::from_bits(0x4000470591dfbd0e),
        f64::from_bits(0x40053524c73e9d27),
        f64::from_bits(0xbcaf48ad494ea3e9),
        f64::from_bits(0x40026bb1bbb55516),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    // k = round(x*S) (without FMA, x*S is rounded first, by at most 2^-29)
    let kd = bk.fma(x, opq_k[0], EXP_SHIFT);
    let (ie, z) = exp2_table(kd, bk);
    let t = kd - EXP_SHIFT;
    // log10(2)/2^14 = L10HI + L10LO + O(2^-98.3). L10HI has 28 bits and |t| < 2^23, so
    // t*L10HI and x - t*L10HI are exact, with or without FMA; |dx| < 2^-15.7.
    let dx = bk.fma(t, -opq_k[1], x);
    let dx = bk.fma(t, -opq_k[2], dx);
    // 10^dx - 1 = (C1HI + C1LO)*dx + dx^2*(C2 + C3*dx) within 2^-67.7 for
    // |dx| <= log10(2)/2^15, where C1HI + C1LO is log(10) within 2^-106 (Sollya).
    let r = bk.fma(dx, opq_k[3], opq_k[4]);
    let w = bk.fma(dx * dx, r, dx * opq_k[5]);
    (z, bk.fma(dx, opq_k[6], w), ie)
}

/// As EXP2_ERR for exp2, plus the error of dx (rounding 2^-70.7, log10(2) split
/// 2^23*2^-98.3), times log(10) and z.hi: 1.15. Total 9.0, so EXP10_ERR = 10*2^-68.
const EXP10_ERR: f64 = f64::from_bits(0x3be4000000000000);

#[cold]
#[inline(never)]
fn exp10_accurate(x: f64) -> f64 {
    // 10^23 = 5^23*2^23, with 5^23 odd and of 54 bits, is the only midpoint among the
    // values of 10^x (10^x is a dyadic number only for integers x >= 0): it rounds to
    // even, which no approximation can decide.
    if x == 23.0 {
        return f64::from_bits(0x44b52d02c7e14af6);
    }
    rational128_exp10(x).fast_as_f64()
}

/// |x| <= 2^-56, |x| > 307.65 (subnormal results, results near overflow,
/// over/underflow), infinities and NaN.
#[inline(always)]
fn exp10_special<B: ExpfBackend>(x: f64, bk: B) -> f64 {
    let ix = x.to_bits();
    if ix.wrapping_sub(0xc0733a7146f72a42) < 0xc07439b746e36b53 - 0xc0733a7146f72a42 {
        // log10(2^-1075) < x < log10(2^-1022): subnormal result, as for exp. With
        // c = 2^(-1022-ie), which scales to 2^-1022, c + 10^x/2^ie rounds at the
        // subnormal ulp, and clearing the exponent of the sum leaves the subnormal
        // result. Here 10^x/2^ie < c.
        let (z, q, ie) = exp10_reduce(x, &bk);
        let c = f64::from_bits(((1 - ie) as u64) << 52);
        let s = DoubleDouble::from_exact_add(c, z.hi);
        // s.lo + lo is rounded within 2^-53*(c*2^-53 + 2^-14): add that to the bound.
        let e = bk.fma(
            c,
            f64::from_bits(0x3950000000000000),
            EXP10_ERR + f64::from_bits(0x3bc0000000000000),
        );
        let ub = s.hi + (s.lo + bk.fma(z.hi, q, z.lo + e));
        let lb = s.hi + (s.lo + bk.fma(z.hi, q, z.lo - e));
        if ub != lb {
            return exp10_accurate(x);
        }
        return to_denormal(lb);
    }
    let aix = ix & 0x7fff_ffff_ffff_ffff;
    // 10^x rounds to 1 to nearest for |x| <= 2^-56 (< 2^-54/log(10))
    if aix <= 0x3c70000000000000 {
        return 1.0 + x;
    }
    if aix >= 0x7ff0000000000000 {
        if aix > 0x7ff0000000000000 {
            return x + x; // NaN
        }
        return if (ix >> 63) != 0 { 0.0 } else { x };
    }
    if (ix >> 63) != 0 {
        // x <= log10(2^-1075): rounds to 0
        return f64::from_bits(0x18000000000000) * f64::from_bits(0x3c80000000000000);
    }
    if aix >= 0x40734413509f79ff {
        // 10^x >= DBL_MAX + ulp/2
        let z = std::hint::black_box(f64::from_bits(0x7fe0000000000000));
        return z * z;
    }
    // log10(2^1022) <= x < log10(2^1024): ie can reach 1024, so scale through the
    // exponent bits; the result stays finite.
    let (z, q, ie) = exp10_reduce(x, &bk);
    let ub = z.hi + bk.fma(z.hi, q, z.lo + EXP10_ERR);
    let lb = z.hi + bk.fma(z.hi, q, z.lo - EXP10_ERR);
    if ub != lb {
        return exp10_accurate(x);
    }
    fast_ldexp(lb, ie as i32)
}

#[inline(always)]
fn exp10_gen<B: ExpfBackend>(x: f64, bk: B, special: fn(f64) -> f64) -> f64 {
    let aix = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    // 2^-56 < |x| <= 307.6526555685887, the largest double below log10(2^1022): the
    // result is normal and -1022 <= ie <= 1022, so 2^ie is a normal double. Exact
    // results (10^n for 0 <= n <= 22) lie on doubles, away from rounding boundaries.
    if aix.wrapping_sub(0x3c70000000000001) >= 0x40733a7146f72a41 - 0x3c70000000000000 {
        return special(x);
    }
    let (z, q, ie) = exp10_reduce(x, &bk);
    let ub = z.hi + bk.fma(z.hi, q, z.lo + EXP10_ERR);
    let lb = z.hi + bk.fma(z.hi, q, z.lo - EXP10_ERR);
    if ub != lb {
        return exp10_accurate(x);
    }
    lb * f64::from_bits(((ie + 1023) as u64) << 52)
}

#[cold]
#[inline(never)]
fn exp10_special_gen(x: f64) -> f64 {
    exp10_special(x, GenericExpfBackend {})
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn exp10_special_fma(x: f64) -> f64 {
    use crate::exponents::expf::FmaBackend;
    exp10_special(x, FmaBackend {})
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn exp10_fma_impl(x: f64) -> f64 {
    use crate::exponents::expf::FmaBackend;
    exp10_gen(x, FmaBackend {}, |x| unsafe { exp10_special_fma(x) })
}

/// Computes exp10
///
/// Correctly rounded (to nearest).
pub fn f_exp10(x: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        exp10_gen(x, GenericExpfBackend {}, exp10_special_gen)
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                exp10_fma_impl
            } else {
                fn def_exp10(x: f64) -> f64 {
                    exp10_gen(x, GenericExpfBackend {}, exp10_special_gen)
                }
                def_exp10
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exp10f() {
        // hard cases from the CORE-MATH worst-case list (checked against MPFR)
        for (x, expected) in [
            (0x3fd12e02aa997af2, 0x3ffdafa4a686c17f),
            (0x3f57c3ddd23ac8ca, 0x3ff00db40291e4f5),
            (0xbf0485426a688467, 0x3fefff4301df6b37),
        ] {
            assert_eq!(f_exp10(f64::from_bits(x)).to_bits(), expected, "x = {x:#x}");
        }
        assert_eq!(f_exp10(-3.370739843267434), 0.00042585343701025656);
        assert_eq!(f_exp10(1.), 10.0);
        assert_eq!(f_exp10(2.), 100.0);
        assert_eq!(f_exp10(3.), 1000.0);
        assert_eq!(f_exp10(4.), 10000.0);
        assert_eq!(f_exp10(5.), 100000.0);
        assert_eq!(f_exp10(6.), 1000000.0);
        assert_eq!(f_exp10(7.), 10000000.0);
        assert_eq!(f_exp10(f64::INFINITY), f64::INFINITY);
        assert_eq!(f_exp10(f64::NEG_INFINITY), 0.);
        assert!(f_exp10(f64::NAN).is_nan());
        // exact results, and 10^23, a midpoint rounding to even
        let mut p = 1.0;
        for n in 0..=22 {
            assert_eq!(f_exp10(n as f64), p);
            p *= 10.0;
        }
        assert_eq!(f_exp10(23.0).to_bits(), 0x44b52d02c7e14af6);
        // overflow threshold, and around log10(2^1022) where the hot path ends
        assert!(f_exp10(f64::from_bits(0x40734413509f79fe)).is_finite());
        assert_eq!(f_exp10(f64::from_bits(0x40734413509f79ff)), f64::INFINITY);
        for b in [
            0x40733a7146f72a40u64,
            0x40733a7146f72a41,
            0x40733a7146f72a42,
        ] {
            let x = f64::from_bits(b);
            let r = f_exp10(x);
            assert!(r > 4.4e307 && r < 4.5e307, "x = {x}");
        }
        assert_eq!(
            rational128_exp10(23.0).fast_as_f64().to_bits() & !1,
            0x44b52d02c7e14af6
        );
        for (x, expected) in [
            (f64::from_bits(0xc073_3a71_46f7_2a42), 0x000f_ffff_ffff_ffe3),
            (-308.0, 0x0007_30d6_7819_e8d2),
            (-310.0, 0x0000_1268_8b70_e62b),
            (-315.0, 0x0000_0000_0c10_69cd),
            (-320.0, 0x0000_0000_0000_07e8),
            (-323.0, 0x0000_0000_0000_0002),
            (f64::from_bits(0xc074_39b7_46e3_6b52), 0x0000_0000_0000_0001),
            (-324.0, 0x0000_0000_0000_0000),
        ] {
            assert_eq!(f_exp10(x).to_bits(), expected);
            assert_eq!(
                exp10_gen(x, GenericExpfBackend {}, exp10_special_gen).to_bits(),
                expected
            );
        }
    }
}
