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
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, mulhi_u128};
use crate::sincospi::{GenSinCosPiBackend, PI, SinCosPiBackend, refine_wide, unrounded_sine};

// See notes/sincpi_bounds.py for the cutoffs and error bounds.
// Carry the wide numerator through the division. Rounding sinpi or even
// the two-word quotient first can lose the side of a rounding midpoint.
#[cold]
#[inline(never)]
fn refine(x: f64) -> f64 {
    // INV_PI = RN(2^129 / pi). Taking the high product divides by
    // 2^128, so the scaled numerator has exponent sine.exponent - 1.
    const INV_PI: u128 = 0xa2f9_836e_4e44_1529_fc27_57d1_f534_ddc1;
    let sine = refine_wide(x, false);
    let n = mulhi_u128(sine.mantissa, INV_PI);

    // x = m * 2^e is positive and normal. Since n >= 2^126, n/m
    // has at least 74 significant bits. Preserve a nonzero remainder
    // in the sticky bit for the final rounding to 53 bits.
    let m = ((x.to_bits() & ((1 << 52) - 1)) | (1 << 52)) as u128;
    let e = (x.to_bits() >> 52) as i16 - 1075;
    let q = n / m;
    let sticky = u128::from(n % m != 0);
    DyadicFloat128::new(sine.sign, sine.exponent - 1 - e, q | sticky).fast_as_f64()
}

#[inline(always)]
fn rounded(x: f64, hi: f64, lo: f64, err: f64) -> f64 {
    let lower = hi + (lo - err);
    let upper = hi + (lo + err);
    if lower == upper { lower } else { refine(x) }
}

#[inline(always)]
fn small<B: SinCosPiBackend>(x: f64, b: &B) -> f64 {
    // |x| <= 9/256. Taylor through x^10, keeping the leading 1 separate.
    // The remainder and all rounding up to the endpoints cost less than
    // 8.51u*x^2 for u = 2^-53, including the unfused case.
    static C: crate::common::Opq<[f64; 5]> = crate::common::Opq([
        f64::from_bits(0xbffa_51a6_6253_07d3),
        f64::from_bits(0x3fe9_f9cb_402b_c46c),
        f64::from_bits(0xbfc8_6a8e_4720_db67),
        f64::from_bits(0x3f9a_c680_5cf3_50a6),
        f64::from_bits(0xbf63_3816_aa46_07ab),
    ]);
    let a = crate::common::opaque_consts(&C);
    let z = x * x;
    let w = z * z;
    let p = b.fma(
        w,
        b.fma(w, a[4], b.fma(z, a[3], a[2])),
        b.fma(z, a[1], a[0]),
    );
    rounded(x, 1., z * p, z * f64::from_bits(0x3cd2_0000_0000_0000)) // 9u
}

// At a half-integer or very close to an integer only the quotient
// and the cubic correction contribute to the rounding uncertainty.
#[inline(always)]
fn rounded_axis(x: f64, r: DoubleDouble) -> f64 {
    rounded(
        x,
        r.hi,
        r.lo,
        r.hi.abs() * f64::from_bits(0x39f0_0000_0000_0000),
    ) // 2^-96
}

// For x = n + y with nonzero integer n, cancel pi before dividing.
// sin(pi*x)/pi = (-1)^n * y * (1 - pi^2*y^2/6 + O(y^4)).
// At |y| <= 2^-27 the omitted term is below 2^-108 relative to y.
#[inline(always)]
fn near_integer<B: SinCosPiBackend>(x: f64, y: f64, b: &B) -> DoubleDouble {
    let correction = f64::from_bits(0xbffa_51a6_6253_07d3) * y * (y * y);
    b.div(DoubleDouble::new(correction, y), DoubleDouble::new(0., x))
}

#[inline(always)]
fn run<B: SinCosPiBackend>(input: f64, b: B) -> f64 {
    // sincpi is even except for the signed zero at nonzero integers.
    let x = input.abs();
    let ax = x.to_bits();
    if ax <= 0x3fa2_0000_0000_0000 {
        // Last magnitude rounding to 1.
        if ax <= 0x3e38_f346_b4c3_05be {
            return 1.;
        }
        return small(x, &b);
    }
    // Every finite |x| >= 2^52 is integral.
    if ax >= 0x4330_0000_0000_0000 {
        if !x.is_finite() {
            return f64::NAN;
        }
        return 0f64.copysign(input);
    }
    // x = k/64 + y exactly, |y| <= 1/128. The low seven bits of k
    // identify the table entry and the parity of the integer part.
    let (y, k) = b.arg_reduce_pi_64_even(x);
    let k = k as u64;
    if (y.abs() <= f64::from_bits(0x3e40_0000_0000_0000)) & (k & 31 == 0) {
        let sign = if k & 64 == 0 { 1. } else { -1. };
        if k & 32 == 0 {
            if y == 0. {
                return 0f64.copysign(input);
            }
            let r = near_integer(x, sign * y, &b);
            return rounded_axis(x, r);
        }
        if y == 0. {
            // At a half-integer the numerator is exactly +1 or -1.
            let r = b.div(DoubleDouble::new(0., sign), b.quick_mult_f64(PI, x));
            return rounded_axis(x, r);
        }
    }
    let den = b.quick_mult_f64(PI, x);
    let z = y * y;
    let (n, weight) = unrounded_sine(k, y, z, &b);
    let r = b.div(n, den);
    // Scale 2^-65 + (64u or 80u)*y^2 by weight/(pi*x). At an
    // integer table index the error decreases with the residual |y|.
    let factor = if B::HAS_FMA {
        f64::from_bits(0x3d00_0000_0000_0000)
    } else {
        f64::from_bits(0x3d04_0000_0000_0000)
    };
    let err = weight * b.fma(z, factor, f64::from_bits(0x3be0_0000_0000_0000)) * (1. / den.hi);
    rounded(x, r.hi, r.lo, err)
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn fused(x: f64) -> f64 {
    run(x, crate::sincospi::FmaSinCosPiBackend {})
}

/// Computes the normalized sinc, sin(πx)/(πx), with sincpi(±0) = 1.
/// Nonzero integers return zero with the sign of x.
///
/// Max ULP 0.5
pub fn f_sincpi(x: f64) -> f64 {
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        static KERNEL: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        fn generic(x: f64) -> f64 {
            run(x, GenSinCosPiBackend {})
        }
        let f = KERNEL.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                fused
            } else {
                generic
            }
        });
        // SAFETY: the specialized kernel requires both detected features.
        unsafe { f(x) }
    }
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    run(x, GenSinCosPiBackend {})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sincpi_rounding() {
        // Directed MPFR enclosures. The previous double-double retry
        // landed exactly halfway on the five small and three large cases.
        for (bits, expected) in [
            (0x3e38_f346_b4c3_05be, 0x3ff0_0000_0000_0000),
            (0x3e38_f346_b4c3_05bf, 0x3fef_ffff_ffff_ffff),
            (0x3e59_b7da_85c6_0838, 0x3fef_ffff_ffff_fff7),
            (0x3e76_37ca_d725_b6e0, 0x3fef_ffff_ffff_ff9b),
            (0x3ee9_a99b_dccb_f572, 0x3fef_ffff_ffde_259f),
            (0x3f25_b6bf_7353_4091, 0x3fef_ffff_e7c3_6b21),
            (0x42f2_1118_a85e_f8f1, 0xbcac_2855_b0f3_3393),
            (0x42fe_995d_b82a_6a91, 0xbca0_a00e_4299_c683),
            (0x42ff_4942_c49c_7231, 0xbca0_4296_3122_4673),
            // The cutoff on each side of 1 and its immediate neighbors.
            (0x3fef_ffff_fbff_ffff, 0x3e40_0000_0600_0001),
            (0x3fef_ffff_fc00_0000, 0x3e40_0000_0200_0000),
            (0x3fef_ffff_fc00_0001, 0x3e3f_ffff_fbff_fffe),
            (0x3ff0_0000_01ff_ffff, 0xbe3f_ffff_ec00_0004),
            (0x3ff0_0000_0200_0000, 0xbe3f_ffff_fc00_0000),
            (0x3ff0_0000_0200_0001, 0xbe40_0000_05ff_fffe),
            (0x432f_ffff_ffff_ffff, 0xbc94_5f30_6dc9_c883),
        ] {
            let x = f64::from_bits(bits);
            assert_eq!(f_sincpi(x).to_bits(), expected, "x = {x:e}");
            assert_eq!(f_sincpi(-x).to_bits(), expected, "x = -{x:e}");
        }
    }

    #[test]
    fn test_sincpi_axes() {
        for x in [0., -0., f64::from_bits(1), -f64::from_bits(1)] {
            assert_eq!(f_sincpi(x), 1.);
        }
        for x in [1., 2., 3., 4503599627370495., 4503599627370496., f64::MAX] {
            assert_eq!(f_sincpi(x).to_bits(), 0);
            assert_eq!(f_sincpi(-x).to_bits(), (-0f64).to_bits());
        }
        for x in [0.5, -0.5] {
            assert_eq!(f_sincpi(x), std::f64::consts::FRAC_2_PI);
        }
    }

    #[test]
    fn test_sincpi_zero() {
        assert_eq!(f_sincpi(2.2204460492503131e-24), 1.0);
        assert_eq!(f_sincpi(f64::EPSILON), 1.0);
        assert_eq!(f_sincpi(0.007080019335262543), 0.9999175469662566);
        assert_eq!(f_sincpi(0.05468860710998057), 0.9950875152844804);
        assert_eq!(f_sincpi(0.5231231231), 0.6068750737806441);
        // |x| <= 0.035, the result is within 0.0003 ulp of a rounding boundary
        assert_eq!(f_sincpi(0.026078815885133697), 0.9988816481172035);
        assert_eq!(f_sincpi(0.021820945358646426), 0.9992169426491457);
        assert_eq!(f_sincpi(-0.011505957620193928), 0.999782246240176);
        assert!(f_sincpi(f64::INFINITY).is_nan());
        assert!(f_sincpi(f64::NEG_INFINITY).is_nan());
        assert!(f_sincpi(f64::NAN).is_nan());
    }
}
