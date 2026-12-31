/*
 * // Copyright (c) Radzivon Bartoshyk 6/2025. All rights reserved.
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
use crate::exponents::GenericExpfBackend;
use crate::tangent::atan2_core::atan2_fast;

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn atan2_fma(y: f64, x: f64) -> f64 {
    atan2_fast::<_, false>(y, x, &crate::exponents::FmaBackend {})
}

/// Computes atan2(y, x), the angle in radians in `[-π, π]`, rounded to nearest.
///
/// For negative x (including −0), y = ±0 gives ±π.
pub fn f_atan2(y: f64, x: f64) -> f64 {
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        atan2_fast::<_, false>(y, x, &GenericExpfBackend {})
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
                atan2_fma
            } else {
                fn def_atan2(y: f64, x: f64) -> f64 {
                    atan2_fast::<_, false>(y, x, &GenericExpfBackend {})
                }
                def_atan2
            }
        });
        unsafe { q(y, x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_atan2() {
        assert_eq!(
            f_atan2(0.05474853958030223, 0.9999995380640253),
            0.05469396182367716
        );
        assert_eq!(f_atan2(-5., 2.), -1.1902899496825317);
        assert_eq!(f_atan2(2., -5.), 2.761086276477428);
        assert_eq!(
            f_atan2(1.220342145227879E-321, 6.9806238698201653E-309),
            0.00000000000017481849301519772
        );
    }

    #[test]
    fn test_atan2_tiny_angle() {
        // An underflowed angle keeps the sign of y.
        assert_eq!(f_atan2(-1e-300, 1e300).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(f_atan2(-1e-200, 1e200).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(f_atan2(-1e-30, 1e300).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(f_atan2(-5e-324, 2.0).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(f_atan2(1e-300, 1e300).to_bits(), 0);
        // y / x exactly halfway between two subnormals rounds toward zero.
        let y = f64::from_bits(0x0000_1268_8b70_e62b);
        assert_eq!(f_atan2(y, 2.0).to_bits(), 0x0000_0934_45b8_7315);
        assert_eq!(f_atan2(-y, 2.0).to_bits(), 0x8000_0934_45b8_7315);
        assert_eq!(f_atan2(f64::from_bits(3), 2.0).to_bits(), 1);
        assert_eq!(f_atan2(f64::from_bits(1), 2.0).to_bits(), 0);
        let y = f64::from_bits(0x001f_ffff_ffff_ffff);
        assert_eq!(f_atan2(y, 2.0).to_bits(), 0x000f_ffff_ffff_ffff);
        // Exact quotients that are not midpoints are unchanged.
        assert_eq!(f_atan2(f64::from_bits(4), 2.0).to_bits(), 2);
        assert_eq!(
            f_atan2(f64::from_bits(0x0020_0000_0000_0000), 2.0).to_bits(),
            0x0010_0000_0000_0000
        );
    }
    #[test]
    fn test_atan2_small_angles() {
        // these used to fall back to the slow path: the bound was absolute
        assert_eq!(f_atan2(1e-5, 1.5), 6.666666666567902e-6);
        assert_eq!(f_atan2(-3e-10, 1.25), -2.4e-10);
        assert_eq!(f_atan2(2.5e-14, -0.75), 3.14159265358976);
        assert_eq!(f_atan2(7e-3, 0.9), 0.007777620947621898);
        assert_eq!(f_atan2(1e-200, 3e-190), 3.3333333333333335e-11);
    }

    #[test]
    fn test_atan2_out_of_range() {
        // |x| or |y| outside 2^-900..2^991: scaled by a power of two first
        // (references: mpmath, 400 bits)
        let cases: [(u64, u64, u64); 10] = [
            (0x7fefffffffffffff, 0x7fe55c576d815726, 0x3fef6e323f4ee998),
            (0xffeab36d48e1acf0, 0x7fee42d130773b76, 0xbfe722a598d15d3a),
            (0x7fe1ccf385ebc8a0, 0xffec7b1f3cac7433, 0x4004a9f8694c6d6b),
            (0x0008000000000001, 0x000c000000000003, 0x3fe2d0ead6066394),
            (0x8000000000000003, 0x0000000000000005, 0xbfe14b1dd5f90ce1),
            (0x0010000000000001, 0x8000000000007fff, 0x3ff921fb5444ad17),
            (0x00003739a252b281, 0x800e61acf033d1a4, 0x40090343995224ef),
            (0x01a56e1fc2f8f359, 0x03d2b6044942f855, 0x3dc2533fe68fd3d2),
            (0x3ff0000000000000, 0x3c814b37f4b51f71, 0x3ff921fb54442d18),
            (0xc004000000000000, 0x01a56e1fc2f8f359, 0xbff921fb54442d18),
        ];
        for (y, x, r) in cases {
            let (y, x) = (f64::from_bits(y), f64::from_bits(x));
            assert_eq!(f_atan2(y, x).to_bits(), r, "atan2({y:e}, {x:e})");
        }
    }

    #[test]
    fn test_atan2_hard() {
        // CORE-MATH worst cases that neither the fast nor the double-double
        // test can round (references: MPFR)
        let cases: [(u64, u64, u64); 4] = [
            (0x436fa5b2069e4497, 0x4348784542556b94, 0x3ff613ddb7660ca8),
            (0x436aabd698f858c4, 0x43334efbf8aa612d, 0x3ff7b0541130c126),
            (0x43b43a2619d9e519, 0x43414ac1301a468d, 0x3ff906a029d226b6),
            (0x4457756440fde025, 0x434295a207627371, 0x3ff921f4fdc91b5c),
        ];
        for (y, x, r) in cases {
            let (y, x) = (f64::from_bits(y), f64::from_bits(x));
            assert_eq!(f_atan2(y, x).to_bits(), r, "atan2({y:e}, {x:e})");
            assert_eq!(f_atan2(-y, x).to_bits(), r ^ (1 << 63));
        }
    }

    #[test]
    fn test_atan2_special() {
        use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
        let inf = f64::INFINITY;
        assert_eq!(f_atan2(0.0, 0.0).to_bits(), 0);
        assert_eq!(f_atan2(-0.0, 0.0).to_bits(), 1 << 63);
        assert_eq!(f_atan2(0.0, -0.0), PI);
        assert_eq!(f_atan2(-0.0, -0.0), -PI);
        assert_eq!(f_atan2(0.0, -1.0), PI);
        assert_eq!(f_atan2(-0.0, 1.0).to_bits(), 1 << 63);
        assert_eq!(f_atan2(1.0, 0.0), FRAC_PI_2);
        assert_eq!(f_atan2(-1.0, -0.0), -FRAC_PI_2);
        assert_eq!(f_atan2(inf, inf), FRAC_PI_4);
        assert_eq!(f_atan2(-inf, -inf), -3.0 * FRAC_PI_4);
        assert_eq!(f_atan2(1.0, inf).to_bits(), 0);
        assert_eq!(f_atan2(-1.0, -inf), -PI);
        assert_eq!(f_atan2(inf, -1.0), FRAC_PI_2);
        assert_eq!(f_atan2(1.0, 1.0), FRAC_PI_4);
        assert_eq!(f_atan2(-3.0, -3.0), -3.0 * FRAC_PI_4);
        assert!(f_atan2(f64::NAN, 1.0).is_nan());
        assert!(f_atan2(1.0, f64::NAN).is_nan());
    }
}
