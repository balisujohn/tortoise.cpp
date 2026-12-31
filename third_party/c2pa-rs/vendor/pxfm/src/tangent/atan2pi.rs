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
use crate::exponents::GenericExpfBackend;
use crate::tangent::atan2_core::atan2_fast;

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn atan2pi_fma(y: f64, x: f64) -> f64 {
    atan2_fast::<_, true>(y, x, &crate::exponents::FmaBackend {})
}

/// Computes atan2(y, x) / π in half-turns in `[-1, 1]`, rounded to nearest.
///
/// For negative x (including −0), y = ±0 gives ±1.
pub fn f_atan2pi(y: f64, x: f64) -> f64 {
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        atan2_fast::<_, true>(y, x, &GenericExpfBackend {})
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
                atan2pi_fma
            } else {
                fn def_atan2pi(y: f64, x: f64) -> f64 {
                    atan2_fast::<_, true>(y, x, &GenericExpfBackend {})
                }
                def_atan2pi
            }
        });
        unsafe { q(y, x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_atan2pi_tiny_angle_sign() {
        assert_eq!(f_atan2pi(-1e-300, 1e300).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(f_atan2pi(-1e-200, 1e200).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(f_atan2pi(-1e-30, 1e300).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(f_atan2pi(-5e-324, 2.0).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(f_atan2pi(1e-300, 1e300).to_bits(), 0);
    }

    #[test]
    fn test_atan2pi() {
        assert_eq!(
            f_atan2pi(-0.000000000000010659658919444194, 2088960.4374061823),
            -0.0000000000000000000016242886924270424
        );
        assert_eq!(f_atan2pi(-3.9999999981625933, 0.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003577142133480227), -0.5);
        assert_eq!(f_atan2pi(0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000472842255026406,
            0.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000008045886150098693
        ),1.8706499392673612e-162);
        assert_eq!(f_atan2pi(0.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000002670088630208647,
                             2.0000019071157054
        ), 4.249573987697093e-307);
        assert_eq!(f_atan2pi(-5., 2.), -0.3788810584091566);
        assert_eq!(f_atan2pi(2., -5.), 0.8788810584091566);
    }
    #[test]
    fn test_atan2pi_small_angles() {
        // these used to fall back to the slow path: the bound was absolute
        assert_eq!(f_atan2pi(1e-5, 1.5), 2.1220659078605e-6);
        assert_eq!(f_atan2pi(-3e-10, 1.25), -7.639437268410976e-11);
        assert_eq!(f_atan2pi(2.5e-14, -0.75), 0.9999999999999893);
        assert_eq!(f_atan2pi(7e-3, 0.9), 0.0024756936386181928);
        assert_eq!(f_atan2pi(1e-200, 3e-190), 1.0610329539459689e-11);
    }

    #[test]
    fn test_atan2pi_out_of_range() {
        // |x| or |y| outside 2^-900..2^991: scaled by a power of two first
        // (references: mpmath, 400 bits)
        let cases: [(u64, u64, u64); 10] = [
            (0x7fefffffffffffff, 0x7fe55c576d815726, 0x3fd4025e1dde2f7f),
            (0xffeab36d48e1acf0, 0x7fee42d130773b76, 0xbfcd74f2bcf1a765),
            (0x7fe1ccf385ebc8a0, 0xffec7b1f3cac7433, 0x3fea4f66424480f8),
            (0x0008000000000001, 0x000c000000000003, 0x3fc7f516f1bbd0a0),
            (0x8000000000000003, 0x0000000000000005, 0xbfc604c7a4a11c61),
            (0x0010000000000001, 0x8000000000007fff, 0x3fe000000000517c),
            (0x00003739a252b281, 0x800e61acf033d1a4, 0x3fefd8e3967180d7),
            (0x01a56e1fc2f8f359, 0x03d2b6044942f855, 0x3da75515a31ab13b),
            (0x3ff0000000000000, 0x3c814b37f4b51f71, 0x3fe0000000000000),
            (0xc004000000000000, 0x01a56e1fc2f8f359, 0xbfe0000000000000),
        ];
        for (y, x, r) in cases {
            let (y, x) = (f64::from_bits(y), f64::from_bits(x));
            assert_eq!(f_atan2pi(y, x).to_bits(), r, "atan2pi({y:e}, {x:e})");
        }
    }

    #[test]
    fn test_atan2pi_hard() {
        // CORE-MATH worst cases that neither the fast nor the double-double
        // test can round (references: MPFR)
        let cases: [(u64, u64, u64); 4] = [
            (0x434b4ede9b9ec864, 0xc332ea18ac06ced9, 0x3fe36557cf4c4f4d),
            (0x448a45f854d5b62a, 0xc33922693b7d2a34, 0x3fe000004df47ac5),
            (0x42a050fc84b8c330, 0xc31d35ed83bcb81c, 0x3feff49ef1332128),
            (0x4440b51da2510b25, 0xc33bacfa07f774c0, 0x3fe000086fb860f8),
        ];
        for (y, x, r) in cases {
            let (y, x) = (f64::from_bits(y), f64::from_bits(x));
            assert_eq!(f_atan2pi(y, x).to_bits(), r, "atan2pi({y:e}, {x:e})");
            assert_eq!(f_atan2pi(-y, x).to_bits(), r ^ (1 << 63));
        }
    }

    #[test]
    fn test_atan2pi_exact() {
        let inf = f64::INFINITY;
        for v in [1e-300, 1.0, 3.0, 1e300, f64::MAX] {
            assert_eq!(f_atan2pi(v, v), 0.25);
            assert_eq!(f_atan2pi(-v, v), -0.25);
            assert_eq!(f_atan2pi(v, -v), 0.75);
            assert_eq!(f_atan2pi(-v, -v), -0.75);
        }
        assert_eq!(f_atan2pi(0.0, 0.0).to_bits(), 0);
        assert_eq!(f_atan2pi(-0.0, -0.0), -1.0);
        assert_eq!(f_atan2pi(0.0, -2.0), 1.0);
        assert_eq!(f_atan2pi(2.0, 0.0), 0.5);
        assert_eq!(f_atan2pi(-2.0, -0.0), -0.5);
        assert_eq!(f_atan2pi(inf, inf), 0.25);
        assert_eq!(f_atan2pi(inf, -inf), 0.75);
        assert_eq!(f_atan2pi(-1.0, inf).to_bits(), 1 << 63);
        assert_eq!(f_atan2pi(1.0, -inf), 1.0);
        assert_eq!(f_atan2pi(-inf, 5.0), -0.5);
        assert!(f_atan2pi(f64::NAN, 1.0).is_nan());
    }
}
