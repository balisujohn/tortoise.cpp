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
use super::inverf::inverf_core;

/// Inverse complementary error function.
///
/// ulp 0.5
pub fn f_erfcinv(x: f64) -> f64 {
    if x.to_bits() >= 2f64.to_bits() || x == 0. {
        if x == 0. {
            return f64::INFINITY;
        }
        if x == 2. {
            return f64::NEG_INFINITY;
        }
        return f64::NAN;
    }
    // erfcinv(2-x) = -erfcinv(x), with an exact subtraction for x>1.
    if x > 1. {
        -inverf_core::<true>(2. - x)
    } else if x == 1. {
        0.
    } else {
        inverf_core::<true>(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_boundaries() {
        for (input, expected) in [
            (0x0000_0000_0000_3bbe, 0x403b_092a_6363_7e56),
            (0x0016_6e12_15bc_e388, 0x403a_8972_33af_ac64),
            (0x2895_3326_5822_555b, 0x402f_f9bf_ec5a_ed92),
            (0x3c7a_2d1b_cfc6_7e64, 0x4017_fb7c_b608_a05a),
            (0x3ef8_7521_7fd7_1db0, 0x4007_ee51_0f8d_d00f),
            (0x3fde_b2a0_8d5f_8b00, 0x3fdf_fd28_9c8c_78f3),
            (0x3fef_8001_663f_ba24, 0x3f8c_5c1f_fd09_8435),
            (0x3fef_ae14_7ae1_6a4c, 0x3f82_2680_c945_0241),
            (0x3ff0_28f5_c28f_5c29, 0xbf82_2680_c94c_add9),
        ] {
            let x = f64::from_bits(input);
            assert_eq!(f_erfcinv(x).to_bits(), expected, "{x:?}");
        }
        assert_eq!(f_erfcinv(0.), f64::INFINITY);
        assert_eq!(f_erfcinv(-0.), f64::INFINITY);
        assert_eq!(f_erfcinv(1.).to_bits(), 0);
        assert_eq!(f_erfcinv(2.), f64::NEG_INFINITY);
    }

    #[test]
    fn test_inverfc() {
        assert_eq!(f_erfcinv(0.12), 1.0993909519492193);
        assert_eq!(f_erfcinv(1.0000000000027623e-13), 5.261512368864527);
        assert_eq!(f_erfcinv(1.0001200000182189), -0.00010634724760131264);
        assert_eq!(f_erfcinv(0.7001200000182189), 0.2723481758403576);
        assert_eq!(f_erfcinv(1.5231200000182189), -0.502985998867995);
        assert_eq!(f_erfcinv(1.99545434324323243), -2.0064739778442213);
        assert_eq!(f_erfcinv(1.), 0.);
        // Once misrounded
        assert_eq!(f_erfcinv(0.7439836074340174), 0.23092876947816485);
        assert_eq!(f_erfcinv(1.2358568287556122), -0.2121635386982157);
        assert_eq!(f_erfcinv(0.9320508408719219), 0.060291348740468945);
        assert_eq!(f_erfcinv(1.0089851180418878), -0.007963021844877606);
        assert!(f_erfcinv(2.05).is_nan());
        assert!(f_erfcinv(-0.01).is_nan());
        assert!(f_erfcinv(f64::NAN).is_nan());
        assert!(f_erfcinv(f64::NEG_INFINITY).is_nan());
        assert!(f_erfcinv(f64::INFINITY).is_nan());
    }

    #[test]
    fn test_inverfc_tail() {
        assert_eq!(f_erfcinv(1e-20), 6.601580622355143);
        assert_eq!(f_erfcinv(1e-30), 8.148616223169865);
        assert_eq!(f_erfcinv(1e-80), 13.454826697932685);
        assert_eq!(f_erfcinv(1e-300), 26.209469960516124);
        assert_eq!(f_erfcinv(f64::from_bits(1)), 27.21329321081295);
    }
}
