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

/// Computes atan(x)/π, rounded to nearest.
///
/// Max ULP 0.5
pub fn f_atanpi(x: f64) -> f64 {
    super::atan_core::atan_impl::<true>(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exponents::GenericExpfBackend;
    use crate::tangent::atan_core::atan_fast;
    use crate::tangent::atan_mp::atan_round;

    #[test]
    fn atanpi_test() {
        assert_eq!(f_atanpi(119895888825197.97), 0.49999999999999734);
        assert_eq!(f_atanpi(1.5610674235815122E-307), 4.969031939254545e-308);
        assert_eq!(f_atanpi(0.00004577636903266291), 0.000014571070806516354);
        assert_eq!(f_atanpi(-0.00004577636903266291), -0.000014571070806516354);
        assert_eq!(f_atanpi(-0.4577636903266291), -0.13664770469904508);
        assert_eq!(f_atanpi(0.9876636903266291), 0.24802445507819193);
    }

    #[test]
    fn special_values() {
        for (x, y) in [
            (0.0, 0.0),
            (1.0, 0.25),
            (f64::MAX, 0.5),
            (f64::INFINITY, 0.5),
        ] {
            assert_eq!(f_atanpi(x).to_bits(), f64::to_bits(y));
            assert_eq!(f_atanpi(-x).to_bits(), (-y).to_bits());
        }
        assert!(f_atanpi(f64::NAN).is_nan());
        assert!(f_atanpi(f64::from_bits(0xfff0_0000_0000_0001)).is_nan());
    }

    #[test]
    fn rounding_boundaries() {
        // MPFR atanpi rounded directly to binary64, including underflow.
        // Cover the first normal result, the fixed-point cutoff, hard
        // midpoints on both sides of 1 and the first result equal to 1/2.
        let cases = [
            (1, 0),
            (2, 1),
            (0x0000c2bbe762a55c, 0x00003dfc5a9545a2),
            (0x0015cba89af1f855, 0x0006f00f7cd3a40b),
            (0x002921fb54442d17, 0x000fffffffffffff),
            (0x002921fb54442d18, 0x0010000000000000),
            (0x3c8fffffffffffff, 0x3c745f306dc9c882),
            (0x3c90000000000000, 0x3c745f306dc9c883),
            (0x3c959af9a1194efe, 0x3c7b824198b94a89),
            (0x3d3932ddaeecdabe, 0x3d200abfb23406c5),
            (0x3d58ddcd3207fe60, 0x3d3fa930b4eb436c),
            (0x3db09df162e4049c, 0x3d952849d0b1e523),
            (0x3fefffffffffffff, 0x3fcfffffffffffff),
            (0x3ff55dc826702aee, 0x3fd2e7e37f46f81a),
            (0x4317483758e69c03, 0x3fdffffffffffffc),
            (0x43445f306dc9c882, 0x3fdfffffffffffff),
            (0x43445f306dc9c883, 0x3fe0000000000000),
        ];
        for (input, expected) in cases {
            // Force the final comparison on both sides of the exact result.
            if input >= 0x3c90_0000_0000_0000 {
                for lower in [expected - 1, expected] {
                    let y = atan_round(f64::from_bits(input), f64::from_bits(lower), true);
                    assert_eq!(y.to_bits(), expected);
                }
            }
            for sign in [0, 1 << 63] {
                let x = f64::from_bits(input | sign);
                assert_eq!(f_atanpi(x).to_bits(), expected | sign, "atanpi({x:e})");
                let portable = atan_fast::<_, true>(x, &GenericExpfBackend {});
                assert_eq!(portable.to_bits(), expected | sign, "atanpi({x:e})");
            }
        }
    }
}
