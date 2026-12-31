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

/// Computes the inverse tangent in radians, rounded to nearest.
///
/// ULP 0.5
pub fn f_atan(x: f64) -> f64 {
    super::atan_core::atan_impl::<false>(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exponents::GenericExpfBackend;
    use crate::tangent::atan_core::atan_fast;
    use crate::tangent::atan_mp::atan_round;

    #[test]
    fn atan_test() {
        assert_eq!(f_atan(7.7877585082074305E-308), 7.78775850820743e-308);
        assert_eq!(f_atan(0.0), 0.0);
        assert_eq!(f_atan(1.0), 0.7853981633974483096156608458198);
        assert_eq!(f_atan(35.9), 1.542948374599341097473183563168947);
        assert_eq!(f_atan(-35.9), -1.542948374599341097473183563168947);
        assert_eq!(f_atan(f64::INFINITY), 1.5707963267948966);
    }

    #[test]
    fn special_values() {
        for x in [0.0, f64::from_bits(1), f64::MIN_POSITIVE] {
            assert_eq!(f_atan(x).to_bits(), x.to_bits());
            assert_eq!(f_atan(-x).to_bits(), (-x).to_bits());
        }
        for x in [f64::MAX, f64::INFINITY] {
            assert_eq!(f_atan(x), core::f64::consts::FRAC_PI_2);
            assert_eq!(f_atan(-x), -core::f64::consts::FRAC_PI_2);
        }
        assert!(f_atan(f64::NAN).is_nan());
        assert!(f_atan(f64::from_bits(0xfff0_0000_0000_0001)).is_nan());
    }

    #[test]
    fn rounding_boundaries() {
        // MPFR rounded directly to 53 bits. These include both sides of
        // the first change from x, hard interior midpoints, and the last
        // change before the result saturates at pi/2.
        let cases = [
            (0x3e4d12ed0af1a27f, 0x3e4d12ed0af1a27f),
            (0x3e4d12ed0af1a280, 0x3e4d12ed0af1a27f),
            (0x3e60a402fcc79299, 0x3e60a402fcc79297),
            (0x3e6c74847a112b6a, 0x3e6c74847a112b63),
            (0x3ea3bebec4b14d98, 0x3ea3bebec4b14b17),
            (0x3f92b610f9892a6d, 0x3f92b588861a089a),
            (0x3facced5cdeb5bbf, 0x3facc71146767a82),
            (0x3fec9a1386541949, 0x3fe7571c57d317a5),
            (0x402257598c10d197, 0x3ff76518559e4c65),
            (0x42e7832b157bce0f, 0x3ff921fb54442d03),
            (0x43349ff16b9c1e3e, 0x3ff921fb54442d17),
            (0x43349ff16b9c1e3f, 0x3ff921fb54442d18),
        ];
        for (input, expected) in cases {
            // Force the final comparison on both sides of the exact result.
            for lower in [expected - 1, expected] {
                let y = atan_round(f64::from_bits(input), f64::from_bits(lower), false);
                assert_eq!(y.to_bits(), expected);
            }
            for sign in [0, 1 << 63] {
                let x = f64::from_bits(input | sign);
                assert_eq!(f_atan(x).to_bits(), expected | sign, "atan({x:e})");
                // Also exercise the portable arithmetic on x86 with FMA.
                let portable = atan_fast::<_, false>(x, &GenericExpfBackend {});
                assert_eq!(portable.to_bits(), expected | sign, "atan({x:e})");
            }
        }
    }
}
