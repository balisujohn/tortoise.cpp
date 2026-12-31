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

/// Computes the polar angle of (x, y) in half-turns, in the range `[-1, 1]`.
///
/// Rounded to nearest, with a maximum error of 0.5 ULP.
pub fn f_atan2pif(y: f32, x: f32) -> f32 {
    super::atan2f_core::atan2f_impl::<true>(y, x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tangent::atan_mp::atan2f_round;
    #[test]
    fn test_atan2pif() {
        assert_eq!(f_atan2pif(0.32131, 0.987565), 0.10012555);
        assert_eq!(f_atan2pif(532.32131, 12.987565), 0.49223542);
        assert_eq!(f_atan2pif(-754.32131, 12.987565), -0.494520042);
    }

    #[test]
    fn test_atan2pif_hard() {
        // Near-midpoint and subnormal cases checked with MPFR and mpmath.
        let cases: &[(u32, u32, u32)] = &[
            (0x05ec41f9, 0x4b0fce4d, 0x00000217),
            // Needs more than the first 192 fractional bits.
            (0x35a332e9, 0x7ea63ba6, 0x00000003),
            (0x4a0eb5a4, 0x4a94dd56, 0x3e11b0bf),
            (0x4b67eaed, 0x4b3937b2, 0x3e922b89),
            (0x560c6230, 0x4aa562ae, 0x3efffffe),
            (0x402bf1fd, 0xcb11f3a1, 0x3f7ffffe),
            (0x4980baa6, 0xcad4220a, 0x3f73bb35),
            (0x4f86a78b, 0xcb466b13, 0x3f003c09),
            (0x438eb1b3, 0x4b77ba10, 0x36bbc05c),
            (0x53916468, 0x49dd3ea0, 0x3efffff1),
            (0x539feea4, 0xcb463a9f, 0x3f000033),
            (0x3b927d78, 0x4b67f7e5, 0x2ecdd707),
            (0x000116c2, 0x3f800000, 0x000058bb),
            (0x00080000, 0x40400000, 0x0000d94d),
            (0x00000001, 0x501502f9, 0x00000000),
        ];
        for &(y, x, r) in cases {
            let (y, x) = (f32::from_bits(y), f32::from_bits(x));
            // Exercise the midpoint comparison on either side of the result.
            for lower in r.saturating_sub(1)..=r {
                let got = atan2f_round(y, x, f32::from_bits(lower), true);
                assert_eq!(got.to_bits(), r);
            }
            assert_eq!(f_atan2pif(y, x).to_bits(), r, "atan2pif({y:e}, {x:e})");
            assert_eq!(
                f_atan2pif(-y, x).to_bits(),
                r | 0x8000_0000,
                "atan2pif({:e}, {x:e})",
                -y
            );
        }
        assert_eq!(f_atan2pif(0.0, -3.0), 1.0);
        assert_eq!(f_atan2pif(-0.0, -3.0), -1.0);
        assert_eq!(f_atan2pif(5.0, 0.0), 0.5);
        assert_eq!(f_atan2pif(-5.0, -0.0), -0.5);
    }
}
