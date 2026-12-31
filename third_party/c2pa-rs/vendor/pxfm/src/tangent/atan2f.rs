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

/// Computes the polar angle of (x, y) in radians, in the range `[-π, π]`.
///
/// Rounded to nearest, with a maximum error of 0.5 ULP.
pub fn f_atan2f(y: f32, x: f32) -> f32 {
    super::atan2f_core::atan2f_impl::<false>(y, x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tangent::atan_mp::atan2f_round;

    #[test]
    fn f_atan2_test() {
        assert_eq!(
            f_atan2f(
                0.000000000000000000000000000000000000017907922,
                170141180000000000000000000000000000000.
            ),
            0.
        );
        assert_eq!(f_atan2f(-3590000000., -15437000.), -1.5750962);
        assert_eq!(f_atan2f(-5., 2.), -1.19029);
    }

    #[test]
    fn f_atan2f_hard() {
        // Near-midpoint cases rounded directly to binary32 by MPFR.
        let cases: &[(u32, u32, u32)] = &[
            (0x4aa5d221, 0x4ad51d12, 0x3f2946bc),
            (0x4b27ff59, 0x4b22d391, 0x3f4d1026),
            (0x57ce7b03, 0x4adc3a46, 0x3fc90fda),
            (0x3edc3a46, 0xcb4e7b03, 0x40490fda),
            (0x4ac5ece2, 0xcb0d2c93, 0x4021eec3),
            (0x5376ce75, 0xcb70c3cf, 0x3fc91057),
            (0x34c00003, 0x3f800003, 0x34bfffff),
            (0x34400003, 0x3f000003, 0x34bfffff),
            // y/x is a binary32 midpoint, and atan(y/x) < y/x
            (0x00000003, 0x40000000, 0x00000001),
            (0x00000001, 0x40000000, 0x00000000),
            (0x00800001, 0x40000000, 0x00400000),
            (0x3fc00000, 0x4f000000, 0x30400000),
        ];
        for &(y, x, r) in cases {
            let (y, x) = (f32::from_bits(y), f32::from_bits(x));
            // Exercise the midpoint comparison on either side of the result.
            for lower in r.saturating_sub(1)..=r {
                let got = atan2f_round(y, x, f32::from_bits(lower), false);
                assert_eq!(got.to_bits(), r);
            }
            assert_eq!(f_atan2f(y, x).to_bits(), r, "atan2f({y:e}, {x:e})");
            assert_eq!(
                f_atan2f(-y, x).to_bits(),
                r | 0x8000_0000,
                "atan2f({:e}, {x:e})",
                -y
            );
        }
    }
}
