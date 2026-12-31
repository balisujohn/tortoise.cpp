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

/// Computes cot(x) for x in radians.
/// At either signed zero the result is infinity with the sign of x.
///
/// Maximum observed error 0.5 ULP.
#[inline]
pub fn f_cotf(x: f32) -> f32 {
    super::evalf::cot(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cotf_test() {
        assert_eq!(f_cotf(0.0010348097), 966.36084);
        assert_eq!(f_cotf(0.0020286469), 492.93872);
        assert_eq!(f_cotf(-0.0020286469), -492.93872);
        assert_eq!(f_cotf(1.0020286469), 0.63923126);
        assert_eq!(f_cotf(-1.0020286469), -0.63923126);
        // hard to round arguments
        for (x, r) in [
            (0x59f9e80du32, 0x419cc5d6u32),
            (0x3e1a2931, 0x40d2f2e8),
            (0x4894cf2b, 0xbe1db61a),
            (0x55d93adc, 0xbd3e9859),
            (0x5e9066a5, 0x3d5fd50c),
            (0x6317a5ac, 0x425e0659),
        ] {
            assert_eq!(f_cotf(f32::from_bits(x)).to_bits(), r);
            assert_eq!(f_cotf(-f32::from_bits(x)).to_bits(), r ^ 0x8000_0000);
        }
        assert_eq!(f_cotf(0.0), f32::INFINITY);
        assert_eq!(f_cotf(-0.0), f32::NEG_INFINITY);
        assert!(f_cotf(f32::INFINITY).is_nan());
        assert!(f_cotf(f32::NEG_INFINITY).is_nan());
        assert!(f_cotf(f32::NAN).is_nan());
    }
}
