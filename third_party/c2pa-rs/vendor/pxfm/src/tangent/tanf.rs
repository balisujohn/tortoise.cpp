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

/// Computes tan(x) for x in radians.
///
/// Maximum observed error 0.5 ULP.
#[inline]
pub fn f_tanf(x: f32) -> f32 {
    super::evalf::tan(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f_tanf_test() {
        assert_eq!(f_tanf(0.0), 0.0);
        assert_eq!(f_tanf(1.0), 1.5574077);
        assert_eq!(f_tanf(-1.0), -1.5574077);
        assert_eq!(f_tanf(10.0), 0.64836085);
        assert_eq!(f_tanf(-10.0), -0.64836085);
        // hard to round arguments
        for (x, r) in [
            (0x408174ddu32, 0x3fa29b31u32),
            (0x690c97ba, 0x3d305c98),
            (0x694ec991, 0x400347bf),
            (0x3e19205e, 0x3e1a4733),
            (0x536b7a05, 0xbcfde1da),
            (0x54b1e095, 0xc1d73a73),
            (0x673657c5, 0xbd33ef08),
            (0x56807d7f, 0x4273cdb3),
            (0x5d5873ae, 0x3ea6bfed),
            (0x5ffd33a4, 0x3fd06c8c),
            (0x61f0c8e2, 0xbcc32ad4),
            (0x61fe289f, 0xbcb3073d),
        ] {
            assert_eq!(f_tanf(f32::from_bits(x)).to_bits(), r);
            assert_eq!(f_tanf(-f32::from_bits(x)).to_bits(), r ^ 0x8000_0000);
        }
    }
}
