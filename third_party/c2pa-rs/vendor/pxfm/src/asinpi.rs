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

/// Computes asin(x)/π, rounded to nearest.
///
/// Maximum error 0.5 ULP. Returns NaN outside the interval [-1, 1].
#[inline]
pub fn f_asinpi(x: f64) -> f64 {
    crate::asin_core::asin_impl::<true>(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f_asinpi_test() {
        assert_eq!(
            f_asinpi(-0.00000000032681723993732703),
            -0.00000000010402915844735117
        );
        assert_eq!(
            f_asinpi(f64::from_bits(0x0040002e003d0001)).to_bits(),
            0x00245f6affc2af11
        );
        assert_eq!(
            f_asinpi(f64::from_bits(0x2a6eadadccff23cc)).to_bits(),
            0x2a5387cea9ddca79
        );
        assert_eq!(f_asinpi(-0.4), -0.13098988043445461);
        assert_eq!(f_asinpi(-0.8), -0.2951672353008666);
        assert_eq!(f_asinpi(0.4332432142124432), 0.14263088583055605);
        assert_eq!(f_asinpi(0.8543543534343434), 0.326047108714517);
        assert_eq!(f_asinpi(0.00323146509843243), 0.0010286090778797426);
    }
}
