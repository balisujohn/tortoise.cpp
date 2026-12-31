/*
 * // Copyright (c) Radzivon Bartoshyk 8/2025. All rights reserved.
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

/// Cotangent of πx, rounded to nearest.
///
/// At an integer n the sign is sign(x) times (−1)ⁿ. At n + 1/2
/// the sign is (−1)ⁿ. Integers give infinity and half-integers give zero.
#[inline]
pub fn f_cotpi(x: f64) -> f64 {
    super::eval::evaluate::<true, true>(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cotpi() {
        assert_eq!(f_cotpi(3.382112265043898e-306), 9.411570676518013e304);
        assert_eq!(f_cotpi(0.0431431231), 7.332763436038805);
        assert_eq!(f_cotpi(-0.0431431231), -7.332763436038805);
        assert_eq!(f_cotpi(0.52324), -0.07314061937774036);
        // cotpi(x) = 1/tanpi(x), signs of zeros and infinities included.
        assert_eq!(f_cotpi(1.0), f64::NEG_INFINITY);
        assert_eq!(f_cotpi(-1.0), f64::INFINITY);
        assert_eq!(f_cotpi(2.0), f64::INFINITY);
        assert_eq!(f_cotpi(7119681148991743.0), f64::NEG_INFINITY);
        assert_eq!(f_cotpi(-7119681148991743.0), f64::INFINITY);
        assert_eq!(f_cotpi(0.0), f64::INFINITY);
        assert_eq!(f_cotpi(-0.0), f64::NEG_INFINITY);
        assert_eq!(f_cotpi(0.5).to_bits(), 0.0f64.to_bits());
        assert_eq!(f_cotpi(-0.5).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_cotpi(1.5).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_cotpi(0.25), 1.0);
        assert_eq!(f_cotpi(-0.25), -1.0);
        assert_eq!(f_cotpi(0.75), -1.0);
        assert_eq!(f_cotpi(5e-324), f64::INFINITY);
        assert_eq!(f_cotpi(-1e-310), f64::NEG_INFINITY);
        assert_eq!(f_cotpi(1e-300), 3.1830988618379066e299);
        assert_eq!(f_cotpi(2.5e-308), 1.2732395447351629e307);
        assert_eq!(f_cotpi(1e-17), 3.1830988618379064e16);
        assert_eq!(f_cotpi(-3e-20), -1.0610329539459688e19);
        assert!(f_cotpi(f64::INFINITY).is_nan());
        assert!(f_cotpi(f64::NAN).is_nan());
        assert!(f_cotpi(f64::NEG_INFINITY).is_nan());
    }
}
