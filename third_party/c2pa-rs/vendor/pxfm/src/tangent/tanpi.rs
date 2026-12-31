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

/// Tangent of πx, rounded to nearest.
///
/// At an integer n the sign is sign(x) times (−1)ⁿ. At n + 1/2
/// the sign is (−1)ⁿ. Integers give zero and half-integers give infinity.
#[inline]
pub fn f_tanpi(x: f64) -> f64 {
    super::eval::evaluate::<true, false>(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tanpi() {
        assert_eq!(f_tanpi(0.4999999999119535), 3615246871.564404);
        assert_eq!(f_tanpi(7119681148991743.0), 0.);
        // tanpi(n + 1/2) = (-1)^n * inf, tanpi(n) = sign(x) * (-1)^n * 0 (IEEE 754-2019, MPFR)
        assert_eq!(f_tanpi(63.5), f64::NEG_INFINITY);
        assert_eq!(f_tanpi(1.5), f64::NEG_INFINITY);
        assert_eq!(f_tanpi(-1.5), f64::INFINITY);
        assert_eq!(f_tanpi(2.5), f64::INFINITY);
        assert_eq!(f_tanpi(-0.5), f64::NEG_INFINITY);
        assert_eq!(f_tanpi(1.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_tanpi(-1.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(f_tanpi(2.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(f_tanpi(7119681148991743.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_tanpi(-7119681148991743.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(f_tanpi(-0.75), 1.0);
        // subnormal results
        assert_eq!(f_tanpi(-4.74974967223534e-309), -1.4921778676685076e-308);
        assert_eq!(f_tanpi(-4.53210747121858e-309), -1.423803553685971e-308);
        assert_eq!(f_tanpi(1e-310), 3.1415926535898e-310);
        assert_eq!(f_tanpi(5e-324), 1.5e-323);
        assert_eq!(f_tanpi(0.0078125), 0.024548622108925444);
        assert_eq!(f_tanpi(63.99935913085936), -0.0020133525045719896);
        assert_eq!(f_tanpi(3.3821122649309461E-306), 1.0625219045122997E-305);
        assert_eq!(f_tanpi(1.8010707049867402E-255), 5.6582304953821333E-255);
        assert_eq!(f_tanpi(1.001000000061801), 0.0031416031832113213);
        assert_eq!(f_tanpi(-0.5000000000000226), 14054316517702.594);
        assert_eq!(f_tanpi(0.5000000000000001), -2867080569611329.5);
        assert_eq!(f_tanpi(0.02131), 0.06704753721009375);
        assert!(f_tanpi(f64::INFINITY).is_nan());
        assert!(f_tanpi(f64::NAN).is_nan());
        assert!(f_tanpi(f64::NEG_INFINITY).is_nan());
    }
}
