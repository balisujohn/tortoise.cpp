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

/// Cotangent of x in radians, rounded to nearest.
#[inline]
pub fn f_cot(x: f64) -> f64 {
    super::eval::evaluate::<false, true>(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cot_test() {
        assert_eq!(f_cot(2.3006805685393681E-308), 4.346539948546049e307);
        assert_eq!(f_cot(5070552515158872000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.), 25.068466719883585);
        assert_eq!(f_cot(4.9406564584124654E-324), f64::INFINITY);
        assert_eq!(f_cot(0.0), f64::INFINITY);
        assert_eq!(f_cot(1.0), 0.6420926159343308);
        assert_eq!(f_cot(-0.5), -1.830487721712452);
        assert_eq!(f_cot(12.0), -1.5726734063976893);
        assert_eq!(f_cot(-12.0), 1.5726734063976893);
        assert_eq!(f_cot(-0.0), f64::NEG_INFINITY);
        assert_eq!(f_cot(1e-17), 1e17);
        assert_eq!(f_cot(-3e-20), -3.333333333333333e19);
        assert_eq!(f_cot(1e-5), 99999.99999666667);
        assert_eq!(f_cot(-0.0157858446548002), -63.34263108428723);
        assert_eq!(f_cot(0.013418335692059743), 74.52041780613945);
        assert_eq!(f_cot(0.01227184630308513), 81.48324020654617);
        assert!(f_cot(f64::INFINITY).is_nan());
        assert!(f_cot(f64::NEG_INFINITY).is_nan());
        assert!(f_cot(f64::NAN).is_nan());
    }
}
