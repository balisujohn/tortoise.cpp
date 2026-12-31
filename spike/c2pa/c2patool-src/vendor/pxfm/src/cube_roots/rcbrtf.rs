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
use crate::common::f_fmla;
use crate::cube_roots::rcbrt::rcbrt_coeffs;

// // y1 = y0 * (2+x*y0^3)/(1+2*x*y0^3)
// #[inline(always)]
// fn halley_refine_d(x: f64, a: f64) -> f64 {
//     let tx = x * x * x;
//     x * f_fmla(tx, a, 2.0) / f_fmla(2. * a, tx, 1.0)
// }

#[inline(always)]
fn rcbrtf_gen_impl<Q: Fn(f64, f64, f64) -> f64>(x: f32, fma: Q) -> f32 {
    let u = x.to_bits();
    let au = u.wrapping_shl(1);
    if au.wrapping_sub(1) >= (0xffu32 << 24) - 1 {
        // +-0, +-inf, nan
        if au == 0 {
            return f32::copysign(f32::INFINITY, x);
        }
        if au == 0xffu32 << 24 {
            return f32::copysign(0.0, x);
        }
        return x + x;
    }
    // |x| = m 2^e with m in [1, 2); f32 subnormals are normal as f64
    let xb = (x as f64).to_bits();
    let e = ((xb >> 52) & 0x7ff) as i32 - 1023;
    // e = 3 q + r, r in {0, 1, 2}; e >= -149
    let eb = (e + 150) as u32;
    let q = (eb / 3) as i32 - 50;
    let r = eb - (eb / 3) * 3;
    let m = f64::from_bits((xb & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);

    // x^(-1/3) on [1, 2] with relative error 2^-17.4, then 2^(-r/3)
    let c = rcbrt_coeffs();
    let c = |i: usize| f64::from_bits(c[i]);
    let m2 = m * m;
    let p0 = fma(m, c(1), c(0));
    let p1 = fma(m, c(3), c(2));
    let p2 = fma(m, c(5), c(4));
    let p = fma(m2, fma(m2, p2, p1), p0);
    // z = p 2^(-r/3) 2^-q approximates |x|^(-1/3); the power of two is exact
    // as |q| <= 50, and the scale is ready before p
    let sc = c(6 + r as usize) * f64::from_bits(((1023 - q) as u64) << 52);
    let z = p * sc;

    // One division-free Halley step: with h = m p^3 = 1 + d,
    // (1 + d)^(-1/3) = 1 - d/3 + 2d^2/9 - 14d^3/81 + ..., so the error
    // becomes 14/81 (3 * 2^-17.4)^3 ~ 2^-50 relative. h uses m and p rather
    // than x and z: the two differ only by the rounding of 2^(-r/3).
    // The result was checked exhaustively with exact integer arithmetic
    // (y is correctly rounded iff (y - ulp/2)^3 |x| < 1 < (y + ulp/2)^3 |x|):
    // correctly rounded for every input, with and without FMA.
    const K3: f64 = 2. / 9.;
    const K2: f64 = 7. / 9.;
    const K1: f64 = 14. / 9.;
    let h = (p * p) * (p * m);
    let w = fma(-K3, h, K2);
    let w = fma(-h, w, K1);
    let y = w * z;
    f32::copysign(y as f32, x)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn rcbrtf_fma_impl(x: f32) -> f32 {
    rcbrtf_gen_impl(x, f64::mul_add)
}

/// Computes 1/cbrt(x)
///
/// ULP 0.5
#[inline]
pub fn f_rcbrtf(x: f32) -> f32 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        rcbrtf_gen_impl(x, f_fmla)
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f32) -> f32> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                rcbrtf_fma_impl
            } else {
                fn def_rcbrtf(x: f32) -> f32 {
                    rcbrtf_gen_impl(x, f_fmla)
                }
                def_rcbrtf
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fcbrtf() {
        assert_eq!(f_rcbrtf(0.0), f32::INFINITY);
        assert_eq!(f_rcbrtf(-0.0), f32::NEG_INFINITY);
        assert_eq!(f_rcbrtf(-27.0), -1. / 3.);
        assert_eq!(f_rcbrtf(27.0), 1. / 3.);
        assert_eq!(f_rcbrtf(64.0), 0.25);
        assert_eq!(f_rcbrtf(-64.0), -0.25);
        assert_eq!(f_rcbrtf(f32::NEG_INFINITY), -0.0);
        assert_eq!(f_rcbrtf(f32::INFINITY), 0.0);
        assert!(f_rcbrtf(f32::NAN).is_nan());
    }
}
