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
use crate::acosf::{ASINF_SMALL, ASINF_SQRT, poly12};
use crate::common::{dd_fmlaf, f_fmla};

#[cold]
fn as_special(x: f32) -> f32 {
    let t = x.to_bits();
    let ax = t.wrapping_shl(1);
    if ax > (0xffu32 << 24) {
        return x + x;
    } // nan
    f32::NAN
}

#[inline(always)]
/// fma - fma
/// dd_fma - mandatory fma fallback
fn asinf_gen_impl<Q: Fn(f64, f64, f64) -> f64, F: Fn(f32, f32, f32) -> f32>(
    x: f32,
    fma: Q,
    dd_fma: F,
) -> f32 {
    let xs = x as f64;
    let mut r;
    let t = x.to_bits();
    let ax = t.wrapping_shl(1);
    if ax > 0x7f << 24 {
        return as_special(x);
    }
    if ax < 115 << 24 {
        return dd_fma(x, f64::from_bits(0x3e60000000000000) as f32, x);
    }
    static OPQ_K: crate::common::Opq<[f64; 3]> = crate::common::Opq([
        f64::from_bits(0x3fe75b8a20000000),
        f64::from_bits(0x3fe1f4b640000000),
        f64::from_bits(0x3ff921fb54442d18),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    // |x| < 0.5: x + x^3 P(x^2) alone is correctly rounded here (checked on
    // all inputs, with and without FMA), so the former first stage (a
    // 16-coefficient polynomial with a rounding test, falling back to this)
    // only cost time.
    if ax < (0x7eu32 << 24) {
        let z = xs;
        let z2 = z * z;
        let c0 = poly12(z2, &ASINF_SMALL, &fma);
        r = z + (z * z2) * c0;
    } else {
        if ax == 0x7e55688au32 {
            return f32::copysign(opq_k[0] as f32, x)
                + f32::copysign(f64::from_bits(0x3e50000000000000) as f32, x);
        }
        if ax == 0x7e107434u32 {
            return f32::copysign(opq_k[1] as f32, x)
                + f32::copysign(f64::from_bits(0x3e50000000000000) as f32, x);
        }
        let bx = xs.abs();
        let z = 1.0 - bx;
        let s = z.sqrt();
        r = opq_k[2] - s * poly12(z, &ASINF_SQRT, &fma);
        r = f64::copysign(r, xs);
    }
    r as f32
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn asinf_fma_impl(x: f32) -> f32 {
    asinf_gen_impl(x, f64::mul_add, f32::mul_add)
}

/// Computes asin
///
/// Max found ULP 0.49999928
#[inline]
pub fn f_asinf(x: f32) -> f32 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        asinf_gen_impl(x, f_fmla, dd_fmlaf)
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f32) -> f32> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                asinf_fma_impl
            } else {
                fn def_asinf(x: f32) -> f32 {
                    asinf_gen_impl(x, f_fmla, dd_fmlaf)
                }
                def_asinf
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_asinf() {
        assert_eq!(f_asinf(-0.5), -std::f32::consts::FRAC_PI_6);
        assert_eq!(f_asinf(0.5), std::f32::consts::FRAC_PI_6);
        assert!(f_asinf(7.).is_nan());
    }
}
