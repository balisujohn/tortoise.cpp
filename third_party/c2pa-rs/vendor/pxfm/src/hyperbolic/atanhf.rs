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
use crate::hyperbolic::HypBackend;
use crate::hyperbolic::asinhf::log_eval;

#[inline(always)]
fn atanhf_gen<B: HypBackend>(x: f32, bk: &B) -> f32 {
    let x_abs = x.to_bits() & 0x7fff_ffff;

    // |x| >= 1.0
    if x_abs >= 0x3F80_0000u32 {
        crate::common::cold_path();
        if x.is_nan() {
            return x;
        }
        // |x| == 1.0
        return if x_abs == 0x3F80_0000u32 {
            if x.is_sign_positive() {
                f32::INFINITY
            } else {
                f32::NEG_INFINITY
            }
        } else {
            f32::NAN
        };
    }
    static OPQ_K: crate::common::Opq<[f64; 5]> = crate::common::Opq([
        f64::from_bits(0x3fd5555555555555),
        f64::from_bits(0x3fc999999999999a),
        f64::from_bits(0x3fc2492492492492),
        f64::from_bits(0x3fbc71c71c71c71c),
        f64::from_bits(0x3fb745d1745d1746),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    // |x| < ~0.10
    if x_abs <= 0x3dcc_0000u32 {
        // |x| <= 2^-26
        if x_abs <= 0x3280_0000u32 {
            crate::common::cold_path();
            return if x_abs == 0 {
                x
            } else {
                (x as f64 + opq_k[0] * x as f64 * x as f64 * x as f64) as f32
            };
        }

        let xdbl = x as f64;
        let x2 = xdbl * xdbl;
        // Pure Taylor series.
        let pe = bk.polyeval6(x2, 0.0, opq_k[0], opq_k[1], opq_k[2], opq_k[3], opq_k[4]);
        return bk.fma(xdbl, pe, xdbl) as f32;
    }
    let xdbl = x as f64;
    (0.5 * log_eval((xdbl + 1.0) / (xdbl - 1.0), bk)) as f32
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn atanhf_fma_impl(x: f32) -> f32 {
    atanhf_gen(x, &crate::hyperbolic::FmaHypBackend {})
}

/// Hyperbolic atan
///
/// Max ULP 0.5
pub fn f_atanhf(x: f32) -> f32 {
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        atanhf_gen(x, &crate::hyperbolic::GenHypBackend {})
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f32) -> f32> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                atanhf_fma_impl
            } else {
                fn def_atanhf(x: f32) -> f32 {
                    atanhf_gen(x, &crate::hyperbolic::GenHypBackend {})
                }
                def_atanhf
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_atanhf() {
        assert_eq!(f_atanhf(0.0), 0.0);
        assert_eq!(f_atanhf(1.0), f32::INFINITY);
        assert!(f_atanhf(-1.5).is_nan());
        assert_eq!(f_atanhf(0.25), 0.25541282);
        assert_eq!(f_atanhf(0.124121), 0.12476436);
    }
}
