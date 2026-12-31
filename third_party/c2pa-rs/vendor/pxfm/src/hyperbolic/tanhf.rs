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

use crate::hyperbolic::HypBackend;
#[inline(always)]
fn tanhf_gen<B: HypBackend>(x: f32, bk: &B) -> f32 {
    let z = x as f64;
    let t = x.to_bits();
    let ux = t;
    let e = ux.wrapping_shr(23) & 0xff;
    if e == 0xff {
        crate::common::cold_path();
        if ux << 9 != 0 {
            return x + x;
        } // x = nan
        const IR: [f32; 2] = [1.0, -1.0];
        return IR[ux.wrapping_shr(31) as usize]; // x = +-inf
    }
    static OPQ_K: crate::common::Opq<[f64; 15]> = crate::common::Opq([
        f64::from_bits(0x3fd5555560000000),
        f64::from_bits(0x3fc30877b8b72d33),
        f64::from_bits(0x3f14101377abb729),
        f64::from_bits(0x3f7694aa09ae9e5e),
        f64::from_bits(0x3e12533756e546f7),
        f64::from_bits(0x3e9e0392b1db0018),
        f64::from_bits(0x3c9b06be534182de),
        f64::from_bits(0x3d6d62e5abe6ae8a),
        f64::from_bits(0x3fded99131b0ebea),
        f64::from_bits(0x3f47cbdaca0e9fcc),
        f64::from_bits(0x3fa0d27ed6c95a69),
        f64::from_bits(0x3e5a6f707c5c71ab),
        f64::from_bits(0x3edb4e60b892578e),
        f64::from_bits(0x3d0ca8230677aa01),
        f64::from_bits(0x3dc35a8b6e2cd94c),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    if e < 115 {
        // |x| < 2^-13
        if e < 102 {
            // |x| < 2^-26
            if ux.wrapping_shl(1) == 0 {
                return x;
            }
            return if B::HAS_FMA {
                bk.fmaf(-x, x.abs(), x)
            } else {
                let dx = x as f64;
                bk.fma(-dx, dx.abs(), dx) as f32
            };
        }
        return if B::HAS_FMA {
            let x2 = x * x;
            bk.fmaf(x, -opq_k[0] as f32 * x2, x)
        } else {
            let dx = x as f64;
            let x2 = dx * dx;
            bk.fma(dx, -opq_k[0] * x2, dx) as f32
        };
    }
    if ux.wrapping_shl(1) > (0x41102cb3u32 << 1) {
        crate::common::cold_path();
        return f32::copysign(1.0, x) - f32::copysign(f64::from_bits(0x3e60000000000000) as f32, x);
    }
    let z2 = z * z;
    let z4 = z2 * z2;
    let z8 = z4 * z4;
    let mut n0 = bk.fma(z2, opq_k[1], 1.0);
    let n2 = bk.fma(z2, opq_k[2], opq_k[3]);
    let mut n4 = bk.fma(z2, opq_k[4], opq_k[5]);
    let n6 = bk.fma(z2, opq_k[6], opq_k[7]);
    n0 = bk.fma(z4, n2, n0);
    n4 = bk.fma(z4, n6, n4);
    n0 = bk.fma(z8, n4, n0);
    let mut d0 = bk.fma(z2, opq_k[8], 1.0);
    let d2 = bk.fma(z2, opq_k[9], opq_k[10]);
    let mut d4 = bk.fma(z2, opq_k[11], opq_k[12]);
    let d6 = bk.fma(z2, opq_k[13], opq_k[14]);
    d0 = bk.fma(z4, d2, d0);
    d4 = bk.fma(z4, d6, d4);
    d0 = bk.fma(z8, d4, d0);
    let r = z * n0 / d0;
    r as f32
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn tanhf_fma_impl(x: f32) -> f32 {
    tanhf_gen(x, &crate::hyperbolic::FmaHypBackend {})
}

/// Hyperbolic tangent
///
/// Max found ULP 0.4999994
pub fn f_tanhf(x: f32) -> f32 {
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        tanhf_gen(x, &crate::hyperbolic::GenHypBackend {})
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
                tanhf_fma_impl
            } else {
                fn def_tanhf(x: f32) -> f32 {
                    tanhf_gen(x, &crate::hyperbolic::GenHypBackend {})
                }
                def_tanhf
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tanhf() {
        assert_eq!(f_tanhf(-0.5), -0.46211717);
        assert_eq!(f_tanhf(0.5), 0.46211717);
        assert_eq!(f_tanhf(7.), 0.99999833);
    }
}
