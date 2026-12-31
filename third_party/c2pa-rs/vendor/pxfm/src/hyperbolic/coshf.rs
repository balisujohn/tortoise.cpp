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
use std::hint::black_box;

static TB: [u64; 32] = [
    0x3fe0000000000000,
    0x3fe059b0d3158574,
    0x3fe0b5586cf9890f,
    0x3fe11301d0125b51,
    0x3fe172b83c7d517b,
    0x3fe1d4873168b9aa,
    0x3fe2387a6e756238,
    0x3fe29e9df51fdee1,
    0x3fe306fe0a31b715,
    0x3fe371a7373aa9cb,
    0x3fe3dea64c123422,
    0x3fe44e086061892d,
    0x3fe4bfdad5362a27,
    0x3fe5342b569d4f82,
    0x3fe5ab07dd485429,
    0x3fe6247eb03a5585,
    0x3fe6a09e667f3bcd,
    0x3fe71f75e8ec5f74,
    0x3fe7a11473eb0187,
    0x3fe82589994cce13,
    0x3fe8ace5422aa0db,
    0x3fe93737b0cdc5e5,
    0x3fe9c49182a3f090,
    0x3fea5503b23e255d,
    0x3feae89f995ad3ad,
    0x3feb7f76f2fb5e47,
    0x3fec199bdd85529c,
    0x3fecb720dcef9069,
    0x3fed5818dcfba487,
    0x3fedfc97337b9b5f,
    0x3feea4afa2a490da,
    0x3fef50765b6e4540,
];

#[cold]
fn coshf_accurate<B: HypBackend>(z: f64, ia: f64, sp: u64, sm: u64, bk: &B) -> f32 {
    static OPQ_K: crate::common::Opq<[f64; 8]> = crate::common::Opq([
        f64::from_bits(0x3e55c17f0bbbe880),
        f64::from_bits(0x4047154765000000),
        f64::from_bits(0x3d4430976b8ce6ef),
        f64::from_bits(0x3e43b2ab6fb92e5e),
        f64::from_bits(0x3f2ebfbdff82c58f),
        f64::from_bits(0x3dc5d886e6d54203),
        f64::from_bits(0x3ebc6b08d702e0ed),
        f64::from_bits(0x3f962e42fefa39ef),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    let h = bk.fma(opq_k[0], z, bk.fma(opq_k[1], z, -ia));
    let h2 = h * h;

    let q0 = bk.fma(h2, opq_k[2], opq_k[3]);
    let q1 = bk.fma(h2, opq_k[4], 1.0);

    let te = bk.fma(h2 * h2, q0, q1);

    let j0 = bk.fma(h2, opq_k[5], opq_k[6]);

    let to = bk.fma(h2, j0, opq_k[7]);

    let z0 = bk.fma(h, to, te);
    let z1 = bk.fma(-h, to, te);
    bk.fma(f64::from_bits(sp), z0, f64::from_bits(sm) * z1) as f32
}

#[inline(always)]
fn coshf_gen<B: HypBackend>(x: f32, bk: &B) -> f32 {
    let t = x.to_bits();
    let z = x as f64;
    let ax = t.wrapping_shl(1);
    static OPQ_K: crate::common::Opq<[f64; 9]> = crate::common::Opq([
        f64::from_bits(0x47efffffe0000000),
        f64::from_bits(0x3fa55555555723cf),
        f64::from_bits(0x3efa0483fc0328f7),
        f64::from_bits(0x3f56c16bee4a5986),
        f64::from_bits(0x40471547652b82fe),
        f64::from_bits(0x3f2ebfd1b232f475),
        f64::from_bits(0x3ebc6b19384ecd93),
        f64::from_bits(0x3f962e42fef4c4e7),
        f64::from_bits(0x3de3edbbe4560327),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    if ax > 0x8565a9f8u32 {
        // |x| >~ 89.4
        if ax >= 0xff000000u32 {
            if ax.wrapping_shl(8) != 0 {
                return x + x;
            } // nan
            return f32::INFINITY; // +-inf
        }
        let r = black_box(2.0) * black_box(opq_k[0] as f32);
        return r;
    }
    if ax < 0x7c000000u32 {
        // |x| < 0.125
        if ax < 0x74000000u32 {
            // |x| < 0.000488281
            if ax < 0x66000000u32 {
                // |x| < 5.96046e-08
                return if B::HAS_FMA {
                    bk.fmaf(x.abs(), f64::from_bits(0x3e60000000000000) as f32, 1.0)
                } else {
                    let dx = x as f64;
                    bk.fma(dx.abs(), f64::from_bits(0x3e60000000000000), 1.0) as f32
                };
            }
            return if B::HAS_FMA {
                bk.fmaf(0.5 * x, x, 1.0)
            } else {
                let dx = x as f64;
                bk.fma(0.5 * dx, dx, 1.0) as f32
            };
        }
        let z2 = z * z;
        let z4 = z2 * z2;
        let w0 = bk.fma(z2, opq_k[1], f64::from_bits(0x3fdfffffffffffe3));
        let w1 = bk.fma(z2, opq_k[2], opq_k[3]);
        return bk.fma(z2, bk.fma(z4, w1, w0), 1.0) as f32;
    }
    let a = opq_k[4] * z;
    let ia = bk.round_ties_even(a);
    let h = a - ia;
    let h2 = h * h;
    let ja = (ia + f64::from_bits(0x4338000000000000)).to_bits();
    let jp: i64 = ja as i64;
    let jm = -jp;
    let sp = TB[(jp & 31) as usize].wrapping_add(jp.wrapping_shr(5).wrapping_shl(52) as u64);
    let sm = TB[(jm & 31) as usize].wrapping_add(jm.wrapping_shr(5).wrapping_shl(52) as u64);
    let te = bk.fma(h2, opq_k[5], 1.0);
    let to = bk.fma(h2, opq_k[6], opq_k[7]);
    let rp = f64::from_bits(sp) * bk.fma(h, to, te);
    let rm = f64::from_bits(sm) * bk.fma(-h, to, te);
    let r = rp + rm;
    let ub = r;
    let lb = r - opq_k[8] * r;
    // Ziv's accuracy test
    if ub != lb {
        return coshf_accurate(z, ia, sp, sm, bk);
    }
    ub as f32
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn coshf_fma_impl(x: f32) -> f32 {
    coshf_gen(x, &crate::hyperbolic::FmaHypBackend {})
}

/// Hyperbolic cos
///
/// Max found ULP 0.4999996
pub fn f_coshf(x: f32) -> f32 {
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        coshf_gen(x, &crate::hyperbolic::GenHypBackend {})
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
                coshf_fma_impl
            } else {
                fn def_coshf(x: f32) -> f32 {
                    coshf_gen(x, &crate::hyperbolic::GenHypBackend {})
                }
                def_coshf
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coshf() {
        assert_eq!(f_coshf(-0.5), 1.127626);
        assert_eq!(f_coshf(0.5), 1.127626);
        assert_eq!(f_coshf(7.), 548.317);
    }
}
