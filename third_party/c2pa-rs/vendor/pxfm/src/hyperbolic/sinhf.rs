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
fn sinhf_accurate<B: HypBackend>(z: f64, ia: f64, sp: u64, sm: u64, bk: &B) -> f32 {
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

    let q2 = bk.fma(h2, opq_k[5], opq_k[6]);

    let to = bk.fma(h2, q2, opq_k[7]);

    let b0 = bk.fma(h, to, te);
    let b1 = bk.fma(-h, to, te);

    bk.fma(f64::from_bits(sp), b0, -f64::from_bits(sm) * b1) as f32
}

#[inline(always)]
fn sinhf_gen<B: HypBackend>(x: f32, bk: &B) -> f32 {
    const ST: [(u32, u32, u32); 1] = [(0x74250bfeu32, 0x3a1285ff, 0x2d800000)];
    let t = x.to_bits();
    let z: f64 = x as f64;
    let ux = t.wrapping_shl(1);
    static OPQ_K: crate::common::Opq<[f64; 11]> = crate::common::Opq([
        f64::from_bits(0x47efffffe0000000),
        f64::from_bits(0x3fc5555560000000),
        f64::from_bits(0x3ec71f92198aa6e9),
        f64::from_bits(0x3f2a01a00930dda6),
        f64::from_bits(0x3f811111111146e1),
        f64::from_bits(0x3fc5555555555555),
        f64::from_bits(0x40471547652b82fe),
        f64::from_bits(0x3f2ebfd1b232f475),
        f64::from_bits(0x3ebc6b19384ecd93),
        f64::from_bits(0x3f962e42fef4c4e7),
        f64::from_bits(0x3de4e406496685f4),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    if ux > 0x8565a9f8u32 {
        // |x| > 89.416
        let sgn = f32::copysign(2.0, x);
        if ux >= 0xff000000u32 {
            if ux.wrapping_shl(8) != 0 {
                return x + x;
            } // nan
            return sgn * f32::INFINITY; // +-inf
        }
        let r = sgn * opq_k[0] as f32;

        return r;
    }
    if ux < 0x7c000000u32 {
        // |x| < 0.125
        if ux <= 0x74250bfeu32 {
            // |x| <= 0.000558942
            if ux < 0x66000000u32 {
                // |x| < 5.96046e-08
                if B::HAS_FMA {
                    return bk.fmaf(x, x.abs(), x);
                } else {
                    let dx = x as f64;
                    return bk.fma(dx, dx.abs(), dx) as f32;
                }
            }
            if ST[0].0 == ux {
                let sgn = f32::copysign(1.0, x);
                return bk.fmaf(sgn, f32::from_bits(ST[0].1), sgn * f32::from_bits(ST[0].2));
            }
            return if B::HAS_FMA {
                bk.fmaf(x * opq_k[1] as f32, x * x, x)
            } else {
                let dx = x as f64;
                bk.fma(dx * opq_k[1], dx * dx, dx) as f32
            };
        }
        let z2 = z * z;
        let z4 = z2 * z2;

        let w0 = bk.fma(z2, opq_k[2], opq_k[3]);
        let w1 = bk.fma(z2, opq_k[4], opq_k[5]);
        let w2 = bk.fma(z4, w0, w1);

        return bk.fma(z2 * z, w2, z) as f32;
    }
    let a = opq_k[6] * z;
    let ia = bk.round_ties_even(a);
    let h = a - ia;
    let h2 = h * h;
    let ja = (ia + f64::from_bits(0x4338000000000000)).to_bits();
    let jp: i64 = ja as i64;
    let jm = -jp;
    let sp = TB[(jp & 31) as usize].wrapping_add(jp.wrapping_shr(5).wrapping_shl(52) as u64);
    let sm = TB[(jm & 31) as usize].wrapping_add(jm.wrapping_shr(5).wrapping_shl(52) as u64);
    let te = bk.fma(h2, opq_k[7], 1.0);
    let to = bk.fma(h2, opq_k[8], opq_k[9]);
    let rp = f64::from_bits(sp) * bk.fma(h, to, te);
    let rm = f64::from_bits(sm) * bk.fma(-h, to, te);
    let r = rp - rm;
    let ub = r;
    let lb = r - opq_k[10] * r;
    // Ziv's accuracy test
    if ub != lb {
        return sinhf_accurate(z, ia, sp, sm, bk);
    }
    ub as f32
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn sinhf_fma_impl(x: f32) -> f32 {
    sinhf_gen(x, &crate::hyperbolic::FmaHypBackend {})
}

/// Huperbolic sine function
///
/// Max found ULP 0.4954563
pub fn f_sinhf(x: f32) -> f32 {
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        sinhf_gen(x, &crate::hyperbolic::GenHypBackend {})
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
                sinhf_fma_impl
            } else {
                fn def_sinhf(x: f32) -> f32 {
                    sinhf_gen(x, &crate::hyperbolic::GenHypBackend {})
                }
                def_sinhf
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sinhf() {
        assert_eq!(f_sinhf(-0.5), -0.5210953);
        assert_eq!(f_sinhf(0.5), 0.5210953);
        assert_eq!(f_sinhf(7.), 548.3161);
    }
}
