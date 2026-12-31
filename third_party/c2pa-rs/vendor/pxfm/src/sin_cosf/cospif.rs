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
use crate::common::is_odd_integerf;
use crate::polyeval::f_polyeval5;
use crate::sin_cosf::sincosf_eval::sincospif_eval;

#[inline(always)]
fn cospif_gen_impl(x: f32) -> f32 {
    let x_abs = x.to_bits() & 0x7fff_ffffu32;
    let x = f32::from_bits(x_abs);
    let xd = x as f64;
    static OPQ_K: crate::common::Opq<[f64; 4]> = crate::common::Opq([
        f64::from_bits(0xc013bd3cc9be43f7),
        f64::from_bits(0x40103c1f08091fe0),
        f64::from_bits(0xbff55d3ba3d94835),
        f64::from_bits(0x3fce173c2a00e74e),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    // |x| <= 1/16
    if x_abs <= 0x3d80_0000u32 {
        // |x| < 0.00000009546391
        if x_abs < 0x38a2_f984u32 {
            crate::common::cold_path();
            #[cfg(any(
                all(
                    any(target_arch = "x86", target_arch = "x86_64"),
                    target_feature = "fma"
                ),
                target_arch = "aarch64"
            ))]
            {
                use crate::common::f_fmlaf;
                return f_fmlaf(x, f32::from_bits(0xb3000000), 1.);
            }
            #[cfg(not(any(
                all(
                    any(target_arch = "x86", target_arch = "x86_64"),
                    target_feature = "fma"
                ),
                target_arch = "aarch64"
            )))]
            {
                return f_fmla(xd, f64::from_bits(0xbe60000000000000), 1.) as f32;
            }
        }

        // Cos(x*PI)
        // Generated poly by Sollya:
        // d = [0, 1/16];
        // f_cos = cos(y*pi);
        // Q = fpminimax(f_cos, [|0, 2, 4, 6, 8|], [|D...|], d, relative, floating);
        //
        // See ./notes/cospif.sollya

        let x2 = xd * xd;
        let p = f_polyeval5(
            x2,
            f64::from_bits(0x3ff0000000000000),
            opq_k[0],
            opq_k[1],
            opq_k[2],
            opq_k[3],
        );
        return p as f32;
    }

    // Numbers greater or equal to 2^23 are always integers or NaN
    if x_abs >= 0x4b00_0000u32 {
        crate::common::cold_path();
        if x_abs >= 0x7f80_0000u32 {
            return x + f32::NAN;
        }
        if x_abs < 0x4b80_0000u32 {
            static CF: [f32; 2] = [1., -1.];
            return CF[is_odd_integerf(x) as usize];
        }
        return 1.;
    }

    // Smaller integers and half-integers need no special handling: then y = 0,
    // sin_y = cosm1_y = 0 and the formula below gives exactly cos(k*pi/32),
    // which is +-1 for integers and +0 for half-integers.

    // Formula:
    //   cos(x*pi) = cos((k + y)*pi/32)
    //             = cos(y*pi/32) * cos(k*pi/32) - sin(y*pi/32) * sin(k*pi/32)
    // where k = round(32 * x), y = 32 * x - k, both computed exactly.
    // The same branchless kernel is used in `f_sincospif`: there is no data
    // dependent branch on the quadrant.
    let rs = sincospif_eval(xd);
    // sin_y * sin_k is evaluated as (y * sin_k) * sin_p: y is known long before
    // the polynomial sin_p, so this takes one multiplication off the critical path.
    f_fmla(
        rs.y * rs.sin_k,
        -rs.sin_p,
        f_fmla(rs.cosm1_y, rs.cos_k, rs.cos_k),
    ) as f32
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn cospif_fma_impl(x: f32) -> f32 {
    let x_abs = x.to_bits() & 0x7fff_ffffu32;
    let x = f32::from_bits(x_abs);
    let xd = x as f64;
    static OPQ_K: crate::common::Opq<[f64; 4]> = crate::common::Opq([
        f64::from_bits(0xc013bd3cc9be43f7),
        f64::from_bits(0x40103c1f08091fe0),
        f64::from_bits(0xbff55d3ba3d94835),
        f64::from_bits(0x3fce173c2a00e74e),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    // |x| <= 1/16
    if x_abs <= 0x3d80_0000u32 {
        // |x| < 0.00000009546391
        if x_abs < 0x38a2_f984u32 {
            crate::common::cold_path();
            return f32::mul_add(x, f32::from_bits(0xb3000000), 1.);
        }

        // Cos(x*PI)
        // Generated poly by Sollya:
        // d = [0, 1/16];
        // f_cos = cos(y*pi);
        // Q = fpminimax(f_cos, [|0, 2, 4, 6, 8|], [|D...|], d, relative, floating);
        //
        // See ./notes/cospif.sollya

        let x2 = xd * xd;
        use crate::polyeval::d_polyeval5;
        let p = d_polyeval5(
            x2,
            f64::from_bits(0x3ff0000000000000),
            opq_k[0],
            opq_k[1],
            opq_k[2],
            opq_k[3],
        );
        return p as f32;
    }

    // Numbers greater or equal to 2^23 are always integers or NaN
    if x_abs >= 0x4b00_0000u32 {
        crate::common::cold_path();
        if x_abs >= 0x7f80_0000u32 {
            return x + f32::NAN;
        }
        if x_abs < 0x4b80_0000u32 {
            static CF: [f32; 2] = [1., -1.];
            return CF[is_odd_integerf(x) as usize];
        }
        return 1.;
    }

    // Smaller integers and half-integers need no special handling: then y = 0,
    // sin_y = cosm1_y = 0 and the formula below gives exactly cos(k*pi/32),
    // which is +-1 for integers and +0 for half-integers.

    // Formula:
    //   cos(x*pi) = cos((k + y)*pi/32)
    //             = cos(y*pi/32) * cos(k*pi/32) - sin(y*pi/32) * sin(k*pi/32)
    // where k = round(32 * x), y = 32 * x - k, both computed exactly.
    use crate::sin_cosf::sincosf_eval::sincospif_eval_fma;
    let rs = sincospif_eval_fma(xd);
    // sin_y * sin_k is evaluated as (y * sin_k) * sin_p: y is known long before
    // the polynomial sin_p, so this takes one multiplication off the critical path.
    f64::mul_add(
        rs.y * rs.sin_k,
        -rs.sin_p,
        f64::mul_add(rs.cosm1_y, rs.cos_k, rs.cos_k),
    ) as f32
}

/// Computes cos(PI*x)
///
/// Max ULP 0.5
#[inline]
pub fn f_cospif(x: f32) -> f32 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        cospif_gen_impl(x)
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f32) -> f32> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                cospif_fma_impl
            } else {
                cospif_gen_impl
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f_cospif() {
        assert_eq!(f_cospif(1.), -1.);
        // hard-to-round case, 2^-27 ULP away from a rounding boundary
        assert_eq!(
            f_cospif(f32::from_bits(0x3ef11467)).to_bits(),
            0x3dbb3b76u32
        );
        assert_eq!(f_cospif(8388607.), -1.);
        assert_eq!(f_cospif(8388606.5).to_bits(), 0);
        assert_eq!(f_cospif(-3.5).to_bits(), 0);
        assert_eq!(f_cospif(-2.5).to_bits(), 0);
        assert_eq!(f_cospif(0.5).to_bits(), 0);
        assert_eq!(f_cospif(3.), -1.);
        assert_eq!(f_cospif(-3.), -1.);
        assert_eq!(f_cospif(2.), 1.);
        assert_eq!(f_cospif(-2.), 1.);
        assert_eq!(f_cospif(115.30706), -0.5696978);
        assert!(f_cospif(f32::INFINITY).is_nan());
        assert!(f_cospif(f32::NAN).is_nan());
        assert!(f_cospif(f32::NEG_INFINITY).is_nan());
    }
}
