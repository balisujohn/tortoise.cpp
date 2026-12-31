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
use crate::common::f_fmla;
use crate::logs::{LOG_R_DD, LOG_RANGE_REDUCTION};
use crate::polyeval::{f_estrin_polyeval8, f_polyeval6};

#[inline]
pub(crate) fn core_logf(x: f64) -> f64 {
    let x_u = x.to_bits();

    const E_BIAS: u64 = (1u64 << (11 - 1u64)) - 1u64;

    let mut x_e: i32 = -(E_BIAS as i32);

    // log2(x) = log2(2^x_e * x_m)
    //         = x_e + log2(x_m)
    // Range reduction for log2(x_m):
    // For each x_m, we would like to find r such that:
    //   -2^-8 <= r * x_m - 1 < 2^-7
    let shifted = (x_u >> 45) as i32;
    let index = shifted & 0x7F;
    let r = f64::from_bits(LOG_RANGE_REDUCTION[index as usize]);

    // Add unbiased exponent. Add an extra 1 if the 8 leading fractional bits are
    // all 1's.
    x_e = x_e.wrapping_add(x_u.wrapping_add(1u64 << 45).wrapping_shr(52) as i32);
    let e_x = x_e as f64;

    let log_r_dd = LOG_R_DD.0[index as usize];
    static OPQ_K: crate::common::Opq<[f64; 6]> = crate::common::Opq([
        f64::from_bits(0x3fe62e42fefa3800),
        f64::from_bits(0x3d2ef35793c76730),
        f64::from_bits(0x3fd5555555626b74),
        f64::from_bits(0xbfd0000026aeecc8),
        f64::from_bits(0x3fc9999114d16c06),
        f64::from_bits(0xbfc51e433a85278a),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    // hi is exact
    let hi = f_fmla(e_x, opq_k[0], f64::from_bits(log_r_dd.1));
    let lo = f_fmla(e_x, opq_k[1], f64::from_bits(log_r_dd.0));

    // Set m = 1.mantissa.
    let x_m = (x_u & 0x000F_FFFF_FFFF_FFFFu64) | 0x3FF0_0000_0000_0000u64;
    let m = f64::from_bits(x_m);

    let u;
    #[cfg(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "fma"
        ),
        target_arch = "aarch64"
    ))]
    {
        u = f_fmla(r, m, -1.0); // exact
    }
    #[cfg(not(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "fma"
        ),
        target_arch = "aarch64"
    )))]
    {
        use crate::logs::LOG_CD;
        let c_m = x_m & 0x3FFF_E000_0000_0000u64;
        let c = f64::from_bits(c_m);
        u = f_fmla(r, m - c, f64::from_bits(LOG_CD[index as usize])); // exact
    }

    let r1 = hi;
    // Polynomial for log(1+x)/x generated in Sollya:
    // d = [-2^-8, 2^-7];
    // f_log = log(1 + x)/x;
    // Q = fpminimax(f_log, 5, [|D...|], d);
    // See ./notes/log1pf_core.sollya
    let p = f_polyeval6(
        u,
        f64::from_bits(0x3fefffffffffffff),
        f64::from_bits(0xbfdffffffffff3e6),
        opq_k[2],
        opq_k[3],
        opq_k[4],
        opq_k[5],
    );
    f_fmla(p, u, r1) + lo
}

/// Computes log(x+1)
///
/// Max ULP 0.5
pub fn f_log1pf(x: f32) -> f32 {
    let xd = x as f64;
    let ax = x.to_bits() & 0x7fff_ffffu32;

    // Use log1p(x) = log(1 + x) for |x| > 2^-6;
    if ax > 0x3c80_0000u32 {
        let x1p = xd + 1.;
        // 1 + x <= 0 (x <= -1, -inf or nan with the sign set), x == +inf or x is nan
        if x.to_bits() >= 0xbf80_0000 || ax >= 0x7f80_0000 {
            crate::common::cold_path();
            return log1pf_special(x);
        }
        let r = core_logf(x1p);
        if crate::logs::hard_f32::near_f32_midpoint(r) {
            crate::common::cold_path();
            return crate::logs::hard_f32::log1pf_hard(x);
        }
        return r as f32;
    }
    static OPQ_K: crate::common::Opq<[f64; 5]> = crate::common::Opq([
        f64::from_bits(0x3fd5555555556aad),
        f64::from_bits(0x3fc999998998124e),
        f64::from_bits(0xbfc55555452e2a2b),
        f64::from_bits(0x3fc24adb8cde4aa7),
        f64::from_bits(0xbfc0019db915ef6f),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    // log(1+x) is expected to be used near zero
    // Polynomial generated by Sollya:
    // d = [-2^-6; 2^-6];
    // f_log1pf = log(1+x)/x;
    // Q = fpminimax(f_log1pf, 7, [|0, D...|], d);
    // See ./notes/log1pf.sollya

    let p = f_estrin_polyeval8(
        xd,
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0xbfe0000000000000),
        opq_k[0],
        f64::from_bits(0xbfd000000000181a),
        opq_k[1],
        opq_k[2],
        opq_k[3],
        opq_k[4],
    ) * xd;
    if crate::logs::hard_f32::near_f32_midpoint(p) {
        crate::common::cold_path();
        return crate::logs::hard_f32::log1pf_hard(x);
    }
    p as f32
}

/// Inputs with |x| > 2^-6 where 1 + x <= 0, infinite or nan.
#[cold]
#[inline(never)]
fn log1pf_special(x: f32) -> f32 {
    if x == -1. {
        return f32::NEG_INFINITY;
    }
    if x.is_nan() {
        return x + f32::NAN;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    f32::NAN
}

/// log(1 + x) in double precision for x > -1.
#[inline]
pub(crate) fn core_log1pf(x: f32) -> f64 {
    let xd = x as f64;
    let ax = x.to_bits() & 0x7fff_ffffu32;

    // Use log1p(x) = log(1 + x) for |x| > 2^-6;
    if ax > 0x3c80_0000u32 {
        let x1p = xd + 1.;
        return core_logf(x1p);
    }
    static OPQ_K: crate::common::Opq<[f64; 5]> = crate::common::Opq([
        f64::from_bits(0x3fd5555555556aad),
        f64::from_bits(0x3fc999998998124e),
        f64::from_bits(0xbfc55555452e2a2b),
        f64::from_bits(0x3fc24adb8cde4aa7),
        f64::from_bits(0xbfc0019db915ef6f),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    // log(1+x) is expected to be used near zero
    // Polynomial generated by Sollya:
    // d = [-2^-6; 2^-6];
    // f_log1pf = log(1+x)/x;
    // Q = fpminimax(f_log1pf, 7, [|0, D...|], d);
    // See ./notes/log1pf.sollya

    f_estrin_polyeval8(
        xd,
        1.,
        -0.5,
        opq_k[0],
        f64::from_bits(0xbfd000000000181a),
        opq_k[1],
        opq_k[2],
        opq_k[3],
        opq_k[4],
    ) * xd
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log1pf_works() {
        assert!(f_log1pf(f32::from_bits(0xffefb9a7)).is_nan());
        assert!(f_log1pf(f32::NAN).is_nan());
        // correctly rounded (MPFR); the f64 fast path lies on the rounding midpoint
        assert_eq!(f_log1pf(f32::from_bits(0x41078feb)).to_bits(), 0x400fe5e7);
        assert_eq!(f_log1pf(-0.0000014305108), -0.0000014305118);
        assert_eq!(f_log1pf(0.0), 0.0);
        assert_eq!(f_log1pf(2.0), 1.0986123);
        assert_eq!(f_log1pf(-0.7), -1.2039728);
        assert_eq!(f_log1pf(-0.0000000000043243), -4.3243e-12);
        assert_eq!(f_log1pf(f32::INFINITY), f32::INFINITY);
        assert!(f_log1pf(-2.0).is_nan());
        assert!(f_log1pf(f32::NAN).is_nan());
    }
}
