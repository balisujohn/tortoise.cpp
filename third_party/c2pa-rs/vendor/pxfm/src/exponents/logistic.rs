/*
 * // Copyright (c) Radzivon Bartoshyk 9/2025. All rights reserved.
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
use crate::exponents::{EXP_SHIFT, ExpfBackend, GenericExpfBackend, one_minus_exp_neg_q128};

// The two candidate floats are adjacent. For their midpoint m and
// e = exp(x) * 2^-k, the larger is nearer exactly when
// e - m*e > m * 2^-k. The comparison uses 128 fractional bits.
#[cold]
#[inline(never)]
fn refine(x: f64, lo: f64) -> f64 {
    use crate::dyadic_float::mulhi_u128 as mul;
    // ln(2) * 2^127, rounded to nearest. The shift extracts round(x/ln(2)).
    // With two extra powers of two, k*ln(2) - x lies between 1 and 1.74.
    // Thus the difference fits even though both operands wrap modulo 2.
    const LN2: u128 = 0x58b9_0bfb_e8e7_bcd5_e4f1_d9cc_01f9_7b58;
    let k = (x * std::f64::consts::LOG2_E + EXP_SHIFT).to_bits() as i32 + 2;

    let b = x.abs().to_bits();
    let sig = (b & ((1 << 52) - 1)) | (1 << 52);
    let fixed = (sig as u128) << ((b >> 52) + 127 - 1023 - 52);
    let fixed = if x < 0.0 { fixed.wrapping_neg() } else { fixed };
    // z = (k*ln(2) - x)/32 in Q128. Five squarings give e.
    let z = LN2.wrapping_mul(k as u128).wrapping_sub(fixed) >> 4;
    let mut e = one_minus_exp_neg_q128(z).wrapping_neg();
    for _ in 0..5 {
        e = mul(e, e);
    }

    // Append a one to the significand for the upper midpoint. Use the
    // minimum normal exponent for subnormals, including the interval
    // between zero and the smallest subnormal. Scale before rounding m.
    let b = lo.to_bits();
    let exp = (b >> 52) as i32;
    let sig = (b & ((1 << 52) - 1)) | (((exp != 0) as u64) << 52);
    let mid = (2 * sig + 1) as u128;
    let shift = exp.max(1) + 128 - 1023 - 53;
    let scaled = mid << (shift - k);
    let m = if shift >= 0 {
        mid << shift
    } else {
        mid >> (-shift).min(54)
    };
    f64::from_bits(b + (e - mul(m, e) > scaled) as u64)
}

// Through 2^-25 the cubic correction is smaller than the spacing of
// x/4. Only exact midpoints of 1/2 + x/4 need attention. The correction
// points towards 1/2, where the spacing changes by a factor of two.
#[inline(always)]
fn tiny(x: f64) -> f64 {
    let y = x * 0.25;
    let h = 0.5 + y;
    let l = (0.5 - h) + y;
    if x > 0.0 {
        f64::from_bits(h.to_bits() - (l == -f64::from_bits(0x3c90_0000_0000_0000)) as u64)
    } else {
        f64::from_bits(h.to_bits() + (l == f64::from_bits(0x3c80_0000_0000_0000)) as u64)
    }
}

// On [-1, 1], use 1/2 + x/4 - x^3/48 + x^5 P(x^2). Keep the rounding
// residuals through the cubic term. The last two constants split -1/48.
// See notes/logistic_bounds.py for the coefficients and error budgets.
#[inline(always)]
fn small<B: ExpfBackend>(x: f64, b: &B) -> f64 {
    static C: crate::common::Opq<[f64; 14]> = crate::common::Opq([
        f64::from_bits(0x3f61_1111_1111_1111),
        f64::from_bits(0xbf2b_a1ba_1ba1_ba1a),
        f64::from_bits(0x3ef6_64f4_882c_0e6a),
        f64::from_bits(0xbec2_26e3_55e5_4250),
        f64::from_bits(0x3e8d_6d3d_0d2c_edd6),
        f64::from_bits(0xbe57_da36_1b85_6a6d),
        f64::from_bits(0x3e23_557d_89ff_6a0b),
        f64::from_bits(0xbdef_5720_ab68_03db),
        f64::from_bits(0x3db9_5ea3_8aaf_6a88),
        f64::from_bits(0xbd84_47e0_9b59_88fe),
        f64::from_bits(0x3d4d_dfb7_fa77_e4cc),
        f64::from_bits(0xbd0e_1e8e_be27_4ec2),
        f64::from_bits(0xbf95_5555_5555_5555),
        f64::from_bits(0xbc35_5555_5555_5555),
    ]);
    let k = crate::common::opaque_consts(&C);
    let z = b.exact_mult(x, x);
    let y = z.hi;
    let y2 = y * y;
    let y4 = y2 * y2;
    let p0 = b.fma(y2, b.fma(y, k[3], k[2]), b.fma(y, k[1], k[0]));
    let p1 = b.fma(y2, b.fma(y, k[7], k[6]), b.fma(y, k[5], k[4]));
    let p2 = b.fma(y2, b.fma(y, k[11], k[10]), b.fma(y, k[9], k[8]));
    let p = b.fma(y4, b.fma(y4, p2, p1), p0);

    let u = 0.25 * x;
    let a = 0.5 + u;
    let al = (0.5 - a) + u;
    let c = b.exact_mult(x, k[12]);
    let cl = b.fma(x, k[13], c.lo);
    let (q, e) = if B::HAS_FMA {
        let q = b.fma(c.hi, y, a);
        (q, b.fma(c.hi, y, a - q))
    } else {
        let t = b.exact_mult(c.hi, y);
        let q = a + t.hi;
        (q, ((a - q) + t.hi) + t.lo)
    };
    let e = (al + e) + b.fma(cl, y, c.hi * z.lo);
    let xy4 = x * y2;
    let l = b.fma(xy4, p, e);
    // Multiplications in the polynomial round separately without FMA.
    let bound = b.fma(
        xy4.abs(),
        f64::from_bits(if B::HAS_FMA {
            0x3c48_0000_0000_0000
        } else {
            0x3c50_0000_0000_0000
        }),
        f64::from_bits(0x39c0_0000_0000_0000),
    );
    let lo = q + (l - bound);
    if lo == q + (l + bound) {
        return lo;
    }
    // A second approximation is cheaper here than the fixed-point test.
    general(x, b)
}

#[inline(always)]
fn logistic<B: ExpfBackend>(x: f64, b: &B) -> f64 {
    if x.abs() <= 1. {
        return small(x, b);
    }
    general(x, b)
}

// Write -x = (16*n + j)*ln(2)/16 + r, with |r| < 0.02167.
// Then logistic(x) = 2^-n / (2^-n + 2^(j/16) * exp(r)).
#[inline(always)]
fn general<B: ExpfBackend>(x: f64, b: &B) -> f64 {
    static C: crate::common::Opq<[f64; 10]> = crate::common::Opq([
        f64::from_bits(0x4037_1547_652b_82fe),
        f64::from_bits(0x3fa6_2e42_fefa_0000),
        f64::from_bits(0x3d3c_f79a_bc9e_3b3a),
        1. / 6.,
        1. / 24.,
        1. / 120.,
        1. / 720.,
        1. / 5040.,
        1. / 40320.,
        1. / 362880.,
    ]);
    let c = crate::common::opaque_consts(&C);
    let kd = b.fma(-x, c[0], EXP_SHIFT);
    let k = kd - EXP_SHIFT;
    let ki = kd.to_bits() as i32;
    let n = ki >> 4;

    // 2^(j/16) as (low, high), generated by notes/logistic_bounds.py.
    static T: crate::common::Al16<[(u64, u64); 16]> = crate::common::Al16([
        (0x0000_0000_0000_0000, 0x3ff0_0000_0000_0000),
        (0x3c98_a62e_4adc_610b, 0x3ff0_b558_6cf9_890f),
        (0xbc81_9041_b9d7_8a76, 0x3ff1_72b8_3c7d_517b),
        (0x3c99_b07e_b6c7_0573, 0x3ff2_387a_6e75_6238),
        (0x3c86_f46a_d231_82e4, 0x3ff3_06fe_0a31_b715),
        (0x3c8a_da09_11f0_9ebc, 0x3ff3_dea6_4c12_3422),
        (0x3c7d_4397_afec_42e2, 0x3ff4_bfda_d536_2a27),
        (0x3c96_324c_0546_47ad, 0x3ff5_ab07_dd48_5429),
        (0xbc9b_dd34_13b2_6456, 0x3ff6_a09e_667f_3bcd),
        (0xbc84_1577_ee04_992f, 0x3ff7_a114_73eb_0187),
        (0x3c96_e9f1_5686_4b27, 0x3ff8_ace5_422a_a0db),
        (0x3c7c_7c46_b071_f2be, 0x3ff9_c491_82a3_f090),
        (0x3c97_a1cd_345d_cc81, 0x3ffa_e89f_995a_d3ad),
        (0x3c81_1065_8950_48dd, 0x3ffc_199b_dd85_529c),
        (0x3c82_ed02_d75b_3707, 0x3ffd_5818_dcfb_a487),
        (0xbc9e_9c23_179c_2893, 0x3ffe_a4af_a2a4_90da),
    ]);
    let (al, ah) = T.0[(ki & 15) as usize];
    let a = f64::from_bits(ah);
    let al = f64::from_bits(al);

    // The high part of ln(2)/16 has 36 significant bits. Its product
    // with the 15-bit k is exact, including on the unfused path.
    let t = b.fma(-k, c[1], -x);
    let r = b.fma(-k, c[2], t);
    let rl = b.fma(-k, c[2], t - r);

    // exp(r + rl) - 1 as dr + drl, through degree nine in r.
    let w = r * r;
    let p = b.fma(w, b.fma(r, c[7], c[6]), b.fma(r, c[5], c[4]));
    let p = b.fma(w * w, b.fma(r, c[9], c[8]), p);
    let p = b.fma(w, p, b.fma(r, c[3], 0.5));
    let tail = w * p;
    let dr = r + tail;
    let drl = b.fma(rl, r, rl) + ((r - dr) + tail);

    // For n > 1022, 2^-n is negligible in the denominator. The output
    // scale is still applied exactly by subnormal() below.
    let m = f64::from_bits(((1023 - n).max(0) as u64) << 52);
    let d = a + m;
    let dl = if n < 0 { (m - d) + a } else { (a - d) + m };
    let (h, l) = if B::HAS_FMA {
        let h = b.fma(a, dr, d);
        (h, b.fma(a, dr, d - h))
    } else {
        let p = b.exact_mult(a, dr);
        let h = d + p.hi;
        (h, ((d - h) + p.hi) + p.lo)
    };
    let low = b.fma(a, drl, (l + dl) + b.fma(al, dr, al));

    // One reciprocal and its residual give 1/(h + low) as q + corr.
    let q = 1.0 / h;
    let err = if B::HAS_FMA {
        b.fma(-h, q, 1.)
    } else {
        let p = b.exact_mult(q, h);
        (1. - p.hi) - p.lo
    };
    let corr = b.fma(-q, low, err) * q;
    let bound = b.fma(
        w,
        f64::from_bits(0x3cc0_0000_0000_0000), // 2^-51
        f64::from_bits(0x3bc0_0000_0000_0000), // 2^-67
    );
    if x < -f64::from_bits(0x4086_232b_dd7a_bcd2) {
        return subnormal(x, n, q, corr, q * bound);
    }
    let lo = q + b.fma(-q, bound, corr);
    let hi = q + b.fma(q, bound, corr);
    if lo == hi {
        return lo * m;
    }
    debug_assert_eq!(lo.to_bits() + 1, hi.to_bits());
    refine(x, lo * m)
}

// Add 2^(n-1022) so one ulp of the sum scales to 2^-1074. Removing
// the bias in bits avoids double rounding. The extra allowance covers
// adding corr to the rounding residual of base + q.
#[inline(never)]
fn subnormal(x: f64, n: i32, q: f64, corr: f64, bound: f64) -> f64 {
    let base = f64::from_bits(((n + 1) as u64) << 52);
    let d = base + q;
    let l = ((base - d) + q) + corr;
    let eps = bound + base * f64::from_bits(0x3970_0000_0000_0000);
    let lo = d + (l - eps);
    let hi = d + (l + eps);
    let scaled = f64::from_bits(lo.to_bits() - base.to_bits());
    if lo == hi {
        return scaled;
    }
    debug_assert_eq!(lo.to_bits() + 1, hi.to_bits());
    refine(x, scaled)
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn logistic_fma_impl(x: f64) -> f64 {
    use crate::exponents::FmaBackend;
    logistic(x, &FmaBackend {})
}

/// Computes the logistic function `1 / (1 + exp(-x))` with round-to-nearest.
pub fn f_logistic(x: f64) -> f64 {
    let ax = x.abs().to_bits();
    if ax <= 0x3ca0_0000_0000_0000 {
        return 0.5;
    }
    if ax <= 0x3e60_0000_0000_0000 {
        return tiny(x);
    }
    // The first positive input that rounds to one is just above ln(2^54 - 1).
    if ax >= 0x4042_b708_8723_20e2 {
        if x.is_nan() {
            return x + x;
        }
        if x > 0.0 {
            return 1.0;
        }
        // At the negative cutoff the exact result falls below 2^-1075.
        if ax >= 0x4087_4910_d52d_3052 {
            return 0.0;
        }
    }

    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        logistic(x, &GenericExpfBackend {})
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                logistic_fma_impl
            } else {
                fn def_logistic(x: f64) -> f64 {
                    logistic(x, &GenericExpfBackend {})
                }
                def_logistic
            }
        });
        // SAFETY: the FMA implementation is selected only after feature detection.
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_logistic() {
        assert_eq!(f_logistic(6.), 0.9975273768433652);
        assert_eq!(f_logistic(39.), 1.0);
        assert_eq!(f_logistic(35.), 0.9999999999999993);
        assert_eq!(f_logistic(30.), 0.9999999999999064);
        assert_eq!(f_logistic(40.), 1.);
        assert_eq!(f_logistic(-89.), 2.2273635617957438e-39);
        assert_eq!(f_logistic(-104.), 6.813556821545298e-46);
        assert_eq!(f_logistic(-103.), 1.8521167695179754e-45);
        assert_eq!(f_logistic(-88.9), 2.4616174324780325e-39);
        assert_eq!(f_logistic(-88.), 6.054601895401186e-39);
        assert_eq!(f_logistic(-80.), 1.8048513878454153e-35);
        assert_eq!(f_logistic(-60.), 8.75651076269652e-27);
        assert_eq!(f_logistic(-40.), 4.248354255291589e-18);
        assert_eq!(f_logistic(-20.), 2.0611536181902037e-9);
        assert_eq!(f_logistic(-1.591388e29).to_bits(), 0);
        assert_eq!(f_logistic(-3.), 0.04742587317756678);
        assert_eq!(f_logistic(3.), 0.9525741268224333);
        assert_eq!(f_logistic(20.), 0.9999999979388464);
        assert_eq!(f_logistic(55.), 1.);
        assert_eq!(f_logistic(-90.), 8.194012623990515e-40);
        assert_eq!(f_logistic(0.00000000000524323), 0.5000000000013108);
        assert_eq!(f_logistic(0.00000000524323), 0.5000000013108075);
        assert_eq!(f_logistic(0.02), 0.5049998333399998);
        assert_eq!(f_logistic(-0.02), 0.4950001666600003);
        assert_eq!(f_logistic(90.), 1.);
        assert_eq!(f_logistic(105.), 1.);
        assert_eq!(f_logistic(f64::INFINITY), 1.0);
        assert_eq!(f_logistic(f64::NEG_INFINITY).to_bits(), 0);
        assert!(f_logistic(f64::NAN).is_nan());
    }

    #[test]
    fn logistic_rounding_boundaries() {
        // MPFR, rounded once to binary64. Include both neighbors of the
        // transition to subnormals and both saturation points.
        for (input, expected) in [
            (0, 0x3fe0_0000_0000_0000),
            (0x8000_0000_0000_0000, 0x3fe0_0000_0000_0000),
            (0xbca0_0000_0000_0000, 0x3fe0_0000_0000_0000),
            (0x3cb0_0000_0000_0000, 0x3fe0_0000_0000_0000),
            (0xbcb8_0000_0000_0000, 0x3fdf_ffff_ffff_ffff),
            (0x3cc8_0000_0000_0000, 0x3fe0_0000_0000_0001),
            (0x3e5f_ffff_ffff_ffff, 0x3fe0_0000_0400_0000),
            (0x3e60_0000_0000_0000, 0x3fe0_0000_0400_0000),
            (0x3e60_0000_0000_0001, 0x3fe0_0000_0400_0000),
            (0xbfef_ffff_ffff_ffff, 0x3fd1_3656_1454_ba87),
            (0xbff0_0000_0000_0000, 0x3fd1_3656_1454_ba86),
            (0xbff0_0000_0000_0001, 0x3fd1_3656_1454_ba86),
            (0xbfe2_6fcc_2f9c_4f3c, 0x3fd7_0748_d5ab_ce5c),
            (0xc003_2b9c_5885_d43e, 0x3fb5_5d5a_7f8e_3dc7),
            (0xc049_14ee_ac32_67b4, 0x3b68_bfd5_58b2_174a),
            (0xc086_232b_dd7a_bcd1, 0x0010_0000_0000_027c),
            (0xc086_232b_dd7a_bcd2, 0x0010_0000_0000_007c),
            (0xc086_232b_dd7a_bcd3, 0x000f_ffff_ffff_fe7c),
            (0xc086_232b_de83_0d5c, 0x000f_fffd_ef5f_0e99),
            (0xc086_2800_0000_0000, 0x0008_bfe5_5de0_2338),
            (0xc087_2000_0000_0000, 0x0000_0000_0000_0055),
            (0xc087_4910_d52d_3051, 0x0000_0000_0000_0001),
            (0xc087_4910_d52d_3052, 0x0000_0000_0000_0000),
            (0xc087_4910_d52d_3053, 0x0000_0000_0000_0000),
            (0xc087_5000_0000_0000, 0x0000_0000_0000_0000),
            (0xc08f_4000_0000_0000, 0x0000_0000_0000_0000),
            (0x4042_b708_8723_20e1, 0x3fef_ffff_ffff_ffff),
            (0x4042_b708_8723_20e2, 0x3ff0_0000_0000_0000),
            (0x4042_b708_8723_20e3, 0x3ff0_0000_0000_0000),
        ] {
            let x = f64::from_bits(input);
            assert_eq!(f_logistic(x).to_bits(), expected, "logistic({x:e})");
        }
    }
}
