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

use crate::bessel::alpha1::bessel_1_asympt_alpha_hard;
use crate::bessel::beta1::bessel_1_asympt_beta_hard;
use crate::bessel::i0::bessel_rsqrt_hard;
use crate::bessel::j1_coeffs::J1_ZEROS;
use crate::bessel::j1_coeffs_taylor::J1_COEFFS_TAYLOR;
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign, mulhi_u128};
use crate::rounding::CpuRound;
use crate::sin_helper::sin_f128_small;
use crate::sincospi::{GenSinCosPiBackend, PI, SinCosPiBackend};

/// Normalized jinc, 2 J₁(πx)/(πx), with value 1 at zero.
pub fn f_jincpi(x: f64) -> f64 {
    let x = x.abs();
    // Last input whose exact result rounds to one.
    if x.to_bits() <= 0x3e3c_cf64_29be_6621 {
        return 1.;
    }
    // From 2^716 on, all finite inputs are even integers and the
    // negative tail is below half the least subnormal.
    if x.to_bits() >= 0x6cb0_0000_0000_0000 {
        if !x.is_finite() {
            return if x.is_nan() { x + f64::NAN } else { 0. };
        }
        return -0.;
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        static KERNEL: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        fn generic(x: f64) -> f64 {
            run(x, &GenSinCosPiBackend {})
        }
        let f = KERNEL.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                fused
            } else {
                generic
            }
        });
        // SAFETY: the fused implementation requires both detected features.
        unsafe { f(x) }
    }
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    run(x, &GenSinCosPiBackend {})
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn fused(x: f64) -> f64 {
    run(x, &crate::sincospi::FmaSinCosPiBackend {})
}

#[inline(always)]
fn run<B: SinCosPiBackend>(x: f64, b: &B) -> f64 {
    if x < 0.5 {
        return small(x, b);
    }
    if x < 24. {
        return moderate(x, b);
    }
    jinc_asympt_fast(x, b)
}

// Maclaurin series in z = x² with c_j = (-π²/4)^j / (j! (j+1)!).
// Keep the first three nonconstant coefficients in two words. The error
// including the omitted terms is bounded by 2^-57 * z^4 + 2^-92.
#[inline(always)]
fn small<B: SinCosPiBackend>(x: f64, b: &B) -> f64 {
    const C: [(u64, u64); 3] = [
        (0xbc96_92b7_1366_cc04, 0xbff3_bd3c_c9be_45de),
        (0xbc83_2b33_f87f_c145, 0x3fe0_3c1f_081b_5ac4),
        (0xbc5e_da8e_64ba_3d63, 0xbfba_b48b_9dcb_eff8),
    ];
    static T: crate::common::Opq<[f64; 9]> = crate::common::Opq([
        f64::from_bits(0x3f8a_5b66_5b7f_8364),
        f64::from_bits(0xbf51_579c_73a5_30ec),
        f64::from_bits(0x3f10_4d11_3448_f754),
        f64::from_bits(0xbec6_fbc9_f6b0_e70d),
        f64::from_bits(0x3e79_344b_eb3e_2094),
        f64::from_bits(0xbe26_1c96_844e_35b8),
        f64::from_bits(0x3dcf_be38_5e5f_b8aa),
        f64::from_bits(0xbd72_fcc3_287b_9fc3),
        f64::from_bits(0x3d13_3863_cf4d_1be1),
    ]);
    let t = crate::common::opaque_consts(&T);
    let z = b.exact_mult(x, x);
    let y = z.hi;
    let w = y * y;
    let u = w * w;
    let p0 = b.fma(w, b.fma(y, t[3], t[2]), b.fma(y, t[1], t[0]));
    let p1 = b.fma(w, b.fma(y, t[7], t[6]), b.fma(y, t[5], t[4]));
    let mut p = DoubleDouble::new(0., b.fma(u, b.fma(u, t[8], p1), p0));
    for &c in C.iter().rev() {
        p = b.mul_add(p, z, DoubleDouble::from_bit_pair(c));
    }
    let v = b.quick_mult(p, z);
    let s = DoubleDouble::from_exact_add(1., v.hi);
    let l = s.lo + v.lo;
    let e = b.fma(
        u,
        f64::from_bits(0x3c60_0000_0000_0000),
        f64::from_bits(0x3a30_0000_0000_0000),
    );
    let lo = s.hi + (l - e);
    let hi = s.hi + (l + e);
    if lo == hi { lo } else { small_wide(x) }
}

#[cold]
#[inline(never)]
fn small_wide(x: f64) -> f64 {
    // |c_j| in Q126. z is floor(2^128 * x²), so the high half of
    // each product is already in the coefficient scale.
    static C: [u128; 20] = [
        0x4000_0000_0000_0000_0000_0000_0000_0000,
        0x4ef4_f326_f917_7969_2b71_366c_c046_0d64,
        0x2078_3e10_36b5_8766_a660_3c01_f5db_44a7,
        0x06ad_22e7_72fb_fe1e_da8e_64ba_3d62_8c77,
        0x00d2_db32_dbfc_1b1c_aec2_5a7f_3ddf_026b,
        0x0011_579c_73a5_30eb_a756_103c_587f_5a03,
        0x0001_04d1_1344_8f75_4512_3352_1f95_1ba0,
        0x0000_0b7d_e4fb_5873_867b_e91c_2b6b_2bee,
        0x0000_0064_d12f_acf8_8250_aa7c_1141_82bb,
        0x0000_0002_c392_d089_c6b6_f66b_a2cb_01d7,
        0x0000_0000_0fdf_1c2f_2fdc_54f4_b3c3_e9c6,
        0x0000_0000_004b_f30c_a1ee_7f0c_8e76_f66b,
        0x0000_0000_0001_3386_3cf4_d1be_137d_f151,
        0x0000_0000_0000_042b_4da7_34ab_bcc7_8e4d,
        0x0000_0000_0000_000c_8a51_daeb_2256_fc2e,
        0x0000_0000_0000_0000_2101_3910_6ca3_f6bc,
        0x0000_0000_0000_0000_004c_a54a_8be3_85e4,
        0x0000_0000_0000_0000_0000_9e36_e094_d9b5,
        0x0000_0000_0000_0000_0000_0124_3686_c61e,
        0x0000_0000_0000_0000_0000_0001_e5bb_1600,
    ];
    let v = DyadicFloat128::new_from_f64(x);
    let z = mulhi_u128(v.mantissa, v.mantissa) >> (-2 * (v.exponent + 128));
    let mut p = C[19];
    for &c in C[..19].iter().rev() {
        p = c - mulhi_u128(p, z);
    }
    DyadicFloat128::new(DyadicSign::Pos, -126, p).fast_as_f64()
}

#[inline(always)]
fn moderate<B: SinCosPiBackend>(x: f64, b: &B) -> f64 {
    // The center of each expansion is an extremum (odd i) or a zero (even i).
    // Move the boundaries slightly towards zero to limit the largest |r|
    // (the first extremum is at x = 0.586...). The last cell ends at 24.
    let i = ((2. * x + 0.125) as u32).min(47) as usize;
    let dx = b.quick_mult_f64(PI, x);
    let center = DoubleDouble::from_bit_pair(J1_ZEROS.0[i]);
    // The high words differ by less than a factor of two, so their
    // subtraction is exact. Keep both low words in the reduction.
    let r = DoubleDouble::from_full_exact_add(dx.hi - center.hi, dx.lo - center.lo);
    let c = &J1_COEFFS_TAYLOR.0[i - 1];
    let y = r.hi;
    // Very close to a zero even the low word of pi*x loses precision.
    if (i & 1 == 0) & (y.abs() < f64::from_bits(0x3e30_0000_0000_0000)) {
        return near_root(x, i, dx, c);
    }
    let z = y * y;
    let w = z * z;
    let u = w * w;
    let cf = |i: usize| f64::from_bits(c[i].1);
    let p4 = |j: usize| {
        b.fma(
            z,
            b.fma(y, cf(j + 3), cf(j + 2)),
            b.fma(y, cf(j + 1), cf(j)),
        )
    };
    let p0 = b.fma(w, p4(10), p4(6));
    let p1 = b.fma(w, p4(18), p4(14));
    let tail = b.fma(u, b.fma(u, b.fma(y, cf(23), cf(22)), p1), p0);
    let mut p = DoubleDouble::new(0., tail);
    for &pair in c[..6].iter().rev() {
        p = b.mul_add(p, r, DoubleDouble::from_bit_pair(pair));
    }
    let v = b.div(p, dx);
    // Bound the single-word tail separately. All derivatives of J1
    // have magnitude <= 1 by its integral representation, so the
    // Taylor remainder is at most |r|^24 / 24! < |r|^24 * 2^-78.
    let z6 = w * z;
    let tail_error = (cf(6).abs() + cf(7).abs()) * z6;
    let e = (tail_error * f64::from_bits(0x3ce0_0000_0000_0000)
        + f64::from_bits(0x3a30_0000_0000_0000)
        + u * u * u * f64::from_bits(0x3b10_0000_0000_0000))
        * (1. / dx.hi);
    round_j1_ratio(v, e).unwrap_or_else(|| moderate_retry(x, dx, r, c))
}

// All nonzero values in this range are normal. Scaling the rounded
// quotient by two is exact.
#[inline(always)]
fn round_j1_ratio(v: DoubleDouble, e: f64) -> Option<f64> {
    let lo = v.hi + (v.lo - e);
    let hi = v.hi + (v.lo + e);
    (lo == hi).then_some(lo * 2.)
}

// For the n-th positive zero a of J1, store h = RN(a/pi) and the split
// residual pi*h - a. Subtracting h before multiplying by pi preserves
// the distance even at the two binary64 values straddling a/pi.
#[cold]
#[inline(never)]
fn near_root(x: f64, i: usize, dx: DoubleDouble, c: &[(u64, u64); 24]) -> f64 {
    #[rustfmt::skip]
    static ROOTS: [(u64, u64, u64); 23] = [
        (0x3ff3_83c4_936e_7cfb, 0xb941_476b_51b7_cb40, 0x3ca0_672f_692f_c142),
        (0x4001_dd73_92b4_8691, 0xb944_4e87_c9ca_8e6a, 0xbcbd_defe_5a69_8f46),
        (0x4009_e811_f2d4_fec0, 0x3954_1380_b32b_f695, 0xbcc2_34b2_9289_9df3),
        (0x4010_f6d9_2ef1_230b, 0x3948_dc62_7e53_b3c8, 0xbcc7_e838_dc38_1e3e),
        (0x4014_f897_398d_2a3d, 0xb956_ca60_1a88_f10c, 0xbcc3_7372_8802_8f68),
        (0x4018_f9c6_9b83_031a, 0xb95f_06fb_3c2c_4ea1, 0xbcc0_31d1_df57_0c62),
        (0x401c_faa2_54be_1a14, 0xb97e_a4a3_b8b0_00f2, 0xbcd9_033b_7599_1070),
        (0x4020_7da4_66f4_0eb9, 0x3960_a474_94fb_d2c1, 0xbcdd_123d_f1b5_72b1),
        (0x4022_7de5_a560_5e00, 0x3959_51f0_2cfc_c805, 0x3cb3_e4b3_8908_17b3),
        (0x4024_7e1a_296c_3fd7, 0x3985_03fc_f961_210f, 0x3ce3_bfae_3fa6_3c1a),
        (0x4026_7e45_57cc_e5b2, 0x394d_6bd4_4cce_95af, 0x3ca4_01c0_cf62_d188),
        (0x4028_7e69_79a0_0ab2, 0xb968_465d_74df_341f, 0x3cc1_44d3_9b2e_b806),
        (0x402a_7e88_2769_1760, 0xb941_396e_4790_442a, 0x3cd3_1e4d_86b2_0cc8),
        (0x402c_7ea2_8704_f9d1, 0xb958_ec88_9004_bcc7, 0x3cc9_89fd_0d9a_da6f),
        (0x402e_7eb9_713f_7348, 0x3937_9724_6fc6_b10d, 0xbc92_7ca0_382e_7685),
        (0x4030_3f66_c4c4_4e83, 0xb966_7f86_8c31_4fc6, 0x3cf1_e270_8b46_d8f1),
        (0x4031_3f6f_a6b5_d3c3, 0xb967_03f8_275c_efa2, 0xbcce_ba83_0a70_0e04),
        (0x4032_3f77_8f78_25bc, 0xb949_8930_ec26_f9f1, 0x3cf7_01a9_dfe6_b975),
        (0x4033_3f7e_a5e0_0656, 0xb981_d63e_8ae6_2279, 0x3cf7_da72_3c55_18c9),
        (0x4034_3f85_0916_c6a9, 0x399c_f9b8_3676_0d13, 0xbcf5_3399_1e09_8b43),
        (0x4035_3f8a_d268_3859, 0x399b_02fe_abba_0e50, 0xbcf4_9163_524c_a8dc),
        (0x4036_3f90_1694_1087, 0x398b_f947_c482_6724, 0xbce3_287b_fbc6_480b),
        (0x4037_3f94_e6c8_3b91, 0xb980_2e8a_0937_4875, 0x3ce4_bc19_24e4_d895),
    ];
    let (h, lo, hi) = ROOTS[i / 2 - 1];
    let delta = DoubleDouble::quick_mult_f64(PI, x - f64::from_bits(h));
    let r = DoubleDouble::full_dd_add(delta, DoubleDouble::from_bit_pair((lo, hi)));
    // |r| < 2^-28. J1(a) = 0, so factor r out of the series.
    let p = DoubleDouble::horner_pairs(r, [&c[1..5]])[0];
    let v = DoubleDouble::div(DoubleDouble::quick_mult(p, r), dx);
    let e = v.hi.abs() * f64::from_bits(0x3a50_0000_0000_0000);
    round_j1_ratio(v, e).unwrap_or_else(|| moderate_wide(x))
}

#[cold]
#[inline(never)]
fn moderate_retry(x: f64, dx: DoubleDouble, r: DoubleDouble, c: &[(u64, u64); 24]) -> f64 {
    let p = DoubleDouble::horner_pairs(r, [c.as_slice()])[0];
    let v = DoubleDouble::div(p, dx);
    let z = r.hi * r.hi;
    let t = z * z;
    let u = t * t;
    let e = (f64::from_bits(0x3a30_0000_0000_0000)
        + u * u * u * f64::from_bits(0x3b10_0000_0000_0000))
        / dx.hi;
    round_j1_ratio(v, e).unwrap_or_else(|| moderate_wide(x))
}

// Resolve remaining midpoint cases with the original series, independent
// of the reduction. In Q320, terms have < 320 + 109 bits since their
// absolute sum is bounded by exp(24π). Multiplying by z < 2^11 in Q320
// fits in 760 bits. The alternating tail after 170 terms is < 2^-260.
#[cold]
#[inline(never)]
fn moderate_wide(x: f64) -> f64 {
    use crate::bigint::Big;
    type Fixed = Big<12>;
    // floor(2^320 * pi^2/4), most significant word first.
    const PI2: [u64; 6] = [
        0x2,
        0x77a79937c8bbcb49,
        0x5b89b36602306b1c,
        0x2159a8ff834288a1,
        0x9a0884094f1cda3d,
        0xc426da61174c4544,
    ];
    let mut z = Fixed::ZERO;
    for word in PI2 {
        z = z.shl(64).add(&Fixed::from_u64(word));
    }
    let m = Fixed::from_u64((x.to_bits() & ((1 << 52) - 1)) | (1 << 52));
    let shift = 1075 - (x.to_bits() >> 52) as usize;
    z = z.mul(&m.mul(&m)).shr(2 * shift);
    let mut pos = Fixed::pow2(320);
    let mut neg = Fixed::ZERO;
    let mut term = pos;
    for i in 1..=170u64 {
        term = term.mul(&z).shr(320).div_word(i * (i + 1));
        if term.is_zero() {
            break;
        }
        if i & 1 == 0 {
            pos = pos.add(&term);
        } else {
            neg = neg.add(&term);
        }
    }
    if pos.cmp(&neg).is_lt() {
        neg.sub(&pos).to_dyadic(-320, true).fast_as_f64()
    } else {
        pos.sub(&neg).to_dyadic(-320, false).fast_as_f64()
    }
}
// One reciprocal and one square root suffice for the amplitude.
#[inline(always)]
fn jinc_reciprocal<B: SinCosPiBackend>(x: f64, b: &B) -> DoubleDouble {
    let h = 1. / x;
    let e = if B::HAS_FMA {
        b.fma(-x, h, 1.)
    } else {
        let p = b.exact_mult(h, x);
        (1. - p.hi) - p.lo
    };
    DoubleDouble::new(h * e, h)
}

#[inline(always)]
fn jinc_amplitude<B: SinCosPiBackend>(
    x: f64,
    inv: DoubleDouble,
    c: DoubleDouble,
    b: &B,
) -> DoubleDouble {
    // sqrt(x)/x^2, correcting the rounded sqrt with 1/(2s) ~ s/(2x).
    let h = x.sqrt();
    let e = if B::HAS_FMA {
        b.fma(-h, h, x)
    } else {
        let s = b.exact_mult(h, h);
        (x - s.hi) - s.lo
    };
    let root = DoubleDouble::new(e * (0.5 * h * inv.hi), h);
    b.quick_mult(b.quick_mult(c, root), b.quick_mult(inv, inv))
}

// For x >= 2^51 every binary64 is an integer or a half-integer.
// sin(pi*(x-1/4)) and cos(pi*(x-1/4)) are then both ±1/sqrt(2).
#[inline(always)]
fn jinc_large<B: SinCosPiBackend>(x: f64, b: &B) -> f64 {
    let k = if x < f64::from_bits(0x4340_0000_0000_0000) {
        (2. * x) as u64
    } else {
        0
    };
    let half = k & 1;
    let sign = (!(half ^ (k >> 1))) << 63;
    // For x >= 2^400 work on a = x*2^-256. Then 1/a^2
    // stays normal and the answer is scaled by 2^384.
    let tiny = x >= f64::from_bits(0x58f0_0000_0000_0000);
    let a = if tiny {
        x * f64::from_bits(0x2ff0_0000_0000_0000)
    } else {
        x
    };
    let inv = jinc_reciprocal(a, b);
    const C: DoubleDouble =
        DoubleDouble::from_bit_pair((0xbc62_4a91_8f92_ba3d, 0x3fc9_f02f_6222_c720)); // 2/pi^2
    let mut v = jinc_amplitude(a, inv, C, b);
    // 1 ± 3/(8*pi*x). The next term is <2^-108 relative.
    // For x >= 2^400 the correction itself is negligible.
    let d = f64::from_bits(0x3fbe_8ec8_a4ae_acc4);
    if !tiny {
        v.lo = b.fma(v.hi, if half == 0 { -d * inv.hi } else { d * inv.hi }, v.lo);
    }
    let mut h = v.hi;
    let mut l = v.lo;
    // Adding 2^-638 selects the subnormal grid scaled by 2^384.
    let c = f64::from_bits(0x1810_0000_0000_0000);
    // The residual of adding the bias can be as large as u*c.
    let err = v.hi.max(c) * f64::from_bits(0x39f0_0000_0000_0000);
    let bias = if tiny && h < c { c } else { 0. };
    if bias != 0. {
        h = bias + v.hi;
        l += v.hi - (h - bias);
    }
    let lo = h + (l - err);
    let hi = h + (l + err);
    if hi != lo || (tiny && (v.hi - c).abs() < c * f64::EPSILON * 8.) {
        return jinc_retry(x);
    }
    let y = if tiny {
        (hi - bias) * f64::from_bits(0x27f0_0000_0000_0000)
    } else {
        hi
    };
    f64::from_bits(sign ^ y.to_bits())
}

#[inline(always)]
fn jinc_poly7<B: SinCosPiBackend>(z: f64, c: &[f64], b: &B) -> f64 {
    let z2 = z * z;
    let a = b.fma(z, c[1], c[0]);
    let d = b.fma(z, c[3], c[2]);
    let e = b.fma(z, c[5], c[4]);
    b.fma(z2 * z2, b.fma(z2, c[6], e), b.fma(z2, d, a))
}

// Hankel expansion in t = 1/(pi*x), for x >= 24.
// P*sin(pi*(x-1/4)) + Q*cos(pi*(x-1/4)), times 2*sqrt(2)/pi^2*x^(-3/2).
#[inline(always)]
fn jinc_asympt_fast<B: SinCosPiBackend>(x: f64, b: &B) -> f64 {
    use crate::sincospi::unrounded_sine;
    if x >= f64::from_bits(0x4320_0000_0000_0000) {
        return jinc_large(x, b);
    }
    const C: DoubleDouble =
        DoubleDouble::from_bit_pair((0xbc76_213a_285b_8094, 0x3fd2_5751_e561_4413));
    const INV_PI: DoubleDouble =
        DoubleDouble::from_bit_pair((0xbc76_b01e_c541_7056, 0x3fd4_5f30_6dc9_c883));
    let inv = jinc_reciprocal(x, b);
    let t = b.quick_mult(inv, INV_PI);
    let scale = jinc_amplitude(x, inv, C, b);
    let (y, k) = b.arg_reduce_pi_64_even(x);
    let k = (k as u64).wrapping_sub(16);
    let (s, weight) = unrounded_sine(k, y, y * y, b);
    let (c, _) = unrounded_sine(k.wrapping_add(32), y, y * y, b);
    let s = DoubleDouble::from_exact_add(s.hi, s.lo);
    let c = DoubleDouble::from_exact_add(c.hi, c.lo);
    // a[0]=1, a[j]=a[j-1]*(4-(2j-1)^2)/(8j).
    // (-1)^i * a[2i] and (-1)^i * a[2i+1] for i=1..7.
    static COEFFS: crate::common::Opq<[f64; 14]> = crate::common::Opq([
        f64::from_bits(0x3fbe_0000_0000_0000),
        f64::from_bits(0xbfc2_7500_0000_0000),
        f64::from_bits(0x3fe5_a6a5_8000_0000),
        f64::from_bits(0xc01b_8920_d268_0000),
        f64::from_bits(0x405e_6643_dc4a_1100),
        f64::from_bits(0xc0a9_cc8b_6a2e_a449),
        f64::from_bits(0x40ff_2994_5cc2_3c35),
        f64::from_bits(0xbfba_4000_0000_0000),
        f64::from_bits(0x3fd1_c3d0_0000_0000),
        f64::from_bits(0xbfff_e581_8800_0000),
        f64::from_bits(0x403b_3fb3_258c_4000),
        f64::from_bits(0xc082_dec0_ab49_9cbc),
        f64::from_bits(0x40d3_4198_0ef2_329f),
        f64::from_bits(0xc12b_2b73_c0df_bfb1),
    ]);
    let a = crate::common::opaque_consts(&COEFFS);
    let z = t.hi * t.hi;
    let p = z * jinc_poly7(z, &a[..7], b);
    let q = z * jinc_poly7(z, &a[7..], b);
    let mut dq = b.quick_mult_f64(t, 0.375);
    dq.lo = b.fma(q, t.hi, dq.lo);
    let cq = b.quick_mult(c, dq);
    let sum = DoubleDouble::from_full_exact_add(s.hi, cq.hi);
    let tail = b.fma(s.hi, p, (s.lo + cq.lo) + sum.lo);
    let r = DoubleDouble::from_full_exact_add(sum.hi, tail);
    let v = b.quick_mult(r, scale);
    // The reduced sine error scales with its table entry and |y|.
    // Include the cosine term in the bound, since the two terms may
    // cancel very closely at a Bessel zero.
    let err = (weight + dq.hi)
        * scale.hi
        * b.fma(
            y * y,
            f64::from_bits(0x3d00_0000_0000_0000),
            b.fma(
                z,
                f64::from_bits(0x3cd0_0000_0000_0000),
                f64::from_bits(0x3bf0_0000_0000_0000),
            ),
        );
    let ub = v.hi + (v.lo + err);
    let lb = v.hi + (v.lo - err);
    if ub == lb {
        return ub;
    }
    jinc_retry(x)
}

#[cold]
#[inline(never)]
fn jinc_retry(x: f64) -> f64 {
    let kd = x.cpu_round();
    let q = (x - kd) - 0.25;
    let k = if kd >= f64::from_bits(0x4340_0000_0000_0000) {
        0
    } else {
        kd as u64
    };
    f64::from_bits(jinc_asympt_hard(x, q).to_bits() ^ (k << 63))
}
/// The asymptotic expansion in 128 bits, for results too close to a rounding
/// boundary. `q` is the exactly reduced argument x-round(x)-1/4.
#[cold]
#[inline(never)]
fn jinc_asympt_hard(x: f64, q: f64) -> f64 {
    // PI = PI_HI + PI_LO
    const PI_HI: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -126,
        mantissa: 0xc90fdaa2_2168c234_c4c6628b_80dc1cd1_u128,
    };
    const PI_LO: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -256,
        mantissa: 0xa4093822_299f31d0_082efa98_ec4e6c89_u128,
    };
    const INV_PI: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -129,
        mantissa: 0xa2f9836e_4e441529_fc2757d1_f534ddc1_u128,
    };
    // 2^(3/2) / PI^2
    const Z2_3_2_OVER_PI_SQR: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -129,
        mantissa: 0x92ba8f2b_0a20953b_d8baf48f_ed7d110e_u128,
    };

    let recip_x = DyadicFloat128::new_from_f64(x).reciprocal();
    // 1 / (PI * x)
    let recip = recip_x * INV_PI;

    let alpha = bessel_1_asympt_alpha_hard(recip);
    let beta = bessel_1_asympt_beta_hard(recip);

    // q * PI - alpha, with q * PI in two parts: next to a zero they cancel
    let r0 = if q == 0. {
        alpha.negated()
    } else {
        let dq = DyadicFloat128::new_from_f64(q);
        (dq * PI_HI - alpha) + dq * PI_LO
    };

    let m_sin = sin_f128_small(r0);

    let z0 = beta * m_sin;
    let r_sqrt = bessel_rsqrt_hard(x, recip_x);
    let scale = Z2_3_2_OVER_PI_SQR * r_sqrt * recip_x;
    (scale * z0).fast_as_f64()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_jincpi_rounding() {
        // MPFR references enclosed using directed rounding of πx and |J1'| ≤ 1.
        let cases = [
            (0x3e3c_cf64_29be_6621, 0x3ff0_0000_0000_0000),
            (0x3e3c_cf64_29be_6622, 0x3fef_ffff_ffff_ffff),
            (0x3fdf_ffff_ffff_ffff, 0x3fe7_1830_9089_4b30),
            (0x3fe0_0000_0000_0000, 0x3fe7_1830_9089_4b2f),
            // Adjacent inputs straddling the first and last tabulated zeros.
            (0x3ff3_83c4_936e_7cfa, 0x3ca1_af8d_75b6_28b9),
            (0x3ff3_83c4_936e_7cfb, 0xbc7b_962c_f8ea_f0f8),
            (0x4037_3f94_e6c8_3b90, 0x3c7a_1c92_17ea_2303),
            (0x4037_3f94_e6c8_3b91, 0xbc5b_23d8_dac2_9fbe),
            (0x4037_ffff_ffff_ffff, 0xbf5c_191d_6b8c_7e9b),
            (0x4038_0000_0000_0000, 0xbf5c_191d_6b8c_7e40),
            (0x4320_0000_0000_0000, 0xbb02_5751_e561_4412),
            // Largest negative subnormal magnitude and two near-midpoint results.
            (0x6a6b_d1b2_345b_b9ad, 0x800f_ffff_ffff_ffff),
            (0x6c47_291e_658f_67db, 0x8000_0000_0000_00a9),
            (0x6c83_2816_002d_9133, 0x8000_0000_0000_0003),
        ];
        for (bits, expected) in cases {
            let x = f64::from_bits(bits);
            assert_eq!(f_jincpi(x).to_bits(), expected, "x = {x:e}");
            assert_eq!(f_jincpi(-x).to_bits(), expected, "x = -{x:e}");
            let refined = if x < 0.5 {
                small_wide(x)
            } else if x < 24. {
                moderate_wide(x)
            } else {
                jinc_retry(x)
            };
            assert_eq!(refined.to_bits(), expected, "retry at x = {x:e}");
        }
    }

    #[test]
    fn test_jincpi() {
        assert_eq!(f_jincpi(f64::EPSILON), 1.0);
        assert_eq!(f_jincpi(0.000043242121), 0.9999999976931268);
        assert_eq!(f_jincpi(0.5000000000020244), 0.7217028449014163);
        assert_eq!(f_jincpi(73.81695991658546), -0.0004417546638317049);
        assert_eq!(f_jincpi(0.01), 0.9998766350182722);
        assert_eq!(f_jincpi(0.9), 0.28331697846510623);
        assert_eq!(f_jincpi(3.831705970207517), -0.036684415010255086);
        assert_eq!(f_jincpi(-3.831705970207517), -0.036684415010255086);
        assert_eq!(
            f_jincpi(0.000000000000000000000000000000000000008827127),
            1.0
        );
        assert_eq!(
            f_jincpi(-0.000000000000000000000000000000000000008827127),
            1.0
        );
        assert_eq!(f_jincpi(5.4), -0.010821736808448256);
        // x = k + 1/4 with a large odd k
        assert_eq!(
            f_jincpi(f64::from_bits(0x42eaa612b7eaa9e8)),
            f64::from_bits(0xb82bacaf2fcb696a)
        );
        // next to a zero in the asymptotic range
        assert_eq!(
            f_jincpi(f64::from_bits(0x40439fe0478d5f57)),
            f64::from_bits(0xbcf0aa40900dedc5)
        );
        // mid range, the result is close to -0.0039
        assert_eq!(
            f_jincpi(f64::from_bits(0x402af8b3b22b7d74)),
            f64::from_bits(0xbf70262030154b31)
        );
        // tiny argument
        assert_eq!(
            f_jincpi(f64::from_bits(0x3e501af810222d8e)),
            f64::from_bits(0x3feffffffffffffe)
        );
        // near zero path
        assert_eq!(
            f_jincpi(f64::from_bits(0x3fc1866afdc82f9b)),
            f64::from_bits(0x3fef4400b72edf9f)
        );
        // subnormal result
        assert_eq!(
            f_jincpi(f64::from_bits(0x6bb1234567891234)),
            f64::from_bits(0x80000000002ecc0b)
        );
        assert_eq!(
            f_jincpi(77.743162408196766932633181568235159),
            -0.00041799098646950523
        );
        assert_eq!(
            f_jincpi(84.027189586293545175976760219782591),
            -0.00023927934929850555
        );
        // underflow, and no NaN from intermediate overflow
        assert_eq!(f_jincpi(1e300).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_jincpi(-f64::MAX).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_jincpi(f64::NEG_INFINITY), 0.0);
        assert_eq!(f_jincpi(f64::INFINITY), 0.0);
        assert!(f_jincpi(f64::NAN).is_nan());
    }
}
