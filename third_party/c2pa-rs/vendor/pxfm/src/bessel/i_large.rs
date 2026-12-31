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
//! Modified Bessel functions I0, I1, I2 for arguments from 7.5 up to overflow.
//!
//! I_n(x) = g(x) * exp(x) / sqrt(x) with g(x) = sqrt(x) exp(-x) I_n(x), which is
//! smooth and tends to 1/sqrt(2 pi):
//! - for x < 128, g is a degree-14 polynomial in x - c on intervals of 1/8 binade
//!   (c the interval midpoint), c_0..c_5 kept as double-doubles;
//! - for x >= 128, g = (1/sqrt(2 pi)) * sum_k (-1)^k a_k(n) / x^k (Hankel), with
//!   a_k(n) = prod_{j=1..k} (4n^2 - (2j-1)^2) / (k! 8^k); 14 terms leave less than
//!   2^-80, and the neglected exp(-2x) part is below 2^-369. a_1..a_3 are exact
//!   dyadics and are summed in double-double; the rest is an f64 tail below 2^-29.
//!
//! The 128-bit fallback sums the power series (all terms positive) below 64 and 41
//! Hankel terms above.
use crate::bessel::i_hankel::{hankel_eval_hard, rsqrt_dd};
use crate::common::f_fmla;
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::exponents::{i0_exp_mid, rational128_exp};
use crate::polyeval::{f_estrin_polyeval9, f_polyeval10};

pub(crate) struct ILargeTables {
    order: u32,
    poly_dd: &'static [[(u64, u64); 6]; 33],
    poly_f: &'static [[u64; 9]; 33],
    hankel_q: &'static [u64; 13],
    hankel_hard: &'static [DyadicFloat128; 41],
    series: &'static [DyadicFloat128; 104],
}

pub(crate) static I0_LARGE: ILargeTables = ILargeTables {
    order: 0,
    poly_dd: &I0_POLY_DD.0,
    poly_f: &I0_POLY_F.0,
    hankel_q: &I0_HANKEL_Q,
    hankel_hard: &I0_HANKEL_HARD,
    series: &I0_SERIES,
};

pub(crate) static I1_LARGE: ILargeTables = ILargeTables {
    order: 1,
    poly_dd: &I1_POLY_DD.0,
    poly_f: &I1_POLY_F.0,
    hankel_q: &I1_HANKEL_Q,
    hankel_hard: &I1_HANKEL_HARD,
    series: &I1_SERIES,
};

pub(crate) static I2_LARGE: ILargeTables = ILargeTables {
    order: 2,
    poly_dd: &I2_POLY_DD.0,
    poly_f: &I2_POLY_F.0,
    hankel_q: &I2_HANKEL_Q,
    hankel_hard: &I2_HANKEL_HARD,
    series: &I2_SERIES,
};

/// 1/sqrt(2 pi)
const INV_SQRT_2PI: DoubleDouble =
    DoubleDouble::from_bit_pair((0xbc7cbc0d30ebfd15, 0x3fd9884533d43651));

/// Relative error bound of [i_large_scaled_dd] and [i_large_dd]. Measured
/// against the 128-bit path (test `i_large_fast_error_bound`): worst 2^-77.8,
/// from the polynomial fit on the first interval and the exp(x) evaluation.
const I_LARGE_ERR: f64 = f64::from_bits(0x3b50000000000000); // 2^-74

/// sqrt(x) exp(-x) I_n(x) for 7.5 <= x < 128
fn g_poly(x: f64, t: &ILargeTables) -> DoubleDouble {
    let bits = x.to_bits();
    // exponent and top 3 mantissa bits pick the 1/8-binade interval; 7.5 is 0x200f
    let idx = ((bits >> 49) - 0x200f) as usize;
    // the interval midpoint: same top bits, then a single 1
    let c = f64::from_bits((bits & !((1u64 << 49) - 1)) | (1u64 << 48));
    let u = x - c; // exact, x and c are within a factor 2
    let f = &t.poly_f[idx];
    let d = &t.poly_dd[idx];
    let tail = f_estrin_polyeval9(
        u,
        f64::from_bits(f[0]),
        f64::from_bits(f[1]),
        f64::from_bits(f[2]),
        f64::from_bits(f[3]),
        f64::from_bits(f[4]),
        f64::from_bits(f[5]),
        f64::from_bits(f[6]),
        f64::from_bits(f[7]),
        f64::from_bits(f[8]),
    );
    let [g] = DoubleDouble::horner_pairs_f64_from(u, [tail], [&d[1..=5]]);
    DoubleDouble::mul_f64_add(g, u, DoubleDouble::from_bit_pair(d[0]))
}

/// sqrt(x) exp(-x) I_n(x) for x >= 128, given rs = 1/sqrt(x)
fn g_hankel(rs: DoubleDouble, t: &ILargeTables) -> DoubleDouble {
    let q = t.hankel_q;
    let r = DoubleDouble::quick_mult(rs, rs); // 1/x
    let r2 = DoubleDouble::quick_mult(r, r);
    let r3 = DoubleDouble::quick_mult(r2, r);
    let p = f_polyeval10(
        r.hi,
        f64::from_bits(q[3]),
        f64::from_bits(q[4]),
        f64::from_bits(q[5]),
        f64::from_bits(q[6]),
        f64::from_bits(q[7]),
        f64::from_bits(q[8]),
        f64::from_bits(q[9]),
        f64::from_bits(q[10]),
        f64::from_bits(q[11]),
        f64::from_bits(q[12]),
    );
    // 1 + c1/x + c2/x^2 + c3/x^3 + p/x^4; c1, c2, c3 are exact dyadics,
    // |c1/x| < 2^-6, |p/x^4| < 2^-29
    let c1r = DoubleDouble::quick_mult_f64(r, f64::from_bits(q[0]));
    let c2r2 = DoubleDouble::quick_mult_f64(r2, f64::from_bits(q[1]));
    let c3r3 = DoubleDouble::quick_mult_f64(r3, f64::from_bits(q[2]));
    let mut s = DoubleDouble::from_exact_add(1., c1r.hi);
    s.lo += c1r.lo;
    s = DoubleDouble::add(s, c2r2);
    s = DoubleDouble::add(s, c3r3);
    let r4 = r2.hi * r2.hi;
    s = DoubleDouble::from_exact_add(s.hi, f_fmla(r4, p, s.lo));
    DoubleDouble::quick_mult(s, INV_SQRT_2PI)
}

/// I_n(x) exp(-x) for 7.5 <= x <= 2^1023
fn i_large_scaled_dd(x: f64, t: &ILargeTables) -> DoubleDouble {
    let rs = rsqrt_dd(x);
    let g = if x < 128. {
        g_poly(x, t)
    } else {
        g_hankel(rs, t)
    };
    DoubleDouble::quick_mult(g, rs)
}

/// I_n(x) for 7.5 <= x < 714
fn i_large_dd(x: f64, t: &ILargeTables) -> DoubleDouble {
    let rs = rsqrt_dd(x);
    if x < 128. {
        let g = g_poly(x, t);
        return DoubleDouble::quick_mult(DoubleDouble::quick_mult(g, rs), i0_exp_mid(x));
    }
    // exp(x) overflows above 709.78: multiply by exp(x/2) twice
    let e = i0_exp_mid(x * 0.5);
    let r = DoubleDouble::quick_mult(g_hankel(rs, t), rs);
    DoubleDouble::quick_mult(DoubleDouble::quick_mult(r, e), e)
}

/// Correctly rounded I_n(x) (`scaled`: I_n(x) exp(-x)) for 7.5 <= x < 714
/// (`scaled`: x <= 2^1023)
pub(crate) fn i_large(x: f64, t: &'static ILargeTables, scaled: bool) -> f64 {
    let r = if scaled {
        i_large_scaled_dd(x, t)
    } else {
        i_large_dd(x, t)
    };
    let err = r.hi * I_LARGE_ERR;
    let ub = r.hi + (r.lo + err);
    let lb = r.hi + (r.lo - err);
    if ub == lb {
        return r.to_f64();
    }
    i_large_hard(x, t, scaled)
}

#[cold]
#[inline(never)]
fn i_large_hard(x: f64, t: &ILargeTables, scaled: bool) -> f64 {
    if x < 64. {
        let s = i_series_hard(x, t, 104);
        return if scaled {
            (s * rational128_exp(-x)).fast_as_f64()
        } else {
            s.fast_as_f64()
        };
    }
    let h = hankel_eval_hard(x, t.hankel_hard);
    if scaled {
        h.fast_as_f64()
    } else {
        (h * rational128_exp(x)).fast_as_f64()
    }
}

/// I_n(x) from the first `n` terms of its power series in 128-bit arithmetic.
/// All terms are positive, so there is no cancellation; 104 terms leave a
/// relative error below 2^-150 for x < 64.
pub(crate) fn i_series_hard(x: f64, t: &ILargeTables, n: usize) -> DyadicFloat128 {
    let x2 = DoubleDouble::from_exact_mult(x, x);
    let z = DyadicFloat128::new_from_f64(x2.hi) + DyadicFloat128::new_from_f64(x2.lo);
    let c = t.series;
    let s = DyadicFloat128::horner(z, &c[..n]);
    match t.order {
        0 => s,
        1 => s * DyadicFloat128::new_from_f64(x),
        _ => s * z,
    }
}

/// 1/(2^(2k+0) k! (k+0)!), k = 0..103: I0(x) = x^0 sum_k c_k x^(2k)
pub(crate) static I0_SERIES: [DyadicFloat128; 104] = [
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0x80000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -129,
        mantissa: 0x80000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -133,
        mantissa: 0x80000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -139,
        mantissa: 0xe38e38e3_8e38e38e_38e38e38_e38e38e4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -145,
        mantissa: 0xe38e38e3_8e38e38e_38e38e38_e38e38e4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -151,
        mantissa: 0x91a2b3c4_d5e6f809_1a2b3c4d_5e6f8092_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -158,
        mantissa: 0x81742e04_4c5b8724_8909fcb6_8cd4e410_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -166,
        mantissa: 0xa91521fb_2a434d3f_649f5485_f169a743_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -174,
        mantissa: 0xa91521fb_2a434d3f_649f5485_f169a743_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -182,
        mantissa: 0x85989944_df05c4ef_b7cce721_23e1b391_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -191,
        mantissa: 0xab00c42f_31f2e799_3d2f3c53_6120e5d8_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -200,
        mantissa: 0xb4e54e79_dbfa9c23_29738e18_bb602809_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -209,
        mantissa: 0xa0cbd3fa_8aa5e01f_414a456b_51390724_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -219,
        mantissa: 0xf392aca7_72974a68_e833e9e9_c23b1e83_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -228,
        mantissa: 0x9f116b87_79daf71f_f0757ea3_1b94529e_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -238,
        mantissa: 0xb4fbed42_885e6567_77fd2645_86eabfda_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -248,
        mantissa: 0xb4fbed42_885e6567_77fd2645_86eabfda_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -258,
        mantissa: 0xa0516e12_30291929_299f942b_df26c0fa_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -269,
        mantissa: 0xfd5797d0_e3cf2aeb_b6b6a49d_d2697ccd_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -279,
        mantissa: 0xb3a7c723_61045fad_895ec594_159102b2_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -290,
        mantissa: 0xe5f579c6_e294f559_01c0fce6_82014b21_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -300,
        mantissa: 0x857da9f4_e76056b2_3795c2fd_646de278_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -311,
        mantissa: 0x8d36a718_3a947519_9e3d1a6f_7d47cfd6_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -322,
        mantissa: 0x88ace958_c7f0f4f7_674efb19_27785124_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -334,
        mantissa: 0xf2fa8264_f1ac5e29_9b3713ba_f0d5e596_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -345,
        mantissa: 0xc70c4bb0_7de3a11b_1ee5706b_4444ba70_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -356,
        mantissa: 0x96c21e0f_8537c43e_f48f7b03_fd2c7b08_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -368,
        mantissa: 0xd3c3c3af_42ad25eb_91d19e65_d297ad2b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -379,
        mantissa: 0x8a4b99ea_9e7b867a_7e9357c5_1bd0c4ae_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -391,
        mantissa: 0xa8635b85_c6c0694b_c9e8ac9e_6b8864ac_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -403,
        mantissa: 0xbf9697eb_43fbeab8_1460572c_d9ebf7a9_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -415,
        mantissa: 0xcc25ed44_36538ec0_6af4e87a_616a412c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -427,
        mantissa: 0xcc25ed44_36538ec0_6af4e87a_616a412c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -439,
        mantissa: 0xbff6872f_734294ce_523c9051_3983a5e4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -451,
        mantissa: 0xaa0b18f7_8a6acffe_834f5634_7644c819_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -463,
        mantissa: 0x8e2471a8_4338e509_6a3632be_8ebfa925_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -476,
        mantissa: 0xe09eb9ed_73b58fdc_4f58ce9b_bed00e74_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -488,
        mantissa: 0xa8038903_e41b5917_fb0606d0_200606b2_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -501,
        mantissa: 0xee4a8280_e8bff634_72ea0dea_e736a417_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -513,
        mantissa: 0xa06d6885_e9f384ef_4d888949_2659a2d1_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -526,
        mantissa: 0xcd58d7b5_a6566cb7_6d7b9101_78c4a772_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -539,
        mantissa: 0xfa2dccc7_fcc19f1a_4212a90c_9b0dbdd7_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -551,
        mantissa: 0x913a83a5_6f507839_09e929d3_129b6c76_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -564,
        mantissa: 0xa0dbe126_00a004ad_62e52ebd_c2ec1ddd_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -577,
        mantissa: 0xaa2a2fc2_a5af9f64_e78f00c8_bd45f10b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -590,
        mantissa: 0xac18f78a_535f516f_06c26fca_2268de8b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -603,
        mantissa: 0xa69125c9_259f8580_447c4f29_43a9bbcf_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -616,
        mantissa: 0x9a6d4e06_db9be42f_fe9890c7_93370848_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -629,
        mantissa: 0x8944b722_8a51ae63_8cf9643f_9f4d5cb2_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -643,
        mantissa: 0xea2c824f_2eb634e8_85df9d7a_811a19b5_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -656,
        mantissa: 0xbfd5d18f_199193ca_5c7749b5_ddad57d3_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -669,
        mantissa: 0x970c8dc6_cbca84b4_fd833a87_ea7c7b17_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -683,
        mantissa: 0xe4ced9ca_ac5eb3d1_06d5eea0_70d4cca2_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -696,
        mantissa: 0xa6d20cca_153b1cc1_9770521d_4d6ef2b3_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -710,
        mantissa: 0xea53a5ce_403c8eee_ebe5c30e_d29b2473_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -723,
        mantissa: 0x9ea51ff1_467c715b_42b3c217_6814683a_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -737,
        mantissa: 0xcf35b6c8_32447f28_d4824bdf_e0c1d680_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -750,
        mantissa: 0x829d3fc3_9c422f38_1299d587_af29945e_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -764,
        mantissa: 0x9f092180_495ee490_fb8e8fb6_8f43fa5c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -778,
        mantissa: 0xbb220e90_09d97c24_c028aade_50792be3_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -792,
        mantissa: 0xd4ea726a_feb0e845_1ee6972c_bb225411_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -806,
        mantissa: 0xea5f9261_d37dbb15_f12af614_34b5b703_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -820,
        mantissa: 0xf9bcf249_def552f0_38a74048_ad60653d_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -833,
        mantissa: 0x80dd55ff_8be0f300_f3e37ddb_5397b6da_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -847,
        mantissa: 0x80dd55ff_8be0f300_f3e37ddb_5397b6da_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -862,
        mantissa: 0xf9dc2cd5_9d7c2cd8_5785589c_3b8f3ae9_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -876,
        mantissa: 0xeaf24b8a_195fd76b_c08c6e97_238d7f90_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -890,
        mantissa: 0xd660a5a5_6a5b715b_6b161f38_4cb1b2d7_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -904,
        mantissa: 0xbde5ffaf_c24f3ac7_adb2280e_703a325a_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -918,
        mantissa: 0xa35fc381_f86a728e_6df7a390_51ed2272_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -932,
        mantissa: 0x88914094_c4c9d494_510e8924_d6c4f8a4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -947,
        mantissa: 0xddeea2bd_a800f173_d8132715_52400acb_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -961,
        mantissa: 0xaf5a938c_5ed1567b_22d31566_2e065ab3_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -975,
        mantissa: 0x86c7ff44_bd849b70_905dd620_e69b3f09_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -990,
        mantissa: 0xc9a15ff5_23be564d_83428376_f81e49bb_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1004,
        mantissa: 0x92d2a013_c33142cd_a0e390be_c299c3a4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1019,
        mantissa: 0xd03c7468_9db3c868_6d0cdb78_ec496a91_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1033,
        mantissa: 0x8fdbb314_ad05da06_c55b38d8_86911af2_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1048,
        mantissa: 0xc1b3db14_9a33f9f9_f81074ef_b55c351d_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1063,
        mantissa: 0xfe4185f3_6b1f0542_b2846f53_02519277_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1077,
        mantissa: 0xa2b94b7d_115b887c_9b3609ce_b9cdce61_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1092,
        mantissa: 0xcb2ce362_9b318e48_a10500d0_2c14840b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1107,
        mantissa: 0xf78877dd_684007a7_d42a0936_e1cab7b7_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1121,
        mantissa: 0x932d0e99_1f077cb1_3aa02f19_3c7c3f01_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1136,
        mantissa: 0xaadefa4f_16ac64a6_49de8b6f_264bc026_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1151,
        mantissa: 0xc1bd9301_69532e44_6db151cf_57f5cbcc_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1166,
        mantissa: 0xd6978cd0_22b24042_eea13c92_088a3a34_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1181,
        mantissa: 0xe8414368_7cf2d822_d4bf25fd_ab264bc8_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1196,
        mantissa: 0xf5b0f090_625367d0_37cc5280_b50d01e2_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1211,
        mantissa: 0xfe18d2c9_7cab319c_5bf72798_0472ad0b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1225,
        mantissa: 0x807dd323_c52c78a9_14155115_1ef24f29_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1241,
        mantissa: 0xfe3898de_5fde4f06_5e73efb7_8773e400_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1256,
        mantissa: 0xf60d2901_d07281b7_c46e4661_4c6a5bf3_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1271,
        mantissa: 0xe90ce8a7_3c1fdacb_1f935639_e1c9d1b8_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1286,
        mantissa: 0xd8109a81_c841b0c5_9712f871_ed0798d4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1301,
        mantissa: 0xc41f4bd3_e46f40b8_cc86e157_f38bc9f3_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1316,
        mantissa: 0xae54b52e_2062e432_7ce9abdc_66b5254a_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1331,
        mantissa: 0x97c83dc1_7a336ff8_27523c55_c84ba7fd_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1346,
        mantissa: 0x8177841c_2102d34c_94440345_704fe2fd_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1362,
        mantissa: 0xd86ce4e3_752a69f8_c43ceec5_34d6eee0_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1377,
        mantissa: 0xb14bb072_3e6519c8_1a68cd6e_59fb07ae_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1392,
        mantissa: 0x8e60f880_e2c79739_ed9b825d_c9d401a6_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1408,
        mantissa: 0xe0371236_bd9c575c_e5b178f2_f858fc33_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1423,
        mantissa: 0xad221a5e_ec0877c6_335aa308_c8d73b71_u128,
    },
];

/// (-1)^k a_k(0), k = 0..40
pub(crate) static I0_HANKEL_HARD: [DyadicFloat128; 41] = [
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0x80000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -130,
        mantissa: 0x80000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -131,
        mantissa: 0x90000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -131,
        mantissa: 0x96000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -131,
        mantissa: 0xe5b00000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -130,
        mantissa: 0xe88f0000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -128,
        mantissa: 0x928f7400_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0xdd262cc0_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -125,
        mantissa: 0xc25e8d54_c0000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -123,
        mantissa: 0xc30b5327_b6000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -121,
        mantissa: 0xdc08c69b_ffb80000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -118,
        mantissa: 0x89d57f52_72bba000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -116,
        mantissa: 0xbde172bb_94b923c0_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -113,
        mantissa: 0x8ea382cd_86cc4edb_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -111,
        mantissa: 0xe81b368f_950fe29a_14000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -108,
        mantissa: 0xcb55b4dd_402f3fd8_94300000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -105,
        mantissa: 0xbed32efc_a37c57ab_01120c00_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -102,
        mantissa: 0xbf001562_0c1b47bf_a1c70130_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -99,
        mantissa: 0xcb1a8884_09c33b2f_1bce810a_60000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -96,
        mantissa: 0xe4a89bcc_3afdb0bc_678410db_0c800000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -92,
        mantissa: 0x87dafa2a_710c871b_2380c403_beed4000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -89,
        mantissa: 0xa9eb9946_39f77a81_c0c93e4e_96fdb100_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -86,
        mantissa: 0xdf241e30_c47c7226_649f8c2f_918e3db6_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -82,
        mantissa: 0x997c3c12_10e3dc15_0457d483_27829f25_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -79,
        mantissa: 0xdcbc2b0e_a5f507ad_8f14501f_f3fd0534_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -75,
        mantissa: 0xa59ec8f2_4551d95c_62277b28_9d63344e_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -71,
        mantissa: 0x8170ca6f_31685a92_2018db41_343cafe1_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -68,
        mantissa: 0xd26a761c_290e8631_63e14b86_e219c33d_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -64,
        mantissa: 0xb198db42_7b829db0_f8f1cc63_c61f07b7_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -60,
        mantissa: 0x9b71ff5c_0d58999b_cb8c7760_fbf60e69_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -56,
        mantissa: 0x8ce9ac5a_50192efb_29c92259_fbdf40a9_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -52,
        mantissa: 0x842428ea_1c461148_4d925b1d_cd4a52c4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -48,
        mantissa: 0x800b49e5_5a05a51f_1faaa16a_90bcd4d3_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -44,
        mantissa: 0x80130c84_fb50eb48_294f7574_5922b1b9_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -40,
        mantissa: 0x841b2d8f_85585946_d84204db_995a6ef7_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -36,
        mantissa: 0x8c646cee_c0650879_f95d7964_1da86436_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -32,
        mantissa: 0x9995a3d5_da5cbfc5_e14c174c_3ee39a84_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -28,
        mantissa: 0xacd0a597_b5f955d6_d1ab4b4b_cadf210d_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -24,
        mantissa: 0xc7da57eb_eba7c429_f4791813_9915ef03_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -20,
        mantissa: 0xed5d881d_e52b8330_64df9e49_bcf2b79f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -15,
        mantissa: 0x90aaee15_9ecc3ea1_91e13072_7dc8a129_u128,
    },
];

/// (-1)^k a_k(0) for k = 1, 2, 3 (exact), then k = 4..13
pub(crate) const I0_HANKEL_Q: [u64; 13] = [
    0x3fc0000000000000,
    0x3fb2000000000000,
    0x3fb2c00000000000,
    0x3fbcb60000000000,
    0x3fcd11e000000000,
    0x3fe251ee80000000,
    0x3ffba4c598000000,
    0x40184bd1aa980000,
    0x4038616a64f6c000,
    0x405b8118d37ff700,
    0x40813aafea4e5774,
    0x40a7bc2e57729724,
    0x40d1d47059b0d98a,
];

/// sqrt(x) e^-x I0(x) = sum_k c_k (x - c)^k on 33 intervals of 1/8 binade
/// covering [7.5, 128); c is the interval midpoint. c_0..c_5 as double-doubles.
pub(crate) static I0_POLY_DD: crate::common::Al16<[[(u64, u64); 6]; 33]> = crate::common::Al16([
    [
        (0xbc7060770e257351, 0x3fd9faa9769fe92f),
        (0xbbf23b84ed6ce36b, 0xbf5024a75d075f30),
        (0xbbbd215cfcc380bb, 0x3f226a99a1a38341),
        (0xbb98d8cabbe0615a, 0xbef54db17f2417bc),
        (0x3b543883683759fc, 0x3ec9123dced9b3bd),
        (0x3b0a8a41856a2c4c, 0xbe9e086955223b49),
    ],
    [
        (0xbc5a2c701076f93c, 0x3fd9efb915ca14e2),
        (0xbbde52e9011096e3, 0xbf4a5bd89394d237),
        (0xbb96250c6448474a, 0x3f1b12562afccd06),
        (0xbb6b734a8e3ed84b, 0xbeec15a53f08d0be),
        (0x3b5470801a424fa1, 0x3ebd84733c96e165),
        (0xbb19323b325b8520, 0xbe8f82dd0101c9ce),
    ],
    [
        (0x3c6fb181347c786e, 0x3fd9e40aa6abd105),
        (0xbbd9a059f8b2e004, 0xbf44b5b562159d8b),
        (0x3baa9c4408460330, 0x3f12cbecde1088f4),
        (0x3b77607897636cec, 0xbee12d32ce17dc9b),
        (0xbb0f440093c3f1e0, 0x3eafaa9f915265a2),
        (0xbb1e42b87c1d5727, 0xbe7d83d8e9279725),
    ],
    [
        (0xbc5e1bc09345185a, 0x3fd9dabdbc1ad9db),
        (0x3befd8e78e278066, 0xbf40b537c7804fe7),
        (0x3b97f50dd26c5661, 0x3f0b30bd0ba72d08),
        (0xbb54bd5f03243939, 0xbed63bc27e537b92),
        (0x3b3ecc814c3e174c, 0x3ea24a33878e43f5),
        (0xbb0c933f0a269970, 0xbe6e51e0305f64ce),
    ],
    [
        (0x3c7a158504a6309a, 0x3fd9d3287cbc3765),
        (0xbb9e53f6b03c0004, 0xbf3b88ae51728aa9),
        (0x3ba776fc815306a2, 0x3f044fd6557e551e),
        (0x3b4fc5d7a981a32f, 0xbece1474a2433399),
        (0xbb2b655f02868710, 0x3e965ef130e2fb54),
        (0xbb0746792395db1f, 0xbe60b9fc812389d9),
    ],
    [
        (0xbc5f909ef5ece4a4, 0x3fd9ccdb0cfb4404),
        (0xbb91302701b6c14c, 0xbf37152d95e16037),
        (0xbb8a3acfecf9fb7f, 0x3eff27af5551332a),
        (0x3b49e5076cabe444, 0xbec51641904ae2df),
        (0xbb13ff35c4222abe, 0x3e8ca434aa57bc42),
        (0xbafbdfd916e208ef, 0xbe53873e30983d96),
    ],
    [
        (0x3c6be08d152d4037, 0x3fd9c788a856eae9),
        (0xbbcd3b9a79b8f4e7, 0xbf33a1cd33ff6159),
        (0x3b9c549b02671f76, 0x3ef86bcf055d3305),
        (0xbb302deefef6653a, 0xbebe7373b9ae6d42),
        (0x3b1154cb87e947ac, 0x3e8309322c67f1eb),
        (0xbae2b38b463a5c80, 0xbe47df8793103231),
    ],
    [
        (0xbc7f595684d70a22, 0x3fd9c2fad4a1a7ac),
        (0x3bac41d9226c5190, 0xbf30e7032f299c0b),
        (0xbb9048677747dd9e, 0x3ef37feb8abcc56c),
        (0xbb5d8126c51c88c6, 0xbeb68a6850612b58),
        (0x3b1142a016530b69, 0x3e7a1cfa6ad9ab19),
        (0x3ad1aa153a153662, 0xbe3e539f1112287e),
    ],
    [
        (0xbc68545412956bf5, 0x3fd9bf09d24c9fb6),
        (0x3ba0b6bf4d4fc92c, 0xbf2d69524c5c7b7a),
        (0xbb878e67d02f7746, 0x3eefa32416302940),
        (0xbb322b78dbd3f764, 0xbeb10b53c13c513e),
        (0xbb0c6a5ac172f276, 0x3e72660830bc27c1),
        (0x3ab2a6195e0f74e7, 0xbe33e69faf390e48),
    ],
    [
        (0x3c6ed56fa70b2317, 0x3fd9ba0761b8787b),
        (0x3bb3ea5498e2a15e, 0xbf284549f45883d1),
        (0xbb81d133ee5b923f, 0x3ee7b4c46168c3f6),
        (0x3b45e19986dd03f1, 0xbea72f7f3847aa26),
        (0x3ae7846fb3d7e28b, 0x3e66b5897b3667f0),
        (0xbab8d280f4a8a01f, 0xbe26470c96632d3a),
    ],
    [
        (0xbc67b727d852ff97, 0x3fd9b49f0d33596e),
        (0xbbcec24275961da3, 0xbf2346f84d369706),
        (0x3b88f6f5e9657f8d, 0x3ee0c6137cbf8952),
        (0xbb3b52e2b1c45d48, 0xbe9d38710f433e9d),
        (0x3afc2e0bd1f394a1, 0x3e597ab89d3919b0),
        (0x3ab55dfe63d24a6b, 0xbe163e4c648f58f6),
    ],
    [
        (0x3c7c50310e5af737, 0x3fd9b0465314000f),
        (0x3bbc5d376382bad6, 0xbf1f5cbb5537ad25),
        (0x3b51d6e3becc0826, 0x3ed89b1166ed2ce2),
        (0xbb3c22ce46b545aa, 0xbe935203c9799dc5),
        (0xbadeb42ddeaa48d8, 0x3e4e5dd97b3fe229),
        (0x3a92c14bdc4abde9, 0xbe07e2ce19a582ca),
    ],
    [
        (0xbc3b89443acca5bf, 0x3fd9acb45c1ce5e9),
        (0x3bb0d24f5b06559b, 0xbf1a02c790224a7a),
        (0x3b605d94836f3d79, 0x3ed294bcfe759908),
        (0x3ab801c8036fce2b, 0xbe8a9072c4f7507f),
        (0x3ad44a2fcfa33add, 0x3e430077539c2c7c),
        (0xba980190a8981fc4, 0xbdfb3454370018d1),
    ],
    [
        (0x3c6b50509f632996, 0x3fd9a9b83d89e820),
        (0x3ba6795986cdb868, 0xbf15ebe5b42837ed),
        (0xbb581c54185b9710, 0x3eccbf7401c29316),
        (0xbb2fcef9d0e1bd8e, 0xbe82dc35c2de2da0),
        (0x3ac820bcbfa62dc0, 0x3e38c2be41897fb2),
        (0xba9f1dd1e6f041fe, 0xbdf04368e4b1a4a1),
    ],
    [
        (0xbc7838720dc70b14, 0x3fd9a72fe4354214),
        (0x3bbadd3d3dce3d0f, 0xbf12b9e71a2c52f2),
        (0x3b697f78ef6ed2c3, 0x3ec6b1d5e8b8e406),
        (0xbb1802f9a8c9862c, 0xbe7b84453363a339),
        (0x3ad8988a306a519e, 0x3e30b086677a9444),
        (0xba80721e41727cc5, 0xbde4415cefd96a8c),
    ],
    [
        (0xbc799118bb5174dd, 0x3fd9a502d8825a8a),
        (0xbbba6e7b42ae9b01, 0xbf102e9a859fdb78),
        (0xbb4a9d0ccb1f3e64, 0x3ec23a9832bcd6bb),
        (0xbb06d8998be60fff, 0xbe748ae79f61106e),
        (0xbab03d68a7ae92cc, 0x3e2728ca1b65d927),
        (0xba7481e3f18a2981, 0xbdda1ed1e86b1930),
    ],
    [
        (0xbc5831e8ef912098, 0x3fd9a31f1449e1c5),
        (0x3b88bd4633af5679, 0xbf0c3f2ccf9efe14),
        (0xbb22929ea3cd0dfd, 0x3ebdb980dfa4eb20),
        (0xbb000e4bd3f92de0, 0xbe6f4a4f20c27a10),
        (0x3abab1dbfc348c8c, 0x3e20799455ccaa3c),
        (0x3a55b22bb0cce1de, 0xbdd15ae025cfebc0),
    ],
    [
        (0xbc73fe10839b0065, 0x3fd9a0b6079c9813),
        (0xbb9ea7a749780975, 0xbf0766de4ade5013),
        (0x3b0f537ad78e3561, 0x3eb669bc1d4603e1),
        (0x3b05fce5b027041e, 0xbe6578cd4faa771b),
        (0xbabe360d5f465287, 0x3e14937a3052fb43),
        (0x3a567d8c31ad1bad, 0xbdc3b932e2080235),
    ],
    [
        (0xbc5083a316c15394, 0x3fd99e193c5b0f52),
        (0xbba48ef1ad40e43e, 0xbf02aa54c6cf0bc4),
        (0xbb480e5950034f8a, 0x3eafed9e23436ab6),
        (0x3af645e32e86dba9, 0xbe5b503ba1d563a0),
        (0x3aa0b24347e0f663, 0x3e075eed60d698e5),
        (0xba432b86c80d6977, 0xbdb4007b16db8d08),
    ],
    [
        (0x3c656ae2fc4ccc8d, 0x3fd99bfda1d5767a),
        (0x3b916e6009ee7a44, 0xbefe77d07e95a442),
        (0x3b2f50c3ec4b621f, 0x3ea78a5e81391b59),
        (0xbafe7b2208ffe9f4, 0xbe5230f60f4fc934),
        (0x3a7a1c1cfd675020, 0x3dfc1ebf4973c331),
        (0x3a42069c40555a5b, 0xbda5bcf17eb6f665),
    ],
    [
        (0xbc5e5e96a22017c1, 0x3fd99a4113dec7e9),
        (0xbb85659bcbaf92d2, 0xbef95670925c5d41),
        (0x3b481f078bcebed4, 0x3ea1da0a157e1e1e),
        (0xbac221c2b9f6a517, 0xbe492896f6633c13),
        (0xba8fa07f1fecae5b, 0x3df1bb0cc328f58a),
        (0x3a153ffa1086e9b6, 0xbd98fed0338869e7),
    ],
    [
        (0xbc7859259034ab4d, 0x3fd998cc7d04fa31),
        (0x3b7901f594620b2a, 0xbef566ea85539f19),
        (0x3b21c8f3751428f3, 0x3e9bb740ddebd4d8),
        (0xbae2004edc3fa703, 0xbe41f2c3b3d1a345),
        (0x3a85a5145ee0876b, 0x3de73fb5ec51d61a),
        (0xba287e2e6e9ed12f, 0xbd8e1e5c9a4df901),
    ],
    [
        (0xbc54b777a0a002e1, 0x3fd9978fb248dfad),
        (0x3b7035f7387ad73d, 0xbef2512597e10e31),
        (0xbb3dd259f069050f, 0x3e95f1a8fe148c6d),
        (0xbabec0792f1e3615, 0xbe3a4ab7b4194db1),
        (0x3a79ccd625fa1f7d, 0x3ddf812661a59126),
        (0x3a2db8bdd928811e, 0xbd82e0961073725a),
    ],
    [
        (0xbc61e3a9852c780c, 0x3fd9967f0a3c109b),
        (0x3b71529a85abb2bf, 0xbeefb53b02768dbe),
        (0x3b3a5fb9cad08c6b, 0x3e91ab7ac1437897),
        (0xbace10e4b69cbb65, 0xbe33b207db841306),
        (0xba4c0e06980d23ca, 0x3dd5f48751a31643),
        (0xba1ee2ef01413ab6, 0xbd7879f894926485),
    ],
    [
        (0xbc58dc1a2a2b95f0, 0x3fd99591e544ab43),
        (0xbb8971f57e70b9af, 0xbeebb6701440d53d),
        (0xbb2e1bef09c3d3eb, 0x3e8cdffa11e50ea5),
        (0x3abf513f28d67889, 0xbe2e16951ec1b80d),
        (0xba61a281fe4aded0, 0x3dcf5adce15a2818),
        (0xb9fb96c5632eb6ec, 0xbd7056ba6422aaf9),
    ],
    [
        (0x3c7d57db155c877c, 0x3fd99462efe8dcd0),
        (0xbb4acee94c7d1e6b, 0xbee6fff910c0abfa),
        (0x3b29d416ce8fbc63, 0x3e85d4de56f3e4b7),
        (0x3aa1138cf071b61b, 0xbe24b94adb6227ed),
        (0xba54fedd2a021358, 0x3dc3ac6d44f73cfb),
        (0x3a01b843422885f6, 0xbd62ad7f600dd865),
    ],
    [
        (0x3c6bdfef96e24cf0, 0x3fd99319f872f684),
        (0xbb8256bb34dd4a9c, 0xbee261337e310a63),
        (0xbb19fee3a264402e, 0x3e7f30cdd419ee33),
        (0xba9f0992085fd4fe, 0xbe1a7782c1e38054),
        (0xba4b553e1762131f, 0x3db675a7d0b7345d),
        (0x39bdd53f917891b6, 0xbd530f5f38795847),
    ],
    [
        (0xbc5baec8ecab843a, 0x3fd9921018517c85),
        (0xbab80d38070f796e, 0xbede0c2a7695aa1f),
        (0xbb1cbf81c9acde88, 0x3e770ce904c45b60),
        (0xba94da161e78ebfa, 0xbe11aef6bdbef17f),
        (0xba0a0660f83a49f0, 0x3dab22214736bd4d),
        (0xb9d5817c9a7f00fd, 0xbd44d1427c50a716),
    ],
    [
        (0x3c75e04a5bc4de35, 0x3fd99134bf8c7f6a),
        (0x3b607b0b03d2afa4, 0xbed904ec2b7cd15d),
        (0xbb1bac24220376eb, 0x3e71837382a72c8d),
        (0xba8956309a50f633, 0xbe08850d00df46f1),
        (0x3a4a305a16dbeb96, 0x3da12a3d182560a2),
        (0xb9d5ac0f4d84072e, 0xbd3808920ab86828),
    ],
    [
        (0xbc412d4dbebf7afc, 0x3fd9907cb2df211f),
        (0xbb5403287c2578cc, 0xbed527b63c385c33),
        (0xbaf07cd0bd464a75, 0x3e6b3be81870d0a5),
        (0xba981163350198c1, 0xbe0187c34ee99ed8),
        (0xba3201435795355b, 0x3d9691a499cd9d86),
        (0x39803e456789cb91, 0xbd2d0e7a5b87cea1),
    ],
    [
        (0x3c6db9adfc08412d, 0x3fd98fe00f887358),
        (0xbb6d41dacdd90301, 0xbed21f27e6347279),
        (0xbb00238de8b5b06e, 0x3e659770a1f7729d),
        (0x3a96cec9cad1e559, 0xbdf9b9f7e07d600f),
        (0x3a241dbc1468863c, 0x3d8ea766ba4e921b),
        (0xb9c015c789f5e4cc, 0xbd22435600202edd),
    ],
    [
        (0x3c7840f31f77fdcb, 0x3fd98f592275929a),
        (0xbb5fae26fd55878a, 0xbecf64cafaf888cd),
        (0xbaee83745d1817f2, 0x3e6167f95a1dc15a),
        (0xba4a471453d56e51, 0xbdf34d4df2cc2214),
        (0x39d156c46ccc3a8d, 0x3d85679c81523c30),
        (0xb9a9bd1fb75d67bf, 0xbd17bcb0e5a2b9ff),
    ],
    [
        (0xbc5c12e43e9172b7, 0x3fd98ee3b2de1bfe),
        (0xbb58eade44b35fec, 0xbecb74c3c53ce6c9),
        (0x3af99a8ad8abd44f, 0x3e5c78f4899d386f),
        (0xba7cb9e93147cfab, 0xbded86ea627ba79b),
        (0x39f0034f5c72d976, 0x3d7e9f04d19ba861),
        (0xb9a1d7863c7a1436, 0xbd0fc1a7114194f0),
    ],
]);

/// c_6..c_14 for [I0_POLY_DD]
pub(crate) static I0_POLY_F: crate::common::Al16<[[u64; 9]; 33]> = crate::common::Al16([
    [
        0x3e7234e93862cbbd,
        0xbe460d72c16b6425,
        0x3e1a3170d377b1a2,
        0xbdede1c1737b8c25,
        0x3dc006f2743c1068,
        0xbd8f92a12172db4b,
        0x3d5b95a7639cf8fc,
        0xbd23d6b01672fd80,
        0x3ce1b64ef8ba3152,
    ],
    [
        0x3e61158c4135f263,
        0xbe32b8bbbf9275da,
        0x3e04821503a45d2a,
        0xbdd61c83d27a4cc3,
        0x3da70e65bd45c201,
        0xbd76d534e9d9b939,
        0x3d450f17cbc76bb2,
        0xbd11b989af4e4e4e,
        0x3cd98c23145bdf7a,
    ],
    [
        0x3e4be0ada3f0a14e,
        0xbe1ab32974a110cb,
        0x3de9dbc9cffb8f81,
        0xbdb9244e415470a4,
        0x3d88439a61de9eee,
        0xbd56ec55e6369036,
        0x3d24e3eac0d4d4bf,
        0xbcf23dca5e37e0ea,
        0x3cbd6bd983b093e8,
    ],
    [
        0x3e395ef4fd1fcb0e,
        0xbe0579340da9d480,
        0x3dd266a9c3cd8330,
        0xbd9fe343eab5c25a,
        0x3d6bcef301db4998,
        0xbd38358b89938bb1,
        0x3d04d0d75ff9ae5e,
        0xbcd19f815bc6dcd8,
        0x3c9c754aee5fcf49,
    ],
    [
        0x3e292da2f3760075,
        0xbdf31b365661ec7c,
        0x3dbd48e42c46fb31,
        0xbd86b0ce46e40ae3,
        0x3d51c4db795bd175,
        0xbd1c0c08637d0d8e,
        0x3ce62edecaebdc04,
        0xbcb196b681231643,
        0x3c7b33920dad2df5,
    ],
    [
        0x3e1ac1955f69f042,
        0xbde26facf4183baf,
        0x3da996a3c8aa6fe4,
        0xbd71e914fd0ca946,
        0x3d39515dd819f3e8,
        0xbd02128ff5b1fbdd,
        0x3cca04eb4cd89266,
        0xbc92f59024b24914,
        0x3c5b5f6b18d34416,
    ],
    [
        0x3e0e0bf39943bfab,
        0xbdd2fd14214b2de5,
        0x3d981f9e42841e0c,
        0xbd5ed6a0f550d640,
        0x3d23dbf061a71906,
        0xbce9cc5a13ebe117,
        0x3cb0e92fa427ab35,
        0xbc76812ea7489b32,
        0x3c3deee7eb789fec,
    ],
    [
        0x3e01a8cbdef8016c,
        0xbdc4a20145aa269b,
        0x3d8832db0999cb65,
        0xbd4c827e36701e2a,
        0x3d10e2f32eeaa960,
        0xbcd4229f263cf867,
        0x3c9831525b248131,
        0xbc5d78fca5bdfd6b,
        0x3c22006c48f02a96,
    ],
    [
        0x3df59321617b61cf,
        0xbdb77308392e43f7,
        0x3d798fcc3e702b23,
        0xbd3bf5ad5b40d0e2,
        0x3cfeb4d565a6c176,
        0xbcc0f1632c66fe62,
        0x3c82ce303455c634,
        0xbc451cc6252c820a,
        0x3c07c55ffb91ffde,
    ],
    [
        0x3de5e452a29a2f74,
        0xbda58dcf8927a447,
        0x3d65442e9b8107e7,
        0xbd2508671865c5ec,
        0x3ce4dbd7a7454e25,
        0xbca4bff58fd40204,
        0x3c64b85ade2244be,
        0xbc25190b9d1b583d,
        0x3be54658f21c682d,
    ],
    [
        0x3dd37164cca191a1,
        0xbd9104ba660f7aa6,
        0x3d4dd6578ee236f3,
        0xbd0a32e18053542b,
        0x3cc70bb0df02152f,
        0xbc844fdd0403a437,
        0x3c41f1bd14de2e60,
        0xbc0014969556148c,
        0x3bbc92f38552c079,
    ],
    [
        0x3dc2ce817c8377c3,
        0xbd7da5546999d26c,
        0x3d376468da714490,
        0xbcf27ae7a10ce7f4,
        0x3cad3cb6eb29b5e1,
        0xbc6728fb683e4a2b,
        0x3c22601e3e2e0956,
        0xbbdd7bbe9592307d,
        0x3b977a97e6a3fd6a,
    ],
    [
        0x3db37d2c636aae25,
        0xbd6bf23e9c8fba76,
        0x3d240de72ee2ad2c,
        0xbcdccf0f880a28b1,
        0x3c94b6904226faa8,
        0xbc4dd0e900790c2b,
        0x3c057c278060721f,
        0xbbbf3dc86fd36057,
        0x3b76923e46c237ef,
    ],
    [
        0x3da560a6c25dae68,
        0xbd5c1e5d9feb3546,
        0x3d128170ad22b2e1,
        0xbcc8604b2b5802ad,
        0x3c80112d0da5033b,
        0xbc3532b05de3a2c6,
        0x3bebfe27a8150241,
        0xbba29eb17632e6f6,
        0x3b58a31fbe4b2693,
    ],
    [
        0x3d989882ae574a41,
        0xbd4de1f05273fb20,
        0x3d0229cf5cf40797,
        0xbcb617f018d3e6bf,
        0x3c6ae4264d70f942,
        0xbc20604ce48c7155,
        0x3bd3f5bb3c054e65,
        0xbb887ad95fbf4f0e,
        0x3b3de235608cdaf3,
    ],
    [
        0x3d8d7915312341a9,
        0xbd40a2b4aac5d546,
        0x3cf2c9d405f57c57,
        0xbca53b0014f9ddd5,
        0x3c5800aa0fc0c4d2,
        0xbc0b26c4c1583281,
        0x3bbebb42e5069153,
        0xbb717c16f89932cf,
        0x3b23d0b01a813df4,
    ],
    [
        0x3d8249f6faa7ee31,
        0xbd3347d955dd1b5a,
        0x3ce4559e73420a37,
        0xbc957476c839c9c4,
        0x3c46a5aecf4a2075,
        0xbbf7eaa7bde61a93,
        0x3ba94504c394b2fe,
        0xbb5ad2972e8d7732,
        0x3b0c5e9e59924afe,
    ],
    [
        0x3d72e96ef840e0a1,
        0xbd2223ad18d9c16f,
        0x3cd16772a3a1b937,
        0xbc80b44b9779a09d,
        0x3c3009c95c91ae09,
        0xbbdece71998daa32,
        0x3b8d99a0085e0968,
        0xbb3cd7d73e379c75,
        0x3aebbc8485d5f4b5,
    ],
    [
        0x3d611f6391f2f923,
        0xbd0d529ffeefbfb5,
        0x3cb91d38344a2a32,
        0xbc6583e066aac6ca,
        0x3c126fd3ffc8796e,
        0xbbbf9aeae0e6ee5c,
        0x3b6b1931de1beb95,
        0xbb177e9dd7b018da,
        0x3ac4281b9a00dc6e,
    ],
    [
        0x3d50cec05e0a7aa9,
        0xbcf9fef6d4dc6374,
        0x3ca41b8faae8e77e,
        0xbc4f1cd2bb366351,
        0x3bf8134885af0bc2,
        0xbba2a21d031489d1,
        0x3b4cd9994a1170c7,
        0xbaf6899d1092b317,
        0x3aa174ac5c5a85fd,
    ],
    [
        0x3d419efa5841730d,
        0xbce8d9383f62cc45,
        0x3c9185e8310e301e,
        0xbc38b7efbecc2cbd,
        0x3be16fef2cbe5427,
        0xbb889af9c980abb3,
        0x3b315d1388d6ad5a,
        0xbad8b0eeaee28bcb,
        0x3a816e3fafe5709f,
    ],
    [
        0x3d3382f9916fc2fd,
        0xbcd948996ba39d74,
        0x3c80623b0991df3a,
        0xbc253c733ca59362,
        0x3bcb8792020e4688,
        0xbb71d8a9d6003e24,
        0x3b1724550cc7b93e,
        0xbabe3312a27963ca,
        0x3a63961aafab3fa6,
    ],
    [
        0x3d269fefbf94dd71,
        0xbccb1e805d15f744,
        0x3c7041483f437794,
        0xbc137d0e6b3f5c84,
        0x3bb75e3295433ff4,
        0xbb5c05d1ea169c9d,
        0x3b00cdfaf48236cf,
        0xbaa44398bdfeec91,
        0x3a484f5cc52f3e76,
    ],
    [
        0x3d1b4a2e958c61fd,
        0xbcbe6de913af51e9,
        0x3c60f7787e5fa75e,
        0xbc02ec1c23b18bd5,
        0x3ba51afecbd93951,
        0xbb478aed553757d2,
        0x3aea43aaaec0c1f2,
        0xba8d701dec13e200,
        0x3a306c9211ee71f7,
    ],
    [
        0x3d1107843b66d715,
        0xbcb1c0261c0f2443,
        0x3c5280febcb86693,
        0xbbf34a71a7849cf1,
        0x3b941ce7784e204d,
        0xbb34f8c56d6fd3a9,
        0x3ad5de9056967806,
        0xba76e614794080fa,
        0x3a17e21e1d20f5db,
    ],
    [
        0x3d01bbc585322140,
        0xbca0d68e081a58de,
        0x3c3ffa615db418c4,
        0xbbde5e1cc087a554,
        0x3b7cd71fc9bcf470,
        0xbb1b63ce161020a3,
        0x3aba041dc9af8194,
        0xba590b4c3d60a349,
        0x39f7caa6395178c7,
    ],
    [
        0x3cf02d0859be321f,
        0xbc8b7534eee67344,
        0x3c274e31484f9cc3,
        0xbbc3c83633b5445e,
        0x3b60cad4af392368,
        0xbafc8254c5823804,
        0x3a9833fe868e0d7f,
        0xba34c49aa5080800,
        0x39d1a21db835999d,
    ],
    [
        0x3cdff1d9c9784d0b,
        0xbc7882cd52c57437,
        0x3c12ced0d1b13356,
        0xbbacdd62d247775f,
        0x3b462690861ddea8,
        0xbae0ff9e184c15c9,
        0x3a7a17686bf575be,
        0xba14330f0109a570,
        0x39af01eecd76ff0a,
    ],
    [
        0x3cd0d3651bb0477a,
        0xbc678f6647c5b837,
        0x3c007edced692583,
        0xbb97197566f3606e,
        0x3b302c9668b2eff4,
        0xbac6a68cb76c8697,
        0x3a5fb8dc4612ef87,
        0xb9f65ffe2b9d0b48,
        0x398f56a9142034c3,
    ],
    [
        0x3cc2b481f1189b58,
        0xbc58155ea47562ad,
        0x3bef025d62a9b582,
        0xbb83f6c4738c8626,
        0x3b19b4e30cc29df3,
        0xbab08d0318592ada,
        0x3a4550221db2ed22,
        0xb9db9d30fbab592e,
        0x3971c7e66c93f20a,
    ],
    [
        0x3cb5c31879639843,
        0xbc49eea4b2e69c06,
        0x3bdee6f5627d61af,
        0xbb7269adec13f9b6,
        0x3b05f15c0ad3fc53,
        0xba9a266401052090,
        0x3a2f2a38b52437eb,
        0xb9c2ab1e90925551,
        0x39563ff3d6a49ab5,
    ],
    [
        0x3caa52f9c6707228,
        0xbc3d319a79303188,
        0x3bd0303f71f6f11a,
        0xbb61f438cab893e9,
        0x3af3e99a1bb23b79,
        0xba8615c1a2624a28,
        0x3a187ec80811ce0e,
        0xb9ab4ac8d4d71a2b,
        0x393e45a5fec33605,
    ],
    [
        0x3ca0779c1d199938,
        0xbc311411b5a39be1,
        0x3bc1b66bf94b55ac,
        0xbb525ee4bdb94843,
        0x3ae30db81769b0d3,
        0xba73c31c671b58cf,
        0x3a047f626a8103df,
        0xb995584d81b03969,
        0x392623e1e87b20ab,
    ],
]);

/// 1/(2^(2k+1) k! (k+1)!), k = 0..103: I1(x) = x^1 sum_k c_k x^(2k)
pub(crate) static I1_SERIES: [DyadicFloat128; 104] = [
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -128,
        mantissa: 0x80000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -131,
        mantissa: 0x80000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -136,
        mantissa: 0xaaaaaaaa_aaaaaaaa_aaaaaaaa_aaaaaaab_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -142,
        mantissa: 0xe38e38e3_8e38e38e_38e38e38_e38e38e4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -148,
        mantissa: 0xb60b60b6_0b60b60b_60b60b60_b60b60b6_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -155,
        mantissa: 0xc22e4506_72894ab6_cd8efb11_d33f5618_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -162,
        mantissa: 0x93f27dbb_c4fae397_780b69f5_333c725b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -170,
        mantissa: 0xa91521fb_2a434d3f_649f5485_f169a743_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -178,
        mantissa: 0x964bac6d_7ae67d8d_aec68405_485dea03_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -187,
        mantissa: 0xd5c0f53a_fe6fa17f_8c7b0b68_39691f4e_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -196,
        mantissa: 0xf8bb4be7_8e7896b0_58fee362_01a4370c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -205,
        mantissa: 0xf131bdf7_cff8d02e_e1ef6820_f9d58ab6_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -214,
        mantissa: 0xc5e72c48_0d1aec75_3caa2e0d_edd008ca_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -223,
        mantissa: 0x8b2f3e16_8a9f983b_f266cece_b821c84b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -233,
        mantissa: 0xa9ac2e6e_5fd87f11_007d53e1_2e7c13dc_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -243,
        mantissa: 0xb4fbed42_885e6567_77fd2645_86eabfda_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -253,
        mantissa: 0xaa5684f3_532baabb_bc398d6e_9d192d09_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -263,
        mantissa: 0x8e814565_80248824_96c6bc98_c65b5633_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -274,
        mantissa: 0xd5573c7a_0335319e_13208a9f_d99c3333_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -284,
        mantissa: 0x8fb96c1c_4d9d1957_a1189e10_1140cef5_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -295,
        mantissa: 0xaf34ef11_6fae71c9_e8f48fec_93d0393e_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -306,
        mantissa: 0xc22b25c1_508c2103_39940459_4c42bdc6_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -317,
        mantissa: 0xc4788f6f_9f6a6023_a48188f4_28bcf4a4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -328,
        mantissa: 0xb63be1cb_b541469f_34694ecc_34a06c30_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -339,
        mantissa: 0x9b819b21_e259d5dd_30233fd3_cd55b1a8_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -351,
        mantissa: 0xf4fb70d9_387a9ee6_4d6927e6_7b6847ec_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -362,
        mantissa: 0xb2ad2d1b_e04217fe_c308dda5_e9affa1c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -374,
        mantissa: 0xf2044d5a_95582b56_5d81d998_f0ad5831_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -385,
        mantissa: 0x989a0af1_3c1e5f6c_aefadc6f_91739b3c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -397,
        mantissa: 0xb39d2e6c_8fbc2c0c_931a51ba_0c4d382f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -409,
        mantissa: 0xc5c4bdda_14a0f24a_679d4136_8e5eef22_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -421,
        mantissa: 0xcc25ed44_36538ec0_6af4e87a_616a412c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -433,
        mantissa: 0xc5f63b68_eedca974_c4ce74d3_c34fc313_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -445,
        mantissa: 0xb4abca87_03117cfe_6b844b97_bda9149a_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -457,
        mantissa: 0x9b77dc50_09863a82_4c2b4780_6c21a101_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -470,
        mantissa: 0xfcb2912b_222c41d7_d943e86f_36aa1042_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -482,
        mantissa: 0xc244166c_7fbf9f03_ba3ef7e0_a506f7be_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -494,
        mantissa: 0x8d7c3d7c_8a31fa2f_243af843_7948716e_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -507,
        mantissa: 0xc3855763_3520ca03_a67e6751_26bd3e6f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -519,
        mantissa: 0x805786d1_87f603f2_a46d3aa0_eb7ae8a7_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -532,
        mantissa: 0xa0455730_1dec09ec_d253f44c_1354cd9e_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -545,
        mantissa: 0xbe9cccc9_22199dca_dd0206e5_086bfe5b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -558,
        mantissa: 0xd827768b_10d70648_fce3f6ce_fded4820_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -571,
        mantissa: 0xe9fa01ab_a3d17b2a_be64a114_04402b6f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -584,
        mantissa: 0xf2031c1a_853e0a84_21816d34_406378f4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -597,
        mantissa: 0xef70a651_26154fe8_6272b1cb_5143fdf9_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -610,
        mantissa: 0xe2d08a9a_128cf726_7df014a5_2038d42a_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -623,
        mantissa: 0xcde712b3_cf7a8595_5376165f_6ef40b0b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -636,
        mantissa: 0xb34a13c4_9fc38082_067f3491_cad7fbaf_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -649,
        mantissa: 0x95df0bb7_cbf9bb76_183d3196_152f6c9d_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -663,
        mantissa: 0xf0bc01f4_d4cac380_74092548_9db6642c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -676,
        mantissa: 0xb9e810f4_ac0cf219_d58dd1e2_5bace643_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -689,
        mantissa: 0x8a25f297_5994f3d0_51690400_441fe0fc_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -703,
        mantissa: 0xc5b693e6_06331899_9709dc94_81b2e6c1_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -716,
        mantissa: 0x8855e773_5892f16a_6d527acc_1d718992_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -730,
        mantissa: 0xb54effef_2bfbef43_b9f20263_e4a99bb0_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -744,
        mantissa: 0xe8a81994_6e55e41b_e1220459_b0021048_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -757,
        mantissa: 0x9020465c_427dff23_63f9323d_71d59ae4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -771,
        mantissa: 0xac83656c_c9147e71_e1257d84_f22fb476_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -785,
        mantissa: 0xc79bcb44_4ec5d9c0_ccf82db9_ef702ed0_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -799,
        mantissa: 0xdf631785_3d93d650_e9dcf28b_423d326f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -813,
        mantissa: 0xf1ef0ab7_8ffda858_b6e20646_67f56213_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -827,
        mantissa: 0xfdb3c14f_1b62de69_e027dfc7_cc92affd_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -840,
        mantissa: 0x80dd55ff_8be0f300_f3e37ddb_5397b6da_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -855,
        mantissa: 0xfdc39d88_f3f21d8b_b8e36dfe_ac7d77d5_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -869,
        mantissa: 0xf249dde6_6a2ad627_1e90d20b_dca9eb8d_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -883,
        mantissa: 0xe06d2d69_2b57baab_b41b28ae_f04a073a_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -897,
        mantissa: 0xc9c45faa_be742e74_288d4a8f_573dd57f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -911,
        mantissa: 0xb0233ec8_1fd2c381_8e8efc57_9853a923_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -925,
        mantissa: 0x955edea2_b73cc082_38a7e600_4ae76ff3_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -940,
        mantissa: 0xf634bc8a_66610bdc_83b53f5b_a73f0bf9_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -954,
        mantissa: 0xc545e5fd_eaab814a_872d7812_f3c72609_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -968,
        mantissa: 0x99bc1f2a_682b414c_64ab083d_870913e7_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -983,
        mantissa: 0xe92296f3_715413c9_9fc4e801_8ee30541_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -997,
        mantissa: 0xac0ed397_28bdba48_f88aad9f_8c0c3144_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1012,
        mantissa: 0xf747ca3c_3b457dfc_017f449f_98972e8d_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1026,
        mantissa: 0xad145374_e02b0a50_2571c064_81e6946c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1041,
        mantissa: 0xec133301_1bef58a8_a6540e84_250860bc_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1055,
        mantissa: 0x9cec70ac_3c1d253f_2a2dbcb5_3b6e5865_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1070,
        mantissa: 0xcb679e5c_55b26a9b_c2038c42_684141f9_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1084,
        mantissa: 0x809267e4_66355c09_f5e52a83_bbe4fb8f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1099,
        mantissa: 0x9e936cc9_d6c904e7_83eaede7_28a5ddb1_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1114,
        mantissa: 0xbede6eee_943db5b5_d807bd14_ba7121b5_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1129,
        mantissa: 0xe044a887_cdc2441a_40f41701_e2436c32_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1143,
        mantissa: 0x80a7e39e_eff13cb9_70d7c053_b0693956_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1158,
        mantissa: 0x902dd29b_d74fc32c_f85454b2_1dbcdf1b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1173,
        mantissa: 0x9ddc5bd1_04ed0ee7_ac99ebd2_6a540782_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1188,
        mantissa: 0xa8e9a563_4399575f_265c78b8_7c78f14b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1203,
        mantissa: 0xb0ad4290_18af087e_b7f1d987_b317bc52_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1218,
        mantissa: 0xb4b0f0ea_4d4689ad_c43dfa05_b384bf52_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1233,
        mantissa: 0xb4bc3cae_18280c2e_87266c6c_7a4c6418_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1248,
        mantissa: 0xb0d97579_4dd24d3c_152f4295_eeec7217_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1263,
        mantissa: 0xa9536109_81af24f7_94f10ca6_0e0ca260_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1278,
        mantissa: 0x9eac3177_4f103dd1_1af1ee73_aa11943c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1293,
        mantissa: 0x918f3a47_438a9209_27cc1b3f_46c1bfe2_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1308,
        mantissa: 0x82bf87e2_984a2b25_ddaf40e5_4d07dbf7_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1324,
        mantissa: 0xe60b7d99_3d35f5b4_1b98a372_0392aa9c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1339,
        mantissa: 0xc63f024b_128c538d_43082502_53fa5394_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1354,
        mantissa: 0xa7643907_ec9ecdf6_67c720ac_86de3cc1_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1369,
        mantissa: 0x8a8321d9_40befc24_54a1e07e_364c1e00_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1385,
        mantissa: 0xe0b1082b_65e2faa7_6af969bc_0282929a_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1400,
        mantissa: 0xb2abe283_9f18959e_07096c61_9de6e8f9_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1415,
        mantissa: 0x8b517138_61eed061_7d52ef31_119d31d5_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1431,
        mantissa: 0xd51647d7_49e30991_7a482b1e_8108e6b3_u128,
    },
];

/// (-1)^k a_k(1), k = 0..40
pub(crate) static I1_HANKEL_HARD: [DyadicFloat128; 41] = [
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0x80000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -129,
        mantissa: 0xc0000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -131,
        mantissa: 0xf0000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -131,
        mantissa: 0xd2000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -130,
        mantissa: 0x93a80000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -129,
        mantissa: 0x8e1e8000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -128,
        mantissa: 0xad352c00_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -127,
        mantissa: 0xff2c0c40_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -125,
        mantissa: 0xdc490693_40000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -123,
        mantissa: 0xd9fd992c_62000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -121,
        mantissa: 0xf3321ee2_50880000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -118,
        mantissa: 0x96f6055a_4ce5e000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -116,
        mantissa: 0xce645b51_75224840_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -113,
        mantissa: 0x9a0cc077_9194f901_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -111,
        mantissa: 0xf94ca2e6_11e1a789_0c000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -108,
        mantissa: 0xd95b9e06_fdfd8ade_b0100000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -105,
        mantissa: 0xcb22df70_08df3408_9e0af400_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -102,
        mantissa: 0xca937b87_05152d11_106e3790_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -99,
        mantissa: 0xd6b5a642_70b871c4_1614d18e_a0000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -96,
        mantissa: 0xf104bfe5_1b95c820_88c9798c_f1800000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -92,
        mantissa: 0x8ed283b6_76d8a84a_7aa83087_384ec000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -89,
        mantissa: 0xb23587c6_87b89fb3_ca30b7fb_02424300_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -86,
        mantissa: 0xe9850dbb_f74ca716_517d4b43_a43b8dfa_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -82,
        mantissa: 0xa04e8e62_836b2470_f928889f_bd2d67a3_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -79,
        mantissa: 0xe620c566_6ba84ed0_2dadb021_5012ae47_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -75,
        mantissa: 0xac6158fc_28cd5a65_60ef9f88_50383baa_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -71,
        mantissa: 0x868445d2_ed1217d9_1c561107_86996b7b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -68,
        mantissa: 0xda5b2874_2a9b25d2_a6710ac1_1aef435c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -64,
        mantissa: 0xb80e1fbd_eb0e58f3_eab96d6c_0e7d3fda_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -60,
        mantissa: 0xa0e64732_5ea80f47_6fe23cb0_bcf13756_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -56,
        mantissa: 0x91b08277_68822c3c_1581d9c0_d4ae69e7_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -52,
        mantissa: 0x887947a2_0c69f046_7a150e5d_bad7407f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -48,
        mantissa: 0x841be6a7_8da44ce7_390d81f8_1b6d7e1f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -44,
        mantissa: 0x8403e194_e38a8c1f_0f03226c_1cdcde94_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -40,
        mantissa: 0x880cb4a6_e8d91358_3e3c5910_01463525_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -36,
        mantissa: 0x90762d4e_b7217806_c8f0e115_65029b0f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -32,
        mantissa: 0x9de92ddb_e0836b08_bffb4e09_e2ea03d4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -28,
        mantissa: 0xb18cb828_242a3fa4_984a49da_24981770_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -24,
        mantissa: 0xcd2eac2f_a6d89d05_86f06066_0a650674_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -20,
        mantissa: 0xf387db71_c9e02cd4_8f63c3a5_6b6a0f81_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -15,
        mantissa: 0x945485ef_4815774e_2aa2d6f0_8772f97f_u128,
    },
];

/// (-1)^k a_k(1) for k = 1, 2, 3 (exact), then k = 4..13
pub(crate) const I1_HANKEL_Q: [u64; 13] = [
    0xbfd8000000000000,
    0xbfbe000000000000,
    0xbfba400000000000,
    0xbfc2750000000000,
    0xbfd1c3d000000000,
    0xbfe5a6a580000000,
    0xbfffe58188000000,
    0xc01b8920d2680000,
    0xc03b3fb3258c4000,
    0xc05e6643dc4a1100,
    0xc082dec0ab499cbc,
    0xc0a9cc8b6a2ea449,
    0xc0d341980ef2329f,
];

/// sqrt(x) e^-x I1(x) = sum_k c_k (x - c)^k on 33 intervals of 1/8 binade
/// covering [7.5, 128); c is the interval midpoint. c_0..c_5 as double-doubles.
pub(crate) static I1_POLY_DD: crate::common::Al16<[[(u64, u64); 6]; 33]> = crate::common::Al16([
    [
        (0x3c7417a7afe55c75, 0x3fd83d719e5156e5),
        (0xbc038864a9fa4657, 0x3f666ef79004469c),
        (0xbbd190b5084230ed, 0xbf387e38f23f7865),
        (0xbb6c2b4e22f673b4, 0x3f0af7ea587aa9a6),
        (0x3b5656ce83a64954, 0xbede05a8cc439cfe),
        (0xbb5e18c9556cf260, 0x3eb0ecca956846fa),
    ],
    [
        (0xbc6a204e51946f5e, 0x3fd85bf8becec1b7),
        (0xbc0396a8a2b72de3, 0x3f6276f8b3d1102d),
        (0x3bd1fc40868ab462, 0xbf3240567977324f),
        (0x3ba6fbe5ed332cae, 0x3f0226a804524385),
        (0x3b759ec702c3f07c, 0xbed23278496fb324),
        (0xbb3276aca020ae36, 0x3ea26e1f3e43f77b),
    ],
    [
        (0x3c7a3e846e3808dd, 0x3fd87cd7a84292ca),
        (0xbbfef2e28a308c4d, 0x3f5d42973d51738e),
        (0xbbc370fd52104616, 0xbf29b2c998e897d2),
        (0x3b846db9da9ac2aa, 0x3ef6aa415bbda34f),
        (0xbb586c157bc0906e, 0xbec418d82796af44),
        (0x3b3331494c109523, 0x3e91f18d5059bb11),
    ],
    [
        (0x3c606b036090c0ad, 0x3fd8973584f8de90),
        (0xbbe65d955ef27c0d, 0x3f57c29e83d85015),
        (0xbbb7a7f1ab1e2293, 0xbf22c89ce8f7a844),
        (0x3b85f90ce1c5ae7f, 0x3eedca3338139f32),
        (0xbb53d6803c45f313, 0xbeb7b60d9a529f73),
        (0xbb26faf0df3824ec, 0x3e82f6343e42f303),
    ],
    [
        (0xbc7f870532bf2af4, 0x3fd8acd5409a1b23),
        (0x3bffa0b84d225227, 0x3f53ae2310479a71),
        (0xbba0cb0c24d87a6d, 0xbf1c4c2d1e6418b4),
        (0x3b26061cde44594b, 0x3ee464511c797e81),
        (0x3b3f71aca9950777, 0xbead78a097d5657f),
        (0xbb142af3f0848245, 0x3e755e333401803a),
    ],
    [
        (0x3c5b9f9c13c46e38, 0x3fd8bee408bef1e9),
        (0x3be2c5c4813126f0, 0x3f5091bc34aed401),
        (0x3bb01d250411b7c4, 0xbf15d940b43c0661),
        (0x3b77a52e81e6e1d2, 0x3edcdd279ce102d3),
        (0x3b3884dcb9e56a48, 0xbea31b53ad42671d),
        (0xbb0e63904e3c64c7, 0x3e695c0413d8ee93),
    ],
    [
        (0xbc71a2cbd14373fe, 0x3fd8ce32d9787a12),
        (0x3bea7fab4e711138, 0x3f4c4908e35d61d2),
        (0x3bb4bdcbc3b39150, 0xbf1138e8815aec48),
        (0x3b70f22f48966e79, 0x3ed501257a069cb9),
        (0xbb3d76e425061fdc, 0xbe99a94bb4bbb6a9),
        (0x3aa936284b5e38e6, 0x3e5f698a283fc197),
    ],
    [
        (0xbc6a97fd701ba710, 0x3fd8db57531fbd01),
        (0x3be6b16a73d2b411, 0x3f486d2097b6a4d4),
        (0xbbacc809313bbad2, 0xbf0ba221f5cc7d52),
        (0x3b6a89bcea94b354, 0x3ecf4d12685a62a2),
        (0xbb205c2d402c4153, 0xbe91c0b9eb5e8a17),
        (0x3ae7e0195ff2f60c, 0x3e542b65744e05a8),
    ],
    [
        (0x3c7a7b54c5c5cac7, 0x3fd8e6bf6fae06bd),
        (0x3be236b84240b96c, 0x3f454e9d006b4fed),
        (0x3ba67c7bd5843969, 0xbf0681f2f06dcc9d),
        (0x3b56d480edb17746, 0x3ec7cd20de1faf86),
        (0x3b05eee0abf9bc8d, 0xbe8932f63f9087b1),
        (0x3ad9deaff16266f2, 0x3e4ab6c64d081cd6),
    ],
    [
        (0x3c7bbb2d7568b14c, 0x3fd8f549cc30bcb2),
        (0x3bef5e0998823e0f, 0x3f41a400ee7b871e),
        (0x3bacc933a4fa672b, 0xbf00f378b251d3e9),
        (0x3b33648dc7da27ba, 0x3ec04d689ec8477d),
        (0x3b12c24395779a90, 0xbe7f62e23a1b4a7f),
        (0x3aa75fe6d2539f69, 0x3e3e3e7f08881e7d),
    ],
    [
        (0xbc7138cd57710855, 0x3fd9050992de3dba),
        (0x3bdfee0792a740ca, 0x3f3c1f024a834385),
        (0xbb82667f4d9b7c7b, 0xbef81e4f5e91fa5b),
        (0x3b33fed518282be2, 0x3eb4b2f18b5b477c),
        (0xbaf6984b0abb32e9, 0xbe71c6e577c5512c),
        (0xbab626d3c9131e55, 0x3e2e8edd1fe349de),
    ],
    [
        (0x3c764e573e0077c8, 0x3fd911bc91950e1a),
        (0x3bd5469b32d3d84d, 0x3f36f07e36ba4bc5),
        (0xbb841a85fb967258, 0xbef1c4281f9d008f),
        (0x3b4dd491851e332c, 0x3eab889f3e5b1030),
        (0x3b01420ee070a469, 0xbe6558ebd2513f4b),
        (0xbacfeefd01bb4366, 0x3e208f900151de64),
    ],
    [
        (0x3c54708c3e11552b, 0x3fd91c31a81290db),
        (0xbbc45c8155ca199d, 0x3f3311a027b6ecdf),
        (0xbb2fbef708b90165, 0xbeeaed370b712162),
        (0xbb3d9816c3ea52a0, 0x3ea304eb807d82a9),
        (0xbaf74b59bc4b795b, 0xbe5ae1416952826a),
        (0xbaaa7c0d8c5fe472, 0x3e1300f46e88a634),
    ],
    [
        (0xbc56110db0a6a3fc, 0x3fd924f488310240),
        (0x3baf8e2bc35ba7a0, 0x3f3019fdb1975320),
        (0x3b84169631c185c1, 0xbee4e405d9f47538),
        (0x3b2df24dc7d1dbb8, 0x3e9b1d26744de2b6),
        (0x3ab5b36eb5dc4bba, 0xbe519a168194c147),
        (0x3aaaea5753a210ac, 0x3e06dcd6f4d9198e),
    ],
    [
        (0xbc75530df74ec575, 0x3fd92c66f0f20b1f),
        (0xbbc557854d5340b9, 0x3f2b8daf4b314448),
        (0x3b62b4a44de45e65, 0xbee0885373bc1852),
        (0x3b27ef3f539931b6, 0x3e93d86d1e419008),
        (0xbad0d2fbfdf1d241, 0xbe47d45bb1e558fa),
        (0xba64d650a07567dd, 0x3dfc9f6c6f4268bc),
    ],
    [
        (0x3c77e39d7ab21000, 0x3fd932cf550cb85d),
        (0x3bc0facc502282bb, 0x3f27d7c953099b8f),
        (0x3b7481a86a3a4d6b, 0xbeda9d502859261c),
        (0x3acb158d46d26f73, 0x3e8db73b4203614f),
        (0x3ae8355adb48ecc7, 0xbe4097f23bca5bd0),
        (0x3a83bfdf89a477dd, 0x3df2897c3f32f07e),
    ],
    [
        (0xbc5d1265751d7a0e, 0x3fd93861c3d9f1ad),
        (0xbbcb5643abb3aee9, 0x3f24d5a4088adb65),
        (0xbb76026533e00a93, 0xbed5bd1e62ad922d),
        (0xbb284012e496a1a6, 0x3e86afe79d1ec15d),
        (0x3aaaf0ab31d1e403, 0xbe37aea760f342a9),
        (0x3a42b680c186d098, 0x3de8ba1170a94dd8),
    ],
    [
        (0x3c7862f522348efc, 0x3fd93f7faae7f398),
        (0x3bcd1fe76c11e677, 0x3f2149863e8eb177),
        (0x3b3bed50da9bcc96, 0xbed06dede3c744d3),
        (0xbb1b03049ab6b2e8, 0x3e7f3be1bff85144),
        (0x3ac1396b83bee518, 0xbe2db1e044788e77),
        (0xba75018f8d56d5b5, 0x3ddc3caaa421a079),
    ],
    [
        (0xbc79ec7cb2e3bcee, 0x3fd9473979c11f63),
        (0xbbac75eda280496e, 0x3f1b9f3868dd676e),
        (0xbb6233e93f843a93, 0xbec77674c397bc72),
        (0xbaf5bbcae225491a, 0x3e73eebbfdb94b2e),
        (0x3aa1a995d8ac5804, 0xbe20ef9c5572f232),
        (0x3a6328ec563ac211, 0x3dccc8b96f0ff709),
    ],
    [
        (0xbc751aa2838ecf4f, 0x3fd94d779907cd04),
        (0x3b4d430b2642ee2e, 0x3f1692e99c27367e),
        (0x3b571dd7b8fa213c, 0xbec1556885cb45c6),
        (0xbb06d14f30928ccc, 0x3e6a9f67a9316cd2),
        (0xbabfc101ea02051f, 0xbe14727d64158f88),
        (0xba59c38107c4e2f7, 0x3dbf6988dd41cd22),
    ],
    [
        (0x3c37f184e20e16e6, 0x3fd9529dcd5fa340),
        (0x3b69ce71ff6cc244, 0x3f12cb0c93bedba3),
        (0x3b52a30a793520ef, 0xbeba5534e61a0266),
        (0x3af8dff9fe8fcc57, 0x3e62734dc886d297),
        (0xbaa1631142f1c044, 0xbe09db81792e2b4c),
        (0xba51e7a075d716ca, 0x3db21eedf842f33f),
    ],
    [
        (0xbc638627b84e35ce, 0x3fd956efb7251595),
        (0xbba5b54476756c11, 0x3f0fc6e7c7bfc3f5),
        (0x3b51efc5361a398c, 0xbeb478413088a2b4),
        (0x3af7ab2f27443c0b, 0x3e5a5fbf2432b276),
        (0xbaa806ed545d7ffa, 0xbe00fdf3f081cd4a),
        (0x3a43c23945a1ba60, 0x3da5e58d8febaf96),
    ],
    [
        (0x3c6a8a5a7ebd5474, 0x3fd95a9ccd3b4eae),
        (0xbb9b308b5e4ef624, 0x3f0b37a741bcaca4),
        (0xbb4d4f197f86bc93, 0xbeb039ce3e85f386),
        (0x3af9b25c1f08b4ca, 0x3e5358f52194389e),
        (0xba976118fb22b9d7, 0xbdf712423b116135),
        (0xba2d0fb8b439c973, 0x3d9b8387d244785e),
    ],
    [
        (0x3c66979bb0a1c585, 0x3fd95dc75b45871f),
        (0xbb927965e7c0b725, 0x3f0792bccfa91501),
        (0x3b27fe16f3c759ca, 0xbeaa28324148ccbb),
        (0xbaeaa49536f5dd43, 0x3e4d0694b0cc1d26),
        (0xba990c8002bb0e39, 0xbdf01afe535c431d),
        (0xba05f05d45834c4f, 0x3d91dfb554be4dc9),
    ],
    [
        (0x3c71cbc06d7ef0a6, 0x3fd96088c70f4fd3),
        (0x3ba3947f72d83f2d, 0x3f049d61c040942e),
        (0xbb4e3f781a91acd2, 0xbea56400e6758797),
        (0x3ae6b594cbf971ff, 0x3e463262009d22d3),
        (0x3a7ccea594b5b226, 0xbde708d6a78b6ac3),
        (0xba2294f19343fbe1, 0x3d87e7b40b69cbdd),
    ],
    [
        (0xbc6ee5f5a105ef82, 0x3fd9640e901504fb),
        (0x3bab70afbf49ffe3, 0x3f011f23df7202ec),
        (0x3b4463bb09216d74, 0xbea030d8d8203c6c),
        (0x3abbe3420e630386, 0x3e3e9f56d46900b0),
        (0x3a7e0dbeeefaba15, 0xbddcf5c27a4bcf8d),
        (0x3a14fd5c1b07ed3c, 0x3d7b6394c1a76791),
    ],
    [
        (0xbc7759261759a63f, 0x3fd967e28391f525),
        (0x3b9c2a938754dc4c, 0x3efb62e5e7f0ad70),
        (0x3b1a8f6e9601b287, 0xbe9728da3020106b),
        (0xbaa4fcf6cdf572ef, 0x3e3395f8591c5dc2),
        (0x3a7b65ad9c0655f3, 0xbdd090675238fa8e),
        (0xb9f85839353fb58e, 0x3d6c049c1c06d101),
    ],
    [
        (0xbc676416294fd345, 0x3fd96afb1832ba87),
        (0xbb90a0cddd6edcc9, 0x3ef66678603875fd),
        (0xbb3d0672f3990ccd, 0xbe9121c629629b4e),
        (0x3ac28ae7e9e56c3b, 0x3e2a34bc65d1b2a7),
        (0x3a660a1d2ca555b0, 0xbdc40b2cb1a5ecee),
        (0x39dbceed8db74670, 0x3d5ea95e324dbe46),
    ],
    [
        (0xbc679a0821dfe5b1, 0x3fd96d895af9ffc2),
        (0x3b9db2dbe53459a6, 0x3ef2a95e062cffa7),
        (0xbb2e6459685c06ba, 0xbe8a0ddacf1ea519),
        (0xbaba68f70047f6f1, 0x3e22301d4ff125fd),
        (0x3a5a9da751f9040c, 0xbdb964db3b1dfbaa),
        (0x39f42546890f1f60, 0x3d51ba57a87de533),
    ],
    [
        (0x3c576a3926467501, 0x3fd96fae99a01937),
        (0x3b5d21de9cf33175, 0x3eef92a3985eae05),
        (0x3b2c3bb682d591e2, 0xbe844562ee452428),
        (0x3a9f06f58cb9cf84, 0x3e1a07b8d17cb94c),
        (0x3a470c087e47c6af, 0xbdb0b68adde6af61),
        (0x39e3627742bb51d5, 0x3d45764ef0fd21a3),
    ],
    [
        (0xbc7031e5ab3294c4, 0x3fd971823c283746),
        (0x3b58151229556c7f, 0x3eeb0e4a192adbe5),
        (0xbb2f2ebb5a3472d6, 0xbe801491d6c5ea0d),
        (0xbab29770943f3613, 0x3e131d5c22ddc2be),
        (0xba43028c46ffebb7, 0xbda6b8d27045f465),
        (0xb9d9e9be2db90586, 0x3d3b02ab42025ac6),
    ],
    [
        (0xbbff9b5cc1a8f731, 0x3fd9731531048a8e),
        (0xbb7e162206890a93, 0x3ee771715561787b),
        (0xbb1cfd1819468572, 0xbe79f06fc7ed4c9a),
        (0xbaa1f17884db1352, 0x3e0cb39111060a9a),
        (0x3a3a2a05916a1379, 0xbd9fc21c20af2e3c),
        (0x39a908c3e2601179, 0x3d31920f9c5ccf08),
    ],
    [
        (0x3c7ebe048d722c8c, 0x3fd97474052ef100),
        (0x3b8c05d0eb5d611c, 0x3ee4822fbf54e5c7),
        (0xbafca705a870830f, 0xbe75396e3e738e04),
        (0xbaaac45f080f2037, 0x3e05f7232ab17850),
        (0xba222d24677f576c, 0xbd96bb899da8f168),
        (0xb9c4b1e145fef702, 0x3d2786ded614f240),
    ],
]);

/// c_6..c_14 for [I1_POLY_DD]
pub(crate) static I1_POLY_F: crate::common::Al16<[[u64; 9]; 33]> = crate::common::Al16([
    [
        0xbe834e38b07ced62,
        0x3e5625d461e7c0b1,
        0xbe294834c9f3366f,
        0x3dfc52a370314bbb,
        0xbdceb13a8e971bdc,
        0x3d9fbd8ca0222e75,
        0xbd6eeec8e0569543,
        0x3d3c18e5c12c186d,
        0xbd074104c94d14a9,
    ],
    [
        0xbe72e1bf19e95fd6,
        0x3e438bb50fbc927f,
        0xbe14578fa8570c07,
        0x3de5185878f675c9,
        0xbdb58b897b47d201,
        0x3d8566b410973a74,
        0xbd546e459459395f,
        0x3d22b7d811b1be0a,
        0xbcefdae151e8b6d0,
    ],
    [
        0xbe60290a74b8ed2d,
        0x3e2d668881cc80b9,
        0xbdfb018c991781fa,
        0x3dc8f9ea6fc266e9,
        0xbd971d6a098ab055,
        0x3d6537da4cc4130e,
        0xbd331f8aa0ef75db,
        0x3d00e97ee7831989,
        0xbccc7607ddab6eeb,
    ],
    [
        0xbe4e82467670a238,
        0x3e18ba2b79139556,
        0xbde4375dba404f8b,
        0x3db0ad70da95fa29,
        0xbd7bb8a7cb2d0588,
        0x3d471db5fdbb1ec4,
        0xbd133771122a2727,
        0x3cdfe22c21d7c77d,
        0xbca9aa219a2ea48c,
    ],
    [
        0xbe3f1d39b40ad641,
        0x3e06c54df26a3d15,
        0xbdd0c5a4deaab8b0,
        0x3d98e547e0ce51c7,
        0xbd62a0f32c879113,
        0x3d2c167c58269b71,
        0xbcf547ddad0f2861,
        0x3cc042fc1acc2be1,
        0xbc887e0bb23db34c,
    ],
    [
        0xbe30e13a16fb2fdb,
        0x3df68dbe601ca28d,
        0xbdbe4594ba04a17d,
        0x3d846de51af6c64e,
        0xbd4bc1f37098c531,
        0x3d12ff1d32d03cef,
        0xbcda310163aefed3,
        0x3ca24a197d450f2c,
        0xbc696d2ae0b15649,
    ],
    [
        0xbe23451d2dac053b,
        0x3de7b4db1ddf85b3,
        0xbdad427687c0e8af,
        0x3d722101aa9e743a,
        0xbd36931f46fdc5eb,
        0x3cfc463e6dffc3ad,
        0xbcc1d2f631112a5a,
        0x3c86c360aa5ac6d9,
        0xbc4d12f4ea8e3182,
    ],
    [
        0xbe16f4e09c71d4dc,
        0x3dda2ee05f51ee03,
        0xbd9defa4818ec495,
        0x3d6129d58f98f1b3,
        0xbd23c00df6d19b05,
        0x3ce6d2f168db7e0a,
        0xbcaa82f7adac9738,
        0x3c6f22a2ebd4d46d,
        0xbc324e529576e25a,
    ],
    [
        0xbe0c5c8d23e9167e,
        0x3dce2924cacbfe38,
        0xbd901149553b3e78,
        0x3d51283c970053fc,
        0xbd125e5ce8528c81,
        0x3cd3ba1cefe6c53d,
        0xbc954415c09a67ca,
        0x3c57211b3f6df3d0,
        0xbc192dc5d151be68,
    ],
    [
        0xbdfd2d1f05775e23,
        0x3dbc2e5aa4cf97c0,
        0xbd7b41f248d9f0a2,
        0x3d3a67d90d99f04d,
        0xbcf9a04265e987a9,
        0x3cb8eb35f2bc4742,
        0xbc784ab334e87796,
        0x3c38170196e92242,
        0xbbf7a2a15db5f924,
    ],
    [
        0xbdea493300dbf32e,
        0x3da6a1a340d19d9e,
        0xbd63810ce68145bb,
        0x3d20d3bdd26330ac,
        0xbcdd11dfdd55e252,
        0x3c9924658158f326,
        0xbc55c76a7cac450a,
        0x3c131c314f820c14,
        0xbbd09db0c59d699f,
    ],
    [
        0xbdd9b618267caca2,
        0x3d93f8f9c576e883,
        0xbd4f0d60a3947a62,
        0x3d08288ea38cd5d7,
        0xbcc2cfb53ec1a6d5,
        0x3c7d52839059afa3,
        0xbc36e0adcd350437,
        0x3bf20821851a9d09,
        0xbbac34d89ebfb75d,
    ],
    [
        0xbdcae262a17d9028,
        0x3d8306d32264eb8a,
        0xbd3af25976aafc44,
        0x3cf317ed24eadcac,
        0xbcab13647e2d1b20,
        0x3c6335f66cefa3a8,
        0xbc1b484d2718957d,
        0x3bd388a7be1ce6ca,
        0xbb8bca3ca1defa00,
    ],
    [
        0xbdbdb5388d940927,
        0x3d734f48dea0f64c,
        0xbd291d1628c88f27,
        0x3ce056c82016b28e,
        0xbc95457d9ffa1ce3,
        0x3c4bb5369ed8f7bd,
        0xbc020e91f72a376b,
        0x3bb7b2a9e075749c,
        0xbb6eedb008bcd6ee,
    ],
    [
        0xbdb1322750bf4f6f,
        0x3d64ab54198b98f0,
        0xbd18da81c9f934c8,
        0x3ccde595c55d6e06,
        0xbc81fd438e37e13f,
        0x3c35a881cd429581,
        0xbbea168b95a97138,
        0x3b9f9bb0e640ba88,
        0xbb530e75096d9c66,
    ],
    [
        0xbda4b6d264f36c12,
        0x3d57276610c0e7df,
        0xbd09e3a18122ff96,
        0x3cbcf50a8eb65b46,
        0xbc703335538629fc,
        0x3c2221f47a4da7a4,
        0xbbd44dc716f9a5eb,
        0x3b86d972e99eef58,
        0xbb399b6509e84ff0,
    ],
    [
        0xbd99d2e6c606c737,
        0x3d4af9f6d18c36f8,
        0xbcfc3020e068e4dc,
        0x3cad7655b15392cf,
        0xbc5ecd992fa6bffd,
        0x3c101b7b6e82e5d8,
        0xbbc0d9dcfffa0cd8,
        0x3b71b4c34b793220,
        0xbb22895a20f59b1c,
    ],
    [
        0xbd8adb24aae54a40,
        0x3d398c41bb285659,
        0xbce84f03f4fbad21,
        0x3c97227bb3b525a9,
        0xbc4605c59cb9c530,
        0x3bf4f7a9355454fd,
        0xbba3f8259ccf7a0a,
        0x3b5347c042b1af73,
        0xbb025f5e389de88b,
    ],
    [
        0xbd7876d6b030c25d,
        0x3d24cbc511fafc07,
        0xbcd1ae40ca9b7ffc,
        0x3c7e11b9ee08b6fc,
        0xbc2992dae4ee01c7,
        0x3bd5c0d04703e92e,
        0xbb8281ff3fc5ebd6,
        0x3b2fd65c94d71684,
        0xbadb1937d13e900f,
    ],
    [
        0xbd6821b3a9689262,
        0x3d128a762cc64d02,
        0xbcbc7e91f81ac866,
        0x3c65e60ffd2fb508,
        0xbc10d4ffda08814d,
        0x3bb9e0d1a760f96e,
        0xbb63e58810293800,
        0x3b0ede0fbc8791a1,
        0xbab7bd741324eb6a,
    ],
    [
        0xbd59668c9e172975,
        0x3d01cde545fdf29f,
        0xbca8f64c782b495c,
        0x3c51802dae1aeeab,
        0xbbf88ab9e21cc65b,
        0x3ba135ab6cf29685,
        0xbb4823af5508616c,
        0x3af10e0667df7d65,
        0xba97ed9b4ef68ebe,
    ],
    [
        0xbd4c382ecad86ced,
        0x3cf22f7fc1e7dfca,
        0xbc9770d69e4920ea,
        0x3c3e37a62360e8f3,
        0xbbe37a73e5c622f1,
        0x3b891d1df6fce7ce,
        0xbb30310c94e887d4,
        0x3ad5022ddf798970,
        0xba7b185df0db8120,
    ],
    [
        0xbd40683102cdfd5c,
        0x3ce391abc2696938,
        0xbc87579965f9dde8,
        0x3c2bd84f83911219,
        0xbbd09c056c1230d5,
        0x3b73d0fd28db1dc9,
        0xbb17a50636cefc9f,
        0x3abc5cdccfe34e3d,
        0xba60ec843aa917e0,
    ],
    [
        0xbd33d670bbff69eb,
        0x3cd604c1a24bf236,
        0xbc7870d924dfecad,
        0x3c1b219a91892d0e,
        0xbbbe1eaf98ff25de,
        0x3b60b846814f1ced,
        0xbb029068d26fbbcc,
        0x3aa4b4eee4ebd68c,
        0xba46fe7ddbc30f66,
    ],
    [
        0xbd28cf5320049a6e,
        0x3cc9c010cb7cab0c,
        0xbc6aba4e17842cd9,
        0x3c0bbe7067a33db4,
        0xbbaccce1a6bdb02e,
        0x3b4de6044afa7556,
        0xbaef0a641fe8a387,
        0x3a902d9179adf76a,
        0xba30cc4c0c88a927,
    ],
    [
        0xbd19e7816fed63dc,
        0x3cb8804ed5e537b1,
        0xbc572cd4c5c3d7a3,
        0x3bf5ebfbdb96da96,
        0xbb94bcbb7b1b666f,
        0x3b339dc0fe68c2ea,
        0xbad28ed8f3673be8,
        0x3a71ca8085e940fb,
        0xba10d53b8569cec1,
    ],
    [
        0xbd07b269d6d8fcd5,
        0x3ca40aff65c5c6c1,
        0xbc40f3f8af746d3c,
        0x3bdcae0d429b51fa,
        0xbb78429a241e4436,
        0x3b14857987dfcf77,
        0xbab15c372cf35826,
        0x3a4daf3288ce705c,
        0xb9e91d182e10f7fb,
    ],
    [
        0xbcf773ea517943d7,
        0x3c91f078f2c8eeaf,
        0xbc2b71e1d4ba89f5,
        0x3bc4fe7eb81c5fed,
        0xbb600f6001131d66,
        0x3af8923aa90dda95,
        0xba92cc2db7ddaee5,
        0x3a2d02c5c0a62e43,
        0xb9c632034df8c2b4,
    ],
    [
        0xbce8c0b5c26646da,
        0x3c8147f3becdb946,
        0xbc18214723a4dc62,
        0x3bb0d8d90f3718ea,
        0xbb47866d3bd22747,
        0x3ae06cd99ccdc911,
        0xba76efe7e9f02f91,
        0x3a102189cff7bd71,
        0xb9a68706eb062b62,
    ],
    [
        0xbcdb8fac9a5ab0c7,
        0x3c71b276115e04f5,
        0xbc06ba26054ea6dd,
        0x3b9d2ffb4a5fcc15,
        0xbb32be0ecce137c6,
        0x3ac812155b9c6367,
        0xba5eea29896de188,
        0x39f3f933e07fe3d6,
        0xb989a7539a50cecf,
    ],
    [
        0xbcd00ded45562fba,
        0x3c6315c7c100f92d,
        0xbbf6b031465f6dd7,
        0x3b8af8de2ecc4961,
        0xbb2008603ab834dd,
        0x3ab30f7576989997,
        0xba46a912f498ef62,
        0x39db14c514f4d416,
        0xb970193ff816d6fb,
    ],
    [
        0xbcc37142a56880d9,
        0x3c558396d11a1ef3,
        0xbbe7ce830c336a43,
        0x3b7a581410bbcaab,
        0xbb0d26fc6b92b3f5,
        0x3aa0214aa2b12577,
        0xba31d99a49fb9424,
        0x39c3d7b94a251080,
        0xb955f58d2b9008bb,
    ],
    [
        0xbcb859624c25d191,
        0x3c493355c69b4d6d,
        0xbbda14fd70ad070a,
        0x3b6afe9ff302cf47,
        0xbafbf08682718074,
        0x3a8ceaf14ec6ed50,
        0xba1dee4605e17856,
        0x39af1a07edefefa3,
        0xb94018950050b308,
    ],
]);

/// 1/(2^(2k+2) k! (k+2)!), k = 0..103: I2(x) = x^2 sum_k c_k x^(2k)
pub(crate) static I2_SERIES: [DyadicFloat128; 104] = [
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -130,
        mantissa: 0x80000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -134,
        mantissa: 0xaaaaaaaa_aaaaaaaa_aaaaaaaa_aaaaaaab_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -139,
        mantissa: 0xaaaaaaaa_aaaaaaaa_aaaaaaaa_aaaaaaab_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -145,
        mantissa: 0xb60b60b6_0b60b60b_60b60b60_b60b60b6_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -152,
        mantissa: 0xf2b9d648_0f2b9d64_80f2b9d6_480f2b9d_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -159,
        mantissa: 0xddebbc99_a7785563_34111eef_ccdaab89_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -166,
        mantissa: 0x93f27dbb_c4fae397_780b69f5_333c725b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -174,
        mantissa: 0x964bac6d_7ae67d8d_aec68405_485dea03_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -183,
        mantissa: 0xf07913e2_5e3d95af_7e0a6cd5_40964338_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -191,
        mantissa: 0x9b750f70_b90b5e2e_379f4e1d_4106a268_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -200,
        mantissa: 0xa5d2329a_5efb0f20_3b549796_abc2cf5d_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -209,
        mantissa: 0x946d6136_09d43157_ed7fa28a_725c0698_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -219,
        mantissa: 0xe22cc4e4_a1435761_69e7100f_eb36e579_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -228,
        mantissa: 0x9476a8a0_93dd6f2e_e06da965_08ac9161_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -238,
        mantissa: 0xa9ac2e6e_5fd87f11_007d53e1_2e7c13dc_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -248,
        mantissa: 0xaa5684f3_532baabb_bc398d6e_9d192d09_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -258,
        mantissa: 0x976959bb_d826d0a6_e0332862_52c10b96_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -269,
        mantissa: 0xf0022409_439bd7d1_d5849bf3_d4cfb99a_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -279,
        mantissa: 0xaaac3061_9c2a8e18_0f4d3bb3_147cf5c3_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -290,
        mantissa: 0xdb022ad5_cb9a0e3c_6331b3e7_b8c4478d_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -301,
        mantissa: 0xfed8a18d_b9b7eb54_3b9245b5_34179914_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -311,
        mantissa: 0x8712e29c_bd992218_81190e27_dc01e831_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -322,
        mantissa: 0x82fb0a4a_6a46eac2_6dabb0a2_c5d34dc3_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -334,
        mantissa: 0xe94268b2_d386c0cb_c834dfbd_b4008a7b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -345,
        mantissa: 0xbf647029_b41fcc23_ec7a272c_10697831_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -356,
        mantissa: 0x912cb4a6_a635b37e_fe773416_cddefb37_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -368,
        mantissa: 0xcc33a144_6e026490_dee58f99_0b124269_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -379,
        mantissa: 0x8586c993_149a937f_191b80e1_9f4527d4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -391,
        mantissa: 0xa2c67212_624287eb_654fda10_9b25faea_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -403,
        mantissa: 0xb96871fc_7356e325_c1236d23_25790030_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -415,
        mantissa: 0xc5c4bdda_14a0f24a_679d4136_8e5eef22_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -427,
        mantissa: 0xc5f63b68_eedca974_c4ce74d3_c34fc313_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -439,
        mantissa: 0xba5128db_3b2a08e6_5ee06df4_7b965d3f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -451,
        mantissa: 0xa52f5a15_0a1e9e2a_70edfbf8_72e3bb11_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -463,
        mantissa: 0x8a31a763_96b03402_0ad1231c_d1e500e4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -476,
        mantissa: 0xda8c993a_0fb792e4_3186d6dc_b9a7d6b6_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -488,
        mantissa: 0xa397a717_ffc9c946_81e42f0e_043bc327_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -501,
        mantissa: 0xe82e57c5_cf16efe4_55b61ab0_5e00ba24_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -513,
        mantissa: 0x9c6aac4f_5db3d4cf_b8651f74_1efdcb8c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -526,
        mantissa: 0xc856acfc_25670c68_06e8f15f_182a0105_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -539,
        mantissa: 0xf438e661_b3b0d22b_eb2a98d5_72ca5de4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -551,
        mantissa: 0x8dd9e5cb_430d1c1f_e5f599f7_d6a3b755_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -564,
        mantissa: 0x9d33f91f_5210bec0_b7eb9c39_72db1d2f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -577,
        mantissa: 0xa6622352_3b9aa73a_d708fb13_ec446327_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -590,
        mantissa: 0xa85b34f1_0ec6fc2f_6538a502_f523ce93_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -603,
        mantissa: 0xa305e39e_bd5551a3_aa848ed6_af28d87e_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -616,
        mantissa: 0x9735b1bc_0c5dfa19_a94ab86e_157b381c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -629,
        mantissa: 0x86778ed3_77d2a061_84df676d_5821fcc3_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -643,
        mantissa: 0xe57d89f1_7056670c_d51db3ed_d0709e50_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -656,
        mantissa: 0xbc12e187_463e68bc_5aa72520_bb367e42_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -669,
        mantissa: 0x9424ed82_f91a50ec_962d0340_610dc77e_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -683,
        mantissa: 0xe07daa35_f1920c32_844aa680_6eb3cd9a_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -696,
        mantissa: 0xa3bb327a_7d22505f_31142aaa_fb682718_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -710,
        mantissa: 0xe610f692_a577f763_987b2f38_71af9826_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -723,
        mantissa: 0x9bcfe3f1_89cc819e_33cbfa0d_d881c1cb_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -737,
        mantissa: 0xcb931661_e08b2798_64fdc3ce_7a01ce3f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -750,
        mantissa: 0x805cbeaa_2b38373b_8509f0be_b9623df3_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -764,
        mantissa: 0x9c5713ea_963a9297_3409f9c0_7b7b3b8b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -778,
        mantissa: 0xb8039f62_f89e64bd_bcf4ca27_68bb6b28_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -792,
        mantissa: 0xd16ce60c_e9ba98eb_db3f2362_8e195f48_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -806,
        mantissa: 0xe697d636_f53dc474_8e4f6dfb_1b15e17b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -820,
        mantissa: 0xf5c62344_a287c776_9126a0c9_8e2e1a7d_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -834,
        mantissa: 0xfdb3c14f_1b62de69_e027dfc7_cc92affd_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -848,
        mantissa: 0xfdc39d88_f3f21d8b_b8e36dfe_ac7d77d5_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -862,
        mantissa: 0xf613055e_03d3817f_bb0b1554_0c1c933b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -876,
        mantissa: 0xe77096d4_74b27881_11bc01f4_67cc5773_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -890,
        mantissa: 0xd3399426_bf61a0a1_9a73ea0e_0f54bb81_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -904,
        mantissa: 0xbb2572b4_a1cfefb9_a777ec1d_11d8e3b5_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -918,
        mantissa: 0xa10a4807_6d8d7f8c_651503f8_50c184b2_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -932,
        mantissa: 0x86a4d71b_affd127c_98071ea6_1f767a8c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -947,
        mantissa: 0xdad98b25_b056436e_adf67135_0670ee32_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -961,
        mantissa: 0xacf3a30f_b530a975_f1406945_37ea3663_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -975,
        mantissa: 0x84f5ba16_d6a1f348_fd1e4c50_e37d78ff_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -990,
        mantissa: 0xc6f124a6_c71b5f64_5f6058c0_79ee18f6_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1004,
        mantissa: 0x90e4107f_4abab7d1_a8e09235_83689546_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1019,
        mantissa: 0xcd88231a_ca331c3f_2c771477_5a41d040_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1033,
        mantissa: 0x8e038cae_aacdfb55_740e90bb_7e470a31_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1048,
        mantissa: 0xbf402951_e9438564_fb67bdfc_e06e7bbc_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1063,
        mantissa: 0xfb13e779_f9c83b98_437c6121_f8b08d6f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1077,
        mantissa: 0xa0b701dd_7fc2b30c_735e7524_aade3a72_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1092,
        mantissa: 0xc8b295af_73d66a35_02f55518_8f71ec94_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1107,
        mantissa: 0xf48cfe21_adef10d0_fcc9ea42_8ee0f330_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1121,
        mantissa: 0x916c8548_0f6bf829_061e46eb_38b7b828_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1136,
        mantissa: 0xa8dc5ac0_9aec9fb3_641b2c6d_d78a1b41_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1151,
        mantissa: 0xbf7cdbb6_f9f5ef37_b9d0007c_8f7ed850_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1166,
        mantissa: 0xd4201b60_de9e8c07_4feed4e2_bee0ea16_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1181,
        mantissa: 0xe59d9cd2_efe472c5_5825b41a_c9346802_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1196,
        mantissa: 0xf2ee3b86_21f0abae_3cec8b1a_9640a2f1_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1211,
        mantissa: 0xfb460f05_d3761775_a4e62faf_eda49a0e_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1226,
        mantissa: 0xfe28b554_d1f85121_6e0e0878_8bfb6cc2_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1241,
        mantissa: 0xfb753308_7aa705d1_6e1f32ad_2fb83238_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1256,
        mantissa: 0xf367db7d_aa6bc523_e61a822e_b4322969_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1271,
        mantissa: 0xe69237e1_5ee399d3_db278e80_13218b67_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1286,
        mantissa: 0xd5ca5d98_ab33867d_7273c804_efec91d5_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1301,
        mantissa: 0xc2144db4_5a0e180c_35102454_5e57aa83_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1316,
        mantissa: 0xac889e32_ede87847_14b27a95_82adfff5_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1331,
        mantissa: 0x963bbfbc_e40e5751_0ccc2c0b_c3a3b356_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1346,
        mantissa: 0x8028bbaa_112995b0_a7747504_17422684_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1362,
        mantissa: 0xd642d85c_10276e08_32ea6743_3bfdbe68_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1377,
        mantissa: 0xaf8a4e61_e79953d2_cb92da9a_e1f60289_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1392,
        mantissa: 0x8cfba0bb_db89660e_b18d6f85_069833d4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1408,
        mantissa: 0xde09cc71_dc149c1b_5fbc2d36_3412876c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1423,
        mantissa: 0xab77edcf_3d74b1b3_106612b2_8bd529a4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -1438,
        mantissa: 0x81e1b1e2_4f2b4c89_6f1aebf5_55f6cc02_u128,
    },
];

/// (-1)^k a_k(2), k = 0..40
pub(crate) static I2_HANKEL_HARD: [DyadicFloat128; 41] = [
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0x80000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -127,
        mantissa: 0xf0000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -128,
        mantissa: 0xd2000000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -129,
        mantissa: 0x9d800000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -129,
        mantissa: 0xa26c0000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -128,
        mantissa: 0x83f7c000_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0x9056fa00_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -126,
        mantissa: 0xc52dac60_00000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -124,
        mantissa: 0xa0fa49ba_60000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -122,
        mantissa: 0x9897eb38_ab000000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -120,
        mantissa: 0xa483c999_185c0000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -118,
        mantissa: 0xc6a2070b_06dda000_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -115,
        mantissa: 0x84ae3ab4_5d9609e0_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -113,
        mantissa: 0xc23c99a1_e414e0eb_00000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -110,
        mantissa: 0x9a90cb65_aeed2f8d_4a000000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -107,
        mantissa: 0x84d46ecb_6253d4dd_6b980000_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -105,
        mantissa: 0xf52a167e_62fbba62_ad160c00_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -102,
        mantissa: 0xf1c8cd3e_0e5314c1_c949be30_00000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -99,
        mantissa: 0xfdbf6765_cb088673_5fea0eee_60000000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -95,
        mantissa: 0x8d2b02ae_6b95e696_b684a29f_5a400000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -92,
        mantissa: 0xa5fb9227_147f401f_3499f335_5d1d4000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -89,
        mantissa: 0xcda03a33_d7ada494_5f734a70_65116100_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -85,
        mantissa: 0x85d8c011_33354d09_ab95dd17_290f673b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -82,
        mantissa: 0xb6acddc9_8fcd70f7_ce877deb_9c0a10e4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -78,
        mantissa: 0x8267e753_a367e864_e6af3923_f1a42f8f_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -75,
        mantissa: 0xc262e19f_12c6e336_67dd312c_c7658a17_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -71,
        mantissa: 0x96fcf58e_b68205de_cc36cf32_3e43b756_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -68,
        mantissa: 0xf40b8790_e4530c27_aaf6cfc8_c3c01e1c_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -64,
        mantissa: 0xcce44051_00d6026b_4dbfedbb_e97cf023_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -60,
        mantissa: 0xb273c353_caba64ba_48e3a50e_7dc5b664_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -56,
        mantissa: 0xa1067540_9bee30e4_17c569f0_137d6794_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -52,
        mantissa: 0x965a3939_095656cf_d0429655_e7e02001_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -48,
        mantissa: 0x911a72d9_9b92e327_eeed4336_4817bce3_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -44,
        mantissa: 0x90968959_ed0574e5_107125b3_5c90617d_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -40,
        mantissa: 0x949ba9c2_21c9aaca_ba226929_1cf60ac9_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -36,
        mantissa: 0x9d660383_9d802ae5_01250486_1dd12adb_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -32,
        mantissa: 0xaba4697f_b140eec6_ba6a336e_eb83ede6_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -28,
        mantissa: 0xc08dcb53_3209c337_e9aab50d_073c6188_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -24,
        mantissa: 0xde0beef0_f02d0c1e_8782614e_dda8f1f1_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -19,
        mantissa: 0x8381aed1_ed034b68_8aded52b_3f1fac37_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -15,
        mantissa: 0x9fe36bcc_bb6a416e_dad76cac_d47f4221_u128,
    },
];

/// (-1)^k a_k(2) for k = 1, 2, 3 (exact), then k = 4..13
pub(crate) const I2_HANKEL_Q: [u64; 13] = [
    0xbffe000000000000,
    0x3fea400000000000,
    0x3fd3b00000000000,
    0x3fd44d8000000000,
    0x3fe07ef800000000,
    0x3ff20adf40000000,
    0x4008a5b58c000000,
    0x40241f49374c0000,
    0x404312fd67156000,
    0x4064907933230b80,
    0x4088d440e160dbb4,
    0x40b095c7568bb2c1,
    0x40d84793343c829c,
];

/// sqrt(x) e^-x I2(x) = sum_k c_k (x - c)^k on 33 intervals of 1/8 binade
/// covering [7.5, 128); c is the interval midpoint. c_0..c_5 as double-doubles.
pub(crate) static I2_POLY_DD: crate::common::Al16<[[(u64, u64); 6]; 33]> = crate::common::Al16([
    [
        (0xbc5c70fcee27b918, 0x3fd3b941d1e5c23e),
        (0x3c2ee9bfe495218f, 0x3f865d2816572c34),
        (0xbbf4c1b813a9bf32, 0xbf55493aadaec9ff),
        (0xbbc5a25a9d921f60, 0x3f23f2388206640e),
        (0x3b79688c668fce7c, 0xbef24482bf12e7af),
        (0xbb6e1ac139b921eb, 0x3ec02767a202001a),
    ],
    [
        (0xbc5cf00ef922101f, 0x3fd4346f7f7b50b7),
        (0x3c27bf41f140d8e2, 0x3f82d81bb11f2b03),
        (0x3bf5f1322730b86b, 0xbf5085479fe7bf6e),
        (0x3bb103ce34f954c0, 0x3f1ca2f5b6d8222f),
        (0xbb75627938fe14b1, 0xbee86cf4bbc30b3f),
        (0x3b5dda79ff3d9c8b, 0x3eb45ab2b60a829a),
    ],
    [
        (0x3c5bd00c271a988e, 0x3fd4bc4909fc1de8),
        (0x3c01fcfb78d83649, 0x3f7e9a08dbdf68ad),
        (0xbbcfaeaa077ce016, 0xbf483f69e9c7adf0),
        (0x3bb5e28fc022e04a, 0x3f130ec8553b3e67),
        (0x3b7dccff80dac096, 0xbedda3bb813c1d72),
        (0x3b4814c813961c53, 0x3ea6b6fc490ce711),
    ],
    [
        (0x3c687c377335b0a6, 0x3fd52ba759a24df0),
        (0x3c0bd58eefe6e9b3, 0x3f79546c346a83fa),
        (0xbbe0ecd9d51b87c1, 0xbf424bd6c0a352dc),
        (0xbbabcccd1dbee09a, 0x3f0a45955a499dd0),
        (0x3b677e9374d42166, 0xbed2b800463e21a2),
        (0x3b3510af02d461c3, 0x3e9a6967b5d5306a),
    ],
    [
        (0xbc7ade2108c9425d, 0x3fd588941874e4c4),
        (0xbc151101ff7996da, 0x3f754e3e1bc0915b),
        (0xbbc1335c1387cce9, 0xbf3c447f13c5e92f),
        (0x3b3254b31cd17537, 0x3f02a9fed4f0bece),
        (0xbb63fdc6412b1b33, 0xbec8815b09a993dd),
        (0xbae3b85111ad11b3, 0x3e8ff1f881d58662),
    ],
    [
        (0xbc671cc25dd2f605, 0x3fd5d745ecdcb6e9),
        (0x3c179a161789f7fc, 0x3f722a8caa41953f),
        (0x3ba8f4855a06c3de, 0xbf36473a26d10f71),
        (0xbb9c07c3dffcdb29, 0x3efb37d65c5be459),
        (0x3b66c8329d1e5468, 0xbec08d5c46ff0fec),
        (0x3b062e0938dcbba6, 0x3e8405cfd4d5a19a),
    ],
    [
        (0xbc5c9c0e3d31ac9d, 0x3fd61ac37ea3e24f),
        (0xbbd6adab36f53f79, 0x3f6f577bb6866b42),
        (0x3ba517ea0158e2e9, 0xbf31dce84b7b2876),
        (0x3b927de231b723fe, 0x3ef44c783fa8638b),
        (0xbb2938139684b6fc, 0xbeb6fbc358cec4eb),
        (0x3b17413b869f2559, 0x3e79e9871d24d067),
    ],
    [
        (0x3c73096b82e43f2f, 0x3fd655470fc96a4a),
        (0x3bf38aa5eb93938c, 0x3f6b4f7d8aacafae),
        (0xbbc9ae9dcb4821f3, 0xbf2d13a6d64254dc),
        (0x3b49842c352221db, 0x3eeee09c90cf8dd8),
        (0x3b48c12109762b2b, 0xbeb058992b0ef86a),
        (0x3b1154b26401acb9, 0x3e713f3f0cd6bd67),
    ],
    [
        (0x3c5440fa8d87d834, 0x3fd6887d81d31274),
        (0xbc0bc24947248bdb, 0x3f68021e10aeed81),
        (0xbbcaf37ab936edf4, 0xbf27fa138af0e36f),
        (0x3b7d06f9f45f0385, 0x3ee7e4a2b6b22c11),
        (0x3b321ea7378302cd, 0xbea7c01b59c48d98),
        (0xbb0b2f3a6bf63707, 0x3e678a8d414619bf),
    ],
    [
        (0x3c6fd69222018ff6, 0x3fd6ca590d768066),
        (0xbc0ae75f6eff2f68, 0x3f64128fb601e559),
        (0xbbaa90e1d39cc1d4, 0xbf2256d9e6cfeb3f),
        (0xbb8c62a0b91a1445, 0x3ee0b9f432124e15),
        (0x3b224269da17ef7a, 0xbe9e736e15a52aa2),
        (0x3ae1bd5481520576, 0x3e5ba8381ee086d1),
    ],
    [
        (0x3beee86ffab152ac, 0x3fd7126826296de1),
        (0x3c0128277961062f, 0x3f602aeabdd2be6e),
        (0x3bafb8b49b9f7742, 0xbf1a87096338b073),
        (0xbb761724c9bfed70, 0x3ed5bbcd60468eef),
        (0xbb3f73bae095baea, 0xbe91c795884482dd),
        (0x3ae9d50ecae80ed6, 0x3e4d0ac6a5468e92),
    ],
    [
        (0xbc64c3df446ebaab, 0x3fd74d0fcb4ef287),
        (0x3bf2b3715219ba1b, 0x3f5a995c52c11c2a),
        (0x3b488dde5de588af, 0xbf13cc6c7510ef75),
        (0xbb530c6df10d7f5d, 0x3ecd7125b5545b88),
        (0xbb03ef8389044fb3, 0xbe85dda79903a45c),
        (0xbaa677a156a6780a, 0x3e4037f21ee9864b),
    ],
    [
        (0x3c71501ac61b2e39, 0x3fd77dbb2c1b489e),
        (0xbbfd5da0bc60848a, 0x3f564352220648c0),
        (0xbbaa3650f8791ad6, 0xbf0e5411c2c5b245),
        (0x3b629e358090b6a3, 0x3ec4a3d8d8419173),
        (0xbabd75d1aae09070, 0xbe7c1121c6225f3b),
        (0x3adff1739f07260e, 0x3e331051ba911fb9),
    ],
    [
        (0x3c61f4d64a4b1baa, 0x3fd7a6c365d7e7f2),
        (0xbbad063bfa096a19, 0x3f52e7f865bf9649),
        (0x3ba3c8e2e8846ec9, 0xbf07bd2fff61a38b),
        (0xbb549712573961a8, 0x3ebdc934fcfc0381),
        (0x3b09eb73fc4f2a4d, 0xbe72ac18979c9d3f),
        (0xbacea04f18eb5ec1, 0x3e276423b00ff588),
    ],
    [
        (0xbc4d6c6bb5bdd0a7, 0x3fd7c9d2eecdfee2),
        (0x3ba2b28b05c308ae, 0x3f50412dc345302c),
        (0xbba6f92afffe8595, 0xbf02ed6154889d92),
        (0xbb54899c71e69194, 0x3eb606aea1a79384),
        (0xbadeb29d8a08c2e9, 0xbe699da52750f039),
        (0xbaba0390f34eb254, 0x3e1dc5208aec32e1),
    ],
    [
        (0x3c7e2a3d82d73a96, 0x3fd7e820af5556a6),
        (0xbbe3d3aafd703a5f, 0x3f4c3f6e429ffb7b),
        (0xbb96f3fd6b602888, 0xbefeaa1bad2fa582),
        (0x3b4ac8e5c3245814, 0x3eb0a2aac76a9842),
        (0xbacbb5ad3fe02179, 0xbe620a1cb70d7ef4),
        (0x3a58f432f4ace577, 0x3e138cfc27d960f2),
    ],
    [
        (0xbc7e5aa1e34b083e, 0x3fd80294a48e66d3),
        (0x3bee20b6b275a9c5, 0x3f48c5aa894dd1e5),
        (0x3b9627882913d51d, 0xbef92f68d5e19c23),
        (0xbb4ccf8bc03d7b5b, 0x3ea998018724cfeb),
        (0xbaf54b67becc338f, 0xbe59ff2c47858e56),
        (0x3aaba829419674f0, 0x3e0a649a39b600e4),
    ],
    [
        (0x3c68e92b8b5a66db, 0x3fd8248157e94d82),
        (0xbbcf92a9e4e30d86, 0x3f44a5f10e5bec2e),
        (0x3b60bce3e1ac39da, 0xbef32af29444c1be),
        (0x3b4e4fa74c73c52f, 0x3ea1c9795aa4960f),
        (0x3ae8cb828060f456, 0xbe507fd9b6793650),
        (0x3a8d83a1cc305a26, 0x3dfe9906d8d9a172),
    ],
    [
        (0x3c7b8d38bcfd56bc, 0x3fd84982000d86ee),
        (0x3bd05755181b2c5a, 0x3f4093d87398c808),
        (0xbb49c2c082d05c94, 0xbeeb94a0ca6b0168),
        (0xbb370a364593e718, 0x3e96efd3a162ef96),
        (0x3ad9db32527b8b65, 0xbe4311ba5aedefbb),
        (0xba8be548d513c635, 0x3defb29f569926ea),
    ],
    [
        (0xbc69559fd29968d9, 0x3fd8678a3905da6e),
        (0xbba28a00825c4610, 0x3f3b340a2b8690ee),
        (0x3b83234af86e7fed, 0xbee47fe16217a9cd),
        (0x3b215d6479762a15, 0x3e8ee374426ca654),
        (0x3aaf205acac48d15, 0xbe3744029092202c),
        (0x3a8ec539d1c1128a, 0x3de18508de8166f0),
    ],
    [
        (0x3c76f385ce81ad7a, 0x3fd88066bd0724fc),
        (0x3bab288f20beb16a, 0x3f36b89807ff5d0c),
        (0x3b533eb6be1559b9, 0xbedf4c29635ca9f3),
        (0x3ac684e4b55d08a6, 0x3e858d31ff268b26),
        (0x3aaf0db104ba26b5, 0xbe2dacd113931166),
        (0x3a6727a673306f1b, 0x3dd46d17d31a5b2c),
    ],
    [
        (0x3c3a46a975203db4, 0x3fd89552427e5fba),
        (0x3bd888c4467d9457, 0x3f3342fdd35b4ab9),
        (0x3b73648a31effca7, 0xbed86e2064727a3f),
        (0x3aebe78bca156a0e, 0x3e7efb0a09911607),
        (0x3aca668ef458cd7f, 0xbe23a3f6fd92bbba),
        (0x3a4a21f126c9cf71, 0x3dc8e5fa89d6040b),
    ],
    [
        (0xbc76436452ccb1b1, 0x3fd8a72b12fad348),
        (0xbbc007cdbc39df98, 0x3f30893c3b64595f),
        (0xbb63b56cd495b3d7, 0xbed36ef27096db33),
        (0x3b11b243025cb3c1, 0x3e76d5d36fa7e11c),
        (0xbab9efa79a3b82f3, 0xbe1ad432d0f31306),
        (0x3a5936a5be742e4c, 0x3dbf8436e7e923bb),
    ],
    [
        (0xbc6fe8e3dab67607, 0x3fd8b692a5fbdfcf),
        (0xbbc8ac754852cfb3, 0x3f2cb3764e15092f),
        (0x3b437242b4f6c8e5, 0xbecf6c3151788896),
        (0x3affbfdd5aa0cb53, 0x3e7132fbec590df2),
        (0x3ab8d27ccab5d139, 0xbe12d35d880bf937),
        (0x3a3ca2f19e431651, 0x3db49a795ef9ceb3),
    ],
    [
        (0xbc52e5e069d8de48, 0x3fd8c40118a74597),
        (0x3ba59f86df744e0b, 0x3f292476bcd90fed),
        (0xbb6a897f112fd5c7, 0xbec9c3a331c91cb4),
        (0xbb0b52a60ef13110, 0x3e6a66108be8beaa),
        (0xba9daf6629d34d20, 0xbe0b0bc600e80e5a),
        (0x3a3fe07113ab6b33, 0x3dabb4ca25f65d7f),
    ],
    [
        (0x3c38ff184e7e91fd, 0x3fd8d53555156bba),
        (0xbb9cdef39236d66d, 0x3f24ed9bcbd52148),
        (0x3b421bbaaf8635fc, 0xbec391067f73814a),
        (0x3af1719991cbb2b7, 0x3e624abb5f848958),
        (0xbaad6e20a1da776b, 0xbe011951ea83b964),
        (0x3a3cf7c1e093c846, 0x3d9ff6f0632e567b),
    ],
    [
        (0xbc7172bd18ff0450, 0x3fd8e7f2534d7011),
        (0x3bb5403135df7a9d, 0x3f20c70932e10869),
        (0xbb525616ec7c480b, 0xbebc16f923b798af),
        (0xbada21e31e27a0fc, 0x3e57835a68537629),
        (0x3a9c44f048b10730, 0xbdf3ae48b0431049),
        (0xba3f57c8d1ddb692, 0x3d9078d2f287fd13),
    ],
    [
        (0xbc4090fd73e1b761, 0x3fd8f7227f5c7814),
        (0x3b99dd157482ea1b, 0x3f1b7fb225297108),
        (0xbb5ca55a079bfe47, 0xbeb4d6f56fe48240),
        (0x3ac8d57690392251, 0x3e4f95a621deee68),
        (0xba7840a2f1b89d25, 0xbde7eef541092705),
        (0x3a1245d7a8ec754a, 0x3d82227c94a44f3d),
    ],
    [
        (0x3c6b91d7ad24dd3b, 0x3fd903b1c322e398),
        (0x3bbeadc12f0e14a3, 0x3f16f212e317ec54),
        (0xbb459bcd8bf151d2, 0xbeafc4e4c05e0806),
        (0xbae31d793672b811, 0x3e45fde8e642136d),
        (0xba5c00ce81470382, 0xbdde72234b022a02),
        (0xba1ab22f43d1de05, 0x3d7512ea8563ad64),
    ],
    [
        (0xbc586ab2416b63ac, 0x3fd90e40e2ffc475),
        (0x3bbf3332984ca0b5, 0x3f136fae6bc0d3bb),
        (0x3b43f7a512b99525, 0xbea8c4701df15eef),
        (0x3ac20c2096fc760d, 0x3e3f8f396135e9e7),
        (0xba7dae4906f20951, 0xbdd41b3aa553599a),
        (0xba01942acc782004, 0x3d699e49caea5816),
    ],
    [
        (0x3c64d7f8dc726c9c, 0x3fd9174134584c65),
        (0x3b8616159e69dc15, 0x3f10acaa40642bc1),
        (0xbb4b971fc0c66382, 0xbea3ae46cc531cfa),
        (0x3ad28c0b10a6fd78, 0x3e373a740973151d),
        (0xba6021d38a382159, 0xbdcb6a1b02a0983f),
        (0xb9e3058accccb88a, 0x3d602d4ea1c72bef),
    ],
    [
        (0xbc784bbf29f76da4, 0x3fd91f04e83c1d75),
        (0xbb950d637d581768, 0x3f0cec95a5505cef),
        (0x3b3c73e1bcee0811, 0xbe9fcb37e35250dd),
        (0xbad467f8ee43d54d, 0x3e31793eb5868ef8),
        (0x3a65e2e0c4c4f97a, 0xbdc334c6cc7b6251),
        (0x39f63f1d27b3d5ad, 0x3d551c21a7aa6bdd),
    ],
    [
        (0x3c7b951d933ce4ab, 0x3fd925c90d9f6aaf),
        (0x3b88fcbaed0d2661, 0x3f09532ebb5682d5),
        (0xbb212e74ad2a12cf, 0xbe9a0c514540dfc7),
        (0x3acba4cb80b3af27, 0x3e2aca92d03b6031),
        (0x3a1a9d7562d7ae8f, 0xbdbb8e15d0994f84),
        (0xb9e49d6447943053, 0x3d4c56fd8dbf785a),
    ],
]);

/// c_6..c_14 for [I2_POLY_DD]
pub(crate) static I2_POLY_F: crate::common::Al16<[[u64; 9]; 33]> = crate::common::Al16([
    [
        0xbe8b03d93fdc5bdc,
        0x3e548aaa81f38755,
        0xbe19ee39e2916efa,
        0x3dd29c2c8be97852,
        0x3d9dc7266fbc7973,
        0xbd868d13b41f46b9,
        0x3d611e5b71359023,
        0xbd34ab1eb184347c,
        0x3d0586620924347c,
    ],
    [
        0xbe805f2a890a9252,
        0x3e48e5af3d30dabb,
        0xbe1133d0f95f1025,
        0x3dd3a4ef87177f5d,
        0xbd886adc46e103bf,
        0xbd55d4e786fce288,
        0x3d3ca42013ed2a64,
        0xbd1454116bbc166a,
        0x3ce6b82fb8356dae,
    ],
    [
        0xbe710c9e954797e4,
        0x3e38d056e90122a5,
        0xbe0135a1811406bb,
        0x3dc60b0c820ca417,
        0xbd884cfbb9a1b277,
        0x3d42142d9210b581,
        0x3cf035e10168c0ac,
        0xbce2eb3fa732fb1d,
        0x3cba9d4455e0870f,
    ],
    [
        0xbe6262fc4b63b37a,
        0x3e29208287f33596,
        0xbdf0b57d0c10e8ee,
        0x3db55292adb2adac,
        0xbd79746c1bfdc536,
        0x3d3af5afd6b4d24f,
        0xbcf5b2e7dd4e9ac6,
        0x3c80f22e263dce9f,
        0x3c8525e3e18b6735,
    ],
    [
        0xbe54a1b29b36a0f4,
        0x3e1a53bae84e4c3a,
        0xbde084ae8708d2df,
        0x3da43cca721cd8f3,
        0xbd67ecb31f857274,
        0x3d2abd166a5d5261,
        0xbceb20a014dc91fc,
        0x3ca6700ac796c096,
        0xbc51702c7d727333,
    ],
    [
        0xbe480f059da35967,
        0x3e0ca9a9bd497b3a,
        0xbdd0e27071984ba6,
        0x3d9398299d302abe,
        0xbd564318b9dd1353,
        0x3d18856ab610762a,
        0xbcd9c0d5408e0e26,
        0x3c9907c8af008a0d,
        0xbc54cc2c14a5ae8c,
    ],
    [
        0xbe3d1075faacf7dd,
        0x3e003287667beae2,
        0xbdc1e9300662c9b2,
        0x3d839a9893aba2cb,
        0xbd452a78ee93b66e,
        0x3d066ceeacfa36ea,
        0xbcc7205358618b74,
        0x3c86f67d98047a8e,
        0xbc4547054aaacecf,
    ],
    [
        0xbe321faae65aba9e,
        0x3df2f3ce98aab4c9,
        0xbdb3b3a666e24ed1,
        0x3d745488fc7d92c3,
        0xbd34c8316d81757c,
        0x3cf4fb6fb92789f5,
        0xbcb4d4ab71e3017a,
        0x3c7441cdd50cb3e2,
        0xbc32f50a991b0cda,
    ],
    [
        0xbe2741b98fbdf188,
        0x3de6e2fe8b024ea7,
        0xbda66b3b1a1579d4,
        0x3d65d6a60c4a0f57,
        0xbd252094b79aa461,
        0x3ce44328f7af8c4b,
        0xbca337090223ff62,
        0x3c620091904060d6,
        0xbc2076cffd74aef2,
    ],
    [
        0xbe190e765a447037,
        0x3dd6a28f53e5cbfd,
        0xbd946119e3dedff5,
        0x3d5246d611d1a3c8,
        0xbd1050a3fd9dfc25,
        0x3cccf69842226573,
        0xbc89886b9661a99e,
        0x3c468e865493d9e4,
        0xbc037c2cba0ed741,
    ],
    [
        0xbe07ad0161374216,
        0x3dc342e2b3dc5b4d,
        0xbd7f444538f19ef3,
        0x3d394f643620c7e7,
        0xbcf46d0456053970,
        0x3cb06cda5b127de7,
        0xbc6a4eb02607b83b,
        0x3c2527fa3345605a,
        0xbbe0c139cf8c711c,
    ],
    [
        0xbdf8069b6ec7d3ba,
        0x3db1c4a1706089aa,
        0xbd6a3c37c6dc406d,
        0x3d2354d431ba1bbf,
        0xbcdc6d49df66794e,
        0x3c94d96bb304df48,
        0xbc4e7f9f9785415b,
        0x3c06684934c02aef,
        0xbbc046165a65bfc3,
    ],
    [
        0xbde9de56e7b876c9,
        0x3da187a88215e60e,
        0xbd57ba1ac9776f98,
        0x3d1008b0a42659bb,
        0xbcc5a2ae0697581c,
        0x3c7d24144b5a87d0,
        0xbc3395fff015f4fa,
        0x3bea70e670f5b939,
        0xbba1af525f6b5310,
    ],
    [
        0xbddd46c73510427a,
        0x3d924db4e26b496b,
        0xbd46dccfdab65aef,
        0x3cfc863de9c8a138,
        0xbcb1c599f94dd0a7,
        0x3c661d4fee2b3d24,
        0xbc1b7a13e4d2552b,
        0x3bd12316642a49b6,
        0xbb8537660bcd4325,
    ],
    [
        0xbdd149456bd90086,
        0x3d840f10b6833baa,
        0xbd37419d6f0f3af2,
        0x3ceaf0459463d179,
        0xbc9f2c311d7d3551,
        0x3c52042cbbff9a0e,
        0xbc04ccf832d7a4f6,
        0x3bb819da710a4cb3,
        0xbb6bbfe19268373b,
    ],
    [
        0xbdc52ce80a7fbf92,
        0x3d76eb8170827448,
        0xbd28ca660c517705,
        0x3cdacb294190723a,
        0xbc8cef4b677e8298,
        0x3c3f3820412a3e1e,
        0xbbf0d37dd206779b,
        0x3ba2321bc94579a9,
        0xbb53924374120bdb,
    ],
    [
        0xbdbac7f5662f0594,
        0x3d6b28e019a4f9e6,
        0xbd1b86f4327de9d0,
        0x3ccbe1c25d01f118,
        0xbc7c38d12fae058f,
        0x3c2c8b91ce3f28c4,
        0xbbdcd9888ec333a0,
        0x3b8d3dedbf4023be,
        0xbb3d8084cd9e61c5,
    ],
    [
        0xbdac5bffe7060ddd,
        0x3d5a45e1a7426ea4,
        0xbd08541c3cfe5804,
        0x3cb6844a3e0c1bc1,
        0xbc64d42d0b84c36c,
        0x3c13415c2cc16426,
        0xbbc1ca86a5083e5b,
        0x3b70a292d7be80ce,
        0xbb1eb2ed383546f7,
    ],
    [
        0xbd9a5608eafac071,
        0x3d45dfb2df23398a,
        0xbcf2293d35ea5639,
        0x3c9e2549a510797a,
        0xbc49026c77e04a56,
        0x3bf4bd2384f2351e,
        0xbba130c652f7233d,
        0x3b4cc6322a2713e1,
        0xbaf7d3efeffc9e54,
    ],
    [
        0xbd8a60f1f2e03eae,
        0x3d33da7235ad0c7d,
        0xbcdde0335e824c6a,
        0x3c8678e78951a38b,
        0xbc30e5f0944d5e4c,
        0x3bd9678e750fd73c,
        0xbb83172663234d35,
        0x3b2ceb7b6b861b5b,
        0xbad5b74cec4cf6eb,
    ],
    [
        0xbd7c1d2057dfc02f,
        0x3d2357d642db62b0,
        0xbcca9c76b422b5a5,
        0x3c724cfd955c9a74,
        0xbc192a388642d675,
        0x3bc14c0b75a185fc,
        0xbb67c5b09efabaf7,
        0x3b1071d7462b05bf,
        0xbab69673d5d0326f,
    ],
    [
        0xbd6f8ee86ef76750,
        0x3d13ff01b24d90de,
        0xbcb955d9663849cb,
        0x3c600c069097158b,
        0xbc0452d9e5bdae21,
        0x3ba9bbfaeb325ab5,
        0xbb504a1440e0cc54,
        0x3af4bd1a45f13b5f,
        0xba9a3e02af6fd8cf,
    ],
    [
        0xbd62823f2d764fd4,
        0x3d05bc70a71e610e,
        0xbca985a94ff624ef,
        0x3c4df67339679aa8,
        0xbbf195c0f3c7ca7f,
        0x3b94a32469f8f7fa,
        0xbb38371a182984c0,
        0x3adc8d523a385379,
        0xba80bea3d57c300c,
    ],
    [
        0xbd568bd44a4963fa,
        0x3cf8ab423160e075,
        0xbc9afcec9847ffbf,
        0x3c3d8559aea869df,
        0xbbe024b9e94961f7,
        0x3b81a73ff9804ade,
        0xbb234d35df360683,
        0x3ac5317412bd8a75,
        0xba672a1f5a3422d1,
    ],
    [
        0xbd4c6122e00981ab,
        0x3ced10d55311db01,
        0xbc8dc3e5d00ab888,
        0x3c2e7a57c42cea18,
        0xbbcf342d9b1746a1,
        0x3b6ff15c59f87340,
        0xbb1058fe551e230b,
        0x3ab0cb7cb7ca655a,
        0xba512f911d6d4770,
    ],
    [
        0xbd3ddfe2e2780d7e,
        0x3cdbeb298039efd1,
        0xbc7a1697a6174908,
        0x3c186023ee5df5a6,
        0xbbb6c5e4d9737599,
        0x3b5545b444c6670c,
        0xbaf3dea34583b78b,
        0x3a92cc3479c590b3,
        0xba318deb0c023a9b,
    ],
    [
        0xbd2b9219095da839,
        0x3cc7127a3ca36bff,
        0xbc634e65018af3f8,
        0x3c00275cbe5ce3b9,
        0xbb9b07aeba04d104,
        0x3b369ca23f1cd7c5,
        0xbad2ea461527307d,
        0x3a6ff872c8619bd8,
        0xba0abd3f96fec1c6,
    ],
    [
        0xbd1b7af5ecb16fa1,
        0x3cb4d1e15502a75a,
        0xbc4f8ba6540a4151,
        0x3be7e59a3e0f45e3,
        0xbb821a05f3f4ad9a,
        0x3b1b6bcfa9598dc8,
        0xbab4c4c2aabd1a45,
        0x3a4fb97432b992d4,
        0xb9e806505970d193,
    ],
    [
        0xbd0d2c1d03e9b0f9,
        0x3ca430c27a08a4b5,
        0xbc3bf25b77b8eb1e,
        0x3bd3571e894a85d7,
        0xbb6ac46c6e081ed3,
        0x3b02859738c3408b,
        0xba99a1c04cc057ab,
        0x3a31dc1fb50124ab,
        0xb9c8b68b16d4281e,
    ],
    [
        0xbd0051ec356ec492,
        0x3c94cad56fdf2fa6,
        0xbc2a7d37dd331be7,
        0x3bc0df695294611c,
        0xbb557e698b5d2867,
        0x3aeb61038e331aed,
        0xba816fefa5a2c87a,
        0x3a1657c104639b97,
        0xb9ac74ff0a20b566,
    ],
    [
        0xbcf31750ef8ac749,
        0x3c8687838e264993,
        0xbc1a95ffa9e92508,
        0x3baf5f305ddd95e1,
        0xbb42824c3c4f9399,
        0x3ad5d6ceeffe7651,
        0xba69c48741d6408e,
        0x39fe8ebfb1fdadd2,
        0xb99206a28c23cfb2,
    ],
    [
        0xbce7339f3b2e23e2,
        0x3c797ffb970ff782,
        0xbc0c06696dfd93ba,
        0x3b9ecc9da42e2c9b,
        0xbb30ec6df4f1ebf3,
        0x3ac298f8c5e928c1,
        0xba546fc7a92c7b30,
        0x39e68e7e8f15a897,
        0xb978c91e84bb0402,
    ],
    [
        0xbcdd256e2632e996,
        0x3c6df98c93addb3b,
        0xbbfed37eaf3b5d3a,
        0x3b8fb36b37db9d7e,
        0xbb204cbce64fc261,
        0x3ab0c2e2e2fbf729,
        0xba413c495bd6a148,
        0x39d1caa17af704cc,
        0xb9624b3b6bdd2c9a,
    ],
]);

#[cfg(test)]
mod tests {
    use super::*;

    fn hard_dy(x: f64, t: &ILargeTables, scaled: bool) -> DyadicFloat128 {
        if x < 64. {
            let s = i_series_hard(x, t, 104);
            if scaled { s * rational128_exp(-x) } else { s }
        } else {
            let h = hankel_eval_hard(x, t.hankel_hard);
            if scaled { h } else { h * rational128_exp(x) }
        }
    }

    /// Relative error of the fast kernels against the 128-bit path stays well
    /// below [I_LARGE_ERR].
    #[test]
    fn i_large_fast_error_bound() {
        let mut s = 0x9e3779b97f4a7c15u64;
        for (t, name) in [(&I0_LARGE, "i0"), (&I1_LARGE, "i1"), (&I2_LARGE, "i2")] {
            for scaled in [false, true] {
                let mut worst = 0f64;
                let mut wx = 0.;
                for (lo, hi) in [
                    (7.5f64, 16.),
                    (16., 64.),
                    (64., 128.),
                    (128., 136.),
                    (136., 713.98),
                ] {
                    for _ in 0..200_000 {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        let x = lo + (hi - lo) * ((s >> 11) as f64 / (1u64 << 53) as f64);
                        let r = if scaled {
                            i_large_scaled_dd(x, t)
                        } else {
                            i_large_dd(x, t)
                        };
                        let h = hard_dy(x, t, scaled);
                        let d = (DyadicFloat128::new_from_f64(r.hi)
                            + DyadicFloat128::new_from_f64(r.lo))
                            - h;
                        let rel = (d.fast_as_f64() / h.fast_as_f64()).abs();
                        if rel > worst {
                            worst = rel;
                            wx = x;
                        }
                    }
                }
                assert!(
                    worst < I_LARGE_ERR * 0.25,
                    "{name} {scaled} {worst:e} at {wx}"
                );
            }
        }
    }

    /// The 128-bit fallback rounds like the fast path wherever both are decisive.
    #[test]
    fn i_large_hard_agrees() {
        let mut s = 0x2545f4914f6cdd1du64;
        for t in [&I0_LARGE, &I1_LARGE, &I2_LARGE] {
            for scaled in [false, true] {
                for _ in 0..5_000 {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let x = 7.5 + (713.98 - 7.5) * ((s >> 11) as f64 / (1u64 << 53) as f64);
                    assert_eq!(i_large_hard(x, t, scaled), i_large(x, t, scaled), "x = {x}");
                }
            }
        }
    }
}
