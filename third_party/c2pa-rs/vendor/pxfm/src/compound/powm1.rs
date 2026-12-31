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
use crate::bigint::{Big, Offset, checked_pow_u128, pow_offset, pow_offset_u128};
use crate::common::{dd_fmla, f_fmla, is_integer};
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::exponents::{EXP_REDUCE_T0, EXP_REDUCE_T1};
use crate::logs::log_dyadic;
use crate::pow::{is_odd_exponent, odd_parts};
use crate::pow_exec::{POW_EXP_RHO3, exp_dyadic, pow_exp_core, pow_log_1, round_scaled_dd};
use crate::rounding::CpuRound;

/// Below this y*log(x), x^y < 2^-54 and x^y - 1 rounds to -1.
/// log(2^-54) = -37.4299477...
pub(crate) const EXPM1_LOWER: f64 = -37.43;

/// Relative error bounds of log(x) from `pow_log_1`, without and with
/// cancellation (2^-73.527 and 2^-67.0544), rounded up. Every use adds
/// 2^-75, which also covers the rounding of y * log(x) (below 2^-75.89).
/// See notes/powm1_bounds.py.
static LOG_ERR: [u64; 2] = [0x3b56_4000_0000_0000, 0x3bbe_e000_0000_0000];

/// LOG_ERR + 2^-75, rounded up. The relative error of w is below
/// ERR_SLOPE * (1 + |r|), see [powm1_expm1_core] and
/// notes/powm1_bounds.py.
static ERR_SLOPE: [u64; 2] = [0x3b5e_4000_0000_0000, 0x3bbf_0000_0000_0000];

/// Computes x^y - 1
///
/// Correctly rounded. Special cases follow [crate::f_pow]: where x^y is
/// exactly 1 (y = 0, x = 1, or x = -1 with y infinite) the result is +0.
pub fn f_powm1(x: f64, y: f64) -> f64 {
    let x_a = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    let y_a = y.to_bits() & 0x7fff_ffff_ffff_ffff;

    // x or y is zero, infinite or NaN, or |x| = 1.
    if x_a.wrapping_sub(1) >= 0x7fef_ffff_ffff_ffff
        || y_a.wrapping_sub(1) >= 0x7fef_ffff_ffff_ffff
        || x_a == 0x3ff0_0000_0000_0000
    {
        return powm1_special(x, y);
    }

    // x^y = -|x|^y for negative x and odd integer y.
    let mut negate = false;
    if x.is_sign_negative() {
        crate::common::cold_path();
        if !is_integer(y) {
            return f64::NAN;
        }
        negate = is_odd_exponent(y_a);
    }

    // For |y| > 1075 / |log2(1 - 2^-53)|, |y * log2(x)| > 1075 and x^y
    // overflows or underflows. Clamp y so that y * log(x) stays finite.
    let y = if y_a > 0x43d7_4910_d52d_3052 {
        f64::copysign(f64::from_bits(0x4630_0000_0000_0000), y) // 2^100
    } else {
        y
    };

    let ax = f64::from_bits(x_a);
    let (l, cancel) = pow_log_1(ax);
    let r = DoubleDouble::quick_mult_f64(l, y);

    if negate {
        crate::common::cold_path();
        return powm1_odd(ax, y, r, cancel);
    }

    let ar = r.hi.abs();
    if ar < f64::from_bits(0x3b30_0000_0000_0000) {
        crate::common::cold_path();
        // |r| < 2^-76: expm1(r) = r * (1 + r/2 + ...), and r/2 is below
        // 2^-77, inside the error bound. A separate return keeps the
        // polynomial off this path.
        if ar < f64::from_bits(0x0360_0000_0000_0000) {
            return powm1_edge(ax, y, l, r, cancel);
        }
        // The log has |l.lo| < 2^-23.89 |l.hi|, so normalize r first.
        let w = DoubleDouble::from_exact_add(r.hi, r.lo);
        let err = f64::from_bits(ERR_SLOPE[cancel as usize]);
        let res_min = w.hi + f_fmla(err, -w.hi, w.lo);
        let res_max = w.hi + f_fmla(err, w.hi, w.lo);
        if res_min == res_max {
            // |w| > 2^-970: normal.
            return res_max;
        }
        return powm1_slow(ax, y, false, w, 0, err);
    }

    if !(r.hi >= EXPM1_LOWER && r.hi <= POW_EXP_RHO3) {
        return powm1_edge(ax, y, l, r, cancel);
    }

    let (w, m) = if ar < f64::from_bits(0x3f10_0000_0000_0000) {
        // |r| < 2^-14: the reduction would give k = 0 anyway. The log has
        // |l.lo| < 2^-23.89 |l.hi|, so normalize r first.
        (expm1_poly(DoubleDouble::from_exact_add(r.hi, r.lo)), 0)
    } else {
        powm1_expm1_core(r)
    };
    // A relative error d in r moves expm1(r) by d*r*e^r/(e^r - 1), at most
    // d*(1 + max(r, 0)) relative to expm1(r). The evaluation adds less than
    // 2^-75 * (1 + |r|).
    let a = f64::from_bits(ERR_SLOPE[cancel as usize]);
    let err = f_fmla(a, ar, a);
    let res_min = w.hi + f_fmla(err, -w.hi, w.lo);
    let res_max = w.hi + f_fmla(err, w.hi, w.lo);
    if res_min == res_max && m < 1024 {
        // -55 <= m <= 1023. For m = 0, |w| > 2^-970. For m > 0,
        // 1/2 < w < 3, and for m < 0, 2^-14 < |w * 2^m| < 1. So the scaled
        // result is normal or overflows, and the scaling is exact.
        return res_max * f64::from_bits(((m + 1023) as u64) << 52);
    }
    powm1_slow(ax, y, false, w, m, err)
}

/// expm1(r) = w * 2^m for EXPM1_LOWER <= r.hi <= POW_EXP_RHO3 and
/// |r.lo| < 2^-23.88 |r.hi|, with relative error below 2^-75 * (1 + |r|).
///
/// The reduced argument z = r - k*log(2)/4096 has |z| < 2^-12.9 because of
/// the large r.lo. z.hi is exact, and z.lo is rounded once, an absolute
/// error below 2^-53 * |z.lo| < 2^-76.88 * |r| that dominates for large |r|.
/// The polynomial and the tables add less than 2^-78 relative.
///
/// For m = 0, w = expm1(r). For m > 0, 1/2 < w < 3. For m < 0,
/// 2^-14 < |w * 2^m| < 1.
#[inline(always)]
pub(crate) fn powm1_expm1_core(r: DoubleDouble) -> (DoubleDouble, i64) {
    static OPQ_K: crate::common::Opq<[f64; 3]> = crate::common::Opq([
        f64::from_bits(0x40b71547652b82fe),
        f64::from_bits(0x3f262e42fefa39ef),
        f64::from_bits(0x3bbabc9e3b39803f),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    let k = (r.hi * opq_k[0]).cpu_round();
    // r.hi - k*LOG2H is exact: for k != 0 we have |r.hi| > 2^-14, so both
    // terms are multiples of 2^-66, and the difference is below 2^-13.5.
    let zh = dd_fmla(opq_k[1], -k, r.hi);
    // Not exact anyway; without FMA the product adds below |r| 2^-107.
    let zl = f_fmla(opq_k[2], -k, r.lo);
    let z = DoubleDouble::from_full_exact_add(zh, zl);

    let bk = unsafe { k.to_int_unchecked::<i64>() }; // k is an integer
    let m = bk >> 12;
    let t0 = DoubleDouble::from_bit_pair(EXP_REDUCE_T0.0[((bk >> 6) & 0x3f) as usize]);
    let t1 = DoubleDouble::from_bit_pair(EXP_REDUCE_T1.0[(bk & 0x3f) as usize]);
    // t = 2^((k mod 4096)/4096), exactly 1 when k = 0.
    let t = DoubleDouble::quick_mult(t1, t0);

    // expm1(r) = 2^m * (t - 2^-m + t * expm1(z)). The first difference is
    // exact; 2^-m is clamped to 2^-1000, far below the error bound.
    let q = expm1_poly(z);
    let tq = DoubleDouble::quick_mult(t, q);
    // 1 <= t.hi < 2, so t.hi has the larger exponent iff m >= 0.
    let p = -f64::from_bits(((1023 - m.min(1000)) as u64) << 52);
    let (a, b) = if m >= 0 { (t.hi, p) } else { (p, t.hi) };
    let v = DoubleDouble::from_exact_add(a, b);
    let s = DoubleDouble::from_full_exact_add(v.hi, tq.hi);
    let lo = (v.lo + t.lo) + (tq.lo + s.lo);
    (DoubleDouble::from_exact_add(s.hi, lo), m)
}

/// expm1(z) for |z| < 2^-12.9 and |z.lo| <= 2^-52 |z.hi|, with relative
/// error below 2^-78.
///
/// Degree-6 Taylor polynomial: the first omitted term is below 2^-89
/// relative. z^2/2 and the cross term with z.lo are kept in double-double.
#[inline(always)]
pub(crate) fn expm1_poly(z: DoubleDouble) -> DoubleDouble {
    let zh = z.hi;
    let sq = DoubleDouble::from_exact_mult(zh, zh);
    static OPQ_K: crate::common::Opq<[f64; 4]> = crate::common::Opq([
        f64::from_bits(0x3f56c16c16c16c17),
        f64::from_bits(0x3f81111111111111),
        f64::from_bits(0x3fa5555555555555),
        f64::from_bits(0x3fc5555555555555),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    // 1/6 + z/24 + z^2 * (1/120 + z/720)
    let c = f_fmla(
        sq.hi,
        f_fmla(zh, opq_k[0], opq_k[1]),
        f_fmla(zh, opq_k[2], opq_k[3]),
    );
    let p = sq.hi * zh * c;
    let s = DoubleDouble::from_exact_add(zh, sq.hi * 0.5);
    let lo = s.lo + f_fmla(zh, z.lo, z.lo) + f_fmla(sq.lo, 0.5, p);
    DoubleDouble::from_exact_add(s.hi, lo)
}

/// -(x^y + 1) for x > 0 and odd integer y.
/// x^y - 1 for x >= 2 and integer 1 <= y <= 102 by double-double squaring.
/// Returns None when x^y is near overflow.
#[inline(never)]
pub(crate) fn powm1_powi(x: f64, y: f64) -> Option<f64> {
    let mut n = unsafe { y.to_int_unchecked::<u32>() };
    let mut s = DoubleDouble::new(0., x);
    let mut acc = if n & 1 != 0 {
        s
    } else {
        DoubleDouble::new(0., 1.)
    };
    loop {
        n >>= 1;
        if n == 0 {
            break;
        }
        s = DoubleDouble::mult(s, s);
        if n & 1 != 0 {
            acc = DoubleDouble::mult(acc, s);
        }
    }
    // Each product has a relative error below 2^-102.4, and squaring at
    // most doubles the error of its input: x^y is within y 2^-101.4 < 2^-94.7
    // relative. Without FMA, Dekker's splitting overflows above 2^996:
    // larger (or NaN) values take the general path.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(acc.hi < f64::from_bits(0x7de0_0000_0000_0000)) {
        crate::common::cold_path();
        return None;
    }
    // x^y >= 4, so x^y - 1 >= 3/4 x^y and the subtraction is exact.
    let v = DoubleDouble::from_exact_add(acc.hi, -1.0);
    let w = DoubleDouble::from_exact_add(v.hi, v.lo + acc.lo);
    const ERR: f64 = f64::from_bits(0x3aa0_0000_0000_0000); // 2^-85
    let res_min = w.hi + f_fmla(ERR, -w.hi, w.lo);
    let res_max = w.hi + f_fmla(ERR, w.hi, w.lo);
    if res_min == res_max {
        return Some(res_max);
    }
    Some(powm1_slow(x, y, false, w, 0, ERR))
}

#[inline(never)]
fn powm1_odd(ax: f64, y: f64, r: DoubleDouble, cancel: bool) -> f64 {
    if r.hi > POW_EXP_RHO3 {
        crate::common::cold_path();
        return f64::NEG_INFINITY;
    }
    // e^-40 < 2^-54, so 1 + x^y rounds to 1.
    if r.hi < -40.0 {
        crate::common::cold_path();
        return -1.0;
    }
    let (de, m) = pow_exp_core(r);
    // The f_pow bounds for |r| <= 709.79.
    static ERR: [u64; 2] = [0x3bf2700000000000, 0x3c55700000000000];
    let err = f64::from_bits(ERR[cancel as usize]);
    // x^y + 1 = f * 2^max(m, 0). Adding 1 cannot increase the relative error.
    let (f, scale) = if m >= 0 {
        let one = f64::from_bits(((1023 - m.min(1000)) as u64) << 52);
        let t = DoubleDouble::from_full_exact_add(de.hi, one);
        (DoubleDouble::from_exact_add(t.hi, t.lo + de.lo), m)
    } else {
        // -58 <= m < 0: the scaled terms stay normal.
        let sc = f64::from_bits(((m + 1023) as u64) << 52);
        let t = DoubleDouble::from_full_exact_add(1.0, de.hi * sc);
        (DoubleDouble::from_exact_add(t.hi, t.lo + de.lo * sc), 0)
    };
    let res_min = f.hi + f_fmla(err, -f.hi, f.lo);
    let res_max = f.hi + f_fmla(err, f.hi, f.lo);
    if res_min == res_max && scale < 1024 {
        return -(res_max * f64::from_bits(((scale + 1023) as u64) << 52));
    }
    powm1_slow(ax, y, true, f, scale, err)
}

#[cold]
#[inline(never)]
fn powm1_special(x: f64, y: f64) -> f64 {
    // pow(x, +-0) = 1 and pow(1, y) = 1, even for NaN.
    if y == 0.0 || x == 1.0 {
        return 0.0;
    }
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    let y_a = y.to_bits() & 0x7fff_ffff_ffff_ffff;
    if x == -1.0 {
        if y.is_infinite() {
            return 0.0;
        }
        if !is_integer(y) {
            return f64::NAN;
        }
        return if is_odd_exponent(y_a) { -2.0 } else { 0.0 };
    }
    if y.is_infinite() {
        // x^+inf = 0 for |x| < 1, +inf for |x| > 1, the other way for -inf.
        return if (x.abs() < 1.0) == y.is_sign_positive() {
            -1.0
        } else {
            f64::INFINITY
        };
    }
    // Otherwise x is +-0 or +-inf and y is finite and nonzero, so x^y is
    // +-0 or +-inf.
    let negative = x.is_sign_negative() && is_odd_exponent(y_a);
    if (x == 0.0) == y.is_sign_negative() {
        if negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }
    } else {
        // +-0 - 1
        -1.0
    }
}

#[cold]
#[inline(never)]
fn powm1_edge(ax: f64, y: f64, l: DoubleDouble, r: DoubleDouble, cancel: bool) -> f64 {
    if r.hi > POW_EXP_RHO3 {
        return f64::INFINITY;
    }
    if r.hi < EXPM1_LOWER {
        return -1.0;
    }
    if r.hi.abs() < f64::from_bits(0x0360_0000_0000_0000) {
        // |y log(x)| < 2^-969: expm1(r) = r * (1 + r/2 + ...) and r/2 is
        // far below the error bound. Recompute r scaled by 2^200, which
        // keeps its low part normal, and round r with subnormal results.
        let rs = DoubleDouble::quick_mult_f64(l, y * f64::from_bits(0x4c70_0000_0000_0000));
        let rs = DoubleDouble::from_exact_add(rs.hi, rs.lo);
        if rs.hi == 0.0 {
            return powm1_slow(ax, y, false, rs, 0, 0.0);
        }
        let e = ((rs.hi.to_bits() >> 52) & 0x7ff) as i64 - 1023;
        let norm = f64::from_bits(((1023 - e) as u64) << 52);
        let v = DoubleDouble::new(rs.lo.abs() * norm, rs.hi.abs() * norm);
        let v = if rs.hi.is_sign_negative() == rs.lo.is_sign_negative() {
            v
        } else {
            DoubleDouble::new(-v.lo, v.hi)
        };
        let err = f64::from_bits(LOG_ERR[cancel as usize]) + f64::from_bits(0x3b40_0000_0000_0000);
        let s = if rs.hi.is_sign_negative() { -1.0 } else { 1.0 };
        if let Some(result) = round_scaled_dd(v, e - 200, err, s) {
            return result;
        }
        return powm1_slow(ax, y, false, rs, 0, 0.0);
    }
    // NaN cannot occur for finite inputs; keep the accurate path as a guard.
    powm1_slow(ax, y, false, r, 0, 0.0)
}

/// Retries the rounding of w * 2^m when it overflows, else computes
/// x^y - 1 (or -(x^y + 1) when `negate`) exactly or with 128-bit precision.
#[cold]
#[inline(never)]
fn powm1_slow(ax: f64, y: f64, negate: bool, w: DoubleDouble, m: i64, err: f64) -> f64 {
    if m == 1024 && w.hi.abs() >= 0.5 {
        // Positive results above 2^1023: scale in two steps.
        let s = if negate { -1.0 } else { 1.0 };
        if let Some(result) = round_scaled_dd(w, m, err, s) {
            return result;
        }
    }
    if let Some(result) = powm1_exact(ax, y, negate) {
        return result;
    }
    powm1_accurate(ax, y, negate)
}

const DYADIC_ONE: DyadicFloat128 = DyadicFloat128 {
    sign: DyadicSign::Pos,
    exponent: -127,
    mantissa: 0x8000_0000_0000_0000_0000_0000_0000_0000_u128,
};

#[cold]
#[inline(never)]
fn powm1_accurate(ax: f64, y: f64, negate: bool) -> f64 {
    // Relative error about 2^-120, including near x = 1.
    let l = log_dyadic(ax) * DyadicFloat128::new_from_f64(y);
    if negate {
        let p = exp_dyadic(l) + DYADIC_ONE;
        return -p.fast_as_f64();
    }
    expm1_dyadic_f64(l)
}

/// 1/1! .. 1/15!
pub(crate) static EXPM1_TAYLOR: [DyadicFloat128; 15] = [
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0x8000_0000_0000_0000_0000_0000_0000_0000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -128,
        mantissa: 0x8000_0000_0000_0000_0000_0000_0000_0000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -130,
        mantissa: 0xaaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaab_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -132,
        mantissa: 0xaaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaab_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -134,
        mantissa: 0x8888_8888_8888_8888_8888_8888_8888_8889_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -137,
        mantissa: 0xb60b_60b6_0b60_b60b_60b6_0b60_b60b_60b6_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -140,
        mantissa: 0xd00d_00d0_0d00_d00d_00d0_0d00_d00d_00d0_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -143,
        mantissa: 0xd00d_00d0_0d00_d00d_00d0_0d00_d00d_00d0_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -146,
        mantissa: 0xb8ef_1d2a_b639_9c7d_560e_4472_800b_8ef2_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -149,
        mantissa: 0x93f2_7dbb_c4fa_e397_780b_69f5_333c_725b_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -153,
        mantissa: 0xd732_2b3f_aa27_1c7f_3a3f_25c1_bee3_8f10_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -156,
        mantissa: 0x8f76_c77f_c6c4_bdaa_26d4_c3d6_7f42_5f60_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -160,
        mantissa: 0xb092_309d_4368_4be5_1c19_8e91_d7b4_269e_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -164,
        mantissa: 0xc9cb_a546_03e4_e905_d6f8_a2ef_d1f2_7546_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -168,
        mantissa: 0xd73f_9f39_9dc0_f88e_c32b_5877_4657_f48f_u128,
    },
];

/// e^l - 1 rounded to binary64, for |l| <= 746.
pub(crate) fn expm1_dyadic_f64(l: DyadicFloat128) -> f64 {
    expm1_dyadic(l).fast_as_f64()
}

/// e^l - 1 with relative error about 2^-120, for |l| <= 746.
pub(crate) fn expm1_dyadic(l: DyadicFloat128) -> DyadicFloat128 {
    // |l| < 2^-6: Taylor series, whose omitted terms are below 2^-134
    // relative. Otherwise e^l - 1 loses at most 7 bits to cancellation.
    if l.mantissa == 0 || l.exponent + 128 <= -6 {
        return DyadicFloat128::horner(l, &EXPM1_TAYLOR) * l;
    }
    exp_dyadic(l) - DYADIC_ONE
}

/// x^y - 1, or -(x^y + 1) when `negate`, rounded to binary64 when x^y is
/// dyadic (see [pow_exact_dyadic]).
#[cold]
#[inline(never)]
fn powm1_exact(ax: f64, y: f64, negate: bool) -> Option<f64> {
    let offset = if negate {
        Offset::NegPlusOne
    } else {
        Offset::MinusOne
    };
    pow_exact_dyadic(ax, y, offset).map(|d| d.fast_as_f64())
}

/// x^y, x^y - 1 or -(x^y + 1) (by `offset`) for x > 0, exactly up to a
/// sticky bit (see [pow_offset]), when x^y is a dyadic number with an odd
/// part root^n, bits(root) * n <= 1400. A rounding boundary of the result
/// needs x^y to be dyadic, and then far fewer bits (see
/// notes/powm1_bounds.py), so this covers every exact or halfway case, in
/// binary64 and binary32. Returns None otherwise.
pub(crate) fn pow_exact_dyadic(ax: f64, y: f64, offset: Offset) -> Option<DyadicFloat128> {
    let (mx, ex) = odd_parts(ax);
    let (ny, fy) = odd_parts(y);
    let ex = i64::from(ex);
    if mx == 1 {
        // x^y = 2^(ex*y), dyadic iff ex*y is an integer.
        let k = if fy >= 0 {
            (i128::from(ex) * i128::from(ny)) << fy.min(64)
        } else {
            let shift = fy.unsigned_abs();
            if shift > 63 || ex % (1i64 << shift) != 0 {
                return None;
            }
            i128::from(ex >> shift) * i128::from(ny)
        };
        let k = if y.is_sign_negative() { -k } else { k };
        // Beyond 2^+-5000 every format overflows or rounds the same.
        let k = k.clamp(-5000, 5000) as i64;
        let one = Big::from_u64(1);
        return Some(pow_offset_u128(1, k, offset).unwrap_or_else(|| pow_offset(&one, k, offset)));
    }
    // An odd significand m >= 3 gives a dyadic power only for y > 0 whose
    // denominator 2^d makes m a perfect 2^d-th power: 3^(2^6) > 2^53.
    if y.is_sign_negative() || fy < -5 {
        return None;
    }
    let (root, n, ex) = if fy >= 0 {
        if fy > 11 {
            return None;
        }
        (mx, ny << fy, ex)
    } else {
        let d = fy.unsigned_abs();
        if ex % (1i64 << d) != 0 {
            return None;
        }
        let mut m = mx;
        for _ in 0..d {
            // m < 2^53 is exact in binary64, as is an integral root.
            let s = (m as f64).sqrt() as u64;
            if s * s != m {
                return None;
            }
            m = s;
        }
        (m, ny, ex >> d)
    };
    let root_bits = u64::from(64 - root.leading_zeros());
    if root_bits.saturating_mul(n) > 1400 {
        return None;
    }
    // x^y = root^n * 2^e
    let e = ex * n as i64;
    if let Some(a) = checked_pow_u128(root, n) {
        if offset == Offset::None && a >> 54 != 0 {
            // An odd significand above 2^54 is no rounding boundary.
            return None;
        }
        if let Some(d) = pow_offset_u128(a, e, offset) {
            return Some(d);
        }
    } else if offset == Offset::None {
        return None;
    }
    let a = Big::from_u64(root).pow(n, 1400)?;
    Some(pow_offset(&a, e, offset))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_powm1() {
        assert_eq!(f_powm1(f64::INFINITY, f64::INFINITY), f64::INFINITY);
        assert_eq!(f_powm1(50850368932909610000000000., 0.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000023201985303960773), 1.3733470789307166e-303);
        assert_eq!(f_powm1(-3.375, -9671689000000000000000000.), -1.);
        assert_eq!(f_powm1(1.83329e-40, 2.4645883e-32), -2.255031542428047e-30);
        assert_eq!(f_powm1(3., 2.), 8.);
        assert_eq!(f_powm1(3., 3.), 26.);
        assert_eq!(f_powm1(5., 2.), 24.);
        assert_eq!(f_powm1(5., -2.), 1. / 25. - 1.);
        assert_eq!(f_powm1(-5., 2.), 24.);
        assert_eq!(f_powm1(-5., 3.), -126.);
        assert_eq!(
            f_powm1(196560., 0.000000000000000000000000000000000000001193773),
            1.4550568430468268e-38
        );
    }
}
