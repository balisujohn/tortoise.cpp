/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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
//! Pieces shared by f_compound and f_compound_m1: special cases, the
//! double-double log(1 + x), and the exact (midpoint) check.
//! Error bounds are certified in notes/compound_bounds.py.

use crate::bigint::{Big, Offset, dyadic_to_f32, pow_offset};
use crate::common::f_fmla;
use crate::compound::powm1::{EXPM1_TAYLOR, expm1_dyadic, pow_exact_dyadic};
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::logs::log_dyadic;
use crate::pow::odd_parts;
use crate::pow_exec::{exp_dyadic, pow_log_1};

/// Relative error bounds of y * log(1 + x) from [compound_log1p] and the
/// product with y, without and with cancellation in `pow_log_1`
/// (1.8125 * 2^-74 and 1.9375 * 2^-68).
pub(crate) static COMPOUND_LOG_ERR: [u64; 2] = [0x3b5d_0000_0000_0000, 0x3bbf_0000_0000_0000];

/// The exponent of a compound evaluation: a binary64 y for (1 + x)^y, or
/// 1/n for an integer n for (1 + x)^(1/n), whose 1/n is not a binary64
/// number in general.
#[derive(Clone, Copy)]
pub(crate) enum Exponent {
    Real(f64),
    InvN(i32),
}

impl Exponent {
    /// The exponent as a 128-bit dyadic number, with relative error below
    /// 2^-127.
    #[inline]
    pub(crate) fn to_dyadic(self) -> DyadicFloat128 {
        match self {
            Exponent::Real(y) => DyadicFloat128::new_from_f64(y),
            Exponent::InvN(n) => dyadic_recip_int(n),
        }
    }
}

/// 1/n truncated to 128 bits, for an integer n that is not zero or a power
/// of two: 2^b / |n| with 2^(b-1) < |n| < 2^b lies in (1, 2), so the long
/// division floor(2^(127 + b) / |n|) gives 128 significant bits.
fn dyadic_recip_int(n: i32) -> DyadicFloat128 {
    let a = n.unsigned_abs() as u128;
    debug_assert!(a > 2 && !a.is_power_of_two());
    let b = 128 - a.leading_zeros();
    let q = (1u128 << 127) / a;
    let r = (1u128 << 127) % a;
    // 2^127 / a < 2^(128 - b): shifting by b keeps it below 2^128, and the
    // remainder r < a < 2^31 shifted by b fits.
    let mantissa = (q << b) | ((r << b) / a);
    DyadicFloat128 {
        sign: if n < 0 {
            DyadicSign::Neg
        } else {
            DyadicSign::Pos
        },
        exponent: -(127 + b as i16),
        mantissa,
    }
}

/// (1 + x)^(1/n) - 1 when x/n is exactly a midpoint of the subnormal grid
/// of the target format, spacing 2 h with h = 2^h_exp (2^-1075 for
/// binary64, 2^-150 for binary32), for |n| >= 3 not a power of two.
///
/// The result is x/n + t with t = (1/n) (1/n - 1) x^2/2 (1 + e), |e| < 1,
/// negative for n > 0 and positive for n < 0, and |t| < h |x| is far below
/// h: it rounds x/n towards t. x/n can be a midpoint only in the subnormal
/// range: x = k 2^e with k odd and |n| = o 2^j with o odd, so x/n is dyadic
/// only when o divides k, and then k/o has fewer than 53 (binary64) or 24
/// (binary32) bits, while a normal midpoint has 54 or 25. Elsewhere x/n is
/// at least 2^-86 |x/n| away from any midpoint (x - n M is a nonzero
/// multiple of min(lsb(x), lsb(M))). Midpoints of the result itself are
/// impossible (see notes/compound_bounds.py).
pub(crate) fn rootn_m1_subnormal_midpoint(x: f64, n: i32, h_exp: i64) -> Option<f64> {
    let bits = x.to_bits();
    let ex = ((bits >> 52) & 0x7ff) as i64;
    let (m, e) = if ex == 0 {
        (bits & 0x000f_ffff_ffff_ffff, -1074i64)
    } else {
        ((bits & 0x000f_ffff_ffff_ffff) | (1 << 52), ex - 1075)
    };
    if m == 0 {
        return None;
    }
    let tz = m.trailing_zeros();
    let (k, e) = (m >> tz, e + tz as i64);
    let a = n.unsigned_abs();
    let j = a.trailing_zeros();
    let o = (a >> j) as u64;
    // x/n = +-(k/o) 2^(e - j) with k/o odd: a midpoint of the grid exactly
    // when e - j = h_exp.
    if k % o != 0 || e - j as i64 != h_exp {
        return None;
    }
    let q = (k / o) as i64;
    let q = if (x < 0.0) != (n < 0) { -q } else { q };
    // q h moved by h towards t: (q -+ 1) h, an even multiple of h.
    let r = if n > 0 { q - 1 } else { q + 1 };
    // (r/2) 2^(h_exp + 1): scale in two exact steps, |r/2| < 2^53 and the
    // result is a multiple of the smallest subnormal.
    let up = f64::from_bits(((h_exp + 1 + 600 + 1023) as u64) << 52);
    let v = (r / 2) as f64 * up * f64::from_bits(((1023 - 600) as u64) << 52);
    // A zero result keeps the sign of x/n.
    Some(f64::copysign(v, q as f64))
}

/// compound(x, y) = (1 + x)^y for special inputs: x or y zero, infinite or
/// NaN, or x <= -1. Follows IEEE 754-2019 for integer y, extended as in
/// CORE-MATH compoundf:
///   compound(x, 0) = 1 for x >= -1 or NaN, compound(+-0, y) = 1 even for NaN y,
///   compound(-1, y) = +inf for y < 0 and +0 for y > 0,
///   compound(+inf, y) = +inf for y > 0 and +0 for y < 0,
///   compound(x, y) = NaN for x < -1 (including -inf) or NaN arguments otherwise.
#[cold]
#[inline(never)]
pub(crate) fn compound_special(x: f64, y: f64) -> f64 {
    if x.is_nan() {
        return if y == 0.0 { 1.0 } else { x + x };
    }
    if y.is_nan() {
        return if x == 0.0 { 1.0 } else { y + y };
    }
    if x == 0.0 {
        return 1.0;
    }
    if x < -1.0 {
        return f64::NAN;
    }
    if y == 0.0 {
        return 1.0;
    }
    if x == -1.0 {
        return if y < 0.0 { f64::INFINITY } else { 0.0 };
    }
    if x == f64::INFINITY {
        return if y < 0.0 { 0.0 } else { f64::INFINITY };
    }
    // y = +-inf with -1 < x < 0 or x > 0.
    if (x > 0.0) == (y > 0.0) {
        f64::INFINITY
    } else {
        0.0
    }
}

/// True when x or y needs [compound_special]: x <= -1 (or a negative NaN),
/// x or y zero, infinite or NaN.
#[inline(always)]
pub(crate) fn compound_is_special(x: f64, y: f64) -> bool {
    let x_a = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    let y_a = y.to_bits() & 0x7fff_ffff_ffff_ffff;
    x.to_bits() >= 0xbff0_0000_0000_0000
        || x_a.wrapping_sub(1) >= 0x7fef_ffff_ffff_ffff
        || y_a.wrapping_sub(1) >= 0x7fef_ffff_ffff_ffff
}

/// 1 + x = hi + lo exactly, |lo| <= ulp(hi) / 2, for finite x > -1.
#[inline(always)]
pub(crate) fn one_plus(x: f64) -> DoubleDouble {
    // max/min order the terms by magnitude: |x| < 1 when x is negative.
    DoubleDouble::from_exact_add(x.max(1.0), x.min(1.0))
}

/// log(1 + x) for |x| < 2^-12, relative error below 2^-74.8.
///
/// x - x^2/2 is kept in double-double; the rest is the Taylor series up to
/// x^7/7, whose first omitted term is below 2^-87 relative.
#[inline(always)]
fn log1p_small(x: f64) -> DoubleDouble {
    let sq = DoubleDouble::from_exact_mult(x, x);
    let x2 = sq.hi;
    static OPQ_K: crate::common::Opq<[f64; 4]> = crate::common::Opq([
        f64::from_bits(0x3fd5555555555555),
        f64::from_bits(0xbfc5555555555555),
        f64::from_bits(0x3fc999999999999a),
        f64::from_bits(0x3fc2492492492492),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    // 1/3 - x/4 + x^2 * (1/5 - x/6 + x^2/7)
    let a = f_fmla(x, -0.25, opq_k[0]);
    let b = f_fmla(x, opq_k[1], opq_k[2]);
    let b = f_fmla(x2, opq_k[3], b);
    let c = f_fmla(x2, b, a);
    let p = x2 * x * c;
    // |x| > x^2/2, so the fast two-sum is exact.
    let s = DoubleDouble::from_exact_add(x, -0.5 * x2);
    let lo = s.lo + f_fmla(sq.lo, -0.5, p);
    DoubleDouble::from_exact_add(s.hi, lo)
}

/// log(1 + x) for finite x > -1 with 1 + x = u.hi + u.lo exactly.
///
/// Returns the cancellation flag of `pow_log_1`. With y, the relative error
/// of y * log(1 + x) as computed by `quick_mult_f64` is below
/// COMPOUND_LOG_ERR[flag], and |lo| < 2^-23.88 |hi|.
#[inline(always)]
pub(crate) fn compound_log1p(x: f64, u: DoubleDouble) -> (DoubleDouble, bool) {
    if x.abs() < f64::from_bits(0x3f30_0000_0000_0000) {
        return (log1p_small(x), false);
    }
    // log(1 + x) = log(u.hi) + log(1 + u.lo/u.hi), with |u.lo/u.hi| <= 2^-53
    // against |log(1 + x)| > 2^-12.01.
    let (l, cancel) = pow_log_1(u.hi);
    let c = u.lo / u.hi;
    (DoubleDouble::new(l.lo + c, l.hi), cancel)
}

/// The exact value of compound(x, y) (or compound(x, y) - 1 when `m1`), up
/// to a sticky bit, when it is a dyadic rounding boundary candidate, for 1 + x = u.hi + u.lo with
/// u.lo != 0. Returns None when (1 + x)^y is not dyadic, or too long.
///
/// 1 + x has at least 54 significant bits. An integer y then gives a dyadic
/// power that is a rounding boundary only for y = 1, which the callers
/// handle. Otherwise y = n / 2^d with n odd: (1 + x)^y is dyadic only when
/// 1 + x is the 2^d-th power of a dyadic c and n > 0, and then it is c^n.
#[cold]
#[inline(never)]
pub(crate) fn compound_exact(u: DoubleDouble, y: f64, m1: bool) -> Option<DyadicFloat128> {
    if y <= 0.0 {
        return None;
    }
    let (n, f) = odd_parts(y);
    // 1 + x < 2^1025 has at most 2100 bits, so its 2^d-th root is not an
    // integer power above d = 11 unless it is a power of two.
    if f >= 0 || f < -11 {
        return None;
    }
    let d = f.unsigned_abs();
    let (mh, eh) = odd_parts(u.hi);
    let (ml, el) = odd_parts(u.lo.abs());
    // |u.lo| <= ulp(u.hi)/2, so el < eh and U is odd.
    let shift = (eh - el) as usize;
    let high = Big::from_u64(mh).shl(shift);
    let low = Big::from_u64(ml);
    let big_u = if u.lo > 0.0 {
        high.add(&low)
    } else {
        high.sub(&low)
    };
    let e = i64::from(el);
    // U * 2^e is a 2^d-th power: 2^d divides e, and U = 1 mod 2^(d+2).
    if e % (1i64 << d) != 0 || big_u.low() & ((4u64 << d) - 1) != 1 {
        return None;
    }
    let mut c = big_u;
    for _ in 0..d {
        c = c.sqrt_exact()?;
    }
    let c_bits = c.bits() as u64;
    if c_bits.saturating_mul(n) > 1400 {
        return None;
    }
    let v = c.pow(n, 1400)?;
    let e = (e >> d) * n as i64;
    if m1 {
        return Some(pow_offset(&v, e, Offset::MinusOne));
    }
    // v is odd: above 2^54 it is no rounding boundary.
    if v.bits() > 54 {
        return None;
    }
    Some(pow_offset(&v, e, Offset::None))
}
/// 1, -1/2, 1/3, .., 1/11: log(1 + x) = x * sum(LOG1P_TAYLOR[k] x^k).
pub(crate) static LOG1P_TAYLOR: [DyadicFloat128; 11] = [
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0x8000_0000_0000_0000_0000_0000_0000_0000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -128,
        mantissa: 0x8000_0000_0000_0000_0000_0000_0000_0000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -129,
        mantissa: 0xaaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaab_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -129,
        mantissa: 0x8000_0000_0000_0000_0000_0000_0000_0000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -130,
        mantissa: 0xcccc_cccc_cccc_cccc_cccc_cccc_cccc_cccd_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -130,
        mantissa: 0xaaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaab_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -130,
        mantissa: 0x9249_2492_4924_9249_2492_4924_9249_2492_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -130,
        mantissa: 0x8000_0000_0000_0000_0000_0000_0000_0000_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -131,
        mantissa: 0xe38e_38e3_8e38_e38e_38e3_8e38_e38e_38e4_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -131,
        mantissa: 0xcccc_cccc_cccc_cccc_cccc_cccc_cccc_cccd_u128,
    },
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -131,
        mantissa: 0xba2e_8ba2_e8ba_2e8b_a2e8_ba2e_8ba2_e8ba_u128,
    },
];

/// log(1 + x) with relative error about 2^-120, for finite x > -1 with
/// 1 + x = u.hi + u.lo exactly.
#[cold]
#[inline(never)]
pub(crate) fn compound_log1p_dyadic(x: f64, u: DoubleDouble) -> DyadicFloat128 {
    if x.abs() < f64::from_bits(0x3f30_0000_0000_0000) {
        // x (1 - x/2 + ... - x^9/10 + x^10/11): the omitted terms are below
        // 2^-131 relative for |x| < 2^-12.
        let dx = DyadicFloat128::new_from_f64(x);
        return DyadicFloat128::horner(dx, &LOG1P_TAYLOR) * dx;
    }
    // log(u.hi) + log(1 + c) with c = u.lo / u.hi, |c| <= 2^-53, against
    // |log(1 + x)| > 2^-12.01: c - c^2/2 leaves an error below 2^-147.
    let l = log_dyadic(u.hi);
    if u.lo == 0.0 {
        return l;
    }
    let c = DyadicFloat128::new_from_f64(u.lo) * DyadicFloat128::new_from_f64(u.hi).reciprocal();
    let c2 = c * c;
    let half_c2 = DyadicFloat128 {
        exponent: c2.exponent - 1,
        ..c2
    };
    l + c - half_c2
}

/// compound(x, y) - 1 for |x| < 2^-12 and |y x| < 2^-7, rounding as the
/// exact value in binary64 and binary32 (but for generic cases closer than
/// 2^-118 to a rounding boundary).
///
/// The result is y x + t with t = (1 + x)^y - 1 - y x, about y (y - 1) x^2/2.
/// y x has at most 106 bits and is kept exactly: when it is a rounding
/// boundary, or within |t| of one, t can be far below 128-bit precision.
#[cold]
#[inline(never)]
pub(crate) fn compound_m1_small_dyadic(x: f64, y: f64) -> DyadicFloat128 {
    let dx = DyadicFloat128::new_from_f64(x);
    let dy = DyadicFloat128::new_from_f64(y);
    // Exact: both significands have 53 bits.
    let p = dy * dx;
    // e = y log(1 + x) = p + d, d = y x^2 (log(1 + x) - x) / x^2.
    let g = DyadicFloat128::horner(dx, &LOG1P_TAYLOR[1..]);
    let d = dy * (dx * dx) * g;
    let e = p + d;
    // t = d + e^2 (1/2! + e/3! + ...), |e| < 2^-6.
    let t = d + (e * e) * DyadicFloat128::horner(e, &EXPM1_TAYLOR[1..]);
    if t.mantissa == 0 {
        return p;
    }
    // A rounding boundary of p + t differs from p by at least
    // min(lsb(p), ulp/2) >= 2^-107 |p|. When |t| < 2^-110 |p|, p + t
    // rounds as p + sign(t) 2^-118 |p|, which 128 bits hold exactly.
    let t = if t.exponent < p.exponent - 110 {
        DyadicFloat128 {
            sign: t.sign,
            exponent: p.exponent - 118,
            mantissa: 1u128 << 127,
        }
    } else {
        t
    };
    p + t
}

/// True when d, with |d| < 2^-126, is a binary32 rounding midpoint: an odd
/// multiple of 2^-150.
#[inline(always)]
fn is_subnormal_mid32(d: f64) -> bool {
    let s = d.abs() * f64::from_bits(0x4940_0000_0000_0000); // 2^149
    s - s.floor() == 0.5
}

/// The binary32 rounding of every value in [v - err, v + err], when they
/// all round the same way, for err >= 0.
///
/// The bounds are rounded to binary64, so err must exceed the true bound
/// by ulp(v) at least.
#[inline(always)]
pub(crate) fn f32_round_test(v: f64, err: f64) -> Option<f32> {
    let lo = v - err;
    let hi = v + err;
    let a = lo as f32;
    if a != hi as f32 {
        return None;
    }
    // A binary32 midpoint inside the interval lies between the rounded
    // bounds, so only the bounds themselves can be midpoints. For
    // |d| >= 2^-127 these have the 29 bits below the binary32 significand
    // equal to 1/2; |lo|, |hi| >= 2^-127 when |a| >= 2^-126.
    const MASK: u64 = 0x1fff_ffff;
    const HALF: u64 = 0x1000_0000;
    if a.abs() >= f32::MIN_POSITIVE {
        if (lo.to_bits() & MASK) != HALF && (hi.to_bits() & MASK) != HALF {
            return Some(a);
        }
        return None;
    }
    if !is_subnormal_mid32(lo) && !is_subnormal_mid32(hi) {
        Some(a)
    } else {
        None
    }
}

/// The binary32 rounding of w when every value within K units of the
/// binade of w (2^(e - 52) for 2^e <= |w| < 2^(e + 1)) rounds the same way.
///
/// The binary32 midpoints near w (binade boundaries are far from any) have
/// their 29 bits below the binary32 significand equal to 1/2, so the
/// rounding is decided when those bits of w are more than K away from 1/2.
/// This holds for |w| >= 2^-126, where the binary32 grid follows the binade
/// of w; smaller |w| goes through [f32_round_test].
#[inline(always)]
pub(crate) fn f32_round_ulps<const K: u64>(w: f64) -> Option<f32> {
    if (w.to_bits() << 1) < (0x381u64 << 53) {
        return f32_round_ulps_tiny(w, K);
    }
    f32_round_ulps_normal::<K>(w)
}

/// [f32_round_ulps] for |w| >= 2^-126 (or w infinite or NaN).
#[inline(always)]
pub(crate) fn f32_round_ulps_normal<const K: u64>(w: f64) -> Option<f32> {
    const MASK: u64 = 0x1fff_ffff;
    const HALF: u64 = 0x1000_0000;
    debug_assert!(w.abs() >= f64::from_bits(0x3810_0000_0000_0000) || w.is_nan());
    if (w.to_bits() & MASK).wrapping_sub(HALF - K) <= 2 * K {
        return None;
    }
    Some(w as f32)
}

// Inlined though rare: a call here would keep the arguments of the slow
// path alive across it, in callee-saved registers saved on every call.
#[inline(always)]
fn f32_round_ulps_tiny(w: f64, k: u64) -> Option<f32> {
    // K units of the binade of w are at most K |w| 2^-52.
    f32_round_test(
        w,
        w.abs() * (k as f64 * f64::from_bits(0x3cb0_0000_0000_0000)),
    )
}

/// Binary32 (1 + x)^y - 1 for binary32 x and y when x y is a binary32
/// midpoint and |x| is small enough for the sign of the rest to decide.
fn compound_m1f_midpoint(x: f64, y: f64) -> Option<f32> {
    // (1+x)^y - 1 = x y + y (y-1) x^2/2 (1 + e) with |e| < 2^-18 when
    // |x| < 2^-20 and |x (y-1)| < 2^-26: the second term is below
    // |x y| 2^-26.9, far less than the distance 2^-25 |x y| (2^-150 in the
    // subnormal range, where |x y| < 2^-126) from a midpoint x y to the
    // binary32 numbers next to it. Its sign is that of y (y-1).
    if !(x.abs() < f64::from_bits(0x3eb0_0000_0000_0000)
        && (x * (y - 1.0)).abs() < f64::from_bits(0x3e50_0000_0000_0000))
    {
        return None;
    }
    let p = x * y; // exact: 24-bit significands
    let mid = if p.abs() >= f64::from_bits(0x3800_0000_0000_0000) {
        // |p| >= 2^-127
        (p.to_bits() & 0x1fff_ffff) == 0x1000_0000
    } else {
        is_subnormal_mid32(p)
    };
    let c = y * (y - 1.0);
    if !mid || c == 0.0 {
        return None;
    }
    // Move p off the midpoint towards the exact value.
    Some((p + f64::copysign(p.abs() * f64::from_bits(0x3d70_0000_0000_0000), c)) as f32)
}

/// Correctly rounded binary32 (1 + x)^y, or (1 + x)^y - 1 when `m1`, for
/// finite x > -1 and y != 0 with |y log(1 + x)| < 110; y is 1/n for
/// [Exponent::InvN] (only with `m1`, |n| >= 3 not a power of two).
#[cold]
#[inline(never)]
pub(crate) fn compound_f32_slow(x: f64, e: Exponent, m1: bool) -> f32 {
    let u = one_plus(x);
    match e {
        Exponent::Real(y) => {
            if m1 {
                if let Some(r) = compound_m1f_midpoint(x, y) {
                    return r;
                }
            }
            if u.lo == 0.0 {
                let offset = if m1 { Offset::MinusOne } else { Offset::None };
                if let Some(d) = pow_exact_dyadic(u.hi, y, offset) {
                    return dyadic_to_f32(d);
                }
            } else if let Some(d) = compound_exact(u, y, m1) {
                return dyadic_to_f32(d);
            }
            if m1
                && x.abs() < f64::from_bits(0x3f30_0000_0000_0000)
                && (x * y).abs() < f64::from_bits(0x3f80_0000_0000_0000)
            {
                return dyadic_to_f32(compound_m1_small_dyadic(x, y));
            }
        }
        Exponent::InvN(n) => {
            // Exact results are binary32 numbers, which the 128-bit value
            // rounds to; only x/n on a subnormal midpoint needs care.
            if let Some(r) = rootn_m1_subnormal_midpoint(x, n, -150) {
                return r as f32;
            }
        }
    }
    let l = compound_log1p_dyadic(x, u) * e.to_dyadic();
    dyadic_to_f32(if m1 { expm1_dyadic(l) } else { exp_dyadic(l) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compound_exact() {
        // (2^53 + 1)^2 - 1 = 2^106 + 2^54: the square root is a midpoint.
        let x = f64::from_bits(0x4690_0000_0000_0001);
        assert_eq!(x, 2f64.powi(106) + 2f64.powi(54));
        let u = one_plus(x);
        assert_eq!(u.lo, 1.0);
        let f = |y, m1| compound_exact(u, y, m1).map(|d| d.fast_as_f64());
        assert_eq!(f(0.5, false), Some(2f64.powi(53)));
        assert_eq!(f(0.5, true), Some(2f64.powi(53)));
        // (2^53 + 1)^3 is odd with 160 bits: no rounding boundary.
        assert_eq!(f(1.5, false), None);
        assert_eq!(f(1.5, true), Some(2f64.powi(159) * (1.0 + 2f64.powi(-51))));
    }

    #[test]
    fn test_small_midpoint() {
        // -10 x is a binary64 midpoint; 55 x^2 decides the rounding.
        let x = f64::from_bits(0x2b3f_7861_c91f_6c0c);
        assert_eq!(crate::f_compound_m1(x, -10.0), -2.2481306193696877e-99);
        let x = f64::from_bits(0x0a26_8849_a98a_dcce);
        assert_eq!(crate::f_compound_m1(x, -5.0), -4.5796333160417777e-259);
    }
}
