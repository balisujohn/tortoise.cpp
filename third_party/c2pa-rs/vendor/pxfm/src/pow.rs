/*
 * // Copyright (c) Radzivon Bartoshyk 4/2025. All rights reserved.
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
use crate::bigint::Big;
use crate::bits::{EXP_MASK, get_exponent_f64};
use crate::common::is_integer;
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
use crate::exponents::FmaBackend;
use crate::exponents::exp;
use crate::exponents::{ExpfBackend, GenericExpfBackend};
use crate::logs::log_dyadic;
use crate::pow_exec::{
    POW_EXP_RHO0, POW_EXP_RHO3, exp_dyadic, pow_exp_core_b, pow_log_1_b, round_scaled_dd,
};
use crate::{f_exp2, f_exp10, log};
use std::cmp::Ordering;

// Largest |y| sent to the integer fast path. With hardware FMA the general
// log/exp path is faster from 16 (positive y) and 8 (negative y) on, since
// squaring needs one more level there. Without FMA the general path is
// several times slower and squaring wins up to 102. The non-FMA reciprocal
// can overflow in intermediate operations, so negative y is excluded there.
pub(crate) const POWI_MAX_POS: u64 = powi_max_pos::<GenericExpfBackend>();
const POWI_MAX_NEG: u64 = powi_max_neg::<GenericExpfBackend>();

/// The largest |y| of positive integer exponents on the integer path.
const fn powi_max_pos<B: ExpfBackend>() -> u64 {
    if B::HAS_FMA {
        0x402e_0000_0000_0000 // 15
    } else {
        0x4059_8000_0000_0000 // 102
    }
}

/// The largest |y| of negative integer exponents on the integer path.
const fn powi_max_neg<B: ExpfBackend>() -> u64 {
    if B::HAS_FMA {
        0x401c_0000_0000_0000 // 7
    } else {
        0
    }
}

#[inline]
pub(crate) fn is_odd_exponent(y_abs: u64) -> bool {
    let exponent = y_abs >> 52;
    // OR-ing in bit 52 accounts for the implicit bit when the fraction is zero.
    // An odd integer's least significant set bit has place value 2^0.
    let trailing_zeros = (y_abs | EXP_MASK).trailing_zeros() as u64;
    exponent + trailing_zeros == 1023 + 52
}

#[cold]
fn pow_exp10_fallback(x: f64) -> f64 {
    f_exp10(x)
}

#[cold]
fn pow_exp2_fallback(x: f64) -> f64 {
    f_exp2(x)
}

#[inline(always)]
fn f_powi_gen<B: ExpfBackend>(x: f64, y: f64, bk: &B) -> f64 {
    // The caller checks that |y| is an integer in 1..=102.
    let n = unsafe { y.abs().to_int_unchecked::<usize>() };
    // For |x| >= 2^-9, |x|^n >= 2^-918. For smaller |x| in
    // [2^e, 2^(e+1)), the exponent of |x|^n lies in [e*n, (e+1)*n).
    if x.abs() < f64::from_bits(0x3f60_0000_0000_0000) && y.is_sign_positive() {
        let lower_exponent = get_exponent_f64(x) * n as i64;
        if lower_exponent < -968 {
            crate::common::cold_path();
            let negative_result = x.is_sign_negative() && n % 2 != 0;
            if lower_exponent + n as i64 <= -1075 {
                // The magnitude is strictly below half the least subnormal.
                return if negative_result { -0.0 } else { 0.0 };
            }
            return f_powi_dyadic(x.abs(), n, negative_result);
        }
    }
    let mut iter_count = n;

    let mut s = DoubleDouble::new(0., x);

    // exponentiation by squaring: O(log(y)) complexity
    let mut acc = if iter_count % 2 != 0 {
        s
    } else {
        DoubleDouble::new(0., 1.)
    };

    while {
        iter_count >>= 1;
        iter_count
    } != 0
    {
        s = dd_mult(s, s, bk);
        if iter_count % 2 != 0 {
            acc = dd_mult(acc, s, bk);
        }
    }

    let dz = if B::HAS_FMA && y.is_sign_negative() {
        // Below 2^-968, the products forming the accumulator can lose low bits
        // to underflow before we take the reciprocal. A product at or above
        // 2^-968 has operand exponents summing to at least -969, so its exact
        // 106-bit significand fits down to the subnormal grid (2^-1074).
        // At 2^900 and above, use the dyadic path to preserve the low terms
        // of the reciprocal, including those in the triple-double fallback.
        let magnitude = acc.hi.abs();
        if magnitude < f64::from_bits(0x0370_0000_0000_0000)
            || magnitude >= f64::from_bits(0x7830_0000_0000_0000)
        {
            crate::common::cold_path();
            let sign = if x.is_sign_negative() && is_odd_exponent(y.to_bits() & i64::MAX as u64) {
                -1.0
            } else {
                1.0
            };
            return pow_rational128(x.abs(), y, sign);
        }
        dd_recip(acc, bk)
    } else {
        acc
    };
    // A double-double product has relative error below 2^-103 (2^-103.4 with FMA):
    // with |lo| <= 2^-53 |hi| for both factors, the dropped lo*lo term and the
    // roundings of the low-order sums give below 4*2^-105. Squaring doubles the
    // relative error of s, so acc = x^n is within (1 + 2^-103)^(n + 6) - 1 < 2^-96.2
    // for n <= 102 (the products stay at or above 2^-968, so their low parts are
    // normal). For negative y, n <= 7 and the reciprocal adds below 2^-103 (the
    // dropped square of 1 - acc*y is below 2^-104), within 2^-99.4. The rounding of
    // lo -+ err*hi adds 2^-104.9: 2^-90 leaves a wide margin.
    let err = f64::from_bits(0x3a50000000000000); // 2^-90
    let ub = dz.hi + bk.fma(err, -dz.hi, dz.lo);
    let lb = dz.hi + bk.fma(err, dz.hi, dz.lo);
    if ub == lb {
        return dz.to_f64();
    }
    f_powi_hard(x, y)
}

#[inline(never)]
fn f_powi(x: f64, y: f64) -> f64 {
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        f_powi_gen(x, y, &GenericExpfBackend {})
    }
    // The thresholds stay those of the build (no negative y, |y| <= 102): squaring
    // with FMA is correct there too, and faster than without.
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64, f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                f_powi_fma
            } else {
                fn def_powi(x: f64, y: f64) -> f64 {
                    f_powi_gen(x, y, &GenericExpfBackend {})
                }
                def_powi
            }
        });
        unsafe { q(x, y) }
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn f_powi_fma(x: f64, y: f64) -> f64 {
    f_powi_gen(x, y, &FmaBackend {})
}

/// `DoubleDouble::mult` in the backend's arithmetic, with the same operations.
#[inline(always)]
fn dd_mult<B: ExpfBackend>(a: DoubleDouble, b: DoubleDouble, bk: &B) -> DoubleDouble {
    if B::HAS_FMA {
        let c = bk.exact_mult(a.hi, b.hi);
        let tl0 = a.lo * b.lo;
        let tl1 = bk.fma(a.hi, b.lo, tl0);
        let cl2 = bk.fma(a.lo, b.hi, tl1);
        DoubleDouble::from_exact_add(c.hi, c.lo + cl2)
    } else {
        DoubleDouble::mult(a, b)
    }
}

/// `DoubleDouble::recip` in the backend's arithmetic, with the same operations.
#[inline(always)]
fn dd_recip<B: ExpfBackend>(a: DoubleDouble, bk: &B) -> DoubleDouble {
    if B::HAS_FMA {
        let y = 1. / a.hi;
        let e1 = bk.fma(-a.hi, y, 1.0);
        let e2 = bk.fma(-a.lo, y, e1);
        DoubleDouble::new(y * e2, y)
    } else {
        a.recip()
    }
}

/// Correctly rounded x^y for an integer 1 <= |y| <= 102 and the f_powi range, when
/// the double-double test fails: exact or near-midpoint results.
#[cold]
#[inline(never)]
fn f_powi_hard(x: f64, y: f64) -> f64 {
    let n = unsafe { y.abs().to_int_unchecked::<usize>() };
    let negative_result = x.is_sign_negative() && n % 2 != 0;
    if y.is_sign_negative() {
        return f_powi_recip_exact(x.abs(), n, negative_result);
    }
    f_powi_dyadic(x.abs(), n, negative_result)
}

/// Limbs for m^n with a 53-bit m and n <= 102: below 2^5406.
const POWI_LIMBS: usize = (53usize * 102).div_ceil(64);

/// Correctly rounded x^-n for x > 0 and n <= 7, with x^-n normal: x = m*2^e with m
/// odd gives x^-n = 2^(-e*n)/M for M = m^n. With 2^(L-1) < M < 2^L, the 55-bit
/// quotient q = floor(2^(L+54)/M) holds the significand, the round bit and one more;
/// an odd M > 1 never divides a power of two, so the remainder is nonzero and a
/// sticky bit makes the rounding of q exact.
#[cold]
#[inline(never)]
fn f_powi_recip_exact(x: f64, n: usize, negative_result: bool) -> f64 {
    debug_assert!(n <= 7);
    let (m, e) = odd_parts(x);
    let scale = -(e as i64) * n as i64;
    if m == 1 {
        // A power of two.
        return round_pow_dyadic(
            DyadicFloat128::new(DyadicSign::Pos, scale as i16, 1),
            negative_result,
        );
    }
    // M < 2^371, and twice the remainder (below 2M) fits in 7 limbs.
    let big_m = Big::<7>::from_u64(m).pow(n as u64, 7 * 64).unwrap();
    let bits = big_m.bits();
    // Restoring division of 2^(L-1) * 2^55 by M: the remainder stays below M.
    let mut rem = Big::<7>::pow2(bits - 1);
    let mut q = 0u64;
    for _ in 0..55 {
        rem = rem.shl(1);
        q <<= 1;
        if rem.cmp(&big_m) != Ordering::Less {
            rem = rem.sub(&big_m);
            q |= 1;
        }
    }
    // 2^54 <= q < 2^55: the leading bit at 127, then the sticky bit.
    let mantissa = ((q as u128) << 73) | 1;
    let exponent = scale - bits as i64 - 54 - 73;
    round_pow_dyadic(
        DyadicFloat128::new(DyadicSign::Pos, exponent as i16, mantissa),
        negative_result,
    )
}

/// Correctly rounded x^n for x > 0 and n <= 102, the subnormal range included: a
/// truncated 128-bit power, and the exact power when a rounding boundary is close.
#[cold]
#[inline(never)]
fn f_powi_dyadic(x: f64, n: usize, negative_result: bool) -> f64 {
    let mut power = DyadicFloat128::new_from_f64(x);
    let mut lower = DyadicFloat128::new_from_f64(1.0);
    let mut remaining = n;
    while remaining != 0 {
        if remaining & 1 != 0 {
            lower = lower * power;
        }
        remaining >>= 1;
        if remaining != 0 {
            power = power * power;
        }
    }

    // Each dyadic multiplication truncates downward by less than 2^-126
    // relative. The expanded product has at most n multiplications, so
    // lower >= x^n * (1 - n*2^-126). For n <= 102 the missing relative
    // amount is below 2^-119 of lower, or 512 units of the mantissa.
    // The binary64 grid has step 2^shift in those same units.
    let shift = (-lower.exponent as i32 - 1074).max(75);
    let spans_midpoint = if shift <= 128 {
        let midpoint = 1u128 << (shift - 1);
        let remainder = lower.mantissa & (midpoint | (midpoint - 1));
        midpoint.wrapping_sub(remainder) <= 512
    } else {
        // The first nonzero result starts just above half a subnormal unit.
        shift == 129 && lower.mantissa > u128::MAX - 512
    };
    let value = if spans_midpoint {
        f_powi_exact(x, n)
    } else {
        lower
    };
    round_pow_dyadic(value, negative_result)
}

#[cold]
#[inline(never)]
fn f_powi_exact(x: f64, n: usize) -> DyadicFloat128 {
    // x = m * 2^e with a 53-bit integer significand m. m^n fits in 5406 bits, and the
    // leading 128 bits with a sticky bit for the rest round as m^n does: the binary64
    // round bit lies at least 74 positions above the sticky bit.
    let (m, exponent) = odd_parts(x);
    let scale = i64::from(exponent) * n as i64;
    Big::<POWI_LIMBS>::from_u64(m)
        .pow(n as u64, 64 * POWI_LIMBS)
        .unwrap()
        .to_dyadic(scale, false)
}

#[inline]
fn rsqrt_midpoint_above_root(x: u64, midpoint: u64) -> bool {
    // The midpoint exceeds 1/sqrt(m) exactly when m times its square
    // exceeds 1. Here m and the midpoint are on the 2^-52 and 2^-54
    // grids, so compare the integer product with 2^160. Equality is
    // impossible because the midpoint numerator is odd and exceeds 1.
    let square = u128::from(midpoint) * u128::from(midpoint);
    let x = u128::from(x);
    let product_hi = (square >> 64) * x + ((square as u64 as u128 * x) >> 64);
    product_hi >= 1 << 96
}

#[inline(never)]
fn pow_inverse_sqrt(x: f64) -> f64 {
    let mut bits = x.to_bits();
    let mut e = 0;
    if bits < 1 << 52 {
        bits = (x * f64::from_bits(0x4350_0000_0000_0000)).to_bits();
        e -= 54;
    }
    e += (bits >> 52) as i32 - 1023;
    let significand = bits & ((1 << 52) - 1);
    // Write x = m * 2^(2 * floor(e/2)), with 1 <= m < 4. The final
    // scaling is exact and the normalized result lies in (1/2, 1].
    let m = f64::from_bits(significand | ((1023 + (e & 1)) as u64) << 52);
    // The reciprocal rounding moves sqrt(1/m) by less than 2^-54,
    // since the square-root denominator exceeds 1. Rounding the square
    // root adds at most 2^-54, so r and its two neighbors suffice.
    let r = (1.0 / m).sqrt();
    let r_bits = r.to_bits();
    let scale = f64::from_bits(((1023 - (e >> 1)) as u64) << 52);

    let x_grid = ((1 << 52) | significand) << (e & 1);
    let r_grid = (r_bits - 0.5f64.to_bits()) + (1 << 52);
    let upper = 2 * r_grid + 1;
    let lower = 2 * r_grid - 1;
    let result = if !rsqrt_midpoint_above_root(x_grid, upper) {
        r_bits + 1
    } else if rsqrt_midpoint_above_root(x_grid, lower) {
        r_bits - 1
    } else {
        r_bits
    };
    f64::from_bits(result) * scale
}

/// Raises `x` to the power `y`.
pub fn f_pow(x: f64, y: f64) -> f64 {
    let mut y = y;
    let x_sign = x.is_sign_negative();
    let y_sign = y.is_sign_negative();

    let x_u = x.to_bits();
    let x_a = x_u & 0x7fff_ffff_ffff_ffff;
    let y_a = y.to_bits() & 0x7fff_ffff_ffff_ffff;

    if x.is_nan() || y.is_nan() {
        crate::common::cold_path();
        let x_is_snan = x_a > 0x7ff0_0000_0000_0000 && x_a < 0x7ff8_0000_0000_0000;
        let y_is_snan = y_a > 0x7ff0_0000_0000_0000 && y_a < 0x7ff8_0000_0000_0000;
        if y_a == 0 && !x_is_snan {
            return 1.0;
        }
        if x_u == 0x3ff0_0000_0000_0000 && !y_is_snan {
            return 1.0;
        }
        return x + y;
    }

    // Exceptional exponents.
    if y == 0.0 {
        crate::common::cold_path();
        return 1.0;
    }

    match y_a {
        0x3fe0_0000_0000_0000 => {
            if x == 0.0 || x_u == f64::NEG_INFINITY.to_bits() {
                crate::common::cold_path();
                // pow(-0, 1/2) = +0
                // pow(-inf, 1/2) = +inf
                return if y_sign { 1.0 / (x * x) } else { x * x };
            }
            return if y_sign {
                if x.is_infinite() {
                    crate::common::cold_path();
                    return 0.0;
                }
                if x < 0.0 {
                    crate::common::cold_path();
                    return f64::NAN;
                }
                #[cfg(any(
                    all(
                        any(target_arch = "x86", target_arch = "x86_64"),
                        target_feature = "fma"
                    ),
                    target_arch = "aarch64"
                ))]
                {
                    let r = x.sqrt() / x;
                    let rx = r * x;
                    use crate::common::f_fmla;
                    let drx = f_fmla(r, x, -rx);
                    let h = f_fmla(r, rx, -1.0) + r * drx;
                    let correction = (-r * 0.5) * h;
                    // The Newton correction and the rounded interval endpoints
                    // are enclosed using 2^-100 * r. See notes/pow_bounds.py.
                    let radius = r * f64::from_bits(0x39b0_0000_0000_0000);
                    let lower = r + (correction - radius);
                    let upper = r + (correction + radius);
                    if lower == upper {
                        return lower;
                    }
                    crate::common::cold_path();
                }
                pow_inverse_sqrt(x)
            } else {
                x.sqrt()
            };
        }
        0x3ff0_0000_0000_0000 => {
            return if y_sign { 1.0 / x } else { x };
        }
        0x4000_0000_0000_0000 => {
            if !y_sign {
                // One binary64 multiplication rounds the exact square, including
                // at the subnormal and overflow boundaries.
                return x * x;
            }
            let x_e = get_exponent_f64(x);
            // For |x| >= 2^538, x^-2 <= 2^-1076 and rounds to +0.
            if x_e > 537 {
                crate::common::cold_path();
                return 0.0;
            }
            // not enough precision to make 0.5 ULP for subnormals
            let a_xe = x_e & 0x7fff_ffff_ffff_ffff;
            if a_xe < 70 {
                let x_sqr = DoubleDouble::from_exact_mult(x, x);
                return x_sqr.recip().to_f64();
            }
        }
        _ => {}
    }

    // |y| > |1075 / log2(1 - 2^-53)|.
    if y_a > 0x43d7_4910_d52d_3052 {
        crate::common::cold_path();
        if y_a == f64::INFINITY.to_bits() {
            if x_a == 0x3ff0_0000_0000_0000 {
                // pow(+-1, +-Inf) = 1.0
                return 1.0;
            }

            // pow (|x| < 1, -inf) = +inf
            // pow (|x| < 1, +inf) = 0.0
            // pow (|x| > 1, -inf) = 0.0
            // pow (|x| > 1, +inf) = +inf
            return if (x_a < 1f64.to_bits()) == y_sign {
                f64::INFINITY
            } else {
                0.0
            };
        }
        // x^y will overflow / underflow in double precision.  Set y to a
        // large enough exponent but not too large, so that the computations
        // won't overflow in double precision.
        y = if y_sign {
            f64::from_bits(0xc630000000000000)
        } else {
            f64::from_bits(0x4630000000000000)
        };
    }

    // y is finite and non-zero.

    if x_u == 1f64.to_bits() {
        crate::common::cold_path();
        // pow(1, y) = 1
        return 1.0;
    }

    if x_a == 0 || x_a == f64::INFINITY.to_bits() {
        crate::common::cold_path();
        let magnitude = if (x_a != 0) ^ y_sign {
            f64::INFINITY
        } else {
            0.0
        };
        return if x_sign && is_odd_exponent(y_a) {
            -magnitude
        } else {
            magnitude
        };
    }
    if x == 2.0 {
        return pow_exp2_fallback(y);
    }
    if x == 10.0 {
        return pow_exp10_fallback(y);
    }

    let is_y_integer = is_integer(y);
    // y is integer and in [-102;102] and |x|<2^10
    if is_y_integer
        && y_a <= if y_sign { POWI_MAX_NEG } else { POWI_MAX_POS }
        && x_a <= 0x4090000000000000u64
        && x_a > 0x3cc0_0000_0000_0000
    {
        return f_powi(x, y);
    }

    f64::from_bits(pow_main(x, y, PowBits { x_sign, y_a }, is_y_integer))
}

/// Integer exponents and the log/exp fast path, after the special cases: x and y
/// are finite and nonzero, x != 1, 2, 10.
/// `b.y_a` is |y| from before a huge y was clamped: an even integer either way,
/// so recomputing it from the clamped y changes nothing.
#[inline(always)]
fn pow_main(x: f64, y: f64, b: PowBits, is_y_integer: bool) -> u64 {
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        pow_gen(x, y, b, is_y_integer, &GenericExpfBackend {})
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        // The dispatched entry points recompute b from (x, y).
        let _ = b;
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64, f64, bool) -> u64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                pow_fma_impl
            } else {
                fn def_pow(x: f64, y: f64, is_y_integer: bool) -> u64 {
                    pow_gen(
                        x,
                        y,
                        PowBits::of(x, y),
                        is_y_integer,
                        &GenericExpfBackend {},
                    )
                }
                def_pow
            }
        });
        unsafe { q(x, y, is_y_integer) }
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn pow_fma_impl(x: f64, y: f64, is_y_integer: bool) -> u64 {
    pow_gen(x, y, PowBits::of(x, y), is_y_integer, &FmaBackend {})
}

/// The sign of x and the bits of |y|, as f_pow has them.
#[derive(Clone, Copy)]
struct PowBits {
    x_sign: bool,
    y_a: u64,
}

impl PowBits {
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    #[inline(always)]
    fn of(x: f64, y: f64) -> PowBits {
        PowBits {
            x_sign: x.is_sign_negative(),
            y_a: y.to_bits() & 0x7fff_ffff_ffff_ffff,
        }
    }
}

#[inline(always)]
fn pow_gen<B: ExpfBackend>(x: f64, y: f64, b: PowBits, is_y_integer: bool, bk: &B) -> u64 {
    let PowBits { x_sign, y_a } = b;
    let mut x = x;
    let mut s = 1.0;

    if x_sign {
        crate::common::cold_path();
        if !is_y_integer {
            return f64::NAN.to_bits();
        }
        x = -x;
        if is_odd_exponent(y_a) {
            s = -1.0;
        }
    }

    // For positive finite x, |ln(x)| <= 1074*ln(2) < 2^10. Thus
    // |y| <= 2^-64 implies |t| < 2^-54 for t = y*ln(x).
    // If t <= 0, exp(t) >= 1+t. Otherwise exp(t)-1 <= t/(1-t) < 2*t.
    // So x^y lies between the rounding midpoints 1-2^-54 and 1+2^-53.
    if y_a <= 0x3bf0_0000_0000_0000 {
        crate::common::cold_path();
        return 1f64.to_bits();
    }

    let (l, cancel) = pow_log_1_b(x, bk);
    let r = bk.quick_mult_f64(l, y);
    if !(r.hi >= POW_EXP_RHO0 && r.hi <= POW_EXP_RHO3) {
        return pow_out_of_range(x, y, r.hi, s).to_bits();
    }
    let (res, m) = pow_exp_core_b(r, bk);
    // Relative error bounds of exp(r), without and with cancellation in
    // log(x): 0x1.27p-64 and 0x1.57p-58 hold for |r| <= 709.79. The fast
    // path now also covers r down to RHO0 = -745.14, so both bounds are
    // scaled by 1.05 > 745.14/709.79.
    static ERR: [u64; 2] = [0x3bf3700000000000, 0x3c56900000000000];
    let err = f64::from_bits(ERR[cancel as usize]);
    let res_min = res.hi + bk.fma(err, -res.hi, res.lo);
    let res_max = res.hi + bk.fma(err, res.hi, res.lo);
    if res_min == res_max {
        // 1 - 2^-12 < res_max < 2 + 2^-12, so for |m| <= 1021 the scaled
        // result is normal and finite, and adding m to its exponent is exact.
        if m.unsigned_abs() <= 1021 {
            let sign = s.to_bits() & (1 << 63);
            return res_max.to_bits().wrapping_add((m as u64) << 52) | sign;
        }
        if let Some(result) = round_scaled_dd(res, m, err, s) {
            return result.to_bits();
        }
    }
    pow_rational128(x, y, s).to_bits()
}

#[cold]
#[inline(never)]
fn pow_out_of_range(x: f64, y: f64, r: f64, s: f64) -> f64 {
    if r > POW_EXP_RHO3 {
        // x^y overflows.
        return f64::INFINITY * s;
    }
    if r < POW_EXP_RHO0 {
        // x^y < 2^-1075 rounds to zero.
        return 0.0 * s;
    }
    pow_rational128(x, y, s)
}

// Nonzero finite input, with its sign handled by the caller.
pub(crate) fn odd_parts(x: f64) -> (u64, i32) {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let mantissa = (bits & 0x000f_ffff_ffff_ffff) | (u64::from(exp != 0) << 52);
    let shift = mantissa.trailing_zeros();
    (mantissa >> shift, exp.max(1) - 1075 + shift as i32)
}

// A binary64 value or rounding midpoint has at most 54 significant bits.
#[cold]
#[inline(never)]
fn pow_rounding_boundary(x: f64, y: f64, s: f64) -> Option<f64> {
    let (mut m, mut e) = odd_parts(x);
    let (n, f) = odd_parts(y);
    let (p, e) = if m == 1 {
        if e == 0 {
            return Some(s);
        }
        // x^y is a power of two with an integer exponent iff the shift
        // of n*e discards only zeros. The unsigned product is below 2^64.
        let magnitude = n * u64::from(e.unsigned_abs());
        let exp = if f >= 0 {
            if f > 10 || magnitude > (1075 >> f) {
                1076
            } else {
                magnitude << f
            }
        } else {
            let shift = f.unsigned_abs();
            if shift > magnitude.trailing_zeros() {
                return None;
            }
            magnitude >> shift
        };
        let exp = exp.min(1076) as i32;
        let exp = if (e < 0) ^ y.is_sign_negative() {
            -exp
        } else {
            exp
        };
        (1, exp)
    } else {
        // A negative y leaves an odd denominator. With m >= 3, 3^34 is
        // the last power of the smallest odd base below 2^54. A 53-bit
        // significand also cannot be a perfect 64th power of an odd base.
        if y.is_sign_negative() || !(-5..=5).contains(&f) || n > (34 >> f.max(0)) {
            return None;
        }
        let n = (n << f.max(0)) as u32;
        if f < 0 {
            let roots = f.unsigned_abs();
            let root_degree = 1 << roots;
            // The denominator 2^roots must divide both e and the
            // multiplicity of every odd prime factor of m.
            if e % root_degree != 0 {
                return None;
            }
            e /= root_degree;
            for _ in 0..roots {
                // m fits exactly in binary64, as does an integral root.
                let root = (m as f64).sqrt() as u64;
                if root * root != m {
                    return None;
                }
                m = root;
            }
        }
        let p = m.checked_pow(n)?;
        if p >= 1 << 54 {
            return None;
        }
        (p, e * n as i32)
    };
    let significant_bits = (64 - p.leading_zeros()) as i32;
    let binade = e + significant_bits - 1;
    if binade < -1075 {
        return Some(0.0 * s);
    }
    if binade > 1023 {
        return Some(f64::INFINITY * s);
    }
    // Subnormal values and midpoints lie on the 2^-1075 grid.
    if e < -1075 {
        return None;
    }
    // p is odd. A one-bit reduction is exactly halfway, so increment
    // the truncated value only when it is odd.
    let halve_even = |m: u64| {
        let half = m >> 1;
        half + (half & 1)
    };
    let encoding = if binade >= -1022 {
        let mantissa = if significant_bits == 54 {
            halve_even(p)
        } else {
            p << (53 - significant_bits)
        };
        // Including the implicit bit also carries across a binade when
        // rounding the significand up to 2^53.
        (((binade + 1022) as u64) << 52) + mantissa
    } else if e == -1075 {
        halve_even(p)
    } else {
        p << (e + 1074)
    };
    Some(f64::from_bits(encoding | (s.to_bits() & (1 << 63))))
}

#[cold]
fn pow_rational128(x: f64, y: f64, s: f64) -> f64 {
    let fraction = x.to_bits() & 0x000f_ffff_ffff_ffff;
    // A power of two has at most one bit in its fraction field. An odd
    // factor can only yield a boundary for y between 1/32 and 34.
    if (fraction & fraction.wrapping_sub(1)) == 0 || (1.0 / 32.0..=34.0).contains(&y) {
        if let Some(result) = pow_rounding_boundary(x, y, s) {
            return result;
        }
    }
    let f_y = DyadicFloat128::new_from_f64(y);

    let r = log_dyadic(x) * f_y;
    round_pow_dyadic(exp_dyadic(r), s < 0.0)
}

#[inline(never)]
fn round_pow_dyadic(mut value: DyadicFloat128, negative: bool) -> f64 {
    value.sign = if negative {
        DyadicSign::Neg
    } else {
        DyadicSign::Pos
    };
    value.fast_as_f64()
}

/// Pow for given value for const context.
/// This is simplified version just to make a good approximation on const context.
pub const fn pow(d: f64, n: f64) -> f64 {
    let value = d.abs();

    let r = n * log(value);
    let c = exp(r);
    if n == 0. {
        return 1.;
    }
    if d < 0.0 {
        let y = n as i32;
        if y % 2 == 0 { c } else { -c }
    } else {
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powf_test() {
        assert!(
            (pow(2f64, 3f64) - 8f64).abs() < 1e-9,
            "Invalid result {}",
            pow(2f64, 3f64)
        );
        assert!(
            (pow(0.5f64, 2f64) - 0.25f64).abs() < 1e-9,
            "Invalid result {}",
            pow(0.5f64, 2f64)
        );
    }

    #[test]
    fn f_pow_test() {
        assert_eq!(f_pow(
             0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000135264499699371,
            -0.5,
        ), 27189929701044785000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.);
        assert_eq!(f_pow(
            0.000000000000000000000000000000000000000000000000000021798599361155193,
            -2.,
        ),2104470396771397700000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.);
        assert_eq!(
            f_pow(-25192281723900620000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.,
            -2.),
            0.
        );
        assert_eq!(
            f_pow(0.000000000000000000000000000000000000000000000000000021799650661798696,
                  -2.),
            2104267423084451500000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.
        );
        assert_eq!(
            f_pow(0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000014916691520383755,
            -2.),
            44942267764413600000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.
        );
        assert_eq!(
            f_pow(
                0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000135264499699371,
                -0.5,
            ),
            27189929701044785000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.
        );
        assert_eq!(f_pow(1., f64::INFINITY), 1.);
        assert_eq!(f_pow(2., f64::INFINITY), f64::INFINITY);
        assert_eq!(f_pow(f64::INFINITY, -0.5), 0.);
        assert_eq!(
            f_pow(f64::from_bits(0x3fef_ffff_ffff_fffe), -0.5).to_bits(),
            0x3ff0_0000_0000_0001
        );
        assert_eq!(
            f_pow(f64::from_bits(0x000f_ffff_ffff_ffff), -0.5).to_bits(),
            0x5fe0_0000_0000_0001
        );
        assert_eq!(f_pow(f64::MAX, -0.5).to_bits(), 0x1ff0_0000_0000_0000);
        let x = f64::from_bits(0x5ff0_0000_0000_0000); // 2^512
        assert_eq!(f_pow(x, -2.0).to_bits(), 1 << 50);
        let x = f64::from_bits(0x6180_0000_0000_0000); // 2^537
        assert_eq!(f_pow(x, -2.0).to_bits(), 1);
        assert_eq!(f_pow(-0.0, 1.5).to_bits(), 0.0f64.to_bits());
        assert_eq!(f_pow(-0.0, 3.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_pow(f64::NEG_INFINITY, 1.5), f64::INFINITY);
        assert_eq!(
            f_pow(f64::NEG_INFINITY, f64::from_bits(0x43e0_0000_0000_0000)),
            f64::INFINITY
        );
        assert!(
            (f_pow(2f64, 3f64) - 8f64).abs() < 1e-9,
            "Invalid result {}",
            f_pow(2f64, 3f64)
        );
        assert!(
            (f_pow(0.5f64, 2f64) - 0.25f64).abs() < 1e-9,
            "Invalid result {}",
            f_pow(0.5f64, 2f64)
        );
        assert_eq!(f_pow(2.1f64, 2.7f64), 7.412967494768546);
        assert_eq!(f_pow(27., 1. / 3.), 3.);
        assert_eq!(f_pow(3072.0, 34.0).to_bits(), 0x588d_9fe7_7988_1944);
        assert_eq!(f_pow(25.0, 11.5), 11_920_928_955_078_124.0);
        let x = f64::from_bits((1023 - 215) << 52);
        assert_eq!(f_pow(x, 5.0).to_bits(), 0);
        let below_one = f64::from_bits(1.0f64.to_bits() - 1);
        assert_eq!(f_pow(f64::from_bits(1), below_one).to_bits(), 1);
        assert_eq!(f_pow(1.0, f64::NAN), 1.0);
        assert_eq!(f_pow(1.0, -f64::NAN), 1.0);
        assert_eq!(f_pow(f64::NAN, 0.0), 1.0);
        assert_eq!(f_pow(f64::NAN, -0.0), 1.0);
        assert!(f_pow(-1.0, f64::NAN).is_nan());
        let snan = f64::from_bits(0x7ff0_0000_0000_0001);
        assert!(f_pow(1.0, snan).is_nan());
        assert!(f_pow(snan, 0.0).is_nan());
        assert!(f_pow(snan, -0.0).is_nan());
        assert_eq!(f_pow(10.0, -308.0).to_bits(), 0x0007_30d6_7819_e8d2);
        assert_eq!(
            f_pow(10.0, f64::from_bits(0xc073_3a71_46f7_2a42)).to_bits(),
            0x000f_ffff_ffff_ffe3
        );
    }

    #[test]
    fn powi_hard_test() {
        // Exact midpoints, (1 + 2^-18)^3 and 3^34, and near-boundary powers, checked
        // with exact rational arithmetic.
        let cases: [(f64, f64, u64); 9] = [
            (1.0000038146972656, 3., 0x3ff0000c00030000),
            (-1.0000038146972656, 3., 0xbff0000c00030000),
            (3., 34., 0x434d9fe779881944),
            (1.0107602245102134, -7., 0x3fedb0b0499ecb48),
            (3., -5., 0x3f70db20a88f4696),
            (-0.75, -3., 0xc002f684bda12f68),
            (1.0001918641212462, 101., 0x3ff05023c3f6cbce),
            (1.0000000074505806, 4., 0x3ff0000008000002),
            (1.5, -7., 0x3fadf75680feb65f),
        ];
        for (x, y, want) in cases {
            assert_eq!(f_powi_hard(x, y).to_bits(), want, "x={x} y={y}");
            assert_eq!(f_pow(x, y).to_bits(), want, "x={x} y={y}");
        }
        assert_eq!(f_powi_hard(0.25, -3.), 64.);
        assert_eq!(f_powi_hard(-2., 7.), -128.);
    }

    #[test]
    fn powi_test() {
        assert_eq!(f_pow(f64::from_bits(0x3cc0_0000_0000_0000), 102.), 0.0);
        assert_eq!(f_pow(3., 3.), 27.);
        assert_eq!(f_pow(3., -3.), 1. / 27.);
        assert_eq!(f_pow(3., 102.), 4.638397686588102e48);
        let x = f64::from_bits(0x3f40_0000_0000_0000); // 2^-11
        assert_eq!(f_pow(x, -102.), f64::INFINITY);
        assert_eq!(f_pow(-x, -101.), f64::NEG_INFINITY);
        let x = f64::from_bits(0x3ce4_e87c_573d_94cf);
        assert_eq!(f_pow(x, 22.).to_bits(), 22);

        let half = f64::from_bits(0x3d40_0000_0000_0000); // (2^-43)^25 = 2^-1075
        let above_half = f64::from_bits(half.to_bits() + 1);
        assert_eq!(f_pow(half, 25.).to_bits(), 0);
        assert_eq!(f_pow(-half, 25.).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_pow(above_half, 25.).to_bits(), 1);
        assert_eq!(f_pow(-above_half, 25.).to_bits(), (1 << 63) | 1);
        assert_eq!(f_pow(0.000000000000011074474670636028, -22.), 10589880229528372000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.);
        for (x_bits, y, expected) in [
            (0x408f_ffff_ffff_fffd, -99.0, 0x0210_0000_0000_0095),
            (0xc08f_ffff_ffff_fffd, -99.0, 0x8210_0000_0000_0095),
            (0x408f_ffff_ffff_ffff, -101.0, 0x00d0_0000_0000_0033),
            (0xc08f_ffff_ffff_ffff, -101.0, 0x80d0_0000_0000_0033),
            (0xc08f_fd94_b875_2705, -102.0, 0x0030_7d44_8457_4011),
        ] {
            assert_eq!(f_pow(f64::from_bits(x_bits), y).to_bits(), expected);
        }
    }
}
