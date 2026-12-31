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
use crate::bessel::i0::bessel_rsqrt_hard;
use crate::common::f_fmla;
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::polyeval::f_polyeval8;

// Hankel's asymptotic expansion for large arguments:
//
//   I_n(x) * exp(-x) = (2 pi x)^(-1/2) * sum_k (-1)^k a_k(n) / x^k + O(exp(-2x))
//   a_k(n) = prod_{j=1..k} (4n^2 - (2j-1)^2) / (k! 8^k)
//
// For x >= 704 the neglected exp(-2x) term is below 2^-2000 relative, so the
// truncated series is as good as the function itself. Through k = 9 the next
// term is below 2^-88 relative; through k = 16 it is below 2^-135.

/// 1/sqrt(2*pi) as a double-double
const INV_SQRT_2PI: DoubleDouble =
    DoubleDouble::from_bit_pair((0xbc7cbc0d30ebfd15, 0x3fd9884533d43651));

/// 1/sqrt(x) as a double-double, relative error below 2^-100
pub(crate) fn rsqrt_dd(x: f64) -> DoubleDouble {
    // Huge x is scaled by 2^-512 so that x*r and the Dekker split used when
    // FMA is unavailable stay finite; the result is scaled back by 2^-256.
    let big = x > f64::from_bits(0x5ff0000000000000); // 2^512
    let xs = if big {
        x * f64::from_bits(0x1ff0000000000000) // 2^-512
    } else {
        x
    };
    let r = 1. / xs.sqrt();
    // e = 1 - xs*r^2 from exact products: x*r ~ sqrt(x) never underflows,
    // and 1 - p.hi is exact because p.hi is within a few ulp of 1.
    let xr = DoubleDouble::from_exact_mult(xs, r);
    let p = DoubleDouble::from_exact_mult(xr.hi, r);
    let e = ((1. - p.hi) - p.lo) - xr.lo * r;
    // r + r*e/2 is the Newton step for 1/sqrt(x)
    let z = DoubleDouble::from_exact_add(r, r * e * 0.5);
    if big {
        const S: f64 = f64::from_bits(0x2ff0000000000000); // 2^-256
        return DoubleDouble::new(z.lo * S, z.hi * S);
    }
    z
}

/// Evaluates (1/sqrt(2 pi x)) * (1 + c1 t + t^2 Q(t)), t = 1/x, where c1 is exact.
fn hankel_eval(x: f64, c1: f64, q: [u64; 8]) -> DoubleDouble {
    let rs = rsqrt_dd(x);
    // t = 1/x = rs^2; avoids a second division, and unlike a reciprocal
    // refined through a Dekker split of x it cannot overflow for huge x
    let t = DoubleDouble::quick_mult(rs, rs);
    let p = f_polyeval8(
        t.hi,
        f64::from_bits(q[0]),
        f64::from_bits(q[1]),
        f64::from_bits(q[2]),
        f64::from_bits(q[3]),
        f64::from_bits(q[4]),
        f64::from_bits(q[5]),
        f64::from_bits(q[6]),
        f64::from_bits(q[7]),
    );
    // c1*t exactly enough: |c1 t| < 2^-10, t^2 p < 2^-20
    let c1t = DoubleDouble::from_exact_mult(c1, t.hi);
    let s = DoubleDouble::from_exact_add(1., c1t.hi);
    let tail = f_fmla(c1, t.lo, c1t.lo) + (t.hi * t.hi) * p;
    let s = DoubleDouble::from_exact_add(s.hi, s.lo + tail);
    DoubleDouble::quick_mult(DoubleDouble::quick_mult(s, rs), INV_SQRT_2PI)
}

/// (1/sqrt(2 pi x)) * sum_k c_k / x^k in 128-bit arithmetic
#[inline]
pub(crate) fn hankel_eval_hard(x: f64, c: &[DyadicFloat128]) -> DyadicFloat128 {
    const INV_SQRT_2PI_F128: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -129,
        mantissa: 0xcc42299e_a1b28468_7e59e280_5d5c7180_u128,
    };
    const ONE: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0x80000000_00000000_00000000_00000000_u128,
    };
    let fx = DyadicFloat128::new_from_f64(x);
    let t = DyadicFloat128::accurate_reciprocal(x); // ~2^-108
    let t = t + t * (ONE - fx * t); // Newton step
    let s = DyadicFloat128::horner(t, c);
    // bessel_rsqrt_hard is good to ~2^-106; one more Newton step
    // r -= r/2 * (x r^2 - 1) takes it to the limit of 128-bit arithmetic
    let r = bessel_rsqrt_hard(x, t);
    const M_ONE: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Neg,
        exponent: -127,
        mantissa: 0x80000000_00000000_00000000_00000000_u128,
    };
    let h = r * r * fx + M_ONE;
    let mut half_r = r;
    half_r.exponent -= 1;
    let r = r - half_r * h;
    s * r * INV_SQRT_2PI_F128
}

// relative error of hankel_eval: 2^-88 truncation, < 2^-74 for the f64 part of
// the polynomial, ~2^-100 for each double-double step; 2^-70 is a safe bound.
const HANKEL_ERR: f64 = f64::from_bits(0x3b90000000000000); // 2^-70

/// I0(x) * exp(-x) for x >= 704
pub(crate) fn i0e_hankel(x: f64) -> f64 {
    let r = hankel_eval(x, 0.125, I0E_Q);
    let err = r.hi * HANKEL_ERR;
    let ub = r.hi + (r.lo + err);
    let lb = r.hi + (r.lo - err);
    if ub == lb {
        return r.to_f64();
    }
    i0e_hankel_hard(x)
}

/// (-1)^k a_k(0), k = 2..9
const I0E_Q: [u64; 8] = [
    0x3fb2000000000000,
    0x3fb2c00000000000,
    0x3fbcb60000000000,
    0x3fcd11e000000000,
    0x3fe251ee80000000,
    0x3ffba4c598000000,
    0x40184bd1aa980000,
    0x4038616a64f6c000,
];

#[cold]
#[inline(never)]
fn i0e_hankel_hard(x: f64) -> f64 {
    hankel_eval_hard(x, &I0E_HARD).fast_as_f64()
}

/// (-1)^k a_k(0), k = 0..16
static I0E_HARD: [DyadicFloat128; 17] = [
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
];

/// I1(x) * exp(-x) for x >= 704
#[inline]
pub(crate) fn i1e_hankel(x: f64) -> f64 {
    let r = hankel_eval(x, -0.375, I1E_Q);
    let err = r.hi * HANKEL_ERR;
    let ub = r.hi + (r.lo + err);
    let lb = r.hi + (r.lo - err);
    if ub == lb {
        return r.to_f64();
    }
    i1e_hankel_hard(x)
}

/// (-1)^k a_k(1), k = 2..9
const I1E_Q: [u64; 8] = [
    0xbfbe000000000000,
    0xbfba400000000000,
    0xbfc2750000000000,
    0xbfd1c3d000000000,
    0xbfe5a6a580000000,
    0xbfffe58188000000,
    0xc01b8920d2680000,
    0xc03b3fb3258c4000,
];

#[cold]
#[inline(never)]
fn i1e_hankel_hard(x: f64) -> f64 {
    hankel_eval_hard(x, &I1E_HARD).fast_as_f64()
}

/// (-1)^k a_k(1), k = 0..16
static I1E_HARD: [DyadicFloat128; 17] = [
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
];

#[cfg(test)]
mod tests {
    use super::*;

    fn worst_rel(c1: f64, q: [u64; 8], hard: &[DyadicFloat128; 17]) -> f64 {
        let mut worst = 0f64;
        let mut s = 0x1234_5678_9abc_def0u64;
        for i in 0..200_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let x = if i % 2 == 0 {
                704. + (s >> 11) as f64 / (1u64 << 53) as f64 * 9296.
            } else {
                f64::from_bits(0x4086000000000000 + s % (0x7fe0000000000000 - 0x4086000000000000))
            };
            let r = hankel_eval(x, c1, q);
            let h = hankel_eval_hard(x, hard);
            let d = (DyadicFloat128::new_from_f64(r.hi) + DyadicFloat128::new_from_f64(r.lo)) - h;
            worst = worst.max((d.fast_as_f64() / h.fast_as_f64()).abs());
        }
        worst
    }

    /// The fast path must stay well inside HANKEL_ERR of the 128-bit evaluation.
    #[test]
    fn hankel_fast_error_bound() {
        let bound = f64::from_bits(0x3b70000000000000); // 2^-72
        let w0 = worst_rel(0.125, I0E_Q, &I0E_HARD);
        let w1 = worst_rel(-0.375, I1E_Q, &I1E_HARD);
        assert!(w0 < bound, "i0e worst {w0:e}");
        assert!(w1 < bound, "i1e worst {w1:e}");
    }
}
