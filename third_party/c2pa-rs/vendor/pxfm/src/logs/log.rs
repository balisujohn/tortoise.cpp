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
use crate::common::{fmla, min_normal_f64};
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::exponents::{ExpfBackend, GenericExpfBackend};
use crate::logs::LOG_COEFFS;
use crate::logs::log_dyadic::log_step_1;
use crate::logs::log_range_reduction::log_range_reduction;
use crate::logs::log2::{LOG_CD, LOG_RANGE_REDUCTION};
use crate::logs::log10::LOG_R_DD;

/// Assumes that NaN and infinities, negatives were filtered out
pub(crate) fn log_dyadic(x: f64) -> DyadicFloat128 {
    let mut x_u = x.to_bits();

    const E_BIAS: u64 = (1u64 << (11 - 1u64)) - 1u64;

    let mut x_e: i32 = -(E_BIAS as i32);

    const MAX_NORMAL: u64 = f64::to_bits(f64::MAX);

    if x_u == 1f64.to_bits() {
        // log2(1.0) = +0.0
        return DyadicFloat128 {
            sign: DyadicSign::Pos,
            exponent: 0,
            mantissa: 0u128,
        };
    }
    if x_u < min_normal_f64().to_bits() || x_u > MAX_NORMAL {
        // Normalize denormal inputs.
        x_u = (x * f64::from_bits(0x4330000000000000)).to_bits();
        x_e -= 52;
    }

    let index = ((x_u >> 45) & 0x7F) as usize;

    // Add unbiased exponent. Add an extra 1 if the 7 leading fractional bits are
    // all 1's.
    x_e = x_e.wrapping_add(x_u.wrapping_add(1u64 << 45).wrapping_shr(52) as i32);

    // Write m = M * 2^-52 and r = R * 2^-8. From 1/2 through 1,
    // consecutive binary64 encodings of these r values differ by 2^45.
    // The exact residual r*m - 1 is (R*M - 2^60) in units of 2^-60.
    let significand = (x_u & 0x000F_FFFF_FFFF_FFFF) | (1 << 52);
    let reciprocal = ((LOG_RANGE_REDUCTION[index] - 0.5f64.to_bits()) >> 45) + 128;
    let residual = (reciprocal * significand) as i64 - (1 << 60);
    log_accurate(x_e, index, residual)
}

#[cold]
fn log_accurate(e_x: i32, index: usize, residual: i64) -> DyadicFloat128 {
    // > P = fpminimax((log(1 + x) - x)/x^2, 2, [|1, 128...|],
    //                 [-0x1.0002143p-29 , 0x1p-29]);
    // > P;
    // > dirtyinfnorm(log(1 + x)/x - x*P, [-0x1.0002143p-29 , 0x1p-29]);
    // 0x1.99a3...p-121
    const BIG_COEFFS: [DyadicFloat128; 3] = [
        DyadicFloat128 {
            sign: DyadicSign::Neg,
            exponent: -129,
            mantissa: 0x8000_0000_0006_a710_b59c_58e5_554d_581c_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Pos,
            exponent: -129,
            mantissa: 0xaaaa_aaaa_aaaa_aabd_de05_c7c9_4ae9_cbae_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Neg,
            exponent: -128,
            mantissa: 0x8000_0000_0000_0000_0000_0000_0000_0000_u128,
        },
    ];

    const LOG_2: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -128,
        mantissa: 0xb17217f7_d1cf79ab_c9e3b398_03f2f6af_u128,
    };

    let e_x_f128 = DyadicFloat128::new(
        if e_x < 0 {
            DyadicSign::Neg
        } else {
            DyadicSign::Pos
        },
        0,
        u128::from(e_x.unsigned_abs()),
    );
    let sum = LOG_2 * e_x_f128 + log_step_1(index);

    let (v_f128, sum) = log_range_reduction(residual, sum);
    let sum = sum + v_f128;

    // Polynomial approximation
    let mut p = v_f128 * BIG_COEFFS[0];

    p = v_f128 * (p + BIG_COEFFS[1]);
    p = v_f128 * (p + BIG_COEFFS[2]);
    p = v_f128 * p;

    sum + p
}

/// log(x) for normal positive x with bits `x_u`, as s.hi + s.lo within `err`.
///
/// x = 2^e*m with 1 <= m < 2, i = the top 7 fraction bits of m, r = R[i] (8 bits,
/// LOG_RANGE_REDUCTION) and u = r*m - 1, exact, with -2^-8 <= u <= 2^-7. For i = 127,
/// r = 1/2 and e is raised by one (E below), so that x near 1 from either side gets
/// E = 0, T = 0. Then log(x) = E*log(2) + T + log1p(u), with T = -log(r) (+ log(2) for
/// i = 127) from LOG_R_DD, and log1p(u) = u - u^2/2 + u^3*Q(u):
/// - hi = E*LN2_HI + T.hi is exact (both have at least 10 trailing zero bits, |E| < 2^11),
///   and unless hi = 0, |hi| >= 0.00778 (the smallest nonzero T) has an exponent at least
///   that of |fh| < 2^-7, so the fast two-sum of hi and fh is exact;
/// - u - u^2/2 = fh + fl exactly, from the exact square u^2 = p.hi + p.lo up to p.lo/2;
/// - only u^3*Q(u) (|u^3*Q| < 2^-21|u|) and the low parts are rounded.
///
/// Error: the u^3 term (Q within 2^-51 relative, its evaluation, u^3 and the dropped p.lo
/// term) is below 2^-51|u^3|; lo = E*LN2_LO + T.lo with the truncation of log(2) and T,
/// and its rounding, below 2^-85 (0 when hi = 0, where lo = 0); the sums of the low parts
/// and the rounding of low -+ err are below 2^-100|s.hi|.
#[inline(always)]
pub(crate) fn log_core<B: ExpfBackend>(x_u: u64, bias: i64, bk: &B) -> (DoubleDouble, f64) {
    // (log1p(u) - u + u^2/2)/u^3 within 2^-51 relative on [-2^-8, 2^-7] (Sollya)
    let i = ((x_u >> 45) & 0x7f) as usize;
    let e = (x_u.wrapping_add(1 << 45) >> 52) as i64 - bias;
    let ef = e as f64;
    let r = f64::from_bits(LOG_RANGE_REDUCTION[i]);
    let m_u = (x_u & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000;
    let m = f64::from_bits(m_u);
    let u = if B::HAS_FMA {
        bk.fma(r, m, -1.0)
    } else {
        // r*(m - c) is exact (8 by 45 bits), and so is the sum with r*c - 1
        let c = f64::from_bits(m_u & 0x3FFF_E000_0000_0000);
        bk.fma(r, m - c, f64::from_bits(LOG_CD[i]))
    };
    let t = LOG_R_DD.0[i];
    static OPQ_K: crate::common::Opq<[f64; 7]> = crate::common::Opq([
        f64::from_bits(0x3fe62e42fefa3800),
        f64::from_bits(0x3d2ef35793c76730),
        f64::from_bits(0x3fd5555555555554),
        f64::from_bits(0xbfc555559157c9a3),
        f64::from_bits(0x3fc9999999acadb4),
        f64::from_bits(0xbfbfaaf6b35074d1),
        f64::from_bits(0x3fc2491ec281a663),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    let hi = bk.fma(ef, opq_k[0], f64::from_bits(t.1));
    let lo = bk.fma(ef, opq_k[1], f64::from_bits(t.0));
    let p = bk.exact_mult(u, u);
    // u - u^2/2 = fh + fl: |u| > u^2/2, and p.hi/2 is exact
    let fh = bk.fma(p.hi, -0.5, u);
    let fl = (u - fh) - 0.5 * p.hi;
    let a = bk.fma(u, f64::from_bits(0xbfcfffffffffed1a), opq_k[2]);
    let b = bk.fma(u, opq_k[3], opq_k[4]);
    let c = bk.fma(u, opq_k[5], opq_k[6]);
    let q = bk.fma(p.hi, bk.fma(p.hi, c, b), a);
    let u3 = u * p.hi;
    let s = DoubleDouble::from_exact_add(hi, fh);
    let t1 = bk.fma(u3, q, bk.fma(p.lo, -0.5, lo));
    let low = s.lo + (fl + t1);
    let e_tab = if hi == 0.0 {
        0.0
    } else {
        f64::from_bits(0x3aa0000000000000) // 2^-85
    };
    let err = bk.fma(
        s.hi.abs(),
        f64::from_bits(0x39b0000000000000), // 2^-100
        bk.fma(u3.abs(), f64::from_bits(0x3cc0000000000000), e_tab), // 2^-51
    );
    (DoubleDouble::new(low, s.hi), err)
}

/// The correctly rounded log(x) from `log_dyadic` (relative error about 2^-119, while
/// the hardest case of log lies 2^-62 ulp from a rounding boundary).
#[cold]
#[inline(never)]
fn log_hard(x: f64) -> f64 {
    log_dyadic(x).fast_as_f64()
}

/// Second stage for normal x: `log_core`, whose error is below 2^-51|u^3| + 2^-85,
/// against 2^-50 u^2 + 2^-85 for the first.
#[cold]
#[inline(never)]
fn log_mid(x: f64) -> f64 {
    let x_u = x.to_bits();
    let (r, err) = if x_u < 0x0010_0000_0000_0000 {
        // subnormal: scale by 2^52
        let x_u = (x * f64::from_bits(0x4330000000000000)).to_bits();
        log_core(x_u, 1023 + 52, &GenericExpfBackend {})
    } else {
        log_core(x_u, 1023, &GenericExpfBackend {})
    };
    let ub = r.hi + (r.lo + err);
    let lb = r.hi + (r.lo - err);
    if ub != lb {
        return log_hard(x);
    }
    lb
}

/// Zero, negative numbers, +infinity and NaN.
#[cold]
#[inline(never)]
pub(crate) fn log_special(x: f64) -> f64 {
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_nan() {
        return x + x;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    // +inf
    x
}

/// log(x) for normal positive x with bits `x_u` (LLVM-libc's fast path), as (h, p, u^2):
/// |h + p - log(x)| <= 2^-50 u^2 + 2^-85, |p| <= 0.51 u^2 + 2^-34.
#[inline(always)]
pub(crate) fn log_fast<B: ExpfBackend>(x_u: u64, bias: i64, bk: &B) -> (f64, f64, f64) {
    let index = ((x_u >> 45) & 0x7f) as usize;
    let r = f64::from_bits(LOG_RANGE_REDUCTION[index]);
    let e = (x_u.wrapping_add(1 << 45) >> 52) as i64 - bias;
    let e_x = e as f64;
    let log_r_dd = LOG_R_DD.0[index];
    static OPQ_K: crate::common::Opq<[f64; 7]> = crate::common::Opq([
        f64::from_bits(0x3fe62e42fefa3800), // LOG_2_HI
        f64::from_bits(0x3d2ef35793c76730), // LOG_2_LO
        f64::from_bits(0x3fd5555555554a9b), // LOG_COEFFS[1]
        f64::from_bits(0x3fc99999dcc9823c), // LOG_COEFFS[3]
        f64::from_bits(0xbfd0000000094567), // LOG_COEFFS[2]
        f64::from_bits(0x3fc21a02c4e624d7), // LOG_COEFFS[5]
        f64::from_bits(0xbfc55550ac2e537a), // LOG_COEFFS[4]
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    let hi = bk.fma(e_x, opq_k[0], f64::from_bits(log_r_dd.1));
    let lo = bk.fma(e_x, opq_k[1], f64::from_bits(log_r_dd.0));
    let x_m = (x_u & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000;
    let m = f64::from_bits(x_m);
    let u = if B::HAS_FMA {
        bk.fma(r, m, -1.0)
    } else {
        let c = f64::from_bits(x_m & 0x3FFF_E000_0000_0000);
        bk.fma(r, m - c, f64::from_bits(LOG_CD[index]))
    };
    let r1 = DoubleDouble::from_exact_add(hi, u);
    let u_sq = u * u;
    let p0 = bk.fma(u, opq_k[2], f64::from_bits(LOG_COEFFS[0]));
    let p1 = bk.fma(u, opq_k[3], opq_k[4]);
    let p2 = bk.fma(u, opq_k[5], opq_k[6]);
    let q = bk.fma(u_sq, p2, p1);
    let q = bk.fma(u_sq, q, p0);
    let p = bk.fma(u_sq, q, lo + r1.lo);
    (r1.hi, p, u_sq)
}

#[inline(always)]
fn log_gen<B: ExpfBackend>(x: f64, bk: B) -> f64 {
    let mut x_u = x.to_bits();
    let mut bias = 1023;
    // not a positive normal number
    if x_u.wrapping_sub(0x0010_0000_0000_0000) >= 0x7ff0_0000_0000_0000 - 0x0010_0000_0000_0000 {
        crate::exponents::unlikely();
        // zero, negative, infinity or NaN
        if x_u.wrapping_sub(1) >= 0x7ff0_0000_0000_0000 - 1 {
            return log_special(x);
        }
        // subnormal: x*2^k as a normal number with its leading bit moved to bit 52,
        // in integer arithmetic (no subnormal floating-point operand)
        let k = x_u.leading_zeros() as i64 - 11;
        x_u <<= k;
        bias = 1023 + k;
    }
    let (h, p, u_sq) = log_fast(x_u, bias, &bk);
    let err = bk.fma(
        u_sq,
        f64::from_bits(0x3cd0000000000000), // 2^-50
        f64::from_bits(0x3aa0000000000000), // 2^-85
    );
    let ub = h + (p + err);
    let lb = h + (p - err);
    if ub != lb {
        return log_mid(x);
    }
    lb
}

/// (h + p)*(c.hi + c.lo) as hi + lo, with the bound `err` on |h + p - log(x)| carried
/// over, for log2 and log10. c.hi + c.lo is 1/log(b) within 2^-107 relative, and
/// ck >= (c.hi + c.lo) bounds the scaling of err.
///
/// hi + r.lo = h*c.hi exactly; the two fma roundings, the dropped p*c.lo and the
/// truncation of c are below 2^-53*(2*1.45|p|) + 2^-55.4|p| < 2^-51|p| and
/// 2^-104|hi|.
#[inline(always)]
pub(crate) fn log_scaled<B: ExpfBackend>(
    h: f64,
    p: f64,
    err: f64,
    c: DoubleDouble,
    ck: f64,
    bk: &B,
) -> (f64, f64, f64) {
    let r = bk.exact_mult(h, c.hi);
    let inner = bk.fma(p, c.hi, r.lo);
    let lo = bk.fma(h, c.lo, inner);
    let e = bk.fma(
        p.abs(),
        f64::from_bits(0x3cc0000000000000), // 2^-51
        bk.fma(err, ck, r.hi.abs() * f64::from_bits(0x3970000000000000)), // 2^-104
    );
    (r.hi, lo, e)
}

/// log(x)*(c.hi + c.lo) for the logarithms to other bases, falling back to `mid`.
///
/// With |h + p - log(x)| <= 2^-50 u^2 + 2^-85, |p| <= 0.51 u^2 + 2^-34 and |rh| < 2^11,
/// the bound of `log_scaled` is below u^2*(2^-50 ck + 2^-51*0.51) +
/// 2^-85*(ck + 1 + 2^-9): `k` holds these two coefficients rounded up.
#[inline(always)]
pub(crate) fn logb_gen<B: ExpfBackend>(
    x: f64,
    c: DoubleDouble,
    k: (f64, f64),
    mid: fn(f64) -> f64,
    bk: B,
) -> f64 {
    let mut x_u = x.to_bits();
    let mut bias = 1023;
    // not a positive normal number
    if x_u.wrapping_sub(0x0010_0000_0000_0000) >= 0x7ff0_0000_0000_0000 - 0x0010_0000_0000_0000 {
        crate::exponents::unlikely();
        // zero, negative, infinity or NaN
        if x_u.wrapping_sub(1) >= 0x7ff0_0000_0000_0000 - 1 {
            return log_special(x);
        }
        // subnormal: x*2^k as a normal number with its leading bit moved to bit 52,
        // in integer arithmetic (no subnormal floating-point operand)
        let k = x_u.leading_zeros() as i64 - 11;
        x_u <<= k;
        bias = 1023 + k;
    }
    let (h, p, u_sq) = log_fast(x_u, bias, &bk);
    // (h + p)*c as rh + rl, as in `log_scaled`, whose bound becomes u^2*k.0 + k.1 with the
    // bounds on log_fast
    let r = bk.exact_mult(h, c.hi);
    let rl = bk.fma(p, c.hi, bk.fma(h, c.lo, r.lo));
    let rh = r.hi;
    let e = bk.fma(u_sq, k.0, k.1);
    let ub = rh + (rl + e);
    let lb = rh + (rl - e);
    if ub != lb {
        return mid(x);
    }
    lb
}

/// Second stage of `logb_gen` for positive finite x, from `log_core`; `hard` is the
/// last stage.
#[inline(always)]
pub(crate) fn logb_mid(x: f64, c: DoubleDouble, ck: f64, hard: fn(f64) -> f64) -> f64 {
    let x_u = x.to_bits();
    let bk = GenericExpfBackend {};
    let (r, err) = if x_u < 0x0010_0000_0000_0000 {
        // subnormal: scale by 2^52
        let x_u = (x * f64::from_bits(0x4330000000000000)).to_bits();
        log_core(x_u, 1023 + 52, &bk)
    } else {
        log_core(x_u, 1023, &bk)
    };
    let (rh, rl, e) = log_scaled(r.hi, r.lo, err, c, ck, &bk);
    let ub = rh + (rl + e);
    let lb = rh + (rl - e);
    if ub != lb {
        return hard(x);
    }
    lb
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn log_fma_impl(x: f64) -> f64 {
    use crate::exponents::FmaBackend;
    log_gen(x, FmaBackend {})
}

/// Natural logarithm
///
/// Correctly rounded (to nearest).
pub fn f_log(x: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        log_gen(x, GenericExpfBackend {})
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "fma"
    ))]
    {
        log_gen(x, crate::exponents::FmaBackend {})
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
                log_fma_impl
            } else {
                fn def_log(x: f64) -> f64 {
                    log_gen(x, GenericExpfBackend {})
                }
                def_log
            }
        });
        unsafe { q(x) }
    }
}

/// Log for given value for const context.
/// This is simplified version just to make a good approximation on const context.
#[inline]
pub const fn log(d: f64) -> f64 {
    const LN_POLY_2_D: f64 = 0.6666666666666762678e+0;
    const LN_POLY_3_D: f64 = 0.3999999999936908641e+0;
    const LN_POLY_4_D: f64 = 0.2857142874046159249e+0;
    const LN_POLY_5_D: f64 = 0.2222219947428228041e+0;
    const LN_POLY_6_D: f64 = 0.1818349302807168999e+0;
    const LN_POLY_7_D: f64 = 0.1531633000781658996e+0;
    const LN_POLY_8_D: f64 = 0.1476969208015536904e+0;

    let e = d.to_bits().wrapping_shr(52).wrapping_sub(0x3ff);
    if e >= 0x400 || e == 0x00000000fffffc01 {
        let minf = 0xfffu64 << 52;
        if e == 0x400 || (e == 0xc00 && d != f64::from_bits(minf)) {
            /* +Inf or NaN */
            return d + d;
        }
        if d <= 0. {
            return if d < 0. { f64::NAN } else { f64::NEG_INFINITY };
        }
    }

    // reduce into [sqrt(2)/2;sqrt(2)]
    let mut ui: u64 = d.to_bits();
    let mut hx = (ui >> 32) as u32;
    hx = hx.wrapping_add(0x3ff00000 - 0x3fe6a09e);
    let n = (hx >> 20) as i32 - 0x3ff;
    hx = (hx & 0x000fffff).wrapping_add(0x3fe6a09e);
    ui = (hx as u64) << 32 | (ui & 0xffffffff);
    let a = f64::from_bits(ui);

    let m = a - 1.;

    let x = m / (a + 1.);
    let x2 = x * x;
    let f = x2;

    const LN2_H: f64 = 0.6931471805599453;
    const LN2_L: f64 = 2.3190468138462996e-17;

    let mut u = LN_POLY_8_D;
    u = fmla(u, f, LN_POLY_7_D);
    u = fmla(u, f, LN_POLY_6_D);
    u = fmla(u, f, LN_POLY_5_D);
    u = fmla(u, f, LN_POLY_4_D);
    u = fmla(u, f, LN_POLY_3_D);
    u = fmla(u, f, LN_POLY_2_D);
    u *= f;

    let t = m * m * 0.5;
    let r = fmla(x, t, fmla(x, u, LN2_L * n as f64)) - t + m;
    fmla(LN2_H, n as f64, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_test() {
        assert!(
            (log(1f64) - 0f64).abs() < 1e-8,
            "Invalid result {}",
            log(1f64)
        );
        assert!(
            (log(5f64) - 1.60943791243410037460f64).abs() < 1e-8,
            "Invalid result {}",
            log(5f64)
        );
    }

    #[test]
    fn f_log_test() {
        assert_eq!(f_log(1.99999999779061), 0.693147179455250308807056);
        assert_eq!(f_log(0.9999999999999999), -1.1102230246251565e-16);
        assert!(
            (f_log(1f64) - 0f64).abs() < 1e-8,
            "Invalid result {}",
            f_log(1f64)
        );
        assert!(
            (f_log(5f64) - 5f64.ln()).abs() < 1e-8,
            "Invalid result {}, expected {}",
            f_log(5f64),
            5f64.ln()
        );
        assert_eq!(
            f_log(23f64),
            3.13549421592914969080675283181019611844238031484043574199863537748299324598,
            "Invalid result {}, expected {}",
            f_log(23f64),
            3.13549421592914969080675283181019611844238031484043574199863537748299324598,
        );
        assert_eq!(f_log(0.), f64::NEG_INFINITY);
        assert!(f_log(-1.).is_nan());
        assert!(f_log(f64::NAN).is_nan());
        assert!(f_log(f64::NEG_INFINITY).is_nan());
        assert_eq!(f_log(f64::INFINITY), f64::INFINITY);
    }

    #[test]
    fn log_control_values() {
        assert_eq!(
            f_log(f64::from_bits(0x3ff1211bef8f68e9)),
            0.06820362355801819
        );
        assert_eq!(
            f_log(f64::from_bits(0x3ff008000db2e8be)),
            0.0019512710640270448
        );
        assert_eq!(
            f_log(f64::from_bits(0x3ff10803885617a6)),
            0.062464334544603616
        );
        assert_eq!(
            f_log(f64::from_bits(0x3ff48ae5a67204f5)),
            0.24991043470757288
        );
        assert_eq!(
            f_log(f64::from_bits(0x3fedc0b586f2b260)),
            -0.07281366978582131
        );
        assert_eq!(
            f_log(f64::from_bits(0x3fe490af72a25a81)),
            -0.44213668842326787
        );
        assert_eq!(
            f_log(f64::from_bits(0x4015b6e7e4e96f86)),
            1.6916847703128641
        );
        assert_eq!(
            f_log(f64::from_bits(0x3ff0ffc349469a2f)),
            0.06057012512237759
        );
        assert_eq!(
            f_log(f64::from_bits(0x3fe69e7aa6da2df5)),
            -0.3469430325599064
        );
        assert_eq!(
            f_log(f64::from_bits(0x3fe5556123e8a2b0)),
            -0.4054566631657151
        );
    }

    /// Correctly rounded results from MPFR: CORE-MATH worst cases, subnormal and
    /// path-boundary inputs.
    #[test]
    fn f_log_correctly_rounded() {
        const CASES: [(u64, u64); 6] = [
            (0x4019919b7f511bfb, 0x3ffdae65ed4bf0ee),
            (0x3e5891c170c940e6, 0xc03197c94d1ed1d6),
            (0x4e60c3a71d0bb8be, 0x4064053cb35cc258),
            (0x0000000000000001, 0xc0874385446d71c3),
            (0x000fffffffffffff, 0xc086232bdd7abcd2),
            (0x3ff0000000000001, 0x3cafffffffffffff),
        ];
        for (x, r) in CASES {
            let v = f_log(f64::from_bits(x));
            assert_eq!(v.to_bits(), r, "x = {x:#018x}: got {v:e}");
        }
    }
}
