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
use crate::common::{f_fmla, is_odd_integer};
use crate::double_double::DoubleDouble;
use crate::exponents::{ExpfBackend, GenericExpfBackend};
use crate::gamma::lgamma_tables::{
    LGAMMA_LOG_SINC, LGAMMA_NEG_ZEROS, LGAMMA_POLY, LGAMMA_SINC_TAYLOR, LGAMMA_STIRLING,
    LGAMMA_TAYLOR_AT_2,
};
use crate::logs::{fast_log_d_to_dd, log_dd};
use crate::polyeval::{f_polyeval4, f_polyeval8};
use crate::pow_exec::pow_log_1_b;
use crate::rounding::CpuFloor;

// First positive binary64 for which log(Gamma(x)) rounds to infinity.
const OVERFLOW: u64 = 0x7f57_54d9_278b_51a8;
const HUGE: f64 = f64::from_bits(0x4690_0000_0000_0000); // 2^106
const TINY: f64 = f64::from_bits(0x3950_0000_0000_0000); // 2^-106

// pow_log_1_b has relative error below 2^-73.5 outside [1/sqrt(2), sqrt(2)].
// In that interval its relative error is below 2^-67, so allow 2^-68 absolute.
const LOG_ERR: f64 = f64::from_bits(0x3b60_0000_0000_0000); // 2^-73
const LOG_NEAR_ONE_ERR: f64 = f64::from_bits(0x3bb0_0000_0000_0000); // 2^-68

// Above 2^106 the rest of Stirling's series is smaller than 2^-106
// relative to x*(log(x)-1). Keep the product scaled until normalized,
// both for x*log(x) near overflow and for Dekker splitting without FMA.
#[inline]
fn lgamma_huge<B: ExpfBackend>(x: f64, log: DoubleDouble, bk: &B) -> DoubleDouble {
    const SCALE: f64 = f64::from_bits(0x47f0_0000_0000_0000); // 2^128
    let l = DoubleDouble::add_f64(log, -1.);
    let y = bk.quick_mult_f64(DoubleDouble::from_exact_add(l.hi, l.lo), x * (1. / SCALE));
    let y = DoubleDouble::from_exact_add(y.hi, y.lo);
    DoubleDouble::new(y.lo * SCALE, y.hi * SCALE)
}

#[inline(always)]
fn poly_tail<B: ExpfBackend>(t: f64, c: &[u64; 15], b: &B) -> f64 {
    let t2 = t * t;
    let t4 = t2 * t2;
    let p0 = b.fma(t, f64::from_bits(c[7]), f64::from_bits(c[6]));
    let p1 = b.fma(t, f64::from_bits(c[9]), f64::from_bits(c[8]));
    let p2 = b.fma(t, f64::from_bits(c[11]), f64::from_bits(c[10]));
    let p3 = b.fma(t, f64::from_bits(c[13]), f64::from_bits(c[12]));
    let q0 = b.fma(t2, p1, p0);
    let q1 = b.fma(t2, p3, p2);
    let q2 = b.fma(t4, f64::from_bits(c[14]), q1);
    b.fma(t4, q2, q0)
}

// For the lgamma grid only, the two leading Horner steps admit a
// three-operation multiply-add with residual. The subtraction a - h is
// exact over the entire cell, as checked in grid_residuals_are_exact.
// Keep the cubic and higher terms in the low word until the rounding test.
#[inline(always)]
fn grid_poly<B: ExpfBackend>(t: f64, c: &[u64; 15], b: &B) -> DoubleDouble {
    let r = poly_tail(t, c, b);
    let step = |a: f64, p: f64| {
        if B::HAS_FMA {
            let h = b.fma(t, p, a);
            DoubleDouble::new(b.fma(t, p, a - h), h)
        } else {
            let q = b.exact_mult(t, p);
            let v = DoubleDouble::from_exact_add(a, q.hi);
            DoubleDouble::new(v.lo + q.lo, v.hi)
        }
    };
    let s2l = b.fma(t, r, f64::from_bits(c[5]));
    let s1 = step(f64::from_bits(c[2]), f64::from_bits(c[4]));
    let s0 = step(f64::from_bits(c[0]), s1.hi);
    let s1l = b.fma(t, s2l, s1.lo + f64::from_bits(c[3]));
    let s0l = b.fma(t, s1l, s0.lo + f64::from_bits(c[1]));
    DoubleDouble::new(s0l, s0.hi)
}

// Adding a number with ulp equal to the grid step rounds to the nearest
// center. Its low bits give the grid index, and the remainder is exact.
#[inline(always)]
fn reduce(x: f64, step: f64) -> (usize, f64) {
    let shift = step * 6_755_399_441_055_744.; // 1.5 * 2^52
    let u = x + shift;
    (u.to_bits() as u32 as usize, x - (u - shift))
}

#[inline(always)]
pub(super) fn gamma_grid(x: f64) -> (&'static [u64; 15], f64) {
    let (step, offset) = if x >= 4. {
        (0.25, 49)
    } else if x >= 0.96875 {
        (0.0625, 0)
    } else {
        (0.03125, 82)
    };
    let (i, t) = reduce(x, step);
    (&LGAMMA_POLY.0[i - 16 + offset], t)
}

/// Evaluates lgamma(c + t) = c0 + t * (c1 + t * (c2 + t * (c3 + ...)))
/// where c0, c1, c2 are double-double, and the tail is evaluated in double.
///
/// The other tables (including log-sinc) need general two-sums.
#[inline(always)]
pub(crate) fn lgamma_poly(t: f64, c: &[u64; 15]) -> DoubleDouble {
    poly_full(t, c, &GenericExpfBackend {})
}

#[inline(always)]
fn poly_full<B: ExpfBackend>(t: f64, c: &[u64; 15], b: &B) -> DoubleDouble {
    let r = poly_tail(t, c, b);
    // s2 = c2 + t * r
    let s2h = f64::from_bits(c[4]);
    let s2l = b.fma(t, r, f64::from_bits(c[5]));
    // s1 = c1 + t * s2
    let ph = t * s2h;
    let pl = b.fma(t, s2l, b.dd_fma(t, s2h, -ph));
    let s1 = DoubleDouble::from_full_exact_add(f64::from_bits(c[2]), ph);
    let s1l = s1.lo + (f64::from_bits(c[3]) + pl);
    // s0 = c0 + t * s1
    let ph = t * s1.hi;
    let pl = b.fma(t, s1l, b.dd_fma(t, s1.hi, -ph));
    let s0 = DoubleDouble::from_full_exact_add(f64::from_bits(c[0]), ph);
    let s0l = s0.lo + (f64::from_bits(c[1]) + pl);
    DoubleDouble::from_exact_add(s0.hi, s0l)
}

/// Absolute error bound for the grid approximation.
///
/// Error is dominated by rounding of the tail that starts at c3*t^3.
#[inline(always)]
fn lgamma_poly_err(t: f64, c: &[u64; 15], r: DoubleDouble) -> f64 {
    let c3 = f64::from_bits(c[6]).abs();
    let t3 = (t * t) * t.abs();
    f_fmla(
        t3 * c3,
        f64::from_bits(0x3ce0000000000000),              // 2^-49
        r.hi.abs() * f64::from_bits(0x3bc0000000000000), // 2^-67
    )
}

/// Compute -log(a * |sin(pi*a)| / pi) for positive nonintegral a.
/// On 0 < f <= 1/2 the first omitted sinc term is at most (pi/2)^34/35!.
#[inline]
fn reflection_accurate(ax: f64) -> DoubleDouble {
    let fraction = ax - ax.cpu_floor();
    let f = fraction.min(1. - fraction);
    let z = DoubleDouble::from_exact_mult(f, f);
    let [p] = DoubleDouble::horner_pairs_px(z, [&LGAMMA_SINC_TAYLOR.0]);
    let den = DoubleDouble::mult(DoubleDouble::from_exact_mult(f, ax), p);
    -DoubleDouble::full_add_f64(log_dd(den.hi), den.lo / den.hi)
}

/// lgamma(x) around its zeros at negative x.
///
/// lgamma(x0 + t) = a1*t + a2*t^2 + ...
/// `x0` is stored as triple-double, so `t` keeps full double-double precision
/// even if `x` is the closest floating point number to the root.
#[cold]
#[inline(never)]
fn lgamma_near_negative_zero(x: f64, ax: f64) -> DoubleDouble {
    let n = ax.cpu_floor();
    let fraction = ax - n;
    let n = n as usize;
    let split = if n == 2 { 0.6 } else { 0.5 };
    let idx = 2 * (n - 2) + (fraction > split) as usize;
    let z = &LGAMMA_NEG_ZEROS.0[idx];
    // x - x0.hi is exact since x is very close to x0
    let d = x - f64::from_bits(z[0]);
    let mut t = DoubleDouble::from_full_exact_add(d, -f64::from_bits(z[1]));
    t.lo -= f64::from_bits(z[2]);
    let t = DoubleDouble::from_exact_add(t.hi, t.lo);

    let p = f_polyeval4(
        t.hi,
        f64::from_bits(z[11]),
        f64::from_bits(z[12]),
        f64::from_bits(z[13]),
        f64::from_bits(z[14]),
    );
    let mut r = DoubleDouble::f64_mul_f64_add(
        p,
        t.hi,
        DoubleDouble::new(f64::from_bits(z[10]), f64::from_bits(z[9])),
    );
    r = DoubleDouble::mul_add(
        r,
        t,
        DoubleDouble::new(f64::from_bits(z[8]), f64::from_bits(z[7])),
    );
    r = DoubleDouble::mul_add(
        r,
        t,
        DoubleDouble::new(f64::from_bits(z[6]), f64::from_bits(z[5])),
    );
    r = DoubleDouble::mul_add(
        r,
        t,
        DoubleDouble::new(f64::from_bits(z[4]), f64::from_bits(z[3])),
    );
    let r = DoubleDouble::mult(r, t);
    DoubleDouble::from_exact_add(r.hi, r.lo)
}

/// lgamma(2 + u) for |u| <= 0.05 by Taylor series, keeps full relative accuracy around zero
#[inline]
fn lgamma_taylor_at_2(u: f64) -> DoubleDouble {
    let [p] = DoubleDouble::horner_pairs_f64(u, [&LGAMMA_TAYLOR_AT_2.0]);
    let p = DoubleDouble::from_exact_add(p.hi, p.lo);
    DoubleDouble::mult_f64(p, u)
}

/// Stirling series for y >= 12
///
/// lgamma(y) = (y - 1/2) * log(y) - y + log(2*pi)/2 + sum(B(2k)/(2k*(2k-1)*y^(2k-1)))
#[inline]
fn stirling_accurate(y: DoubleDouble) -> DoubleDouble {
    let y_recip = y.recip();
    let y_sqr = DoubleDouble::mult(y_recip, y_recip);
    let [p] = DoubleDouble::horner_pairs_px(y_sqr, [&LGAMMA_STIRLING.0]);
    let p = DoubleDouble::mult(p, y_recip);

    const LOG2_PI_OVER_2: DoubleDouble =
        DoubleDouble::from_bit_pair((0xbc865b5a1b7ff5df, 0x3fed67f1c864beb5));

    // log(hi + lo) = log(hi) + log(1 + lo/hi)
    let y_log = DoubleDouble::full_add_f64(log_dd(y.hi), y.lo / y.hi);
    // y - 1/2
    let mut ym = DoubleDouble::from_full_exact_add(y.hi, -0.5);
    ym.lo += y.lo;
    let ym = DoubleDouble::from_exact_add(ym.hi, ym.lo);

    let mut r = DoubleDouble::mult(ym, y_log);
    r = DoubleDouble::full_dd_sub(r, y);
    r = DoubleDouble::full_dd_add(r, LOG2_PI_OVER_2);
    DoubleDouble::full_dd_add(r, p)
}

/// lgamma(x) for 0 < x < 12 by the recurrence
///
/// lgamma(x) = lgamma(x + k) - log(x * (x + 1) * ... * (x + k - 1))
#[inline]
fn lgamma_shifted(ax: f64) -> DoubleDouble {
    let k = (12. - ax).ceil() as usize;
    let mut prod = DoubleDouble::new(0., ax);
    for j in 1..k {
        prod = DoubleDouble::mult(prod, DoubleDouble::from_full_exact_add(ax, j as f64));
        prod = DoubleDouble::from_exact_add(prod.hi, prod.lo);
    }
    let y = DoubleDouble::from_full_exact_add(ax, k as f64);
    let s = stirling_accurate(y);
    let p_log = DoubleDouble::full_add_f64(log_dd(prod.hi), prod.lo / prod.hi);
    DoubleDouble::full_dd_sub(s, p_log)
}

/// Slow path when fast one cannot decide rounding.
#[cold]
#[inline(never)]
fn lgamma_accurate(ax: f64, is_positive: bool) -> DoubleDouble {
    if ax >= HUGE {
        return lgamma_huge(ax, log_dd(ax), &GenericExpfBackend {});
    }
    if ax < TINY {
        return -log_dd(ax);
    }
    let r = if (ax - 1.).abs() < 0.05 {
        // lgamma(x) = lgamma(x + 1) - log(x), where both terms have high relative
        // accuracy around 1
        let dx = ax - 1.; // exact
        DoubleDouble::full_dd_sub(lgamma_taylor_at_2(dx), log_dd(ax))
    } else if (ax - 2.).abs() < 0.05 {
        lgamma_taylor_at_2(ax - 2.)
    } else if ax < 12. {
        lgamma_shifted(ax)
    } else {
        stirling_accurate(DoubleDouble::new(0., ax))
    };
    if is_positive {
        r
    } else {
        DoubleDouble::full_dd_sub(reflection_accurate(ax), r)
    }
}

#[inline]
pub(crate) fn lgamma_core(x: f64) -> (DoubleDouble, i32) {
    let ax = x.abs();
    if ax.to_bits() >= OVERFLOW || ax == 0. {
        if x.is_nan() {
            return (DoubleDouble::new(0., f64::NAN), 1);
        }
        let sign = if x.is_sign_negative() && x.is_finite() {
            -1
        } else {
            1
        };
        return (DoubleDouble::new(0., f64::INFINITY), sign);
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    let (r, err, signgam) = {
        #[target_feature(enable = "avx", enable = "fma")]
        unsafe fn fused(x: f64) -> (DoubleDouble, f64, i32) {
            lgamma_fast(x, &crate::exponents::FmaBackend {})
        }
        if std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: both features were detected above.
            unsafe { fused(x) }
        } else {
            lgamma_fast(x, &GenericExpfBackend {})
        }
    };
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    let (r, err, signgam) = lgamma_fast(x, &GenericExpfBackend {});
    // Poles, exact zeros, and the dedicated negative-root expansion.
    if err == 0. {
        return (r, signgam);
    }
    let ub = r.hi + (r.lo + err);
    let lb = r.hi + (r.lo - err);
    if ub == lb {
        // The two public APIs only need ub. Preserve the residual for
        // incomplete gamma and log-beta, which use the two-word result.
        return (DoubleDouble::new((r.hi - ub) + r.lo, ub), signgam);
    }
    let y = lgamma_accurate(ax, x.is_sign_positive());
    (DoubleDouble::from_exact_add(y.hi, y.lo), signgam)
}

/// Stirling's approximation for x >= 12, returns approximation and its absolute error bound
///
/// lgamma(x) = (x - 1/2) * log(x) - x + log(2*pi)/2 + 1/(12*x) - 1/(360*x^3) + ...
///
/// With `half = 0.5` computes lgamma(x) + log(x) instead.
#[inline(always)]
pub(crate) fn lgamma_stirling_parts(ax: f64, half: f64) -> (DoubleDouble, f64) {
    stirling_parts(ax, half, fast_log_d_to_dd(ax), &GenericExpfBackend {})
}

#[inline(always)]
fn stirling_parts<B: ExpfBackend>(
    ax: f64,
    half: f64,
    d_log: DoubleDouble,
    bk: &B,
) -> (DoubleDouble, f64) {
    // (x - 1/2) * log(x), x - 1/2 is exact for x < 2^52
    let xm = DoubleDouble::from_exact_add(ax, half);
    let ph = xm.hi * d_log.hi;
    let pl = bk.fma(
        xm.lo,
        d_log.hi,
        bk.fma(xm.hi, d_log.lo, bk.dd_fma(xm.hi, d_log.hi, -ph)),
    );
    // log(x) > 2.48, so |ph| > |x|
    let s0 = DoubleDouble::from_exact_sub(ph, ax);

    // y = 1/x in double-double
    let yh = 1. / ax;
    let yl = bk.dd_fma(-ax, yh, 1.) * yh;
    let y2 = yh * yh;
    static OPQ_K: crate::common::Opq<[f64; 12]> = crate::common::Opq([
        f64::from_bits(0xbf66c16c16c16c17),
        f64::from_bits(0x3f4a01a01a01a01a),
        f64::from_bits(0xbf43813813813814),
        f64::from_bits(0x3f4b951e2b18ff23),
        f64::from_bits(0xbf5f6ab0d9993c7d),
        f64::from_bits(0x3f7a41a41a41a41a),
        f64::from_bits(0xbf9e4286cb0f5398),
        f64::from_bits(0x3fc6fe96381e0680),
        f64::from_bits(0x3fb5555555555555),
        f64::from_bits(0x3c55555555555555),
        f64::from_bits(0x3fed67f1c864beb5),
        f64::from_bits(0xbc865b5a1b7ff5df),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    // Bernoulli coefficients generated by SageMath:
    // var('x')
    // def bernoulli_terms(x, N):
    //     S = 0
    //     for k in range(1, N+1):
    //         B = bernoulli(2*k)
    //         term = (B / (2*k*(2*k-1))) * x**((2*k-1))
    //         S += term
    //     return S
    //
    // terms = bernoulli_terms(x, 9)
    let tail = f_polyeval8(
        y2, opq_k[0], opq_k[1], opq_k[2], opq_k[3], opq_k[4], opq_k[5], opq_k[6], opq_k[7],
    ) * (y2 * yh);
    // y / 12
    let ch = yh * opq_k[8];
    let cl = bk.fma(
        yl,
        opq_k[8],
        bk.fma(yh, opq_k[9], bk.dd_fma(yh, opq_k[8], -ch)),
    ) + tail;

    // log(2*pi)/2
    let s1 = DoubleDouble::from_exact_add(s0.hi, opq_k[10]);
    let s2 = DoubleDouble::from_exact_add(s1.hi, ch);
    let lo = ((s0.lo + pl) + (s1.lo + s2.lo)) + (opq_k[11] + cl);
    // Leave the tail of the series in lo until the rounding test.
    let r = DoubleDouble::new(lo, s2.hi);

    // truncation error is bounded by the first omitted term B(20)/(20*19*x^19) < 1.4/x^19,
    // both fast logarithms have relative error below 2^-73.5 here.
    let y4 = y2 * y2;
    let y8 = y4 * y4;
    let y19 = (y8 * y8) * (y2 * yh);
    (r, y19 * 1.5)
}

/// Stirling series for x >= 12 with absolute error bound, see [lgamma_stirling_parts]
#[inline(always)]
fn lgamma_stirling_fast<B: ExpfBackend>(ax: f64, half: f64, bk: &B) -> (DoubleDouble, f64) {
    let (r, trunc) = stirling_parts(ax, half, lgamma_log(ax, bk), bk);

    let err = bk.fma(
        r.hi.abs(),
        f64::from_bits(0x3b90000000000000), // 2^-70
        trunc,
    );
    (r, err)
}

#[inline(always)]
fn lgamma_log<B: ExpfBackend>(x: f64, bk: &B) -> DoubleDouble {
    let l = if B::HAS_FMA {
        pow_log_1_b(x, bk).0
    } else {
        // Share the larger unfused polynomial across all argument ranges.
        #[inline(never)]
        fn portable(x: f64) -> DoubleDouble {
            pow_log_1_b(x, &GenericExpfBackend {}).0
        }
        portable(x)
    };
    DoubleDouble::from_exact_add(l.hi, l.lo)
}

#[inline(always)]
fn lgamma_log_dd<B: ExpfBackend>(x: DoubleDouble, bk: &B) -> DoubleDouble {
    // log(hi + lo) = log(hi) + lo/hi + O((lo/hi)^2).
    let l = lgamma_log(x.hi, bk);
    DoubleDouble::from_exact_add(l.hi, l.lo + x.lo / x.hi)
}

/// Fast path, returns approximation, its absolute error bound and sign of gamma(x)
#[inline(always)]
fn lgamma_fast<B: ExpfBackend>(x: f64, bk: &B) -> (DoubleDouble, f64, i32) {
    let ax = x.abs();
    if ax < TINY {
        // log(Gamma(1+x)) = -EulerGamma*x + O(x^2), negligible here.
        let l = lgamma_log(ax, bk);
        return (
            -l,
            -l.hi * f64::from_bits(0x3b70_0000_0000_0000),
            if x < 0. { -1 } else { 1 },
        );
    }
    if x >= 0.5 {
        if x < 12. {
            let (c, t) = gamma_grid(x);
            let r = grid_poly(t, c, bk);
            return (r, lgamma_poly_err(t, c, r), 1);
        }
        if x >= HUGE {
            let r = lgamma_huge(x, lgamma_log(x, bk), bk);
            return (r, r.hi * f64::from_bits(0x3b70_0000_0000_0000), 1);
        }
        let (r, err) = lgamma_stirling_fast(x, -0.5, bk);
        return (r, err, 1);
    }
    if x > -1. {
        // Shift x into [1,2]. Reduce x itself to retain the low bits of
        // the remainder when 1+x or 2+x rounds.
        let (i, t) = reduce(ax, 0.0625);
        let (index, t, d_log, sign) = if x > 0. {
            (i, t, lgamma_log(x, bk), 1)
        } else {
            let u = DoubleDouble::from_exact_sub(1., ax);
            (16 - i, -t, lgamma_log_dd(bk.quick_mult_f64(u, ax), bk), -1)
        };
        let c = &LGAMMA_POLY.0[index];
        let p = grid_poly(t, c, bk);
        let err = bk.fma(d_log.hi.abs(), LOG_ERR, lgamma_poly_err(t, c, p));
        return (DoubleDouble::sub(p, d_log), err, sign);
    }

    let n = ax.cpu_floor();
    // Gamma is negative on (-2k-1, -2k). At a pole take the sign
    // from the left, as in f_lgamma_r. Use -n even for huge integers.
    let signgam = if is_odd_integer(-n) { 1 } else { -1 };
    if n == ax {
        return (DoubleDouble::new(0., f64::INFINITY), 0., signgam);
    }

    let (r, err) = if ax < 4. {
        // lgamma(x) = lgamma(x + k) - log(|x * (x + 1) * ... * (x + k - 1)|)
        // where 1 < x + k < 2.
        // All x + j are exact here, hence product keeps its relative accuracy near the poles.
        let k = n + 2.;
        let a = bk.exact_mult(x, x + 1.);
        let b = if ax < 2. {
            DoubleDouble::new(0., x + 2.)
        } else {
            bk.exact_mult(x + 2., x + 3.)
        };
        let mut prod = bk.quick_mult(a, b);
        if ax >= 3. {
            prod = bk.quick_mult_f64(prod, x + 4.);
        }
        let prod = if prod.hi < 0. { -prod } else { prod };
        let d_log = lgamma_log_dd(DoubleDouble::from_exact_add(prod.hi, prod.lo), bk);
        let (c, t) = gamma_grid(x + k);
        let p = grid_poly(t, c, bk);
        let err = bk.fma(
            d_log.hi.abs(),
            LOG_ERR,
            lgamma_poly_err(t, c, p) + LOG_NEAR_ONE_ERR,
        );
        (DoubleDouble::sub(p, d_log), err)
    } else {
        // Reflection with f the distance to the nearest pole:
        // lgamma(-a) = -log(sinc(f)) - log(f) - log(a) - lgamma(a).
        let fraction = ax - n;
        let f = fraction.min(1. - fraction);
        let (i, t) = reduce(f, 0.03125);
        let c = &LGAMMA_LOG_SINC.0[i];
        let p = poly_full(t, c, bk);
        let (g, g_err, d_log) = if ax < 12. {
            let (cg, u) = gamma_grid(ax);
            let g = grid_poly(u, cg, bk);
            (
                g,
                lgamma_poly_err(u, cg, g),
                lgamma_log_dd(bk.exact_mult(f, ax), bk),
            )
        } else {
            // Include log(a) in the Stirling expansion.
            let (s, e) = lgamma_stirling_fast(ax, 0.5, bk);
            (s, e, lgamma_log(f, bk))
        };
        let err = bk.fma(
            d_log.hi.abs(),
            LOG_ERR,
            lgamma_poly_err(t, c, p) + g_err + LOG_NEAR_ONE_ERR,
        );
        (-DoubleDouble::add(DoubleDouble::add(p, d_log), g), err)
    };
    // lgamma(x) has two zeros in each interval (-n-1, -n) for n >= 2, where either
    // formula cancels out.
    if r.to_f64().abs() < f64::from_bits(0x3f10000000000000) && (2. ..15.).contains(&ax) {
        return (lgamma_near_negative_zero(x, ax), 0., signgam);
    }
    (r, err, signgam)
}

/// Computes log(|Gamma(x)|).
///
/// ulp 0.5
pub fn f_lgamma(x: f64) -> f64 {
    lgamma_core(x).0.hi
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_residuals_are_exact() {
        // h = RN(a + t*p). Both a and h lie on the ulp grid of the
        // smaller magnitude. If their difference fits in that binade
        // or below, it is exact. The same bounds give |a| >= |t*p|
        // for the portable fast two-sum, except for the trivial a = 0.
        for (i, c) in LGAMMA_POLY.0.iter().enumerate() {
            let radius = match i {
                0..=48 => 1. / 32.,
                49..=81 => 1. / 8.,
                _ => 1. / 64.,
            };
            let mut p = f64::from_bits(c[4]).abs();
            for j in [2, 0] {
                let a = f64::from_bits(c[j]).abs();
                let upper = (a + radius * p) * (1. + 8. * f64::EPSILON);
                let delta = radius * p + 8. * f64::EPSILON * upper;
                if a != 0. {
                    assert!(
                        a > delta && delta.to_bits() >> 52 <= (a - delta).to_bits() >> 52,
                        "grid row {i}, coefficient {j}"
                    );
                }
                p = upper;
            }
        }
    }

    #[test]
    fn overflow_and_rounding() {
        // MPFR round-to-nearest. The last two finite inputs used to
        // saturate, and x*log(x) overflowed before subtracting x.
        for (input, expected, sign) in [
            (0x7e73_4413_509f_79fd, 0x7f0a_0d37_1f47_5a41, 1),
            (0x7f57_4c5e_34d4_8c3e, 0x7fef_f45a_3888_4545, 1),
            (0x7f57_54d9_278b_51a5, 0x7fef_ffff_ffff_fffc, 1),
            (0x7f57_54d9_278b_51a6, 0x7fef_ffff_ffff_fffe, 1),
            (0x7f57_54d9_278b_51a7, 0x7fef_ffff_ffff_ffff, 1),
            (0x7f57_54d9_278b_51a8, 0x7ff0_0000_0000_0000, 1),
            (0xff57_54d9_278b_51a8, 0x7ff0_0000_0000_0000, -1),
            (0x0007_3e16_5e80_b0ef, 0x4086_2983_25bc_fca2, 1),
            (0x3fca_e9b6_38f9_bd3e, 0x3ff7_89d5_5568_7810, 1),
            (0xbfd5_db9f_d901_a8d9, 0x3ff6_36cc_f83e_24f6, -1),
            (0x3fff_8313_f8a3_45a6, 0xbf89_ca0e_eb37_8a8e, 1),
            (0xc003_a7fc_9600_f86c, 0x3c90_323b_6d1f_e86d, -1),
        ] {
            let x = f64::from_bits(input);
            assert_eq!(f_lgamma(x).to_bits(), expected, "{x:?}");
            let (y, s) = crate::f_lgamma_r(x);
            assert_eq!((y.to_bits(), s), (expected, sign), "{x:?}");
        }
    }

    #[test]
    fn test_lgamma() {
        assert_eq!(f_lgamma(0.), f64::INFINITY);
        assert_eq!(f_lgamma(-0.), f64::INFINITY);
        assert_eq!(f_lgamma(-4.039410591125488), -0.001305303022594149);
        assert_eq!(f_lgamma(-2.000001907348633), 12.47664749001284);
        assert_eq!(
            f_lgamma(0.0000000000000006939032951805219),
            34.90419906721559
        );
        assert_eq!(f_lgamma(0.9743590354901843), 0.01534797880086699);
        assert_eq!(f_lgamma(1.9533844296518055), -0.019000687007583488);
        assert_eq!(f_lgamma(1.9614259600725743), -0.015824770893504085);
        assert_eq!(f_lgamma(1.961426168688831), -0.015824687947423532);
        assert_eq!(f_lgamma(2.0000000026484486), 0.0000000011197225706325235);
        assert_eq!(f_lgamma(f64::INFINITY), f64::INFINITY);
        assert!(f_lgamma(f64::NAN).is_nan());
        assert_eq!(
            f_lgamma(2.000000000000014),
            0.000000000000006008126761947661
        );
        assert_eq!(f_lgamma(-2.74999999558122), 0.004487888879321723);
        assert_eq!(
            f_lgamma(0.00000000000001872488985570349),
            31.608922747730112
        );
        assert_eq!(f_lgamma(-2.7484742253727745), 0.0015213685011468314);
        assert_eq!(f_lgamma(0.9759521409866919), 0.014362097695996162);
        assert_eq!(f_lgamma(1.), 0.);
        assert_eq!(f_lgamma(2.), 0.);
        assert_eq!(f_lgamma(-3.), f64::INFINITY);
        assert_eq!(f_lgamma(0.5), 0.5723649429247001);
        // around 1
        assert_eq!(f_lgamma(0.9999999999999989), 6.408381213480016e-16);
        assert_eq!(f_lgamma(0.9521390092413307), 0.029555520555017315);
        assert_eq!(f_lgamma(1.0312161805831888), -0.017228952849367898);
        // zeros at negative x
        assert_eq!(f_lgamma(-2.4570247382208006), 5.619192358950097e-17);
        assert_eq!(f_lgamma(-12.000000002087905), -0.00010981574949264991);
        assert_eq!(f_lgamma(-13.000000000160849), -0.0016094694163392275);
        assert_eq!(f_lgamma(5e-324), 744.4400719213812);
        assert_eq!(f_lgamma(-1e-300), 690.7755278982137);
        assert_eq!(f_lgamma(12.000000002087905), 17.50230785097393);
        assert_eq!(f_lgamma(-100.5), -364.90096830942736);
        assert_eq!(f_lgamma(1e300), 6.897755278982137e302);
        assert_eq!(f_lgamma(f64::MAX), f64::INFINITY);
        assert_eq!(f_lgamma(f64::NEG_INFINITY), f64::INFINITY);
    }
}
