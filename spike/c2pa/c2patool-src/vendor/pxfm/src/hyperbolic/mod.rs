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
#![deny(unreachable_pub)]
mod acosh;
mod acoshf;
mod asinh;
mod asinhf;
mod atanh;
mod atanhf;
mod cosh;
mod coshf;
mod sinh;
mod sinhf;
mod tanh;
mod tanhf;

use crate::double_double::DoubleDouble;
use crate::dyadic_float::DyadicFloat128;
use crate::exponents::{LN2_F128, dyadic_div_small, rational128_exp};
use crate::logs::log_dyadic;

/// Arithmetic the hyperbolic functions need, in two flavours: `GenHypBackend` is
/// what the crate was compiled for (fused on aarch64 and on x86 built with `+fma`,
/// emulated or unfused elsewhere), `FmaHypBackend` always fuses and is used from
/// the x86 code paths compiled with `#[target_feature(enable = "fma")]`.
/// Both evaluate every expression in the same order, so a fused backend gives the
/// same results as an aarch64 build.
pub(crate) trait HypBackend {
    const HAS_FMA: bool;
    fn fma(&self, a: f64, b: f64, c: f64) -> f64;
    fn dd_fma(&self, a: f64, b: f64, c: f64) -> f64;
    fn fmaf(&self, a: f32, b: f32, c: f32) -> f32;
    fn round_ties_even(&self, x: f64) -> f64;
    fn exact_mult(&self, a: f64, b: f64) -> DoubleDouble;
    fn quick_mult(&self, a: DoubleDouble, b: DoubleDouble) -> DoubleDouble;
    fn quick_mult_f64(&self, a: DoubleDouble, b: f64) -> DoubleDouble;
    fn mult(&self, a: DoubleDouble, b: DoubleDouble) -> DoubleDouble;
    fn mult_f64(&self, a: DoubleDouble, b: f64) -> DoubleDouble;

    // Same evaluation order as `crate::polyeval::f_polyeval{4,6,10}`.
    #[inline(always)]
    fn polyeval4(&self, x: f64, a0: f64, a1: f64, a2: f64, a3: f64) -> f64 {
        let t2 = self.fma(x, a3, a2);
        let t5 = self.fma(x, t2, a1);
        self.fma(x, t5, a0)
    }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn polyeval6(&self, x: f64, a0: f64, a1: f64, a2: f64, a3: f64, a4: f64, a5: f64) -> f64 {
        let x2 = x * x;
        let u0 = self.fma(x, a5, a4);
        let u1 = self.fma(x, a3, a2);
        let u2 = self.fma(x, a1, a0);
        let v0 = self.fma(x2, u0, u1);
        self.fma(x2, v0, u2)
    }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn polyeval10(
        &self,
        x: f64,
        a0: f64,
        a1: f64,
        a2: f64,
        a3: f64,
        a4: f64,
        a5: f64,
        a6: f64,
        a7: f64,
        a8: f64,
        a9: f64,
    ) -> f64 {
        let x2 = x * x;
        let x4 = x2 * x2;
        let x8 = x4 * x4;
        let p0 = self.fma(x, a1, a0);
        let p1 = self.fma(x, a3, a2);
        let p2 = self.fma(x, a5, a4);
        let p3 = self.fma(x, a7, a6);
        let p4 = self.fma(x, a9, a8);
        let q0 = self.fma(x2, p1, p0);
        let q1 = self.fma(x2, p3, p2);
        let r0 = self.fma(x4, q1, q0);
        self.fma(x8, p4, r0)
    }
}

pub(crate) struct GenHypBackend {}

impl HypBackend for GenHypBackend {
    const HAS_FMA: bool = cfg!(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "fma"
        ),
        target_arch = "aarch64"
    ));
    #[inline(always)]
    fn fma(&self, a: f64, b: f64, c: f64) -> f64 {
        crate::common::f_fmla(a, b, c)
    }
    #[inline(always)]
    fn dd_fma(&self, a: f64, b: f64, c: f64) -> f64 {
        crate::common::dd_fmla(a, b, c)
    }
    #[inline(always)]
    fn fmaf(&self, a: f32, b: f32, c: f32) -> f32 {
        crate::common::f_fmlaf(a, b, c)
    }
    #[inline(always)]
    fn round_ties_even(&self, x: f64) -> f64 {
        use crate::rounding::CpuRoundTiesEven;
        x.cpu_round_ties_even()
    }
    #[inline(always)]
    fn exact_mult(&self, a: f64, b: f64) -> DoubleDouble {
        DoubleDouble::from_exact_mult(a, b)
    }
    #[inline(always)]
    fn quick_mult(&self, a: DoubleDouble, b: DoubleDouble) -> DoubleDouble {
        DoubleDouble::quick_mult(a, b)
    }
    #[inline(always)]
    fn quick_mult_f64(&self, a: DoubleDouble, b: f64) -> DoubleDouble {
        DoubleDouble::quick_mult_f64(a, b)
    }
    #[inline(always)]
    fn mult(&self, a: DoubleDouble, b: DoubleDouble) -> DoubleDouble {
        DoubleDouble::mult(a, b)
    }
    #[inline(always)]
    fn mult_f64(&self, a: DoubleDouble, b: f64) -> DoubleDouble {
        DoubleDouble::mult_f64(a, b)
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
pub(crate) struct FmaHypBackend {}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
impl HypBackend for FmaHypBackend {
    const HAS_FMA: bool = true;
    #[inline(always)]
    fn fma(&self, a: f64, b: f64, c: f64) -> f64 {
        f64::mul_add(a, b, c)
    }
    #[inline(always)]
    fn dd_fma(&self, a: f64, b: f64, c: f64) -> f64 {
        f64::mul_add(a, b, c)
    }
    #[inline(always)]
    fn fmaf(&self, a: f32, b: f32, c: f32) -> f32 {
        f32::mul_add(a, b, c)
    }
    #[inline(always)]
    fn round_ties_even(&self, x: f64) -> f64 {
        x.round_ties_even()
    }
    #[inline(always)]
    fn exact_mult(&self, a: f64, b: f64) -> DoubleDouble {
        DoubleDouble::from_exact_mult_fma(a, b)
    }
    #[inline(always)]
    fn quick_mult(&self, a: DoubleDouble, b: DoubleDouble) -> DoubleDouble {
        DoubleDouble::quick_mult_fma(a, b)
    }
    #[inline(always)]
    fn quick_mult_f64(&self, a: DoubleDouble, b: f64) -> DoubleDouble {
        DoubleDouble::quick_mult_f64_fma(a, b)
    }
    // The fused branches of `DoubleDouble::mult` and `DoubleDouble::mult_f64`.
    #[inline(always)]
    fn mult(&self, a: DoubleDouble, b: DoubleDouble) -> DoubleDouble {
        let DoubleDouble { hi: ch, lo: cl1 } = DoubleDouble::from_exact_mult_fma(a.hi, b.hi);
        let tl0 = a.lo * b.lo;
        let tl1 = f64::mul_add(a.hi, b.lo, tl0);
        let cl2 = f64::mul_add(a.lo, b.hi, tl1);
        let cl3 = cl1 + cl2;
        DoubleDouble::from_exact_add(ch, cl3)
    }
    #[inline(always)]
    fn mult_f64(&self, a: DoubleDouble, b: f64) -> DoubleDouble {
        let DoubleDouble { hi: ch, lo: cl1 } = DoubleDouble::from_exact_mult_fma(a.hi, b);
        let cl3 = f64::mul_add(a.lo, b, cl1);
        DoubleDouble::from_exact_add(ch, cl3)
    }
}

/// Hard-case evaluation of `(e^ax + s*e^-ax)/2`, `s = -1` for sinh (`ax >= 0.125`),
/// `s = 1` for cosh (any finite `ax`), rounded once to nearest.
///
/// `rational128_exp` is accurate to about 2^-119 (relative); for `ax >= 0.125` the
/// subtraction for sinh loses less than 4 bits, so the result is accurate to about
/// 2^-115, and the sum for cosh loses nothing. This replaces the CORE-MATH tables of exceptional cases: it is only reached
/// when the double-double accurate path cannot decide the rounding.
#[cold]
#[inline(never)]
pub(crate) fn sinh_cosh_dyadic(ax: f64, is_sinh: bool) -> f64 {
    let ep = rational128_exp(ax);
    let em = rational128_exp(-ax);
    let mut r = if is_sinh { ep - em } else { ep + em };
    r.exponent -= 1;
    r.fast_as_f64()
}

/// Hard-case evaluation of tanh(ax) for finite `ax > 0`, rounded once to nearest.
///
/// For ax < 0.5, tanh(ax) = ax * S / C with S = sinh(ax)/ax and C = cosh(ax) from
/// their Taylor series to degree 32 (remainder below 2^-149, both near 1, so nothing
/// cancels and the result is within about 2^-124 even for tiny ax). Above,
/// tanh(ax) = (1 - E)/(1 + E) with E = e^(-2ax) from `rational128_exp` (about 2^-119),
/// and 1 - E >= 0.63 loses less than a bit. Replaces the CORE-MATH table of
/// exceptional cases.
#[cold]
#[inline(never)]
pub(crate) fn tanh_dyadic(ax: f64) -> f64 {
    let one = DyadicFloat128::new_from_f64(1.0);
    if ax < 0.5 {
        let x = DyadicFloat128::new_from_f64(ax);
        let x2 = x * x;
        let (mut s, mut c) = (one, one);
        for k in (1..=16u64).rev() {
            // s = 1 + x^2/((2k)(2k+1)) s, c = 1 + x^2/((2k-1)(2k)) c
            s = one + dyadic_div_small(x2 * s, (2 * k) * (2 * k + 1));
            c = one + dyadic_div_small(x2 * c, (2 * k - 1) * (2 * k));
        }
        return (x * s * c.reciprocal()).fast_as_f64();
    }
    let e = rational128_exp(-2.0 * ax);
    ((one - e) * (one + e).reciprocal()).fast_as_f64()
}

/// Natural logarithm of `z` in `[1, 2^1000)`, as log(zh) + log1p(r), where zh is `z`
/// rounded to double and r = (z - zh)/zh, |r| <= 2^-53: log1p(r) = r - r^2/2 to within
/// 2^-159. `log_dyadic` is accurate to about 2^-120 and the reciprocal to 2^-106, so
/// the result is within about 2^-119 relative for z >= 1 + 2^-30, and within
/// 2^-130 of log1p(r) absolute.
pub(crate) fn log_of_dyadic(z: DyadicFloat128) -> DyadicFloat128 {
    let zh = z.fast_as_f64();
    let d = z - DyadicFloat128::new_from_f64(zh);
    let r = d * DyadicFloat128::accurate_reciprocal(zh);
    let mut r2 = r * r;
    r2.exponent -= 1;
    log_dyadic(zh) + (r - r2)
}

/// sqrt(a) for a positive dyadic `a` within the normal double range: two Newton steps from the double square
/// root, s <- s + (a - s^2)/(2s), the second removing the 2^-106 left by the first;
/// 1/(2s) only needs double precision. Within about 2^-126 relative.
fn sqrt_dyadic(a: DyadicFloat128) -> DyadicFloat128 {
    let s0 = a.fast_as_f64().sqrt();
    let rcp = DyadicFloat128::new_from_f64(0.5 / s0);
    let mut s = DyadicFloat128::new_from_f64(s0);
    s = s + (a - s * s) * rcp;
    s + (a - s * s) * rcp
}

/// Hard-case evaluation of asinh(ax) for finite `ax >= 0.25`, rounded once to nearest:
/// log(ax + sqrt(ax^2 + 1)), or log(ax) + log(2) for ax > 2^64, where the next term
/// 1/(4ax^2) is below 2^-130. Replaces the CORE-MATH table of exceptional cases.
#[cold]
#[inline(never)]
pub(crate) fn asinh_dyadic(ax: f64) -> f64 {
    if ax > f64::from_bits(0x43f0000000000000) {
        return (log_dyadic(ax) + LN2_F128).fast_as_f64();
    }
    let x = DyadicFloat128::new_from_f64(ax);
    let s = sqrt_dyadic(x * x + DyadicFloat128::new_from_f64(1.0));
    log_of_dyadic(x + s).fast_as_f64()
}

/// Hard-case evaluation of acosh(x) for finite `x > 1`, rounded once to nearest:
/// log(x + sqrt((x - 1)(x + 1))), where the factored form keeps x^2 - 1 accurate near 1,
/// or log(x) + log(2) for x > 2^64, where the next term -1/(4x^2) is below 2^-130.
/// Replaces the CORE-MATH table of exceptional cases.
#[cold]
#[inline(never)]
pub(crate) fn acosh_dyadic(x: f64) -> f64 {
    if x > f64::from_bits(0x43f0000000000000) {
        return (log_dyadic(x) + LN2_F128).fast_as_f64();
    }
    let one = DyadicFloat128::new_from_f64(1.0);
    let dx = DyadicFloat128::new_from_f64(x);
    let s = sqrt_dyadic((dx - one) * (dx + one));
    log_of_dyadic(dx + s).fast_as_f64()
}

/// Hard-case evaluation of atanh(ax) for `0.25 <= ax < 1`, rounded once to nearest:
/// log((1 + ax)/(1 - ax))/2, where both factors are exact and the quotient comes from
/// the Newton reciprocal (about 2^-126). Replaces the CORE-MATH table of exceptional
/// cases.
#[cold]
#[inline(never)]
pub(crate) fn atanh_dyadic(ax: f64) -> f64 {
    let one = DyadicFloat128::new_from_f64(1.0);
    let x = DyadicFloat128::new_from_f64(ax);
    let q = (one + x) * (one - x).reciprocal();
    let mut r = log_of_dyadic(q);
    r.exponent -= 1;
    r.fast_as_f64()
}

/// Decides whether the double-double `rh + rl` (normalized, `|rl| <= ulp(rh)/2`) is
/// within about 8 ulp(rl) of a rounding boundary, the CORE-MATH test `ml <= 16`.
#[inline(always)]
pub(crate) fn dd_near_boundary(rl: f64) -> bool {
    let ml = rl.to_bits().wrapping_add(8) & 0x000f_ffff_ffff_ffff;
    ml <= 16
}

pub use acosh::f_acosh;
pub use acoshf::f_acoshf;
pub use asinh::f_asinh;
pub use asinhf::f_asinhf;
pub use atanh::f_atanh;
pub use atanhf::f_atanhf;
pub use cosh::f_cosh;
pub use coshf::f_coshf;
pub use sinh::f_sinh;
pub use sinhf::f_sinhf;
pub use tanh::f_tanh;
pub use tanhf::f_tanhf;
