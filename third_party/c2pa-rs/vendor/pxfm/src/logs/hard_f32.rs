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
//! Hard cases of the f32 logarithms.
//!
//! Their fast paths compute an f64 result with an error of a few ulp, which rounds to the
//! correct f32 unless it lies within that error of a rounding midpoint of f32. Such results
//! are recomputed in double-double precision and rounded without double rounding. This
//! replaces lists of exceptional inputs, which also differ between the FMA and non-FMA paths.
use crate::double_double::DoubleDouble;
use crate::logs::{log_dd, log1p_dd};

/// True when the f64 result `r` lies within 2^12 ulp of a rounding midpoint of f32 (for
/// normal f32 results), where a fast path's error could change the rounding: the low 29 bits
/// are in [0x1000_0000 - 2^12, 0x1000_0000 + 2^12). An add and a mask with immediates.
#[inline(always)]
pub(crate) fn near_f32_midpoint(r: f64) -> bool {
    (r.to_bits().wrapping_add(1 << 12) & 0x1fff_e000) == 0x1000_0000
}

/// Rounds a double-double to f32 without double rounding: the head is first rounded to odd
/// toward the tail, which f64's 29 extra bits then round correctly.
pub(crate) fn dd_to_f32(r: DoubleDouble) -> f32 {
    let r = DoubleDouble::from_full_exact_add(r.hi, r.lo);
    let mut h = r.hi;
    if r.lo != 0. && h.to_bits() & 1 == 0 {
        // The value lies strictly between h and its neighbour toward lo: take that odd
        // neighbour (bits + 1 grows |h|).
        let up = (r.lo > 0.) == (h > 0.);
        h = f64::from_bits(if up {
            h.to_bits().wrapping_add(1)
        } else {
            h.to_bits().wrapping_sub(1)
        });
    }
    h as f32
}

const INV_LN2: DoubleDouble = DoubleDouble::from_bit_pair((0x3c7777d0ffda0d24, 0x3ff71547652b82fe));
const INV_LN10: DoubleDouble =
    DoubleDouble::from_bit_pair((0x3c695355baaafad3, 0x3fdbcb7b1526e50e));

/// log(x), x > 0
#[cold]
#[inline(never)]
pub(crate) fn logf_hard(x: f32) -> f32 {
    dd_to_f32(log_dd(x as f64))
}

/// log10(x), x > 0
#[cold]
#[inline(never)]
pub(crate) fn log10f_hard(x: f32) -> f32 {
    dd_to_f32(DoubleDouble::quick_mult(log_dd(x as f64), INV_LN10))
}

/// log(1 + x), x > -1
#[cold]
#[inline(never)]
pub(crate) fn log1pf_hard(x: f32) -> f32 {
    dd_to_f32(log1p_dd(x as f64))
}

/// log2(1 + x), x > -1
#[cold]
#[inline(never)]
pub(crate) fn log2p1f_hard(x: f32) -> f32 {
    dd_to_f32(DoubleDouble::quick_mult(log1p_dd(x as f64), INV_LN2))
}

/// log10(1 + x), x > -1
#[cold]
#[inline(never)]
pub(crate) fn log10p1f_hard(x: f32) -> f32 {
    dd_to_f32(DoubleDouble::quick_mult(log1p_dd(x as f64), INV_LN10))
}

/// log(1 + x) - x, x > -1, x != 0
#[cold]
#[inline(never)]
pub(crate) fn log1pmxf_hard(x: f32) -> f32 {
    let xd = x as f64;
    if x.abs() > f32::from_bits(0x3c80_0000) {
        // |x| > 2^-6: the cancellation costs at most 2^7 of log1p_dd's accuracy
        return dd_to_f32(DoubleDouble::full_add_f64(log1p_dd(xd), -xd));
    }
    // -x^2/2 + x^3/3 + x^4 * (-1/4 + x/5 - ... + x^9/13): the first two exactly or in
    // double-double, the rest (below 2^-13 of the result) in f64. Truncation < 2^-70.
    let x2 = xd * xd; // exact: x has 24 bits
    let h = -0.5 * x2;
    let x3 = DoubleDouble::from_exact_mult(x2, xd);
    let t3 = DoubleDouble::quick_mult(
        x3,
        DoubleDouble::from_bit_pair((0x3c75555555555555, 0x3fd5555555555555)),
    );
    let mut u = 1. / 13.;
    let mut k = 12;
    while k >= 4 {
        let c = if k % 2 == 0 { -1. } else { 1. } / k as f64;
        u = crate::common::f_fmla(u, xd, c);
        k -= 1;
    }
    u *= x2 * x2;
    let s = DoubleDouble::from_exact_add(h, t3.hi);
    dd_to_f32(DoubleDouble::new(s.lo + (t3.lo + u), s.hi))
}
