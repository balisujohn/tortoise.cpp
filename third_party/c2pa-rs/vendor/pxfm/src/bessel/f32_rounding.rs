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

// half a f32 ulp in units of the 29 low f64 mantissa bits
const HALF: u64 = 1 << 28;
// tolerance in f64 ulps: 2^14 ulp = relative 2^-38
const TOL: u64 = 1 << 14;

/// The 29 bits of `v` below f32 precision, offset so that values within TOL
/// f64 ulps of a point half-way between two f32 values (bits near 1000...0b)
/// map to [0, 2 * TOL].
#[inline(always)]
fn midpoint_probe(bits: u64) -> u64 {
    bits.wrapping_add(TOL.wrapping_sub(HALF)) & ((1 << 29) - 1)
}

/// Rounds `v`, a f64 approximation of a f32 result, to f32.
///
/// The f32 Bessel kernels evaluate in plain f64 with a relative error below
/// 2^-38, so `v as f32` is correctly rounded unless `v` lies within that error
/// of a f32 rounding boundary (a half-way point between two f32 values). The 29
/// bits of `v` below f32 precision say how far it is from one; when it is too
/// close, `exact` (a correctly rounded slow path) decides instead.
///
/// The result must not be a f32 subnormal: there the rounding point is higher
/// than these 29 bits. Use [round_f32_or_sub] on paths that can produce one.
/// Overflow is fine: the boundary to infinity is a half-way point too.
///
/// `exact` gets the original argument `x`. It must be a `#[cold]`
/// `#[inline(never)]` function: the call is then a tail call, and the hot path
/// needs no stack frame.
#[inline(always)]
pub(crate) fn round_f32_or(v: f64, x: f32, exact: fn(f32) -> f32) -> f32 {
    if midpoint_probe(v.to_bits()) <= 2 * TOL {
        return exact(x);
    }
    v as f32
}

/// [round_f32_or] for paths whose result may be a f32 subnormal. Those are
/// rounded directly: the subnormal grid is so coarse against the kernel error
/// that the exhaustive check found no input near one of its boundaries.
#[inline(always)]
pub(crate) fn round_f32_or_sub(v: f64, x: f32, exact: fn(f32) -> f32) -> f32 {
    let bits = v.to_bits();
    // |v| < 2^-126 sets bit 32 of the probe, so subnormal results never take
    // the slow path. This stays a single, rarely taken branch: a separate test
    // would mispredict for inputs whose results straddle 2^-126.
    let sub = ((bits & 0x7fff_ffff_ffff_ffff) < 0x3810_0000_0000_0000) as u64;
    if (midpoint_probe(bits) | (sub << 32)) <= 2 * TOL {
        return exact(x);
    }
    v as f32
}

/// Correctly rounded f32 results for inputs whose exact result lies so close to
/// a f32 half-way point that even the correctly rounded f64 result sits on it.
///
/// `table` holds `(|x| bits, result bits)`; the lists come from an exhaustive
/// check of every f32 input against MPFR.
#[cold]
pub(crate) fn f32_exception(ax: f32, table: &[(u32, u32)]) -> Option<f32> {
    let b = ax.to_bits();
    table
        .iter()
        .find(|&&(i, _)| i == b)
        .map(|&(_, r)| f32::from_bits(r))
}
