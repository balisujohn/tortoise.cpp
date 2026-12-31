/*
 * // Copyright (c) Radzivon Bartoshyk 9/2025. All rights reserved.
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
use crate::common::{EXP_MASK_F32, f_fmla};

/// Computes the missing leg of a right triangle
///
/// Given a hypotenuse `x` and a known leg `y`, returns
/// `sqrt(x^2 - y^2)` = the length of the other leg.
///
/// Domain: requires `|x| >= |y|`. Returns NaN if the input
/// is outside this range.
pub fn f_cathetusf(x: f32, y: f32) -> f32 {
    let x_bits = x.to_bits() & 0x7fff_ffff;
    let y_bits = y.to_bits() & 0x7fff_ffff;

    if x_bits >= EXP_MASK_F32 || y_bits >= x_bits {
        if x_bits < y_bits && y_bits < EXP_MASK_F32 {
            // |x| < |y| would yield sqrt(negative), undefined
            return f32::NAN;
        }
        return cathetusf_special(x_bits, y_bits);
    }

    let dx = x as f64;
    let dy = y as f64;
    // x^2 and y^2 are exact in f64, so h = RN(x^2 - y^2)
    let h = f_fmla(dx, dx, -(dy * dy));
    let s = h.sqrt();
    // |sqrt(x^2 - y^2) - s| < 0.85 ulp(s): 0.5 ulp from the square root and
    // at most 0.35 ulp from rounding x^2 - y^2. So `s as f32` can only be misrounded
    // when s is within 1 ulp of an f32 midpoint (its low 29 bits are ~0x1000_0000),
    // or when the result is subnormal in f32, where the rounding position moves.
    let sb = s.to_bits();
    if ((sb.wrapping_sub(0x1000_0000 - 2) & 0x1fff_ffff) <= 4)
        | (s < f64::from_bits(0x3810_0000_0000_0000))
    {
        return cathetusf_rare(dx, dy, s);
    }
    s as f32
}

#[cold]
#[inline(never)]
fn cathetusf_special(x_bits: u32, y_bits: u32) -> f32 {
    // x is inf or nan, or |y| >= |x|
    if x_bits > EXP_MASK_F32 || y_bits > EXP_MASK_F32 {
        return f32::NAN;
    }
    if x_bits == EXP_MASK_F32 || y_bits == EXP_MASK_F32 {
        // ∞² - ∞² is undefined
        return if x_bits == y_bits {
            f32::NAN
        } else {
            f32::INFINITY
        };
    }
    // |x| == |y|: sqrt(c² - c²) = 0
    0.0
}

#[cold]
#[inline(never)]
fn cathetusf_rare(dx: f64, dy: f64, s: f64) -> f32 {
    let sb = s.to_bits();
    if s < f64::from_bits(0x3810_0000_0000_0000) {
        // subnormal f32 result: the rounding position is 2^-149, sh = 30..52 bits are dropped
        let sh = 29 + (0x381 - (sb >> 52)) as u32;
        let half = 1u64 << (sh - 1);
        let mask = (1u64 << sh) - 1;
        if (sb.wrapping_sub(half - 2) & mask) > 4 {
            return s as f32;
        }
    }
    let f = s as f32;
    let fd = f as f64;
    if s == fd {
        // s is an f32 number, and the result is within 0.85 ulp(s) of it
        return f;
    }
    let x2 = dx * dx;
    let y2 = dy * dy;
    let h = x2 - y2;
    let hl = (x2 - h) - y2; // x^2 - y^2 = h + hl exactly (Fast2Sum, x2 > y2)
    // the f32 neighbor of f on the side of s, and the midpoint between them (25 bits)
    let nb = if s > fd {
        f32::from_bits(f.to_bits() + 1)
    } else {
        f32::from_bits(f.to_bits() - 1)
    };
    let m = 0.5 * (fd + nb as f64);
    let m2 = m * m; // exact, m has 25 bits and m >= 2^-150
    // sign of x^2 - y^2 - m^2. It is never zero: m^2 + y^2 = x^2 has no solution with
    // x, y of 24 bits and m of 25 bits, so there are no exact midpoint cases.
    let above = (h - m2) > -hl;
    let (lo, hi) = if s > fd { (f, nb) } else { (nb, f) };
    if above { hi } else { lo }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_cathetusf_edge() {
        // s = sqrt(RN(x^2 - y^2)) lands 2^-53 above an f32 midpoint, the exact value is below it
        assert_eq!(
            f_cathetusf(f32::from_bits(0x5804749e), f32::from_bits(0x56b6e727)).to_bits(),
            0x580277ab
        );
        assert_eq!(
            f_cathetusf(f32::from_bits(4), f32::from_bits(1)).to_bits(),
            4
        );
        assert_eq!(f_cathetusf(1e30, 0.0), 1e30);
        assert_eq!(f_cathetusf(5., 3.), 4.);
        assert_eq!(f_cathetusf(5., 4.), 3.);
        assert_eq!(f_cathetusf(13., 12.), 5.);
        assert_eq!(f_cathetusf(65., 16.), 63.);
        assert_eq!(f_cathetusf(25., 24.), 7.);
        assert!(f_cathetusf(24., 25.).is_nan());
    }

    #[test]
    fn test_cathetusf_edge_cases() {
        assert_eq!(f_cathetusf(0.0, 0.0), 0.0);
        assert_eq!(f_cathetusf(f32::INFINITY, 0.0), f32::INFINITY);
        assert_eq!(f_cathetusf(0.0, f32::INFINITY), f32::INFINITY);
        assert!(f_cathetusf(f32::INFINITY, f32::INFINITY).is_nan());
        assert_eq!(f_cathetusf(f32::NEG_INFINITY, 0.0), f32::INFINITY);
        assert_eq!(f_cathetusf(0.0, f32::NEG_INFINITY), f32::INFINITY);
        assert!(f_cathetusf(f32::NEG_INFINITY, f32::NEG_INFINITY).is_nan());
        assert!(f_cathetusf(f32::NAN, 1.0).is_nan());
        assert!(f_cathetusf(1.0, f32::NAN).is_nan());
    }
}
