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
use super::inverf::SQRT_PI_OVER_2;
use super::rerf_poly::{RERF, RerfPoly};
use crate::common::f_fmla;
use crate::double_double::DoubleDouble;

impl RerfPoly {
    #[inline]
    fn coeff(&self, i: usize) -> f64 {
        f64::from_bits(self.hi[i])
    }

    #[inline]
    fn split(&self, i: usize) -> DoubleDouble {
        DoubleDouble::new(f64::from_bits(self.lo[i]), self.coeff(i))
    }

    // Estrin evaluation starting at the cubic term. The polynomial in z²
    // needs one fewer coefficient than the centered polynomials.
    #[inline(always)]
    fn tail<const EVEN: bool>(&self, t: f64) -> f64 {
        let pair = |i| f_fmla(t, self.coeff(i + 1), self.coeff(i));
        let t2 = t * t;
        let t4 = t2 * t2;
        let p3 = f_fmla(t2, pair(5), pair(3));
        let p7 = f_fmla(t2, pair(9), pair(7));
        let mut p11 = f_fmla(t2, pair(13), pair(11));
        if !EVEN {
            p11 = f_fmla(t4, self.coeff(15), p11);
        }
        f_fmla(t4, f_fmla(t4, p11, p7), p3)
    }
}

// Near zero interpolate z/erf(z) in z². Start the division with the
// constant and linear terms while evaluating the rest of the polynomial.
// Recover the product and sum residuals before correcting the quotient.
#[inline]
fn small(z: f64) -> (DoubleDouble, f64) {
    let p = &RERF[0];
    let inv = 1.0 / z;
    let t = z * z;
    let t2 = t * t;
    let c = DoubleDouble::from_exact_mult(t, p.coeff(1));
    let h = DoubleDouble::from_exact_add(p.coeff(0), c.hi);
    let y = h.hi * inv;
    let yz = DoubleDouble::from_exact_mult(y, z);
    let r = ((h.hi - yz.hi) - yz.lo) + h.lo;

    let (lo, err) = if z < 0.0625 {
        let p2 = f_fmla(
            t2,
            f_fmla(t, p.coeff(5), p.coeff(4)),
            f_fmla(t, p.coeff(3), p.coeff(2)),
        );
        let lo = f_fmla(t2, p2, r + p.split(0).lo + c.lo);
        (lo, f64::from_bits(0x3c20_0000_0000_0000)) // 2^-61
    } else {
        let p2 = f_fmla(t, p.tail::<true>(t), p.coeff(2));
        // Account for rounding z² in the first two nonconstant terms.
        let dt = DoubleDouble::from_exact_mult(z, z).lo;
        let derivative = f_fmla(t, 2.0 * p.coeff(2), p.coeff(1));
        let d = f_fmla(t, p.split(1).lo, p.split(0).lo);
        let lo = f_fmla(dt, derivative, c.lo + r + d);
        (f_fmla(t2, p2, lo), f64::from_bits(0x3c30_0000_0000_0000)) // 2^-60
    };
    (DoubleDouble::new(lo * inv, y), err)
}

// On [1/2, 1), [1, 2), [2, 6) use intervals of width 1/16, 1/8,
// and 1/4 respectively. At 4 the spacing of binary64 doubles, so
// use all four leading fraction bits there instead of three.
#[inline]
fn row(z: f64) -> &'static RerfPoly {
    let h = ((z.to_bits() - 0x3fe0_0000_0000_0000) >> 48) as usize;
    &RERF[1 + if h < 48 { h / 2 } else { h - 24 }]
}

#[inline]
fn centered(z: f64) -> DoubleDouble {
    let p = row(z);
    let t = DoubleDouble::new(0., z - f64::from_bits(p.center));
    let a = DoubleDouble::quick_mul_f64_add(t, p.tail::<false>(t.hi), p.split(2));
    // The linear coefficient need not dominate a*t near saturation.
    let b = DoubleDouble::mul_add(a, t, p.split(1));
    DoubleDouble::quick_mul_add(b, t, p.split(0))
}

// The interval endpoints include the rounding error in forming lo ± err*hi.
// See notes/rerf_bounds.py for the bounds on both arithmetic backends.
#[inline]
fn bounds(y: DoubleDouble, err: f64) -> (f64, f64) {
    (
        y.hi + f_fmla(-err, y.hi, y.lo),
        y.hi + f_fmla(err, y.hi, y.lo),
    )
}

#[inline]
fn finish(z: f64, y: DoubleDouble, scale: f64) -> f64 {
    let (lower, upper) = bounds(y, f64::from_bits(0x39c0_0000_0000_0000)); // 2^-99
    if lower == upper {
        lower * scale
    } else {
        round_midpoint(z, lower * scale)
    }
}

// Reuse the full degree-23 interpolant, including the trailing parts
// of the first twelve coefficients, when the fast interval straddles a midpoint.
#[cold]
#[inline(never)]
fn accurate(z: f64) -> f64 {
    let (p, t) = if z < 0.5 {
        (&RERF[0], DoubleDouble::from_exact_mult(z, z))
    } else {
        let p = row(z);
        (p, DoubleDouble::new(0., z - f64::from_bits(p.center)))
    };
    let mut r = p.coeff(23);
    for i in (12..23).rev() {
        r = f_fmla(t.hi, r, p.coeff(i));
    }
    let mut y = DoubleDouble::new(0., r);
    for i in (0..12).rev() {
        y = DoubleDouble::mul_add(y, t, p.split(i));
    }
    if z < 0.5 {
        y = DoubleDouble::div_dd_f64(DoubleDouble::from_exact_add(y.hi, y.lo), z);
    }
    finish(z, y, 1.0)
}

// Big-endian fixed point with 24 integer bytes and 48 fractional
// bytes. Even before shifting the product back, 54 + 106 bits fit
// above the binary point. Each byte times a 53-bit significand and
// the carry from the previous byte fit in u64.
const INTEGER_BYTES: usize = 24;
const FRACTION_BYTES: usize = 48;
type Fixed = [u8; INTEGER_BYTES + FRACTION_BYTES];

#[cold]
#[inline(never)]
fn series(base: Fixed, m: u64, shift: usize, odd: bool) -> Fixed {
    let mut sum = base;
    let bytes = shift / 8;
    if bytes >= sum.len() {
        return base;
    }
    for k in (1..=300).rev() {
        for _ in 0..2 {
            let mut carry = 0;
            for digit in sum.iter_mut().rev() {
                carry += u64::from(*digit) * m;
                *digit = carry as u8;
                carry >>= 8;
            }
        }
        // Absorb the remaining binary shift into the small divisor.
        sum.copy_within(..base.len() - bytes, bytes);
        sum[..bytes].fill(0);
        let divisor = (if odd { 2 * k + 1 } else { k }) << (shift % 8);
        let mut rem = 0;
        for digit in &mut sum {
            let n = (rem << 8) | u32::from(*digit);
            *digit = (n / divisor) as u8;
            rem = n % divisor;
        }
        let mut carry = 0;
        for (digit, a) in sum.iter_mut().zip(&base).rev() {
            carry += u16::from(*digit) + u16::from(*a);
            *digit = carry as u8;
            carry >>= 8;
        }
    }
    sum
}

// For v = z² and K = sqrt(pi)/2, compare K exp(v) with z times the
// output midpoint times sum((2v)^k / (2k+1)!!). Both series are positive.
// This avoids cancellation in erf near 1 and needs no floating-point division.
#[cold]
#[inline(never)]
fn round_midpoint(z: f64, lower: f64) -> f64 {
    // Fraction bits of sqrt(pi)/2, truncated to 384 bits.
    const K: [u64; 6] = [
        0xe2dfc48da77b553c,
        0xe1d82906aedc9c1f,
        0xf1c90aa37b1d9296,
        0xe50805e9f50a3a37,
        0x6bb7feb7ca0f8edd,
        0x66c73b0a0f063ba3,
    ];
    let mut constant = [0; INTEGER_BYTES + FRACTION_BYTES];
    for (word, limb) in constant[INTEGER_BYTES..].chunks_exact_mut(8).zip(K) {
        word.copy_from_slice(&limb.to_be_bytes());
    }

    const HIDDEN: u64 = 1 << 52;
    let e = (z.to_bits() >> 52) as usize;
    let m = (z.to_bits() & (HIDDEN - 1)) | if e == 0 { 0 } else { HIDDEN };
    let shift = 1075 - e.max(1);
    // lower and its successor are normal. Their exact midpoint has 54 bits.
    let bits = lower.to_bits();
    let mid = 2 * ((bits & (HIDDEN - 1)) | HIDDEN) + 1;
    let offset = FRACTION_BYTES * 8 + (bits >> 52) as usize - 1076 - shift;
    let mut z_mid = [0; INTEGER_BYTES + FRACTION_BYTES];
    let product = (u128::from(m) * u128::from(mid)) << (offset % 8);
    let end = z_mid.len() - offset / 8;
    z_mid[end - 16..end].copy_from_slice(&product.to_be_bytes());

    // Horner from k=300. v<35 gives a tail below 2^-498. The largest
    // partial sum is below 6 exp(35) < 2^54.
    let a = series(constant, m, 2 * shift, false);
    let b = series(z_mid, m, 2 * shift - 1, true);
    f64::from_bits(bits + u64::from(a > b))
}

/// Computes the reciprocal error function `1 / erf(x)`.
///
/// Targets 0.5 ULP under round-to-nearest, ties-to-even.
pub fn f_rerf(x: f64) -> f64 {
    let z = x.abs();
    let bits = z.to_bits();
    // First z for which 1/erf(z) is below the midpoint 1 + 2^-53.
    if bits >= 0x4017_744f_8f74_e94b {
        return if bits > f64::INFINITY.to_bits() {
            x + x
        } else {
            1.0f64.copysign(x)
        };
    }
    if bits < 0x3c20_0000_0000_0000 {
        if bits <= 0x0003_8b7f_1236_9ded {
            return f64::INFINITY.copysign(x);
        }
        // For z < 2^-61 the relative correction to sqrt(pi)/(2z) is
        // below 2^-123. Round before undoing the 2^106 scaling so that
        // splitting a product on non-FMA targets cannot overflow.
        const SCALE: f64 = f64::from_bits(0x4690_0000_0000_0000);
        let y = DoubleDouble::div_dd_f64(SQRT_PI_OVER_2, z * SCALE);
        return finish(z, y, SCALE).copysign(x);
    }

    let (y, err) = if z < 0.5 {
        small(z)
    } else {
        (centered(z), f64::from_bits(0x3c10_0000_0000_0000)) // 2^-62
    };
    let (lower, upper) = bounds(y, err);
    let result = if lower == upper { lower } else { accurate(z) };
    result.copysign(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rerf() {
        assert_eq!(f_rerf(65.), 1.0);
        assert_eq!(f_rerf(3.), 1.0000220909849995);
        assert_eq!(f_rerf(-3.), -1.0000220909849995);
        assert_eq!(f_rerf(-0.03723630312089732), -23.811078627277197);
        assert_eq!(
            f_rerf(0.0000000000000000002336808689942018),
            3.7924667486354975e18
        );
        assert_eq!(f_rerf(2.000225067138672), 1.004695025872889);
        assert_eq!(f_rerf(0.), f64::INFINITY);
        assert_eq!(f_rerf(-0.), f64::NEG_INFINITY);
        assert_eq!(f_rerf(f64::INFINITY), 1.0);
        assert_eq!(f_rerf(f64::NEG_INFINITY), -1.0);
        assert!(f_rerf(f64::NAN).is_nan());
    }

    // Binary64 outputs agreed on by directed MPFR enclosures at 192 bits.
    #[test]
    fn rounding_boundaries() {
        for (input, expected) in [
            // Last overflowing and first finite results, including without FMA.
            (0x00038b7f12369ded, 0x7ff0000000000000),
            (0x00038b7f12369dee, 0x7feffffffffffffa),
            (0x000fffffffffffff, 0x7fcc5bf891b4ef6c),
            (0x0010000000000000, 0x7fcc5bf891b4ef6b),
            // Boundaries between the scaled quotient and polynomial paths.
            (0x3c1fffffffffffff, 0x43bc5bf891b4ef6c),
            (0x3c20000000000000, 0x43bc5bf891b4ef6b),
            (0x3fafffffffffffff, 0x402c656cdfbb2cd1),
            (0x3fb0000000000000, 0x402c656cdfbb2cd0),
            (0x3fdfffffffffffff, 0x3ffebd5bb550eac1),
            (0x3fe0000000000000, 0x3ffebd5bb550eac0),
            (0x3ff0000000000000, 0x3ff2fc9009e1c95f),
            (0x4000000000000000, 0x3ff013400337efe8),
            (0x4010000000000000, 0x3ff0000004237746),
            // Adjacent inputs straddling rounding midpoints near one.
            (0x40143478d7a221e9, 0x3ff0000000001001),
            (0x40143478d7a221ea, 0x3ff0000000001000),
            (0x4016685ca18cfa76, 0x3ff000000000000b),
            (0x4016685ca18cfa77, 0x3ff000000000000a),
            (0x4017744f8f74e94a, 0x3ff0000000000001),
            (0x4017744f8f74e94b, 0x3ff0000000000000),
        ] {
            for sign in [0, 1 << 63] {
                let x = f64::from_bits(input | sign);
                assert_eq!(f_rerf(x).to_bits(), expected | sign, "x = {x:e}");
            }
        }
    }

    #[test]
    fn fixed_point_rounding() {
        // Exercise both sides of the midpoint comparison even when an
        // earlier guard would normally decide the result.
        for (input, expected) in [
            (0x00038b7f12369dee, 0x7feffffffffffffa),
            (0x3c20000000000000, 0x43bc5bf891b4ef6b),
            (0x3fe0000000000000, 0x3ffebd5bb550eac0),
            (0x4016685ca18cfa77, 0x3ff000000000000a),
            (0x4017744f8f74e94a, 0x3ff0000000000001),
        ] {
            let z = f64::from_bits(input);
            for lower in [expected - 1, expected] {
                let y = round_midpoint(z, f64::from_bits(lower));
                assert_eq!(y.to_bits(), expected, "z = {z:e}");
            }
        }
    }
}
