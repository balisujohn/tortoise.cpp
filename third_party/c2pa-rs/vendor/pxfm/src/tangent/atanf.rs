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

//! Binary32 atan and atanpi share a rational approximation. The numerator
//! has one degree less than the denominator, so reversing both polynomials
//! computes the reciprocal case with precisely the same arithmetic.

use crate::common::f_fmla;
use core::f64::consts::{FRAC_1_PI, FRAC_PI_2};

struct Coeffs {
    n: [f64; 6],
    d: [f64; 7],
}

// Interpolate g(z) = atan(sqrt(z))/sqrt(z) in 300-bit arithmetic.
// For j = 0..=11, use t = (1 + cos((j + 1/2) pi / 12))/2 and
// z = t / (1 + 3/8 (1 - t)). The change of variable places more nodes
// near zero. Solve N(z) = g(z) D(z) at these nodes with D(0) = 1.
// Round to binary64, setting N(0) to exactly 1 (one step up).
const DIRECT: Coeffs = Coeffs {
    n: [
        1.0,
        f64::from_bits(0x4002334e9f71ce66),
        f64::from_bits(0x3ffd1014d77662e6),
        f64::from_bits(0x3fe35be57f4600cb),
        f64::from_bits(0x3fb3b8cd6f34e37f),
        f64::from_bits(0x3f6489df292e100b),
    ],
    d: [
        1.0,
        f64::from_bits(0x4004ddf94a1c7882),
        f64::from_bits(0x4003e319402b3980),
        f64::from_bits(0x3ff0e05e09b21f91),
        f64::from_bits(0x3fc8b333be53a7b6),
        f64::from_bits(0x3f88c29f2e18e39b),
        f64::from_bits(0x3f1d524179a7f246),
    ],
};
const REVERSED: Coeffs = {
    let [a, b, c, d, e, f] = DIRECT.n;
    let [g, h, i, j, k, l, m] = DIRECT.d;
    Coeffs {
        n: [f, e, d, c, b, a],
        d: [m, l, k, j, i, h, g],
    }
};

// Use one step below the nearest binary64 1/pi in the rational path.
// Together with N(0) this resolves the closest rounding midpoints without
// exceptions. Recheck all binary32 inputs, fused and unfused, if changing
// the coefficients, evaluation order or placement of the scale factor.
const SCALE: f64 = f64::from_bits(0x3fd45f306dc9c882);

// N(z) and D(z) for z = x^2.
#[inline(always)]
fn ratio(z: f64, k: &Coeffs, fma: impl Fn(f64, f64, f64) -> f64) -> (f64, f64) {
    let z2 = z * z;
    let z4 = z2 * z2;
    let n0 = fma(z, k.n[1], k.n[0]);
    let n1 = fma(z, k.n[3], k.n[2]);
    let n2 = fma(z, k.n[5], k.n[4]);
    let num = fma(z4, n2, fma(z2, n1, n0));
    let d0 = fma(z, k.d[1], k.d[0]);
    let d1 = fma(z, k.d[3], k.d[2]);
    let d2 = fma(z, k.d[5], k.d[4]);
    let den = fma(z4, fma(z2, k.d[6], d2), fma(z2, d1, d0));
    (num, den)
}

// For |x| >= 1 use atan(x) = copysign(pi/2,x) - atan(1/x).
// With z = x^2, (1/x) N(1/z)/D(1/z) = x N_rev(z)/D_rev(z).
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn rational(x: f32, scale: f64, half: f64, fma: impl Fn(f64, f64, f64) -> f64) -> f32 {
    let a = x as f64;
    let factor = a * scale;
    // With fixed addresses the coefficient loads can start before
    // the comparison finishes.
    if x.abs().to_bits() >= 0x3f80_0000 {
        let (num, den) = ratio(a * a, &REVERSED, fma);
        (half.copysign(a) - factor * num / den) as f32
    } else {
        let (num, den) = ratio(a * a, &DIRECT, fma);
        (factor * num / den) as f32
    }
}

#[cfg(target_arch = "aarch64")]
#[repr(align(64))]
struct Row {
    k: Coeffs,
    scale: f64,
    // The offsets for x > 0 and for x < 0.
    offset: [f64; 2],
}

// The same reduction without a branch. Select a row, load its coefficients
// in pairs and divide first, so that one fused step applies the scale and
// the offset and |x| < 1 does not wait for a separate subtraction.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn rational_row<const SCALED: bool>(x: f32) -> f32 {
    const fn rows(direct: f64, scale: f64, half: f64) -> [Row; 2] {
        [
            Row {
                k: DIRECT,
                scale: direct,
                offset: [0.0, -0.0],
            },
            Row {
                k: REVERSED,
                scale: -scale,
                offset: [half, -half],
            },
        ]
    }
    // One step above 1 resolves the closest midpoint, near x = 0.00385, in
    // this order of operations.
    static RADIANS: [Row; 2] = rows(1.0 + f64::EPSILON, 1.0, FRAC_PI_2);
    static HALF_TURNS: [Row; 2] = rows(SCALE, SCALE, 0.5);
    let table = if SCALED { &HALF_TURNS } else { &RADIANS };
    let inverse = x.abs().to_bits() >= 0x3f80_0000;
    let row = crate::common::opaque_ref(&table[inverse as usize]);
    let a = x as f64;
    let (num, den) = ratio(a * a, &row.k, f64::mul_add);
    let offset = row.offset[x.is_sign_negative() as usize];
    f64::mul_add(a * row.scale, num / den, offset) as f32
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn fused(x: f32, scale: f64, half: f64) -> f32 {
    rational(x, scale, half, f64::mul_add)
}

#[inline(always)]
pub(super) fn atanf_impl<const SCALED: bool>(x: f32) -> f32 {
    const SMALL: u32 = 0x3900_0000; // 2^-13
    const LARGE: u32 = 0x4c80_0000; // 2^26
    let half = if SCALED { 0.5 } else { FRAC_PI_2 };
    let u = x.abs().to_bits();
    if u.wrapping_sub(SMALL) >= LARGE - SMALL {
        if u >= LARGE {
            // The distance to pi/2 is less than 1/|x|. At 2^26 both
            // limits already round to their binary32 endpoints.
            if x.is_nan() {
                return x + x;
            }
            return (half as f32).copysign(x);
        }
        // Here |atan(x) - x| <= |x|^3/3. The scaled result still needs
        // the cubic term. Keep the sign even when it rounds to zero.
        if !SCALED {
            return x;
        }
        let a = x as f64;
        return (a * f_fmla(a * a, -FRAC_1_PI / 3.0, FRAC_1_PI)) as f32;
    }

    #[cfg(target_arch = "aarch64")]
    {
        rational_row::<SCALED>(x)
    }
    #[cfg(not(target_arch = "aarch64"))]
    let scale = if SCALED { SCALE } else { 1.0 };
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        // Passing the scale and endpoint lets both functions share a single
        // dispatch and one copy of each arithmetic path.
        static EXECUTOR: OnceLock<unsafe fn(f32, f64, f64) -> f32> = OnceLock::new();
        let fun = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                fused
            } else {
                |x, scale, half| rational(x, scale, half, f_fmla)
            }
        });
        // SAFETY: fused is selected only after checking both features.
        unsafe { fun(x, scale, half) }
    }
    #[cfg(not(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            not(target_feature = "fma")
        ),
        target_arch = "aarch64"
    )))]
    {
        rational(x, scale, half, f_fmla)
    }
}

/// Computes the inverse tangent in radians, rounded to nearest.
///
/// Maximum error 0.5 ULP.
#[inline]
pub fn f_atanf(x: f32) -> f32 {
    atanf_impl::<false>(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f_atanpif;

    #[test]
    fn rounded_values() {
        // MPFR at 24 bits, including subnormal rounding. Check both signs
        // at branch boundaries and on inputs close to rounding midpoints.
        // Each row contains the input, atan(x) and atan(x)/pi.
        for (u, rad, scaled) in [
            (0x00000000, 0x00000000, 0x00000000),
            (0x00000001, 0x00000001, 0x00000000),
            (0x00000002, 0x00000002, 0x00000001),
            (0x007fffff, 0x007fffff, 0x0028be61),
            (0x00800000, 0x00800000, 0x0028be61),
            (0x01a332e9, 0x01a332e9, 0x00cfca90),
            (0x38ffffff, 0x38ffffff, 0x3822f983),
            (0x39000000, 0x39000000, 0x3822f983),
            (0x39050b0d, 0x39050b0d, 0x38296554),
            (0x39b89ba2, 0x39b89ba2, 0x38eb0cd5),
            (0x39b89ba3, 0x39b89ba2, 0x38eb0cd6),
            (0x3d8d6b23, 0x3d8d31c3, 0x3cb3c636),
            (0x3f693531, 0x3f3d24bc, 0x3e70d331),
            (0x3f7fffff, 0x3f490fda, 0x3e7fffff),
            (0x3f800000, 0x3f490fdb, 0x3e800000),
            (0x3f800001, 0x3f490fdc, 0x3e800001),
            (0x3fa267dd, 0x3f67402f, 0x3e933802),
            (0x3fc00000, 0x3f7b985f, 0x3ea02ba4),
            (0x40000000, 0x3f8db70d, 0x3eb46fec),
            (0x40a00000, 0x3fafcb99, 0x3edfd45c),
            (0x4ba2f983, 0x3fc90fda, 0x3effffff),
            (0x4ba2f984, 0x3fc90fda, 0x3f000000),
            (0x4c700517, 0x3fc90fda, 0x3f000000),
            (0x4c700518, 0x3fc90fdb, 0x3f000000),
            (0x4c7fffff, 0x3fc90fdb, 0x3f000000),
            (0x4c800000, 0x3fc90fdb, 0x3f000000),
            (0x7f7fffff, 0x3fc90fdb, 0x3f000000),
            (0x7f800000, 0x3fc90fdb, 0x3f000000),
        ] {
            for sign in [0, 0x8000_0000] {
                let x = f32::from_bits(u | sign);
                assert_eq!(f_atanf(x).to_bits(), rad | sign, "atan({x:?})");
                assert_eq!(f_atanpif(x).to_bits(), scaled | sign, "atanpi({x:?})");
            }
        }
    }

    #[test]
    fn nan_inputs() {
        for x in [f32::NAN, f32::from_bits(0xff80_0001)] {
            assert!(f_atanf(x).is_nan());
            assert!(f_atanpif(x).is_nan());
        }
    }
}
