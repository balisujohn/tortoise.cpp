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

//! Shared binary32 atan2 and atan2pi. Choose a nearby direction using
//! the exponents and significands of the inputs. A cross product divided
//! by a dot product gives the tangent of the remaining small angle.
//! Evaluate the polynomial in binary64. If the result is too close
//! to a binary32 midpoint, compare the exact angle directly
//! against that midpoint with [atan2f_round].

use super::atan_mp::atan2f_round;
use crate::common::{Al64, Opq, f_fmla, opaque_consts};

#[derive(Clone, Copy)]
struct Center {
    c: f64,
    s: f64,
    radians: f64,
    half_turns: f64,
}

const fn center(c: f64, s: f64, radians: u64, half_turns: u64) -> Center {
    Center {
        c,
        s,
        radians: f64::from_bits(radians),
        half_turns: f64::from_bits(half_turns),
    }
}

// The last two fields are atan2(s,c) and atan2(s,c)/pi, rounded
// independently to binary64 from 300-bit values. The second half
// reflects the directions in the y axis. Handle the sign of y last.
static CENTERS: Al64<[Center; 16]> = Al64([
    center(1.0, 0.0, 0x0000000000000000, 0x0000000000000000),
    center(1.0, 0.1875, 0x3fc7b97b4bce5b02, 0x3fae34ff3a10b9cc),
    center(1.0, 0.375, 0x3fd6f61941e4def1, 0x3fbd3c3a482f3ab5),
    center(1.0, 0.71875, 0x3fe3f13fb89e96f4, 0x3fc964346db496e2),
    center(0.71875, 1.0, 0x3fee52b6efe9c33c, 0x3fd34de5c925b48f),
    center(0.375, 1.0, 0x3ff3647503caf55c, 0x3fd8b0f16df43153),
    center(0.1875, 1.0, 0x3ff62acbeaca61b8, 0x3fdc396018bde8c7),
    center(0.0, 1.0, 0x3ff921fb54442d18, 0x3fe0000000000000),
    center(-1.0, 0.0, 0x400921fb54442d18, 0x3ff0000000000000),
    center(-1.0, 0.1875, 0x4007a6639f874768, 0x3fee1cb00c5ef463),
    center(-1.0, 0.375, 0x400643382c07913a, 0x3fec5878b6fa18a9),
    center(-1.0, 0.71875, 0x400425ab661c875b, 0x3fe9a6f2e492da47),
    center(-0.71875, 1.0, 0x40018d4d9849bc49, 0x3fe6590d1b6d25b9),
    center(-0.375, 1.0, 0x3ffedf81a4bd64d4, 0x3fe3a7874905e757),
    center(-0.1875, 1.0, 0x3ffc192abdbdf879, 0x3fe1e34ff3a10b9d),
    center(0.0, 1.0, 0x3ff921fb54442d18, 0x3fe0000000000000),
]);

// Interpolate g(z) = (atan(sqrt(z))/sqrt(z) - 1)/z at six Chebyshev
// nodes in [0, 1/36]. Generate both sets with mpmath at 300 bits
//     p = chebyfit(g, [0, mpf(1)/36], 6)
//     coeffs = [1] + p[::-1]
// and divide by pi before rounding for the scaled version.
//
// g(z) = -integral_0^1 t^2/(1+zt^2) dt, so |g^(6)|/6! <= 1/15.
// The monic Chebyshev polynomial has norm 2/144^6 on this interval.
// The error in 1 + z*g(z) is at most 2/(36*15*144^6) < 4 * 2^-53.
static RADIAN_COEFFS: Opq<[f64; 7]> = Opq([
    f64::from_bits(0x3ff0000000000000),
    f64::from_bits(0xbfd555555555545b),
    f64::from_bits(0x3fc999999985c7d0),
    f64::from_bits(0xbfc2492471b65180),
    f64::from_bits(0x3fbc719fe164b20f),
    f64::from_bits(0xbfb73b1ab7782c9e),
    f64::from_bits(0x3fb255441607060c),
]);
static SCALED_COEFFS: Opq<[f64; 7]> = Opq([
    f64::from_bits(0x3fd45f306dc9c883),
    f64::from_bits(0xbfbb2995e7b7b4c5),
    f64::from_bits(0x3fb04c26be2e68bc),
    f64::from_bits(0xbfa748372f6d49d0),
    f64::from_bits(0x3fa21ba04b8a48d7),
    f64::from_bits(0xbf9d9416a4af575a),
    f64::from_bits(0x3f9757a6dd63e814),
]);

// Only the origin and non-finite inputs reach this branch.
#[cold]
fn special<const SCALED: bool>(y: f32, x: f32) -> f32 {
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    let quarters = if y.is_infinite() {
        if !x.is_infinite() {
            2.0
        } else if x.is_sign_negative() {
            3.0
        } else {
            1.0
        }
    } else if x.is_sign_negative() {
        4.0
    } else {
        0.0
    };
    let unit = if SCALED {
        0.25
    } else {
        core::f32::consts::FRAC_PI_4
    };
    (quarters * unit).copysign(y)
}

#[inline(always)]
fn atan2f_fast<const SCALED: bool>(y: f32, x: f32, fma: impl Fn(f64, f64, f64) -> f64) -> f32 {
    let ax = x.abs().to_bits();
    let ay = y.abs().to_bits();
    if ax.max(ay).wrapping_sub(1) >= 0x7f7f_ffff {
        return special::<SCALED>(y, x);
    }
    if ax == ay {
        let unit = if SCALED {
            0.25
        } else {
            core::f32::consts::FRAC_PI_4
        };
        let angle = if x.is_sign_negative() {
            3.0 * unit
        } else {
            unit
        };
        return angle.copysign(y);
    }

    // Widen before reading the exponent so even a binary32 subnormal
    // has an implicit leading bit. For positive operands the high bits
    // of the difference give floor(log2(|y/x|)). Subtracting the two
    // significands borrows one precisely when the ratio needs it.
    let fx = x as f64;
    let fy = y.abs() as f64;
    let delta = fy.to_bits() as i64 - fx.abs().to_bits() as i64;
    if delta.unsigned_abs() >= 124 << 52 {
        // Includes either axis. A correction <= 2^-124 cannot change
        // rounded pi/2 or pi, or their scaled values. Near +x the
        // result itself may be subnormal.
        if ay > ax {
            let half = if SCALED {
                0.5
            } else {
                core::f32::consts::FRAC_PI_2
            };
            return half.copysign(y);
        }
        if x.is_sign_negative() {
            let full = if SCALED { 1.0 } else { core::f32::consts::PI };
            return full.copysign(y);
        }
        let q = fy / fx;
        if !SCALED {
            // q approximates (N/D) * 2^k with N,D < 2^24. A binary32
            // midpoint M * 2^j has M < 2^25. Unless equal, their
            // relative separation is >= 1/(D*M+1) > 2^-49 for k >= j,
            // and >= 1/N otherwise. Moving down one binary64 step
            // therefore only breaks ties. atan(q) < q for q > 0.
            return (f64::from_bits(q.to_bits().saturating_sub(1)) as f32).copysign(y);
        }
        // The cubic correction is below 2^-248 relative. Allow eight
        // units of roundoff for division, 1/pi, product and endpoints.
        let t = q * core::f64::consts::FRAC_1_PI;
        let err = t * f64::from_bits(0x3cd0_0000_0000_0000);
        let lower = (t - err) as f32;
        let upper = (t + err) as f32;
        if lower == upper {
            return lower.copysign(y);
        }
        return atan2f_round(y, x, lower, true);
    }

    // For |y/x| below 1 the bins start at 0, 1/8, 1/4 and 1/2.
    // With center slopes 0, 6/32, 12/32 and 23/32, the maximum |r|
    // in each bin is 1/8, 8/131, 4/35 and 9/55 respectively. The
    // reciprocal bins have the same bounds. Thus |r| < 1/6.
    let j = ((delta >> 52).clamp(-4, 3) + 4) as usize;
    let i = j + 8 * x.is_sign_negative() as usize;
    let Center {
        c,
        s,
        radians,
        half_turns,
    } = CENTERS.0[i];

    // tan(theta - center) = cross / dot. Both are exact. The center
    // components are multiples of 1/32, the inputs have 24 bits, and
    // their exponents differ by at most 3 unless a component is zero.
    // A nonzero |r| is at least 2^-124, so even r^8 is normal.
    let r = fma(c, fy, -s * fx) / fma(c, fx, s * fy);
    let z = r * r;
    let k = opaque_consts(if SCALED {
        &SCALED_COEFFS
    } else {
        &RADIAN_COEFFS
    });
    let zz = z * z;
    let p = fma(z, k[1], k[0]);
    let q = fma(z, k[3], k[2]);
    let t = fma(z, k[5], k[4]);
    let v = fma(zz, k[6], t);
    let p = fma(zz * zz, v, fma(zz, q, p));
    let a = fma(r, p, if SCALED { half_turns } else { radians });

    // Let u = 2^-53. With the common scale factored out, the constant
    // term sees <= 4 roundings. The other terms have absolute sum
    // < 0.01 and see <= 20 each, even without FMA. Together with the
    // interpolation, division and final product this costs < 11u |r|.
    // Since |r| <= 1.01 theta and center <= 1.51 theta, the total is
    // < 16u relative, including the rounded center and final addition.
    //
    // Here |y/x| > 2^-124, so even the scaled result is normal in
    // binary32. The low 29 bits of a midpoint in binary64 equal 1 << 28.
    // Within 64 steps, back up 128 steps to get its lower neighbor
    // and compare against the midpoint.
    if a.to_bits().wrapping_sub(0x1000_0000 - 64) & 0x1fff_ffff <= 128 {
        let lower = f64::from_bits(a.to_bits() - 128) as f32;
        return atan2f_round(y, x, lower, SCALED);
    }
    (a as f32).copysign(y)
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn fused<const SCALED: bool>(y: f32, x: f32) -> f32 {
    atan2f_fast::<SCALED>(y, x, f64::mul_add)
}

#[inline(always)]
pub(super) fn atan2f_impl<const SCALED: bool>(y: f32, x: f32) -> f32 {
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        // A function-local static is shared by all specializations.
        static RADIAN: OnceLock<unsafe fn(f32, f32) -> f32> = OnceLock::new();
        static SCALED_PI: OnceLock<unsafe fn(f32, f32) -> f32> = OnceLock::new();
        let executor = if SCALED { &SCALED_PI } else { &RADIAN };
        let fun = executor.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                fused::<SCALED>
            } else {
                |y, x| atan2f_fast::<SCALED>(y, x, f_fmla)
            }
        });
        // SAFETY: fused is selected only after checking both features.
        unsafe { fun(y, x) }
    }
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        atan2f_fast::<SCALED>(y, x, f_fmla)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{f_atan2, f_atan2f, f_atan2pi, f_atan2pif};

    #[test]
    fn special_values() {
        let inf = f32::INFINITY;
        let tiny = f32::from_bits(1);
        // y, |x|, angle for +x and -x in multiples of pi/4.
        for (y, x, pos, neg) in [
            (0.0, 0.0, 0, 4),
            (0.0, tiny, 0, 4),
            (tiny, 0.0, 2, 2),
            (tiny, tiny, 1, 3),
            (0.0, inf, 0, 4),
            (1.0, inf, 0, 4),
            (inf, 0.0, 2, 2),
            (inf, 1.0, 2, 2),
            (inf, inf, 1, 3),
        ] {
            for (x, count) in [(x, pos), (-x, neg)] {
                for y in [y, -y] {
                    let rad = (count as f64 * core::f64::consts::FRAC_PI_4) as f32;
                    let scaled = count as f32 * 0.25;
                    assert_eq!(f_atan2f(y, x).to_bits(), rad.copysign(y).to_bits());
                    assert_eq!(f_atan2pif(y, x).to_bits(), scaled.copysign(y).to_bits());
                }
            }
        }
        for nan in [f32::NAN, f32::from_bits(0xff80_0001)] {
            for (y, x) in [(nan, inf), (1., nan), (nan, nan)] {
                assert!(f_atan2f(y, x).is_nan());
                assert!(f_atan2pif(y, x).is_nan());
            }
        }
    }

    #[test]
    fn reduction_boundaries() {
        // Check both sides of each table switch and each tiny-ratio
        // cutoff against the independent binary64 implementation.
        for exponent in [-124, -3, -2, -1, 0, 1, 2, 3, 124] {
            let bits = ((127 + exponent) as u32) << 23;
            for u in bits - 1..=bits + 1 {
                let a = f32::from_bits(u);
                for x in [1.0f32, -1.0] {
                    for y in [a, -a] {
                        let rad = f_atan2(y as f64, x as f64) as f32;
                        let scaled = f_atan2pi(y as f64, x as f64) as f32;
                        assert_eq!(f_atan2f(y, x), rad);
                        assert_eq!(f_atan2pif(y, x), scaled);
                        // Also exercise separately rounded products and sums.
                        assert_eq!(atan2f_fast::<false>(y, x, |a, b, c| a * b + c), rad);
                        assert_eq!(atan2f_fast::<true>(y, x, |a, b, c| a * b + c), scaled);
                    }
                }
            }
        }
    }
}
