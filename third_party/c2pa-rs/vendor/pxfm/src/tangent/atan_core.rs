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

//! Shared binary64 atan and atanpi implementation.
//!
//! Reduce |x| to a small residual r by subtracting the angle of a nearby
//! four-bit number c. The table index and c come from the same rounding.
//! The fast path uses a single division. If its error interval crosses a
//! rounding boundary, keep the reduction and evaluate the series more
//! accurately. Only a remaining ambiguity needs a midpoint comparison.
//!
//! The SCALED specialization computes atanpi. Keep both parts of the
//! angle through the multiplication by 1/pi so that it rounds only once.

use crate::common::{Al16, Opq, opaque_consts};
use crate::double_double::DoubleDouble;
use crate::exponents::{ExpfBackend, GenericExpfBackend};

// The f32 residual gives 77 significant bits in 12 bytes. For each i in
// 0..96 the two fields are the bits of hi and lo, generated at 300 bits
// with mpmath and rounded to binary64 and binary32 respectively.
//   c = ldexp(8 + i % 8, i // 8 - 8)
//   v = atan(c)
//   hi = float(v)
//   lo = float32(v - hi)
#[repr(C, packed(4))]
struct Angle(u64, u32);

static ANGLES: Al16<[Angle; 96]> = Al16([
    Angle(0x3f9ffd55bba97625, 0xa1af6219),
    Angle(0x3fa1fe1a5c2ec497, 0x22443049),
    Angle(0x3fa3fd65f169c9d9, 0x21391854),
    Angle(0x3fa5fc89a5fa3b2d, 0x2215db9e),
    Angle(0x3fa7fb818430da2a, 0xa04377c8),
    Angle(0x3fa9fa49986984df, 0x22191484),
    Angle(0x3fabf8ddf139c444, 0xa244ff1a),
    Angle(0x3fadf73a9f9f1882, 0xa0928dae),
    Angle(0x3faff55bb72cfdea, 0xa1e49a6c),
    Angle(0x3fb1f86dbf082d59, 0xa204aee4),
    Angle(0x3fb3f59f0e7c559d, 0x22d62671),
    Angle(0x3fb5f2324fd2d7b2, 0x22c546d2),
    Angle(0x3fb7ee182602f10f, 0xa2e7db2a),
    Angle(0x3fb9e94153cfdcf1, 0x22d19971),
    Angle(0x3fbbe39ebe6f07c3, 0x22fbdc79),
    Angle(0x3fbddd21701eba6e, 0x22ca77fe),
    Angle(0x3fbfd5ba9aac2f6e, 0xa2669bb4),
    Angle(0x3fc1e1fafb043727, 0xa25a42c9),
    Angle(0x3fc3d6eee8c6626c, 0x2330d1d8),
    Angle(0x3fc5c9811e3ec26a, 0xa282a559),
    Angle(0x3fc7b97b4bce5b02, 0x229a3d86),
    Angle(0x3fc9a6a8e96c8626, 0x2267b00f),
    Angle(0x3fcb90d7529260a2, 0x210bd887),
    Angle(0x3fcd77d5df205736, 0x23632469),
    Angle(0x3fcf5b75f92c80dd, 0x23455b72),
    Angle(0x3fd18bf5a30bf178, 0x23186524),
    Angle(0x3fd362773707ebcc, 0xa34b1d2a),
    Angle(0x3fd530ad9951cd4a, 0xa312b324),
    Angle(0x3fd6f61941e4def1, 0xa3e31d57),
    Angle(0x3fd8b24d394a1b25, 0x23db685d),
    Angle(0x3fda64eec3cc23fd, 0xa3926f61),
    Angle(0x3fdc0db4c94ec9f0, 0xa3e60e74),
    Angle(0x3fddac670561bb4f, 0x23d15bf9),
    Angle(0x3fe0657e94db30d0, 0xa3eada4b),
    Angle(0x3fe1e00babdefeb4, 0xa2c946f9),
    Angle(0x3fe345f01cce37bb, 0x2408108a),
    Angle(0x3fe4978fa3269ee1, 0x23920cd4),
    Angle(0x3fe5d58987169b18, 0x23001472),
    Angle(0x3fe700a7c5784634, 0xa3c61a69),
    Angle(0x3fe819d0b7158a4d, 0xa3dfbb11),
    Angle(0x3fe921fb54442d18, 0x240d3132),
    Angle(0x3feb034f38649c88, 0xa45f446b),
    Angle(0x3fecac7c57846f9e, 0x2406d70a),
    Angle(0x3fee24dd44c855d1, 0x247bd631),
    Angle(0x3fef730bd281f69b, 0x23803c44),
    Angle(0x3ff04e67277a01d7, 0x23388aa5),
    Angle(0x3ff0d38f2c5ba09f, 0xa4de86e1),
    Angle(0x3ff14b1dd5f90ce1, 0xa39096ac),
    Angle(0x3ff1b6e192ebbe44, 0x24d8da33),
    Angle(0x3ff270ef55a53a25, 0xa4d3358d),
    Angle(0x3ff30b6d796a4da8, 0x24b12a66),
    Angle(0x3ff38d6a6ce13353, 0xa40963bf),
    Angle(0x3ff3fc176b7a8560, 0xa2220d1e),
    Angle(0x3ff45b54837351a0, 0x23cf2539),
    Angle(0x3ff4ae10fc6589a5, 0xa49d81f4),
    Angle(0x3ff4f68dea672617, 0x24c9a7d0),
    Angle(0x3ff5368c951e9cfd, 0xa4cb7a3d),
    Angle(0x3ff5a25052114e60, 0x23c61686),
    Angle(0x3ff5f97315254857, 0xa4188a8d),
    Angle(0x3ff6414d44094c7c, 0xa4e2fb05),
    Angle(0x3ff67d8863bc99bd, 0xa4cdbde9),
    Angle(0x3ff6b0bae830c070, 0xa4be8d5c),
    Angle(0x3ff6dcc57bb565fd, 0xa494e432),
    Angle(0x3ff7030cf9403197, 0xa3e5f0c5),
    Angle(0x3ff7249faa996a21, 0x24d4660f),
    Angle(0x3ff75cbad2a40bd5, 0x24905e45),
    Angle(0x3ff789bd2c160054, 0xa4fa2a82),
    Angle(0x3ff7aea38c1acbd1, 0x24c40ea4),
    Angle(0x3ff7cd6f6dc59db4, 0x24b4e0ff),
    Angle(0x3ff7e7862aa0157c, 0xa4ac64fb),
    Angle(0x3ff7fde80870c2a0, 0xa18046bb),
    Angle(0x3ff811518cde39a6, 0x23288ff4),
    Angle(0x3ff82250768ac529, 0xa2f3c64b),
    Angle(0x3ff83ea8edb40f72, 0x24d5d01d),
    Angle(0x3ff8555a2787981f, 0x23978473),
    Angle(0x3ff867ed918ab138, 0x23e503ca),
    Angle(0x3ff87769eb8e956b, 0x2337bbfe),
    Angle(0x3ff884855a158b25, 0x24a9ae77),
    Angle(0x3ff88fc218ace9db, 0x24ff107d),
    Angle(0x3ff8997fbb8b19c0, 0x24bb297a),
    Angle(0x3ff8a205fd558740, 0xa4981146),
    Angle(0x3ff8b03bb4c4d9c4, 0xa4288400),
    Angle(0x3ff8bb9a63718f45, 0xa1bcebbd),
    Angle(0x3ff8c4e82889748c, 0x2481e7f9),
    Angle(0x3ff8cca927cf0b3d, 0xa428b9fa),
    Angle(0x3ff8d338e42f92c4, 0xa49054ee),
    Angle(0x3ff8d8d8bf65316f, 0xa4931c28),
    Angle(0x3ff8ddb8ae2ed03e, 0xa4fdb7e4),
    Angle(0x3ff8e1fca98cb633, 0x23894cf7),
    Angle(0x3ff8e918b5bee36e, 0xa196cbd7),
    Angle(0x3ff8eec8cfd00665, 0x247c0148),
    Angle(0x3ff8f37034a61998, 0x24f6bb16),
    Angle(0x3ff8f7510eba96e6, 0x24864eaa),
    Angle(0x3ff8fa992da7733e, 0xa4c615e9),
    Angle(0x3ff8fd694acf36b0, 0x24c408db),
    Angle(0x3ff8ffd965e98ffa, 0x2412f2bb),
]);

const INV_PI: DoubleDouble = DoubleDouble::new(
    f64::from_bits(0xbc76b01ec5417056),
    core::f64::consts::FRAC_1_PI,
);

// Retain the product error and both cross terms. The omitted l * INV_PI.lo
// is bounded by 2^-53 |l|/pi and is included in the fast path bounds.
#[inline(always)]
fn scale_by_inv_pi<B: ExpfBackend>(h: f64, l: f64, b: &B) -> DoubleDouble {
    let v = b.exact_mult(h, INV_PI.hi);
    let lo = b.fma(h, INV_PI.lo, v.lo);
    DoubleDouble::new(b.fma(l, INV_PI.hi, lo), v.hi)
}

// For 0 <= x < 2^-54 write x = m * 2^(e-1074), including subnormals.
// In units of 2^(e-1077) every possible rounding midpoint is an integer.
// The consecutive continued fraction convergents of 8/pi
//   15486085235905811/6081371451248382, 30835862350241505/12109214828328101
// imply |8m/pi - k| > 2^-54 for any integer k and 0 < m < 2^53.
// The atan and asin corrections cost < 8m * 2^-108 / (3 pi) < 2^-55 in these
// units. Truncating 2^128/pi costs < 2^-72. Neither changes the floor.
#[inline(always)]
pub(crate) fn inv_pi_tiny(u: u64) -> f64 {
    let e = (u >> 52).saturating_sub(1);
    let m = (u - (e << 52)) as u128;
    let p = m * 0x517c_c1b7_2722_0a94 + ((m * 0xfe13_abe8_fa9a_6ee0) >> 64);
    let w = (p >> 61) as u64;
    // w = floor(8m/pi) has 54 or 55 bits for normal x. Decrease the
    // exponent by two or one, capped at the subnormal scale. Round on
    // the guard bit (no ties) and let a carry advance the exponent.
    let d = e.min(2 - (w >> 54));
    let sig = ((w >> (2 - d)) + 1) >> 1;
    f64::from_bits(((e - d) << 52) + sig)
}

// The stored angle is accurate to 2^-77 relative. Allow for the slight
// cancellation when adding atan(r), and for the error in the series.
const ANGLE_ERR: f64 = f64::from_bits(0x3b40_0000_0000_0000); // 2^-75

// The first omitted term is at most |r|^17/17 < 2^-84 |r|. The part
// starting at r^7 is smaller than 2^-32 |r|, so even 16 units of roundoff
// (16 * 2^-53) in this part cost less than 2^-81 |r|. Evaluate the r^3
// and r^5 terms in double-double.
#[cold]
#[inline(never)]
fn atan_dd(h: f64, l: f64, offset: DoubleDouble) -> DoubleDouble {
    let r = DoubleDouble::from_exact_add(h, l);
    let z = DoubleDouble::quick_mult(r, r);
    let z0 = z.hi;
    let p = 1.0 / 13.0 - z0 * (1.0 / 15.0);
    let p = -1.0 / 11.0 + z0 * p;
    let p = 1.0 / 9.0 + z0 * p;
    let p = -1.0 / 7.0 + z0 * p;
    // Split 1/5 and -1/3 into their nearest high and low parts.
    let c5 = DoubleDouble::from_bit_pair((0xbc6999999999999a, 0x3fc999999999999a));
    let c3 = DoubleDouble::from_bit_pair((0xbc75555555555555, 0xbfd5555555555555));
    let p = DoubleDouble::mul_f64_add(z, p, c5);
    let p = DoubleDouble::quick_mul_add(z, p, c3);
    let t = DoubleDouble::quick_mult(DoubleDouble::quick_mult(z, r), p);
    let v = DoubleDouble::fast_dd_add(r, t);
    let s = DoubleDouble::from_exact_add(offset.hi, v.hi);
    let w = (s.lo + offset.lo) + v.lo;
    DoubleDouble::new(w, s.hi)
}

#[cold]
fn refine<const SCALED: bool>(x: f64, h: f64, l: f64, offset: DoubleDouble) -> f64 {
    let mut v = atan_dd(h, l, offset);
    if SCALED {
        v = DoubleDouble::quick_mult(v, INV_PI);
    }
    let err = v.hi * ANGLE_ERR;
    let lo = v.hi + (v.lo - err);
    let hi = v.hi + (v.lo + err);
    if lo == hi {
        return lo.copysign(x);
    }
    super::atan_mp::atan_round(x.abs(), lo, SCALED).copysign(x)
}

static COEFFS: Opq<[f64; 9]> = Opq([
    -1.0 / 3.0,
    1.0 / 5.0,
    -1.0 / 7.0,
    1.0 / 9.0,
    -1.0 / 11.0,
    f64::from_bits(0x3c30_0000_0000_0000), // 2^-60
    ANGLE_ERR,
    core::f64::consts::FRAC_PI_2,
    f64::from_bits(0x3c91_a626_3314_5c07), // pi/2 - FRAC_PI_2
]);

#[inline(always)]
fn tail<B: ExpfBackend>(z: f64, k: &[f64; 9], b: &B) -> f64 {
    let p = b.fma(z, k[1], k[0]);
    let q = b.fma(z, b.fma(z, k[4], k[3]), k[2]);
    b.fma(z * z, q, p)
}

#[inline(always)]
pub(super) fn atan_fast<B: ExpfBackend, const SCALED: bool>(x: f64, b: &B) -> f64 {
    let a = x.abs();
    let u = a.to_bits();
    let k = opaque_consts(&COEFFS);
    if u < 0x3fa0_0000_0000_0000 {
        // For |x| < 1/32, use the series directly.
        if SCALED {
            if u < 0x3c90_0000_0000_0000 {
                return inv_pi_tiny(u).copysign(x);
            }
        } else if u < 0x3e40_0000_0000_0000 {
            // Below 2^-27 the correction is at most |x|^3/3, smaller
            // than half the distance to the next float toward zero.
            return x;
        }
        // atan(x) - x = x^3 P(x^2) up to |x|^13/13. This costs < 2
        // units of roundoff relative to the correction, its evaluation
        // < 7 more. Enclose it with 16 units including the last rounding.
        let z = x * x;
        let p = z * x * tail(z, k, b);
        let (left, right) = if SCALED {
            // Dividing the error by pi leaves room for rounding the
            // low product. Allow 2^-96 |x| for the split reciprocal
            // and the second-order errors when p is negligible.
            let v = scale_by_inv_pi(x, p, b);
            let err = b.fma(
                p.abs(),
                f64::from_bits(0x3cd0_0000_0000_0000),
                a * f64::from_bits(0x39f0_0000_0000_0000),
            );
            (v.hi + (v.lo - err), v.hi + (v.lo + err))
        } else {
            let err = f64::from_bits(0x3ce0_0000_0000_0000); // 2^-49
            (x + b.fma(p, err, p), x + b.fma(-p, err, p))
        };
        if left == right {
            return left;
        }
        return refine::<SCALED>(x, a, 0.0, DoubleDouble::new(0.0, 0.0));
    }

    // Round a to four significant bits, ties up. The first center is
    // 2^-5 (biased exponent 1018), the last is 120. The switch to the
    // reciprocal reduction is at 124.
    let (h, l, offset);
    let grid = (u + (1 << 48)) >> 49;
    let i = (grid - 1018 * 8) as usize;
    if i < ANGLES.0.len() {
        // atan(a) = atan(c) + atan(r), r = (a-c)/(1+ac).
        // With t the binade lower bound, |a-c| <= t/16 and a,c >= t,
        // hence |r| <= t/(16(1+t^2)) <= 1/32. Sterbenz gives a-c exactly.
        let c = f64::from_bits(grid << 49);
        let n = a - c;
        // d + dl = 1 + ac. Since 1 <= d < 2^14, 1-d is exact.
        // Without FMA recover both the product and the addition errors.
        let (d, dl) = if B::HAS_FMA {
            let d = b.fma(c, a, 1.0);
            (d, b.fma(c, a, 1.0 - d))
        } else {
            let p = b.exact_mult(c, a);
            let d = 1.0 + p.hi;
            (d, ((1.0 - d) + p.hi) + p.lo)
        };
        // Reuse one reciprocal for the quotient and its correction
        // (n - h*d - h*dl)/d. Each term of the residual is O(2^-53 n),
        // so h + l is accurate to better than 2^-99 relative.
        let inv = 1.0 / d;
        h = n * inv;
        let e = if B::HAS_FMA {
            b.fma(-d, h, n)
        } else {
            let p = b.exact_mult(d, h);
            (n - p.hi) - p.lo
        };
        l = b.fma(-dl, h, e) * inv;
        let Angle(hi, lo) = ANGLES.0[i];
        offset = DoubleDouble::new(f32::from_bits(lo) as f64, f64::from_bits(hi));
    } else {
        // atan(a) = pi/2 - atan(1/a). For a >= 2^53 the correction
        // is below half an ulp and pi/2 is above its rounded value.
        // For atanpi the distance from 0.5 to the lower midpoint is
        // 2^-55, greater than 2^-54 / pi.
        let (half, cutoff) = if SCALED {
            (0.5, 0x4350_0000_0000_0000)
        } else {
            (k[7], 0x4340_0000_0000_0000)
        };
        if u >= cutoff {
            return if x.is_nan() { x + x } else { half.copysign(x) };
        }
        h = -1.0 / a;
        // Here |h| <= 1/124 and the degree-seven remainder |h|^9/9
        // is below 2^-58 |h|. Eight units of roundoff cover the division,
        // polynomial, sums and low part of pi/2 (smaller than |h|).
        let z = h * h;
        let p = b.fma(z, b.fma(z, k[2], k[1]), k[0]);
        let t = if SCALED {
            (h * INV_PI.hi) * b.fma(z, p, 1.0)
        } else {
            b.fma(z * h, p, k[8]) + h
        };
        let err = f64::from_bits(0x3cd0_0000_0000_0000); // 2^-50
        let d = if SCALED { t } else { h };
        let lo = half + b.fma(d, err, t);
        let hi = half + b.fma(-d, err, t);
        if hi == lo {
            return lo.copysign(x);
        }
        // Near a midpoint, recover the division residual and join the
        // table path with pi/2 as the offset.
        l = h * b.dd_fma(h, a, 1.0);
        offset = DoubleDouble::new(k[8], k[7]);
    }

    // |offset.hi| > |h|, so the two-sum is exact. With u = 2^-53,
    // |l| <= 4.1 u |h| even with separate multiply and add. Using l in
    // place of atan(h+l) - atan(h) costs <= 4.1 u |h|^3. The polynomial
    // and final additions cost < 8 u |h|^3/3 + O(u^2) and the remainder
    // |h|^13/13 < 0.62 u |h|^3. Together these fit in 2^-60 |h| plus
    // 2^-75 for the table residual and O(u^2) terms.
    let s = DoubleDouble::from_exact_add(offset.hi, h);
    let z = h * h;
    let t = b.fma(z * h, tail(z, k, b), (s.lo + offset.lo) + l);
    let (v, err) = if SCALED {
        // Scaling divides the bound by pi. Half the original bound
        // covers this plus rounding t/pi and adding the low parts.
        (
            scale_by_inv_pi(s.hi, t, b),
            b.fma(
                h.abs(),
                f64::from_bits(0x3c20_0000_0000_0000),
                f64::from_bits(0x3b30_0000_0000_0000),
            ),
        )
    } else {
        (DoubleDouble::new(t, s.hi), b.fma(h.abs(), k[5], k[6]))
    };
    let hi = v.hi + (v.lo + err);
    let lo = v.hi + (v.lo - err);
    if hi == lo {
        return lo.copysign(x);
    }
    refine::<SCALED>(x, h, l, offset)
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn atan_fma<const SCALED: bool>(x: f64) -> f64 {
    atan_fast::<_, SCALED>(x, &crate::exponents::FmaBackend {})
}

#[inline(always)]
pub(super) fn atan_impl<const SCALED: bool>(x: f64) -> f64 {
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        atan_fast::<_, SCALED>(x, &GenericExpfBackend {})
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        // Statics in a generic function are shared by its specializations.
        static ATAN: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        static ATANPI: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let executor = if SCALED { &ATANPI } else { &ATAN };
        let q = executor.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                atan_fma::<SCALED>
            } else {
                |x| atan_fast::<_, SCALED>(x, &GenericExpfBackend {})
            }
        });
        // SAFETY: The FMA implementation is selected only after checking both features.
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use crate::{f_atan, f_atan2, f_atan2pi, f_atanpi};

    #[test]
    fn reduction_boundaries() {
        // The independent atan2 reduction uses a uniform grid on [0,1].
        // Check each table center and switch, and their immediate neighbors.
        let check = |bits: u64| {
            for u in bits - 1..=bits + 1 {
                let x = f64::from_bits(u);
                assert_eq!(f_atan(x), f_atan2(x, 1.0), "atan({x:e})");
                assert_eq!(f_atanpi(x), f_atan2pi(x, 1.0), "atanpi({x:e})");
            }
        };
        for i in 0..96 {
            let center = (1018 * 8 + i) << 49;
            check(center);
            check(center + (1 << 48));
        }
        check(0x3c90_0000_0000_0000);
        check(0x3e40_0000_0000_0000);
        check(0x4340_0000_0000_0000);
        check(0x4350_0000_0000_0000);
    }
}
