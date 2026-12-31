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

use crate::double_double::DoubleDouble;
use crate::exponents::{ExpfBackend, GenericExpfBackend};
use crate::hyperbolic::acosh_dyadic;
use crate::hyperbolic::hyp_core::{div_residual, log_w, log_w_fast};
use crate::logs::log_fast;

/// (acosh(1 + z)/sqrt(2z) - 1 + z/12)/z^2 for 0 < z <= 2^-6, relative error 2^-54.6
/// (Sollya); the value is below 0.01875.
static ACOSH_R: crate::common::Opq<[f64; 7]> = crate::common::Opq([
    f64::from_bits(0x3f93333333333333),
    f64::from_bits(0xbf76db6db6db681b),
    f64::from_bits(0x3f5f1c71c6ef7869),
    f64::from_bits(0xbf46e8b9e12a696c),
    f64::from_bits(0x3f31c4ab6b5cf2ce),
    f64::from_bits(0xbf1c6506b84cbfb2),
    f64::from_bits(0x3efe84a0bb52c969),
]);

#[cold]
#[inline(never)]
fn acosh_hard(x: f64) -> f64 {
    acosh_dyadic(x)
}

/// x <= 1, +inf and NaN.
#[cold]
#[inline(never)]
fn acosh_special(x: f64) -> f64 {
    if x == 1.0 {
        return 0.0;
    }
    if x.is_nan() || x == f64::INFINITY {
        return x + x;
    }
    f64::NAN
}

/// (acosh(1 + z)/sqrt(2z) - 1)/z for 0 < z <= 1/8, relative error 2^-54 (Sollya); the
/// value lies in [-0.0834, -0.0807].
static ACOSH_P: crate::common::Opq<[f64; 9]> = crate::common::Opq([
    f64::from_bits(0xbfb5555555555555),
    f64::from_bits(0x3f933333333330d5),
    f64::from_bits(0xbf76db6db6d6723b),
    f64::from_bits(0x3f5f1c71c24eb9b2),
    f64::from_bits(0xbf46e8b8eb1a4400),
    f64::from_bits(0x3f31c4b9f743153e),
    f64::from_bits(0xbf1c900b7e5ec467),
    f64::from_bits(0x3f071ca83be4df21),
    f64::from_bits(0xbeeefe7d94b76e3e),
]);

/// acosh for 1 < x < 9/8: x = 1 + z exactly, acosh(x) = sqrt(2z)*(1 + z*P(z)) =
/// sh + (sl + sh*z*P(z)) with sqrt(2z) = sh + sl, in plain double: the correction
/// term ds is below sh/96.
/// None for a failed rounding test with z > 2^-6, which goes on to the logarithm.
#[inline(always)]
fn acosh_near1<B: ExpfBackend>(x: f64, bk: &B) -> Option<f64> {
    let k = crate::common::opaque_consts(&ACOSH_P);
    let z = x - 1.0;
    let tz = 2.0 * z;
    // 1/(2sh) = sh/(4z), with the division alongside the square root
    let iz = 0.25 / z;
    let sh = tz.sqrt();
    // sl = (2z - sh^2)/(2sh) within 2^-104.4 sh, the next term below 2^-105 sh
    let sl = div_residual(tz, sh, sh, bk) * (sh * iz);
    let z2 = z * z;
    let z4 = z2 * z2;
    let p = bk.fma(
        z4,
        bk.fma(
            z4,
            k[8],
            bk.fma(z2, bk.fma(z, k[7], k[6]), bk.fma(z, k[5], k[4])),
        ),
        bk.fma(z2, bk.fma(z, k[3], k[2]), bk.fma(z, k[1], k[0])),
    );
    let ds = bk.fma(sh * z, p, sl);
    // Relative to ds: P itself 2^-54, its evaluation 2.1*2^-53, the roundings of sh*z,
    // ds and ds -+ e 3*2^-53, below 2^-50.8; sl and the square root below 2^-103.9 sh.
    let e = bk.fma(
        ds.abs(),
        f64::from_bits(0x3cd6a09e667f3bcd),      // 2^-50.5
        f64::from_bits(0x3970000000000000) * sh, // 2^-104
    );
    let ub = sh + (ds + e);
    let lb = sh + (ds - e);
    if ub == lb {
        return Some(lb);
    }
    if z <= f64::from_bits(0x3f90000000000000) {
        return Some(acosh_near1_accurate(x));
    }
    None
}

/// Second stage for 1 < x <= 1 + 2^-6: acosh(x) = sqrt(2z)*(1 - z/12 + z^2*R(z)) in
/// double-double, then the dyadic evaluation.
#[cold]
#[inline(never)]
fn acosh_near1_accurate(x: f64) -> f64 {
    let bk = GenericExpfBackend {};
    let bk = &bk;
    let k = crate::common::opaque_consts(&ACOSH_R);
    let z = x - 1.0;
    let tz = 2.0 * z;
    let sh = tz.sqrt();
    // sqrt(2z) = sh + sl, sl = (2z - sh^2)/(2sh) within 2^-104.5 sh, the next term
    // below 2^-105 sh
    let sl = div_residual(tz, sh, sh, bk) / (2.0 * sh);
    let z2 = z * z;
    let z4 = z2 * z2;
    let r = bk.fma(
        z4,
        bk.fma(z2, k[6], bk.fma(z, k[5], k[4])),
        bk.fma(z2, bk.fma(z, k[3], k[2]), bk.fma(z, k[1], k[0])),
    );
    // -1/12 = -85/1024 - 1/3072: z has at most 46 significant bits, so th = -85z/1024 is
    // exact, and -z/3072 = z*c1m within 2^-118 z
    const C1M: DoubleDouble = DoubleDouble::from_bit_pair((0xbbd5555555555555, 0xbf35555555555555));
    let th = z * f64::from_bits(0xbfb5400000000000);
    let fl = bk.fma(z, C1M.hi, bk.fma(z, C1M.lo, z2 * r));
    // (sh + sl)*(1 + th + fl) = sh + sh*th + sh*fl + sl*(1 + th) + sl*fl, where sh*th is
    // exact, |sh*th| < sh/2^9.5 (a fast two-sum) and sl*fl is left out
    let p = bk.exact_mult(sh, th);
    let rh = sh + p.hi;
    let rerr = (sh - rh) + p.hi;
    let rl = rerr + (p.lo + bk.fma(sh, fl, sl * (1.0 + th)));
    // Relative to sh, with |fl| < 0.0193 z^2 + 2^-11.58 z: the evaluation of R 1.4, the
    // roundings of z^2, z^2*r, the inner fma, fl, sh*fl, the two last sums and rl -+ e
    // 8, and sl*fl 1, in units of 2^-58.7 z^2: below 2^-55.3 z^2; the linear part of
    // the last five roundings 5*2^-64.58 z; R itself 2^-60.3 z^2; the small terms, sl
    // and the sqrt below 2^-103.2.
    let e = sh
        * bk.fma(
            z,
            bk.fma(
                z,
                f64::from_bits(0x3c86a09e667f3bcd), // 2^-54.5
                f64::from_bits(0x3c16a09e667f3bcd), // 2^-61.5
            ),
            f64::from_bits(0x39a0000000000000), // 2^-101
        );
    let ub = rh + (rl + e);
    let lb = rh + (rl - e);
    if ub == lb {
        return lb;
    }
    acosh_hard(x)
}

/// acosh(x) = log(w), w = x + sqrt(s), s = (x - 1)(x + 1), as w = wh*(1 + c) for
/// 1 < x < 2^26. x - 1 is exact and x + 1 = ph + pl (a fast two-sum), so s = sh + sl
/// with sl within 2^-105 sh; sqrt(s) = rh + d/(2rh) with d = s - rh^2, the next term
/// below 2^-105 rh; w = wh + werr + d/(2rh) with x > rh (a fast two-sum), so
/// c = (2rh*werr + d)/(2rh*wh), |c| < 2^-51.7, within 2^-101.
#[inline(always)]
fn acosh_arg<B: ExpfBackend>(x: f64, bk: &B) -> (f64, f64) {
    let z = x - 1.0;
    let ph = x + 1.0;
    let pl = (x - ph) + 1.0;
    let p = bk.exact_mult(z, ph);
    let sh = p.hi;
    let sl = bk.fma(z, pl, p.lo);
    let rh = sh.sqrt();
    let d = div_residual(sh, rh, rh, bk) + sl;
    let wh = x + rh;
    let werr = (x - wh) + rh;
    let t = 2.0 * rh;
    (wh, bk.fma(t, werr, d) / (t * wh))
}

/// Second stage for x > 1 + 2^-6: `log_core` (2^-72 instead of 2^-64), then the dyadic
/// evaluation.
#[cold]
#[inline(never)]
fn acosh_accurate(x: f64) -> f64 {
    let bk = GenericExpfBackend {};
    let (h, l, e) = if x < f64::from_bits(0x4190000000000000) {
        let (wh, c) = acosh_arg(x, &bk);
        log_w(wh, c, 1023, &bk)
    } else {
        // x >= 2^26: acosh(x) = log(2x) - 1/(4x^2) - 3/(32x^4) - ..., the third term
        // below 2^-107; c = 1/(4x^2) < 2^-54 within 2^-105, as log_w wants
        let c = 0.5 / x;
        log_w(x, -(c * c), 1022, &bk)
    };
    let ub = h + (l + e);
    let lb = h + (l - e);
    if ub == lb {
        return lb;
    }
    acosh_hard(x)
}

#[inline(always)]
fn acosh_gen<B: ExpfBackend>(x: f64, bk: &B) -> f64 {
    let ix = x.to_bits();
    // negative numbers have the sign bit set
    if ix <= 0x3ff0000000000000 || ix >= 0x7ff0000000000000 {
        return acosh_special(x);
    }
    if ix < 0x3ff2000000000000 {
        if let Some(r) = acosh_near1(x, bk) {
            return r;
        }
    }
    let (h, l, e) = if ix < 0x4060000000000000 {
        // 1 + 2^-6 < x < 128
        let (wh, c) = acosh_arg(x, bk);
        log_w_fast(wh, c, 1023, bk)
    } else if ix < 0x4220000000000000 {
        // 128 <= x < 2^35: acosh(x) = log(2x) + c, c = -(u/4 + 3u^2/32 + 5u^3/96 +
        // 35u^4/1024) with u = 1/x^2 <= 2^-14, the next term below 2^-75. u is within
        // 2^-52 relative and |c| < 2^-16 within 2^-51 relative; with the rounding of
        // p + c, within 2^-66.3.
        static OPQ_S: crate::common::Opq<[f64; 2]> = crate::common::Opq([
            f64::from_bits(0xbfa1800000000000), // -35/1024
            f64::from_bits(0xbfaaaaaaaaaaaaab), // -5/96
        ]);
        let k = crate::common::opaque_consts(&OPQ_S);
        let u = 1.0 / (x * x);
        let c = u * bk.fma(u, bk.fma(u, bk.fma(u, k[0], k[1]), -0.09375), -0.25);
        let (h, p, u2) = log_fast(ix, 1022, bk);
        let e = bk.fma(
            u2,
            f64::from_bits(0x3cd6a09e667f3bcd), // 2^-49.5
            f64::from_bits(0x3bd0000000000000), // 2^-66
        );
        (h, p + c, e)
    } else {
        // x >= 2^35: acosh(x) = log(2x) - 1/(4x^2) - ..., the second term below 2^-72 is
        // left out
        let (h, p, u2) = log_fast(ix, 1022, bk);
        let e = bk.fma(
            u2,
            f64::from_bits(0x3cd6a09e667f3bcd), // 2^-49.5
            f64::from_bits(0x3b80000000000000), // 2^-71
        );
        (h, p, e)
    };
    let ub = h + (l + e);
    let lb = h + (l - e);
    if ub == lb {
        return lb;
    }
    acosh_accurate(x)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn acosh_fma_impl(x: f64) -> f64 {
    use crate::exponents::FmaBackend;
    acosh_gen(x, &FmaBackend {})
}

/// Hyperbolic arc cosine
///
/// Correctly rounded (to nearest).
pub fn f_acosh(x: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        acosh_gen(x, &GenericExpfBackend {})
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                acosh_fma_impl
            } else {
                fn def_acosh(x: f64) -> f64 {
                    acosh_gen(x, &GenericExpfBackend {})
                }
                def_acosh
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f_acosh() {
        assert_eq!(f_acosh(1.52), 0.9801016289951905);
        assert_eq!(f_acosh(1.86), 1.2320677765479648);
        assert_eq!(f_acosh(4.52), 2.189191592518765);
        assert_eq!(f_acosh(1.0), 0.0);
        assert!(f_acosh(0.5).is_nan());
        assert!(f_acosh(-1.0).is_nan());
        assert_eq!(f_acosh(f64::INFINITY), f64::INFINITY);
        assert!(f_acosh(f64::NAN).is_nan());
    }
}
