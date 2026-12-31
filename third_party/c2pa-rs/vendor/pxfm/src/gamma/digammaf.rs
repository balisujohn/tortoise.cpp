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
use crate::common::f_fmla;
use crate::gamma::digamma::{digamma_core, digamma_row, digamma_row_1p};
use crate::gamma::digamma_tables::{DIGAMMA_POLY, DIGAMMA_ROOT_POLY};
use crate::gamma::lgamma_rf::lgamma_polyf;
use crate::gamma::tgammaf::round_f64_to_f32;
use crate::logs::simple_fast_log;
use crate::polyeval::f_polyeval6;
use crate::rounding::CpuFloor;
use crate::tangent::cotpif_core;

/// Asymptotic expansion for x >= 15:
///
/// digamma(x) = log(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - 1/(252x^6) + 1/(240x^8) - ...
///
/// With `half = 0.5` computes digamma(x) + 1/x = digamma(1 + x) instead.
#[inline(always)]
fn digamma_asymptoticf(x: f64, half: f64) -> f64 {
    let y = 1. / x;
    let y2 = y * y;
    static OPQ_K: crate::common::Opq<[f64; 6]> = crate::common::Opq([
        f64::from_bits(0xbfb5555555555555),
        f64::from_bits(0x3f81111111111111),
        f64::from_bits(0xbf70410410410410),
        f64::from_bits(0x3f71111111111111),
        f64::from_bits(0xbf7f07c1f07c1f08),
        f64::from_bits(0x3f95995995995996),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    // -B(2n)/(2n), n = 1..=6, the first omitted term is below 2^-58
    let p = f_polyeval6(
        y2, opq_k[0], opq_k[1], opq_k[2], opq_k[3], opq_k[4], opq_k[5],
    );
    f_fmla(y, f_fmla(y, p, half), simple_fast_log(x))
}

/// Computes digamma(x) in double precision with absolute error bound.
///
/// x is finite, not zero, not negative integer
#[inline(always)]
fn digammaf_fast(x: f32) -> (f64, f64) {
    const ERR_ABS: f64 = f64::from_bits(0x3d00000000000000); // 2^-47
    const ERR_REL: f64 = f64::from_bits(0x3cf0000000000000); // 2^-48
    let dx = x as f64;
    let ax = f64::from_bits(dx.to_bits() & 0x7fff_ffff_ffff_ffff);
    if ax < 0.03125 {
        // digamma(x) = digamma(1 + x) - 1/x for both signs
        let y = 1. / dx;
        let r = lgamma_polyf(dx, &DIGAMMA_POLY.0[0]) - y;
        return (r, f_fmla(ax.recip(), ERR_REL, ERR_ABS));
    }
    static OPQ_K: crate::common::Opq<[f64; 3]> = crate::common::Opq([
        f64::from_bits(0x3ff762d86356be3f), // x0 hi: positive zero of digamma (triple-double hi, mid, lo)
        f64::from_bits(0x3c9b86a722197829), // x0 mid: positive zero of digamma (triple-double hi, mid, lo)
        f64::from_bits(0x400921fb54442d18), // PI
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    if x > 0. {
        if x >= 16. {
            let r = digamma_asymptoticf(dx, -0.5);
            return (r, r * ERR_REL);
        }
        if x >= 1. {
            // x - x0 is exact, x0 = 1.4616321449683623 is the positive zero
            let th = dx - opq_k[0];
            if th.abs() < 0.015625 {
                // digamma(x0 + t) = t * q(t) to keep relative accuracy around the zero
                let t = th - opq_k[1];
                let r = t * lgamma_polyf(t, &DIGAMMA_ROOT_POLY);
                return (r, r.abs() * ERR_REL);
            }
            let (c, t, _) = digamma_row(dx);
            return (lgamma_polyf(t, c), ERR_ABS);
        }
        // digamma(x) = digamma(1 + x) - 1/x
        let i = (dx * 16. + 0.5) as usize;
        let t = dx - i as f64 * 0.0625;
        let y = 1. / dx;
        let r = lgamma_polyf(t, &DIGAMMA_POLY.0[i]) - y;
        return (r, f_fmla(y, ERR_REL, ERR_ABS));
    }
    // reflection: digamma(-a) = digamma(1 + a) + pi * cot(pi * a)
    let c = opq_k[2] * cotpif_core(ax);
    let b = if ax < 15. {
        let (c, t, _) = digamma_row_1p(ax);
        lgamma_polyf(t, c)
    } else {
        digamma_asymptoticf(ax, 0.5)
    };
    let ac = f64::from_bits(c.to_bits() & 0x7fff_ffff_ffff_ffff);
    (b + c, f_fmla(ac + b.abs(), ERR_REL, ERR_ABS))
}

#[cold]
#[inline(never)]
fn digammaf_accurate(x: f32) -> f32 {
    let (v, rem) = digamma_core(x as f64);
    round_f64_to_f32(v, rem)
}

/// Computes digamma(x)
///
/// ulp 0.5
pub fn f_digammaf(x: f32) -> f32 {
    let ax = x.to_bits() << 1;
    // filter out exceptional cases
    if ax >= 0xffu32 << 24 || ax == 0 {
        if ax == 0 {
            // digamma(x) ~ -1/x
            return f32::NEG_INFINITY.copysign(-x);
        }
        if x.is_nan() {
            return x + x;
        }
        return if x.is_sign_negative() { f32::NAN } else { x };
    }
    if x < 0. && x.cpu_floor() == x {
        // poles at negative integers
        return f32::NAN;
    }
    let (r, err) = digammaf_fast(x);
    let lb = (r - err) as f32;
    let ub = (r + err) as f32;
    if lb == ub {
        return lb;
    }
    digammaf_accurate(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_digamma() {
        assert_eq!(f_digammaf(-13.999000000012591), -996.9182);
        assert_eq!(f_digammaf(15.3796425), 2.700182);
        assert_eq!(f_digammaf(0.0005187988), -1928.1058);
        assert_eq!(f_digammaf(0.0019531252), -512.574);
        assert_eq!(f_digammaf(-96.353516), 6.1304626);
        assert_eq!(f_digammaf(-31.06964), 17.582127);
        assert_eq!(f_digammaf(-0.000000000000001191123), 839543830000000.);
        assert_eq!(f_digammaf(1.4616321325302124), -1.2036052e-8);
        assert_eq!(f_digammaf(f32::INFINITY), f32::INFINITY);
        assert_eq!(f_digammaf(0.), f32::NEG_INFINITY);
        assert_eq!(f_digammaf(-0.), f32::INFINITY);
        assert!(f_digammaf(f32::NEG_INFINITY).is_nan());
        assert!(f_digammaf(-7.).is_nan());
        assert!(f_digammaf(f32::NAN).is_nan());
    }

    #[test]
    fn test_digammaf_rounding() {
        // inputs misrounded by the previous implementation
        assert_eq!(f_digammaf(3.9592367e-1), -2.5913117e0);
        assert_eq!(f_digammaf(1.2783784e23), 5.320505e1);
        assert_eq!(f_digammaf(-6.1763377e-15), 1.6190824e14);
        assert_eq!(f_digammaf(-7.72409e-5), 1.2945932e4);
        assert_eq!(f_digammaf(-1.5734985e0), -1.422645e-7);
        assert_eq!(f_digammaf(-6.6795906e1), -6.6815478e-9);
        assert_eq!(f_digammaf(-5.3131577e3), 1.4391036e1);
    }
}
