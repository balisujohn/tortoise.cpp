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

use crate::bigint::Big;
use crate::double_double::DoubleDouble;
use crate::exponents::{ExpfBackend, GenericExpfBackend};
use std::cmp::Ordering;

/// Computes sqrt(1+x) - 1
///
/// Correctly rounded.
pub fn f_sqrt1pm1(x: f64) -> f64 {
    let ix = x.to_bits();
    let ax = ix & 0x7fff_ffff_ffff_ffff;

    if ax < 0x3ca0_0000_0000_0000 {
        // |x| < 2^-53, zeros and subnormals included: sqrt(1+x) - 1 = x/2 - x^2/8 + ...,
        // and |x^2/8| is below a quarter ulp of x/2.
        if ax < 0x0020_0000_0000_0000 {
            // |x| < 2^-1021: x/2 may fall halfway between two subnormals. The -x^2/8 term
            // then decides: toward zero for x > 0, away from zero for x < 0.
            let h = (ax >> 1) + ((ix >> 63) & ax & 1);
            return f64::from_bits(h | (ix & 0x8000_0000_0000_0000));
        }
        // x/2 is exact
        return x * 0.5;
    }

    if ax >= 0x7ff0_0000_0000_0000 || ix >= 0xbff0_0000_0000_0000 {
        // inf, NaN, x <= -1
        if ix == 0xbff0_0000_0000_0000 {
            // x == -1
            return -1.;
        }
        if ix == 0x7ff0_0000_0000_0000 {
            // x == +inf
            return f64::INFINITY;
        }
        return f64::NAN;
    }

    sqrt1pm1_main(x)
}

/// x86 builds without FMA dispatch at run time to an FMA version when the CPU has one.
#[inline(always)]
fn sqrt1pm1_main(x: f64) -> f64 {
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        sqrt1pm1_gen(x, &GenericExpfBackend {})
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                sqrt1pm1_fma
            } else {
                fn def_sqrt1pm1(x: f64) -> f64 {
                    sqrt1pm1_gen(x, &GenericExpfBackend {})
                }
                def_sqrt1pm1
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn sqrt1pm1_fma(x: f64) -> f64 {
    sqrt1pm1_gen(x, &crate::exponents::FmaBackend {})
}

/// sqrt(1+x) - 1 for 2^-53 <= |x|, x > -1, finite.
#[inline(always)]
fn sqrt1pm1_gen<B: ExpfBackend>(x: f64, b: &B) -> f64 {
    let ax = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    if ax <= 0x3f88_9374_bc6a_7efa {
        // 2^-53 <= |x| <= 0.012: x/2 - x^2/8 exactly in double-double, plus x^3*R(x).
        //
        // R(x) = (sqrt(1+x) - 1 - x/2 + x^2/8)/x^3, by Sollya:
        // d = [-0.012, 0.012];
        // P = fpminimax(R, 6, [|D...|], d, absolute);
        // with |R - P| < 2^-57.4, which is below 2^-69 of the result. With the roundings in
        // the tail (below 2^-15.8 of the result) the error is below 2^-65.9 of the result.
        static OPQ_R: crate::common::Opq<[f64; 4]> = crate::common::Opq([
            f64::from_bits(0xbf94_ffff_fd1b_8ee2),
            f64::from_bits(0x3f90_7fff_fc13_9977),
            f64::from_bits(0xbf8a_d139_bee1_b54c),
            f64::from_bits(0x3f86_5946_3483_c103),
        ]);
        #[allow(unused_variables)]
        let opq_r = crate::common::opaque_consts(&OPQ_R);
        let r = b.polyeval7(
            x,
            f64::from_bits(0x3fb0_0000_0000_0000),
            f64::from_bits(0xbfa4_0000_0000_01b5),
            f64::from_bits(0x3f9c_0000_0000_0727),
            opq_r[0],
            opq_r[1],
            opq_r[2],
            opq_r[3],
        );
        let x2 = b.exact_mult(x, x);
        // x/2 - x^2/8 exactly: x/2 is exact and |x^2/8| < |x/2|
        let s = DoubleDouble::from_exact_add(0.5 * x, -0.125 * x2.hi);
        let tail = (x2.hi * x) * r;
        let v = DoubleDouble::from_exact_add(s.hi, s.lo + b.fma(-0.125, x2.lo, tail));
        let err = v.hi.abs() * f64::from_bits(0x3be0_0000_0000_0000); // 2^-65
        return ziv(x, v, err);
    }

    if x > f64::from_bits(0x4d70_0000_0000_0000) {
        // x > 2^216: sqrt(1+x) - 1 differs from sqrt(x) by less than 1, which is closer than
        // sqrt(x) comes to a rounding midpoint (2^-56 of its ulp, at least 2^52 here).
        return x.sqrt();
    }

    // |x| > 0.012:
    // - a = 1 + x exactly (two-sum), with a.hi = RN(1 + x).
    // - s + ds = sqrt(a) within 6.2*2^-106 * s: the Newton step of DoubleDouble::fast_sqrt,
    //   whose final Fast2Sum is left to the two-sum below (a lies in [2^-53, 2^217)).
    // - v = s - 1 + ds: t.hi + t.lo = s - 1 exactly (two-sum), and v.lo = RN(t.lo + ds)
    //   errs by at most 2^-53 * (|t.lo| + |ds|) <= 2^-106 * (|t.hi| + 1.5*s)
    //   <= 2^-106 * (2.5*s + 1).
    // So |v - (sqrt(1+x) - 1)| < 2^-102.5 * (s + 1). The 1 matters near x = -1, where s is as
    // small as 2^-26.5 while the result is close to -1.
    let a = DoubleDouble::from_full_exact_add(x, 1.0);
    let s = a.hi.sqrt();
    let s2 = b.exact_mult(s, s);
    // a - s^2, with a.hi - s2.hi exact (Sterbenz)
    let r = ((a.hi - s2.hi) + a.lo) - s2.lo;
    let ds = r / (2.0 * s);
    let t = DoubleDouble::from_full_exact_add(s, -1.0);
    let v = DoubleDouble::new(t.lo + ds, t.hi);
    const E: f64 = f64::from_bits(0x39a0_0000_0000_0000); // 2^-101
    let err = b.fma(s, E, E);
    ziv(x, v, err)
}

/// RN(v.hi + v.lo) when every value within err of v rounds the same, else the exact result.
/// The returned sum does not wait for the test: when ub == lb it equals both, as rounding is
/// monotone.
#[inline(always)]
fn ziv(x: f64, v: DoubleDouble, err: f64) -> f64 {
    let r = v.hi + v.lo;
    let ub = v.hi + (v.lo + err);
    let lb = v.hi + (v.lo - err);
    if ub == lb {
        return r;
    }
    sqrt1pm1_exact(x, v)
}

/// The significand and exponent of a nonzero finite double: |f| = m * 2^e.
fn decompose(f: f64) -> (u64, i32) {
    let b = f.to_bits() & 0x7fff_ffff_ffff_ffff;
    let e = (b >> 52) as i32;
    if e == 0 {
        (b, -1074)
    } else {
        ((b & 0x000f_ffff_ffff_ffff) | (1 << 52), e - 1075)
    }
}

/// Correctly rounded sqrt(1+x) - 1 from an approximation v within a small fraction of an ulp,
/// for 2^-53 <= |x| <= 2^216: the result is RN(v) or its neighbour on the other side of the
/// rounding midpoint m nearest to v, and sqrt(1+x) - 1 > m exactly when 1+x > (1+m)^2.
/// Both sides are compared as integers. They are never equal: sqrt(1+x) - 1 is never a
/// midpoint, as (1+m)^2 - 1 needs more than 53 bits.
#[cold]
#[inline(never)]
fn sqrt1pm1_exact(x: f64, v: DoubleDouble) -> f64 {
    // |v.lo| may exceed half an ulp of v.hi after a cancellation
    let v = DoubleDouble::from_exact_add(v.hi, v.lo);
    let c = v.hi + v.lo;
    let d = (v.hi - c) + v.lo;
    if d == 0. {
        return c;
    }
    // the neighbour of c on the side of v
    let away = (d > 0.) == (c > 0.);
    let nb = f64::from_bits(if away {
        c.to_bits() + 1
    } else {
        c.to_bits() - 1
    });
    // m = (c + nb)/2 = mm * 2^em, with the sign of c
    let (mc, ec) = decompose(c);
    let (mn, en) = decompose(nb);
    let e0 = ec.min(en);
    let mm = (mc << (ec - e0)) + (mn << (en - e0));
    let em = e0 - 1;
    let (mx, ex) = decompose(x);
    // scale by 2^(2s) so that all terms are integers
    let s = 0.max(-em).max((-ex + 1) / 2) as usize;
    type B = Big<6>;
    let one2 = B::pow2(2 * s);
    let xt = B::from_u64(mx).shl((ex + 2 * s as i32) as usize);
    let lhs = if x > 0. { one2.add(&xt) } else { one2.sub(&xt) };
    let mt = B::from_u64(mm).shl((em + s as i32) as usize);
    let base = if c > 0. {
        B::pow2(s).add(&mt)
    } else {
        B::pow2(s).sub(&mt)
    };
    let rhs = base.mul(&base);
    let above = lhs.cmp(&rhs) == Ordering::Greater;
    if above == (nb > c) { nb } else { c }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sqrt1pm1() {
        assert_eq!(f_sqrt1pm1(15.), 3.0);
        assert_eq!(f_sqrt1pm1(24.), 4.0);
        assert_eq!(f_sqrt1pm1(8.), 2.0);
        assert_eq!(f_sqrt1pm1(-0.75), -0.5);
        assert_eq!(f_sqrt1pm1(0.5), 0.22474487139158905);
        assert_eq!(f_sqrt1pm1(0.0005233212), 0.00026162637581973774);
        assert_eq!(f_sqrt1pm1(-0.0005233212), -0.0002616948420951896);
        assert_eq!(f_sqrt1pm1(-0.00000000000000000000005233212), -2.616606e-23);
        assert_eq!(f_sqrt1pm1(0.00000000000000000000005233212), 2.616606e-23);
        assert_eq!(f_sqrt1pm1(0.), 0.);
        assert_eq!(f_sqrt1pm1(-0.).to_bits(), (-0f64).to_bits());
        assert_eq!(f_sqrt1pm1(f64::INFINITY), f64::INFINITY);
        assert!(f_sqrt1pm1(f64::NEG_INFINITY).is_nan());
        assert!(f_sqrt1pm1(f64::NAN).is_nan());
        assert!(f_sqrt1pm1(-1.0001).is_nan());
        assert_eq!(f_sqrt1pm1(-1.), -1.);
        // halfway between subnormals: -x^2/8 rounds toward zero for x > 0, away for x < 0
        assert_eq!(f_sqrt1pm1(f64::from_bits(3)).to_bits(), 1);
        assert_eq!(
            f_sqrt1pm1(f64::from_bits(0x8010_0000_0000_0001)).to_bits(),
            0x8008_0000_0000_0001
        );
        // former misroundings
        for (x, r) in [
            (0x3cc0000000000001u64, 0x3cb0000000000000u64),
            (0xbf86f5a1ad022c40, 0xbf77063296ee6b8e),
            (0xbf847b89532003c0, 0xbf7488b67f5275da),
            (0x408ff7ffffffffff, 0x403effffffffffff),
        ] {
            assert_eq!(f_sqrt1pm1(f64::from_bits(x)).to_bits(), r, "x={x:#x}");
        }
    }
}
