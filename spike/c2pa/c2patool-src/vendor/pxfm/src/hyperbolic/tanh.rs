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

use crate::double_double::DoubleDouble;
use crate::exponents::{EXP_REDUCE_T0, EXP_REDUCE_T1};
use crate::hyperbolic::acosh::lpoly_xd_generic;
use crate::hyperbolic::sinh::hyperbolic_exp_accurate;
use crate::hyperbolic::{HypBackend, tanh_dyadic};

#[cold]
fn as_tanh_zero<B: HypBackend>(x: f64, bk: &B) -> f64 {
    // |x| < 0.25, CORE-MATH
    static CH: [(u64, u64); 9] = [
        (0xbc75555555554cc4, 0xbfd5555555555555),
        (0x3c4111110f8c0178, 0x3fc1111111111111),
        (0x3c47917c1d676ff5, 0xbfaba1ba1ba1ba1c),
        (0xbc09d5cb27c0af28, 0x3f9664f4882c10fa),
        (0xbc2c9674586913f3, 0xbf8226e355e6c23c),
        (0xbbe71376fa06ce94, 0x3f6d6d3d0e157db3),
        (0xbbeaba8d51bd9c00, 0xbf57da36452b5e46),
        (0xbbee0cfb423aedfd, 0x3f43558247faa32d),
        (0xbbcc30601213cae9, 0xbf2f57d76ea30928),
    ];
    const CL: [u64; 5] = [
        0x3f1967e0a63ca836,
        0xbf0497b99d2a77d1,
        0x3ef0ae346258cbde,
        0xbedaade68fb2f076,
        0x3ec22e609bf8671f,
    ];
    let dx2 = bk.exact_mult(x, x);

    let yw0 = bk.fma(dx2.hi, f64::from_bits(CL[4]), f64::from_bits(CL[3]));
    let yw1 = bk.fma(dx2.hi, yw0, f64::from_bits(CL[2]));
    let yw2 = bk.fma(dx2.hi, yw1, f64::from_bits(CL[1]));
    let yw3 = bk.fma(dx2.hi, yw2, f64::from_bits(CL[0]));

    let y2 = dx2.hi * yw3;

    let mut y1 = lpoly_xd_generic(dx2, &CH, y2, bk);
    y1 = bk.mult_f64(y1, x);
    y1 = bk.mult(y1, dx2);
    let y0 = DoubleDouble::from_exact_add(x, y1.hi);
    let p = DoubleDouble::from_exact_add(y0.lo, y1.lo);
    if (p.hi.to_bits() & 0x000fffffffffffff) == 0 {
        // y0.hi + p.hi is (about) a midpoint between two doubles: the sign of p.lo,
        // which is not accurate enough to decide, would choose the rounding
        // direction. CORE-MATH has a table entry here (x = 0x1.ac343b179fec4p-3).
        return f64::copysign(tanh_dyadic(x.abs()), x);
    }
    y0.hi + p.hi
}

#[inline(always)]
fn tanh_gen<B: HypBackend>(x: f64, bk: &B) -> f64 {
    /*
      The function tanh(x) is approximated by minimax polynomial for
      |x|<0.25.  For other values we use this identity tanh(|x|) = 1 -
      2*exp(-2*|x|)/(1 + exp(-2*|x|)).  For large |x|>3.683 the term
      2*exp(-2*|x|)/(1 + exp(-2*|x|)) becomes small and we can use less
      precise formula for exponent.
    */
    let ax = x.abs();
    let ix = ax.to_bits();
    let aix: u64 = ix;
    /* for |x| >= 0x1.30fc1931f09cap+4, tanh(x) rounds to +1 or -1 to nearest,
    this avoid a spurious overflow in the computation of v0 below */
    if aix >= 0x40330fc1931f09cau64 {
        if aix > 0x7ff0000000000000u64 {
            return x + x;
        } // nan
        let f = f64::copysign(1.0, x);
        if aix == 0x7ff0000000000000u64 {
            return f;
        }
        let df = f64::copysign(f64::from_bits(0x3c80000000000000), x);
        return f - df;
    }
    if aix < 0x3fd0000000000000u64 {
        // |x| < 0x1p-2
        if aix <= 0x3e4d12ed0af1a27fu64 {
            // |x| <= 0x1.d12ed0af1a27fp-27
            // tanh(x) = x - x^3/3 + ... rounds to x to nearest (this also keeps -0)
            return x;
        }

        const C: [u64; 8] = [
            0xbfd5555555555555,
            0x3fc1111111110f33,
            0xbfaba1ba1b9b8ea6,
            0x3f9664f4838e0a43,
            0xbf8226e17d1bc09b,
            0x3f6d6c64dfba2565,
            0xbf57bdd094d327af,
            0x3f41535ad0c31d0e,
        ];
        let x2 = x * x;
        let x3 = x2 * x;
        let x4 = x2 * x2;
        let x8 = x4 * x4;

        let p1w0 = bk.fma(x2, f64::from_bits(C[7]), f64::from_bits(C[6]));
        let p1w1 = bk.fma(x2, f64::from_bits(C[5]), f64::from_bits(C[4]));

        let p0w0 = bk.fma(x2, f64::from_bits(C[3]), f64::from_bits(C[2]));
        let p0w1 = bk.fma(x2, f64::from_bits(C[1]), f64::from_bits(C[0]));

        let p1 = bk.fma(x4, p1w0, p1w1);
        let mut p0 = bk.fma(x4, p0w0, p0w1);
        p0 += x8 * p1;
        p0 *= x3;
        let r = DoubleDouble::from_exact_add(x, p0);
        /* CORE-MATH: the branch 0x1.d12ed0af1a27fp-27 <= x < 0x1p-26 was checked
        exhaustively (with and without fma contraction) with the error bound
        e = x3*0x1.4dp-52; it fails with 0x1.4cp-52 and x=0x1.27a0e7f47f0fap-4
        (rndz, no fma contraction). */
        let e = x3 * f64::from_bits(0x3cbc000000000000); // 0x1.c0p-52
        let lb = r.hi + (r.lo - e);
        let ub = r.hi + (r.lo + e);
        if lb == ub {
            return lb;
        }
        return as_tanh_zero(x, bk);
    }
    const S: f64 = f64::from_bits(0xc0c71547652b82fe);
    // Only selects the reduction point t (dx is computed from t below), so an
    // unfused multiply-add without FMA is fine: it can only move t by one step.
    let v0 = bk.fma(ax, S, f64::from_bits(0x4188000004000000));
    let jt = v0.to_bits();
    let v = v0.to_bits() & 0xfffffffff8000000;
    let t = f64::from_bits(v) - f64::from_bits(0x4188000000000000);

    let i1: i64 = ((jt >> 27) & 0x3f) as i64;
    let i0 = (jt >> 33) & 0x3f;
    let ie = ((jt.wrapping_shl(13)) >> 52) as i64;
    let sp = (1023i64.wrapping_add(ie) as u64).wrapping_shl(52);
    const CH: [u64; 4] = [
        0x4000000000000000,
        0x4000000000000000,
        0x3ff55555557e54ff,
        0x3fe55555553a12f4,
    ];
    let t0h = f64::from_bits(EXP_REDUCE_T0[i0 as usize].1);
    let t1h = f64::from_bits(EXP_REDUCE_T1[i1 as usize].1);
    let mut th = t0h * t1h;
    let mut tl;
    if aix < 0x400d76c8b4395810u64 {
        // |x| ~< 3.683

        let t0l = f64::from_bits(EXP_REDUCE_T0[i0 as usize].0);
        let t1l = f64::from_bits(EXP_REDUCE_T1[i1 as usize].0);
        tl = bk.fma(t0h, t1l, t1h * t0l) + bk.dd_fma(t0h, t1h, -th);
        th *= f64::from_bits(sp);
        tl *= f64::from_bits(sp);
        const L2H: f64 = f64::from_bits(0xbf162e42ff000000);
        const L2L: f64 = f64::from_bits(0xbcf718432a1b0e26);
        let dx = bk.fma(-L2L, t, bk.fma(L2H, t, -ax));
        let dx2 = dx * dx;

        let pw0 = bk.fma(dx, f64::from_bits(CH[3]), f64::from_bits(CH[2]));
        let pw1 = bk.fma(dx, f64::from_bits(CH[1]), f64::from_bits(CH[0]));

        let p = dx * bk.fma(dx2, pw0, pw1);
        let mut rh = th;
        let mut rl = tl + rh * p;
        let mut r = DoubleDouble::from_exact_add(rh, rl);

        let ph = r.hi;
        let pl = r.lo;
        let mut qh = r.hi;
        let mut ql = r.lo;
        let qq = DoubleDouble::from_exact_add(1.0, qh);
        qh = qq.hi;
        ql += qq.lo;

        let rqh = 1.0 / qh;
        let rql = bk.fma(ql, rqh, bk.dd_fma(rqh, qh, -1.)) * -rqh;
        let p = bk.mult(DoubleDouble::new(pl, ph), DoubleDouble::new(rql, rqh));

        /* CORE-MATH uses rh*0x1.0dp-62 after exhaustive tests found failures with
        rh*0x1p-62 (x=+/-0x1.a0112a16e9318p+1) and rh*0x1.0cp-62
        (x=+/-0x1.a0bd10af4ac2bp+1), both rndu without fma contraction; this
        double-double product differs slightly from theirs, so keep a margin. */
        let e = r.hi * f64::from_bits(0x3c11800000000000); // 0x1.18p-62
        r = DoubleDouble::from_exact_sub(0.5, p.hi);
        r.lo -= p.lo;
        rh = r.hi * f64::copysign(2., x);
        rl = r.lo * f64::copysign(2., x);
        let lb = rh + (rl - e);
        let ub = rh + (rl + e);
        if lb == ub {
            return lb;
        }
    } else {
        const L2: f64 = f64::from_bits(0xbf162e42fefa39ef);
        let dx = bk.dd_fma(L2, t, -ax);
        let dx2 = dx * dx;

        let pw0 = bk.fma(dx, f64::from_bits(CH[3]), f64::from_bits(CH[2]));
        let pw1 = bk.fma(dx, f64::from_bits(CH[1]), f64::from_bits(CH[0]));

        let p = dx * bk.fma(dx2, pw0, pw1);
        let mut rh = th * f64::from_bits(sp);
        rh += (p + ((2. * f64::from_bits(0x3c83000000000000)) * ax)) * rh;
        let e = rh * f64::from_bits(0x3ce1000000000000);
        rh = (2. * rh) / (1. + rh);
        let one = f64::copysign(1., x);
        rh = f64::copysign(rh, x);
        let lb = one - (rh + e);
        let ub = one - (rh - e);
        if lb == ub {
            return lb;
        }

        let t0l = f64::from_bits(EXP_REDUCE_T0[i0 as usize].0);
        let t1l = f64::from_bits(EXP_REDUCE_T1[i1 as usize].0);
        tl = bk.fma(t0h, t1l, t1h * t0l) + bk.dd_fma(t0h, t1h, -th);
        th *= f64::from_bits(sp);
        tl *= f64::from_bits(sp);
    }
    tanh_accurate(x, ax, t, DoubleDouble::new(tl, th), bk)
}

// Out of line, so that the fast paths of tanh_gen need no stack frame.
#[cold]
#[inline(never)]
fn tanh_accurate<B: HypBackend>(x: f64, ax: f64, t: f64, z: DoubleDouble, bk: &B) -> f64 {
    let mut r = hyperbolic_exp_accurate(-2. * ax, t, z, bk);
    let mut q = DoubleDouble::from_exact_add(1.0, r.hi);
    q.lo += r.lo;
    q = DoubleDouble::from_exact_add(q.hi, q.lo);
    let rqh = 1. / q.hi;
    let rql = bk.fma(q.lo, rqh, bk.dd_fma(rqh, q.hi, -1.)) * -rqh;
    let p = bk.mult(r, DoubleDouble::new(rql, rqh));
    r = DoubleDouble::from_exact_sub(0.5, p.hi);
    r.lo -= p.lo;
    r = DoubleDouble::from_exact_add(r.hi, r.lo);
    // within 32 ulp(r.lo) of a rounding boundary (CORE-MATH)
    if (r.lo.to_bits().wrapping_add(32) & 0x000fffffffffffff) < 65 {
        return f64::copysign(tanh_dyadic(ax), x);
    }
    bk.fma(f64::copysign(2., x), r.hi, f64::copysign(2., x) * r.lo)
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn tanh_fma_impl(x: f64) -> f64 {
    tanh_gen(x, &crate::hyperbolic::FmaHypBackend {})
}

/// Hyperbolic tan
///
/// Max ULP 0.5
pub fn f_tanh(x: f64) -> f64 {
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        tanh_gen(x, &crate::hyperbolic::GenHypBackend {})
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
                tanh_fma_impl
            } else {
                fn def_tanh(x: f64) -> f64 {
                    tanh_gen(x, &crate::hyperbolic::GenHypBackend {})
                }
                def_tanh
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tanh() {
        assert_eq!(f_tanh(4.799980150947863), 0.9998645463239773);
        assert_eq!(f_tanh(2.549980150947863), 0.9878799187977153);
    }
}
