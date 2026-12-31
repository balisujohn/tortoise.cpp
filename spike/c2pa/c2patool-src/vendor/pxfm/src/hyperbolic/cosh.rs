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
use crate::hyperbolic::{HypBackend, dd_near_boundary, sinh_cosh_dyadic};

#[cold]
fn as_cosh_zero<B: HypBackend>(x: f64, bk: &B) -> f64 {
    static CH: [(u64, u64); 4] = [
        (0xb90c7e8db669f624, 0x3fe0000000000000),
        (0x3c45555555556135, 0x3fa5555555555555),
        (0xbbef49f4a6e838f2, 0x3f56c16c16c16c17),
        (0x3b3a4ffbe15316aa, 0x3efa01a01a01a01a),
    ];
    const CL: [u64; 4] = [
        0x3e927e4fb7789f5c,
        0x3e21eed8eff9089c,
        0x3da939749ce13dad,
        0x3d2ae9891efb6691,
    ];

    let dx2 = bk.exact_mult(x, x);

    let yw0 = bk.fma(dx2.hi, f64::from_bits(CL[3]), f64::from_bits(CL[2]));
    let yw1 = bk.fma(dx2.hi, yw0, f64::from_bits(CL[1]));

    let y2 = dx2.hi * bk.fma(dx2.hi, yw1, f64::from_bits(CL[0]));

    let mut y1 = lpoly_xd_generic(dx2, &CH, y2, bk);
    y1 = bk.quick_mult(y1, dx2); // y2 = y1.l
    let y0 = DoubleDouble::from_exact_add(1.0, y1.hi); // y0 = y0.hi
    let mut p = DoubleDouble::from_exact_add(y0.lo, y1.lo);
    let mut t = p.hi.to_bits();
    if (t & 0x000fffffffffffff) == 0 {
        let w = p.lo.to_bits();
        if ((w ^ t) >> 63) != 0 {
            t = t.wrapping_sub(1);
        } else {
            t = t.wrapping_add(1);
        }
        p.hi = f64::from_bits(t);
    }
    if (t & 0x000fffffffffffff) == 0x000fffffffffffff {
        return sinh_cosh_dyadic(x.abs(), false);
    }
    y0.hi + p.hi
}

#[inline(always)]
fn cosh_gen<B: HypBackend>(x: f64, bk: &B) -> f64 {
    /*
     The function sinh(x) is approximated by a minimax polynomial
     cosh(x)~1+x^2*P(x^2) for |x|<0.125. For other arguments the
     identity cosh(x)=(exp(|x|)+exp(-|x|))/2 is used. For |x|<5 both
     exponents are calculated with slightly higher precision than
     double. For 5<|x|<36.736801 the exp(-|x|) is rather small and is
     calculated with double precision but exp(|x|) is calculated with
     higher than double precision. For 36.736801<|x|<710.47586
     exp(-|x|) becomes too small and only exp(|x|) is calculated.
    */

    const S: f64 = f64::from_bits(0x40b71547652b82fe);
    let ax = x.abs();
    // Only selects the reduction point t (dx is computed from t below), so an
    // unfused multiply-add without FMA is fine: it can only move t by one step.
    let v0 = bk.fma(ax, S, f64::from_bits(0x4198000002000000));
    let jt = v0.to_bits();
    let mut v = v0.to_bits();
    v &= 0xfffffffffc000000;
    let t = f64::from_bits(v) - f64::from_bits(0x4198000000000000);
    let ix = ax.to_bits();
    let aix = ix;
    if aix < 0x3fc0000000000000u64 {
        if aix < 0x3e50000000000000u64 {
            // cosh(x) = 1 + x^2/2 + ... rounds to 1 to nearest
            return 1.;
        }
        /* q(x) = 1 + c0*x^2 + c1*x^4 + c2*x^6 + c3*x^8 + c4*x^10 is a degree-10
           polynomial approximating cosh(x) on [2^-26, 0.125] such that
           |q(x) - cosh(x)| < 2^-67.518 * x^2 (CORE-MATH):
           d = [2^-26,0.125];
           q=1+x^2*fpminimax((cosh(x)-1)/x^2, [|0,2,4,6,8|], [|53...|], d, absolute);
        */
        const C: [u64; 5] = [
            0x3fe0000000000000,
            0x3fa5555555555554,
            0x3f56c16c16c1d0c0,
            0x3efa01a0075066b4,
            0x3e927faff8dcc1c8,
        ];
        let x2 = x * x;
        let x4 = x2 * x2;

        let p0 = bk.fma(x2, f64::from_bits(C[3]), f64::from_bits(C[2]));
        let p1 = bk.fma(x2, f64::from_bits(C[1]), f64::from_bits(C[0]));
        let p2 = bk.fma(x4, f64::from_bits(C[4]), p0);

        let p = x2 * bk.fma(x4, p2, p1);
        // fails with e = x2*(0x1.c8p-52), x=0x1.0f0a7d6ea89ep-14 (CORE-MATH, rndu, no FMA)
        let e = x2 * f64::from_bits(0x3cc8400000000000); // 0x1.84p-51
        let lb = 1. + (p - e);
        let ub = 1. + (p + e);
        if lb == ub {
            return lb;
        }
        return as_cosh_zero(x, bk);
    }

    // treat large values apart to avoid a spurious invalid exception
    if aix > 0x408633ce8fb9f87du64 {
        // |x| > 0x1.633ce8fb9f87dp+9
        if aix > 0x7ff0000000000000u64 {
            return x + x;
        } // nan
        if aix == 0x7ff0000000000000u64 {
            return x.abs();
        } // inf
        return f64::from_bits(0x7fe0000000000000) * 2.0;
    }

    let il: i64 = ((jt.wrapping_shl(14)) >> 40) as i64;
    let jl: i64 = -il;
    let i1 = il & 0x3f;
    let i0 = (il >> 6) & 0x3f;
    let ie = il >> 12;
    let j1 = jl & 0x3f;
    let j0 = (jl >> 6) & 0x3f;
    let je = jl >> 12;
    let mut sp = (1022i64.wrapping_add(ie) as u64).wrapping_shl(52);
    let sm = (1022i64.wrapping_add(je) as u64).wrapping_shl(52);
    let sn0 = EXP_REDUCE_T0[i0 as usize];
    let sn1 = EXP_REDUCE_T1[i1 as usize];
    let t0h = f64::from_bits(sn0.1);
    let t0l = f64::from_bits(sn0.0);
    let t1h = f64::from_bits(sn1.1);
    let t1l = f64::from_bits(sn1.0);
    let mut th = t0h * t1h;
    let mut tl = bk.fma(t0h, t1l, t1h * t0l) + bk.dd_fma(t0h, t1h, -th);

    const L2H: f64 = f64::from_bits(0x3f262e42ff000000);
    const L2L: f64 = f64::from_bits(0x3d0718432a1b0e26);
    let dx = bk.fma(L2L, t, bk.fma(-L2H, t, ax));
    let dx2 = dx * dx;
    let mx = -dx;
    const CH: [u64; 4] = [
        0x3ff0000000000000,
        0x3fe0000000000000,
        0x3fc5555555aaaaae,
        0x3fa55555551c98c0,
    ];

    let pw0 = bk.fma(dx, f64::from_bits(CH[3]), f64::from_bits(CH[2]));
    let pw1 = bk.fma(dx, f64::from_bits(CH[1]), f64::from_bits(CH[0]));

    let pp = dx * bk.fma(dx2, pw0, pw1);
    if aix > 0x4014000000000000u64 {
        // |x| > 5
        if aix > 0x40425e4f7b2737fau64 {
            // |x| >~ 36.736801
            sp = (1021i64.wrapping_add(ie) as u64).wrapping_shl(52);
            let rh = th;
            let rl = bk.fma(th, pp, tl);
            let e = 0.12e-18 * th;
            let lb = rh + (rl - e);
            let ub = rh + (rl + e);
            if lb == ub {
                return (lb * f64::from_bits(sp)) * 2.;
            }
            return cosh_accurate_large(ax, t, DoubleDouble::new(tl, th), sp, bk);
        }

        let q0h = f64::from_bits(EXP_REDUCE_T0[j0 as usize].1);
        let q1h = f64::from_bits(EXP_REDUCE_T1[j1 as usize].1);
        let mut qh = q0h * q1h;
        th *= f64::from_bits(sp);
        tl *= f64::from_bits(sp);
        qh *= f64::from_bits(sm);

        let pmw0 = bk.fma(mx, f64::from_bits(CH[3]), f64::from_bits(CH[2]));
        let pmw1 = bk.fma(mx, f64::from_bits(CH[1]), f64::from_bits(CH[0]));

        let pm = mx * bk.fma(dx2, pmw0, pmw1);
        let em = bk.fma(qh, pm, qh);
        let rh = th;
        let rl = bk.fma(th, pp, tl + em);
        // fails with e = 0x1.afbp-64*rh and x=0x1.4173941572a71p+2 (CORE-MATH, rndz)
        let e = f64::from_bits(0x3c02020000000000) * rh; // 0x1.202p-63
        let lb = rh + (rl - e);
        let ub = rh + (rl + e);
        if lb == ub {
            return lb;
        }
    } else {
        let tq0 = EXP_REDUCE_T0[j0 as usize];
        let tq1 = EXP_REDUCE_T1[j1 as usize];
        let q0h = f64::from_bits(tq0.1);
        let q0l = f64::from_bits(tq0.0);
        let q1h = f64::from_bits(tq1.1);
        let q1l = f64::from_bits(tq1.0);
        let mut qh = q0h * q1h;
        let mut ql = bk.fma(q0h, q1l, q1h * q0l) + bk.dd_fma(q0h, q1h, -qh);
        th *= f64::from_bits(sp);
        tl *= f64::from_bits(sp);
        qh *= f64::from_bits(sm);
        ql *= f64::from_bits(sm);

        let pmw0 = bk.fma(mx, f64::from_bits(CH[3]), f64::from_bits(CH[2]));
        let pmw1 = bk.fma(mx, f64::from_bits(CH[1]), f64::from_bits(CH[0]));

        let pm = mx * bk.fma(dx2, pmw0, pmw1);
        let fph = th;
        let fpl = bk.fma(th, pp, tl);
        let fmh = qh;
        let fml = bk.fma(qh, pm, ql);

        let rh = fph + fmh;
        let rl = ((fph - rh) + fmh) + fml + fpl;
        // fails with e = 0x1.855p-64*rh and x=0x1.dbf464fbc8795p+0 (CORE-MATH, rndz, no fma)
        let e = f64::from_bits(0x3c1c0a0000000000) * rh; // 0x1.c0ap-62
        let lb = rh + (rl - e);
        let ub = rh + (rl + e);
        if lb == ub {
            return lb;
        }
    }
    cosh_accurate(
        ax,
        t,
        DoubleDouble::new(tl, th),
        j0 as usize,
        j1 as usize,
        sm,
        bk,
    )
}

/// The accurate path of cosh for 36.736801 < |x|: `z` is exp(|x|) without the
/// exponent `sp`.
#[cold]
#[inline(never)]
fn cosh_accurate_large<B: HypBackend>(ax: f64, t: f64, z: DoubleDouble, sp: u64, bk: &B) -> f64 {
    let mut tt = hyperbolic_exp_accurate(ax, t, z, bk);
    tt = DoubleDouble::from_exact_add(tt.hi, tt.lo);
    if dd_near_boundary(tt.lo) {
        return sinh_cosh_dyadic(ax, false);
    }
    let mut th = tt.hi + tt.lo;
    th *= 2.;
    th *= f64::from_bits(sp);
    th
}

/// The accurate path of cosh for 0.125 <= |x| <= 36.736801: `z` is exp(|x|), `j0`,
/// `j1` and `sm` the table indices and the exponent for exp(-|x|).
#[cold]
#[inline(never)]
fn cosh_accurate<B: HypBackend>(
    ax: f64,
    t: f64,
    z: DoubleDouble,
    j0: usize,
    j1: usize,
    sm: u64,
    bk: &B,
) -> f64 {
    let tt = hyperbolic_exp_accurate(ax, t, z, bk);
    let (q0l, q0h) = (
        f64::from_bits(EXP_REDUCE_T0[j0].0),
        f64::from_bits(EXP_REDUCE_T0[j0].1),
    );
    let (q1l, q1h) = (
        f64::from_bits(EXP_REDUCE_T1[j1].0),
        f64::from_bits(EXP_REDUCE_T1[j1].1),
    );
    let (rh, rl);
    if ax.to_bits() > 0x403f666666666666u64 {
        // |x| > 31.4: exp(-|x|) in double is enough
        let qh = (q0h * q1h) * f64::from_bits(sm);
        rh = tt.hi + qh;
        rl = ((tt.hi - rh) + qh) + tt.lo;
    } else {
        let mut qh = q0h * q1h;
        let mut ql = bk.fma(q0h, q1l, q1h * q0l) + bk.dd_fma(q0h, q1h, -qh);
        qh *= f64::from_bits(sm);
        ql *= f64::from_bits(sm);
        let qq = hyperbolic_exp_accurate(-ax, -t, DoubleDouble::new(ql, qh), bk);
        rh = tt.hi + qq.hi;
        rl = (((tt.hi - rh) + qq.hi) + qq.lo) + tt.lo;
    }
    let r = DoubleDouble::from_exact_add(rh, rl);
    if dd_near_boundary(r.lo) {
        return sinh_cosh_dyadic(ax, false);
    }
    r.hi + r.lo
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn cosh_fma_impl(x: f64) -> f64 {
    cosh_gen(x, &crate::hyperbolic::FmaHypBackend {})
}

/// Hyperbolic cosine function
///
/// Max ULP 0.5
pub fn f_cosh(x: f64) -> f64 {
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        cosh_gen(x, &crate::hyperbolic::GenHypBackend {})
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
                cosh_fma_impl
            } else {
                fn def_cosh(x: f64) -> f64 {
                    cosh_gen(x, &crate::hyperbolic::GenHypBackend {})
                }
                def_cosh
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn test_cosh() {
        assert_eq!(f_cosh(1.), 1.5430806348152437);
        assert_eq!(f_cosh(1.5454354343), 2.451616191647056);
        assert_eq!(f_cosh(15.5454354343), 2820115.088877147);
    }
}
