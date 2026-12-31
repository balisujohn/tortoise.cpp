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
//! Building blocks shared by the binary64 sinh, cosh and tanh.

use crate::double_double::DoubleDouble;
use crate::dyadic_float::DyadicFloat128;
use crate::exponents::{EXP_SHIFT, EXP2_DIV128, EXP2_DIV16384, ExpfBackend, dyadic_div_small};
use crate::logs::{log_core, log_fast};

/// For kd = EXP_SHIFT + t (an integer |t| < 2^51 held in the low bits), the bits of
/// EXP_SHIFT - t, for the table lookup of e^-ax.
#[inline(always)]
pub(crate) fn neg_kd(kd: f64) -> f64 {
    f64::from_bits((2 * EXP_SHIFT.to_bits()).wrapping_sub(kd.to_bits()))
}

/// The reduced argument of e^(+-ax) for 1/8 <= ax <= 711, with t = round(ax*2^14/log(2)),
/// so that e^(+-ax) = 2^(+-t/2^14) * e^(+-dx), dx = ax - t*log(2)/2^14, |dx| < 2^-15.5
/// (without FMA ax*2^14/log(2) is rounded first, which can move t by one: then
/// |dx| <= (1/2 + 2^-29)*log(2)/2^14 still):
///
/// - `kd` = EXP_SHIFT + t, for `exp2_dd` (and `neg_kd(kd)` for e^-ax);
/// - e^dx = 1 + `dxh` + `rp`, e^-dx = 1 - `dxh` + `rm`, with `dxh` exact;
///
/// With FMA, `dxh` = ax - t*L2H with L2H = RN(log(2)/2^14) is exact (a multiple of
/// 2^-67 below 2^-15.4), and the rest dxl = -t*L2L (L2L ~ log(2)/2^14 - L2H,
/// |dxl| < 2^-45.2) enters `rp`, `rm` linearly and through dxh*dxl: |rp|, |rm| < 2^-31.9,
/// within 2^-76.
///
/// Without FMA, ax - t*L2HI with a 28-bit L2HI is exact, -t*L2LO is rounded within
/// 2^-71 (log(2)/2^14 - L2HI - L2LO is below 2^-98.3, 2^-73.3 after scaling by t), and
/// their two-sum gives `dxh` (|dxh| < 2^-15.5) and dxl (|dxl| <= 2^-69), which enters
/// `rp`, `rm` linearly: |rp|, |rm| < 2^-31.9, within 2^-70.6.
///
/// The Taylor terms of e^dx - 1 - dx are kept to degree 4 (the degree 5 one is below
/// 2^-84).
pub(crate) struct ExpArg {
    pub(crate) kd: f64,
    pub(crate) dxh: f64,
    pub(crate) rp: f64,
    pub(crate) rm: f64,
}

#[inline(always)]
pub(crate) fn exp_arg<B: ExpfBackend>(ax: f64, bk: &B) -> ExpArg {
    static OPQ_K: crate::common::Opq<[f64; 5]> = crate::common::Opq([
        f64::from_bits(0x40d71547652b82fe), // 2^14/log(2)
        f64::from_bits(0x3f062e42fefa39ef), // L2H
        f64::from_bits(0x3b9abc9e3b39803f), // L2L
        f64::from_bits(0x3f062e42fe000000), // L2HI
        f64::from_bits(0x3d3f473de6af278f), // L2LO
    ]);
    const C6: f64 = f64::from_bits(0x3fc5555555555555);
    const C24: f64 = f64::from_bits(0x3fa5555555555555);
    let k = crate::common::opaque_consts(&OPQ_K);
    let kd = bk.fma(ax, k[0], EXP_SHIFT);
    let t = kd - EXP_SHIFT;
    // e^(+-dx) - 1 -+ dxh = +-lp + dxh^2*(1/2 +- dxh/6) + dxh^4/24, the rest below 2^-76
    let (dxh, lp, lm) = if B::HAS_FMA {
        let dxh = bk.fma(t, -k[1], ax);
        let dxl = t * -k[2];
        (dxh, bk.fma(dxl, dxh, dxl), bk.fma(dxl, dxh, -dxl))
    } else {
        // ax - t*L2HI is exact, and so is its two-sum with -t*L2LO (rounded within
        // 2^-71): dx = dxh + dxl exactly, |dxh| < 2^-15.5, |dxl| <= 2^-69 (so that
        // dxh*dxl is below 2^-84)
        let d0 = bk.fma(t, -k[3], ax);
        let d1 = t * -k[4];
        let dxh = d0 + d1;
        let z = dxh - d0;
        let dxl = (d0 - (dxh - z)) + (d1 - z);
        (dxh, dxl, -dxl)
    };
    let x2 = dxh * dxh;
    let x4 = x2 * x2;
    let pp = bk.fma(dxh, C6, 0.5);
    let pm = bk.fma(-dxh, C6, 0.5);
    ExpArg {
        kd,
        dxh,
        rp: bk.fma(x4, C24, bk.fma(x2, pp, lp)),
        rm: bk.fma(x4, C24, bk.fma(x2, pm, lm)),
    }
}

/// 2^(t/2^14) = 2^ie * (zh + zl) for kd = EXP_SHIFT + t, zh in [1, 2), |zl| < 2^-51,
/// relative error below 2^-103 (as `exp2_table`, with the low product summed in a
/// shorter chain).
#[inline(always)]
pub(crate) fn exp2_dd<B: ExpfBackend>(kd: f64, bk: &B) -> (i64, f64, f64) {
    let ki = kd.to_bits();
    let a = DoubleDouble::from_bit_pair(EXP2_DIV128.0[((ki >> 7) & 127) as usize]);
    let b = DoubleDouble::from_bit_pair(EXP2_DIV16384.0[(ki & 127) as usize]);
    let ie = (ki.wrapping_sub(EXP_SHIFT.to_bits()) as i64) >> 14;
    let cross = bk.fma(a.hi, b.lo, a.lo * b.hi);
    if !B::HAS_FMA && cfg!(target_pointer_width = "64") {
        // Without FMA the Dekker product is long: a.hi, b.hi in [1, 2) with
        // a.hi*b.hi < 2, so the product of their 53-bit significands lies in
        // [2^104, 2^105) and splits exactly into zh (truncated) and zl in [0, 2^-52).
        const M: u64 = (1 << 52) - 1;
        let am = (a.hi.to_bits() & M) | (1 << 52);
        let bm = (b.hi.to_bits() & M) | (1 << 52);
        let p = am as u128 * bm as u128;
        let zh = f64::from_bits(((p >> 52) as u64 & M) | (1023 << 52));
        // 2^-52*(1 + pl*2^-52) - 2^-52 = pl*2^-104, exactly
        let zl = f64::from_bits((p as u64 & M) | (971 << 52)) - f64::from_bits(971 << 52);
        return (ie, zh, zl + cross);
    }
    let z = bk.exact_mult(a.hi, b.hi);
    (ie, z.hi, z.lo + cross)
}

/// n - q*d for q ~ n/d (so that n - RN(q*d) is exact), within 2^-105|n|.
#[inline(always)]
pub(crate) fn div_residual<B: ExpfBackend>(n: f64, q: f64, d: f64, bk: &B) -> f64 {
    if B::HAS_FMA {
        bk.fma(-q, d, n)
    } else {
        let p = bk.exact_mult(q, d);
        (n - p.hi) - p.lo
    }
}

/// The low part of (zh + zl)*e^dx = zh + lo, for zh in [1, 2): the roundings of
/// zh*dxh + zh*rp and of lo, both below 2^-14.5, each within 2^-68, plus that of the
/// product zh*dxh without FMA (within 2^-68); the products with zl and rp are rounded
/// within 2^-84. The table low part comes last, as it is the latest input.
#[inline(always)]
pub(crate) fn exp_lo<B: ExpfBackend>(zh: f64, zl: f64, a: &ExpArg, bk: &B) -> f64 {
    let p = bk.fma(zh, a.dxh, zh * a.rp);
    bk.fma(zl, 1.0 + a.dxh, p)
}

/// 2^e as a double, for -1022 <= e <= 1023.
#[inline(always)]
pub(crate) fn pow2i(e: i64) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// x + x^3*(c1 + y*q) for y = x*x = x2 (exact double-double) and q ~ Q(y), as an
/// unnormalized pair (hi, lo), plus x2.hi^2.
///
/// The term x2*c1 is formed in double-double, so only y^2*q and the low parts are
/// rounded: x2.hi^2 against y^2 (3 roundings), the products with q and x (2) give
/// below 2^-50.6*|x*y^2*q|, plus |x*y^2| times the error of q, plus 2^-102*|x|.
#[inline(always)]
pub(crate) fn odd_series<B: ExpfBackend>(
    x: f64,
    x2: DoubleDouble,
    c1: DoubleDouble,
    q: f64,
    bk: &B,
) -> (f64, f64, f64) {
    let t1 = bk.exact_mult(x2.hi, c1.hi);
    let t1h = t1.hi;
    let t1l = t1.lo + bk.fma(x2.hi, c1.lo, x2.lo * c1.hi);
    let x4 = x2.hi * x2.hi;
    let cl = bk.fma(x4, q, t1l);
    let pp = bk.exact_mult(x, t1h);
    let ph = pp.hi;
    let pl = bk.fma(x, cl, pp.lo);
    let s = x + ph;
    let lo = ((x - s) + ph) + pl;
    (s, lo, x4)
}

/// sinh(x)/x = 1 + x^2/(2*3)*(1 + x^2/(4*5)*(1 + ...)), 16 levels, for |x| < 1/2:
/// the remainder is below 2^-149 and the result within about 2^-124.
#[cold]
#[inline(never)]
pub(crate) fn sinh_dyadic_small(x: f64) -> f64 {
    let one = DyadicFloat128::new_from_f64(1.0);
    let dx = DyadicFloat128::new_from_f64(x);
    let x2 = dx * dx;
    let mut s = one;
    for k in (1..=16u64).rev() {
        s = one + dyadic_div_small(x2 * s, (2 * k) * (2 * k + 1));
    }
    (dx * s).fast_as_f64()
}

/// asinh(x)/x = 1 - y/(2*3)*(1 - 3^2*y/(4*5)*(1 - 5^2*y/(6*7)*(...))), 32 levels, for
/// |x| < 1/4: the remainder is below 2^-134 and the result within about 2^-122.
#[cold]
#[inline(never)]
pub(crate) fn asinh_dyadic_small(x: f64) -> f64 {
    let one = DyadicFloat128::new_from_f64(1.0);
    let dx = DyadicFloat128::new_from_f64(x);
    let x2 = dx * dx;
    let mut s = one;
    for k in (1..=32u64).rev() {
        let c = DyadicFloat128::new_from_f64(((2 * k - 1) * (2 * k - 1)) as f64);
        s = one - dyadic_div_small(x2 * s * c, (2 * k) * (2 * k + 1));
    }
    (dx * s).fast_as_f64()
}

/// atanh(x)/x = 1 + y/3 + y^2/5 + ..., 32 terms, for |x| < 1/4: the remainder is below
/// 2^-134 and the result within about 2^-122.
#[cold]
#[inline(never)]
pub(crate) fn atanh_dyadic_small(x: f64) -> f64 {
    let one = DyadicFloat128::new_from_f64(1.0);
    let dx = DyadicFloat128::new_from_f64(x);
    let x2 = dx * dx;
    let mut s = dyadic_div_small(one, 65);
    for k in (0..32u64).rev() {
        s = dyadic_div_small(one, 2 * k + 1) + x2 * s;
    }
    (dx * s).fast_as_f64()
}

/// log(w) for w = wh*(1 + c), normal wh > 0 and |c| < 2^-50, as (h, l, e): `log_core`
/// of wh plus c, as log(1 + c) = c - c^2/2 + ... The bound e is that of `log_core` plus
/// 2^-99, which covers c^2/2 (below 2^-101), the rounding of the sum s.lo + c (below
/// 2^-105|h|, |h| < 2^6 here) and an error of the caller's c below 2^-100.
#[inline(always)]
pub(crate) fn log_w<B: ExpfBackend>(wh: f64, c: f64, bias: i64, bk: &B) -> (f64, f64, f64) {
    let (s, err) = log_core(wh.to_bits(), bias, bk);
    (s.hi, s.lo + c, err + f64::from_bits(0x39c0000000000000))
}

/// First stage of log(w) for w = wh*(1 + c), normal wh > 0 and |c| < 2^-50 within
/// 2^-100, as (h, l, e) from `log_fast`: its bound 2^-50 u^2 + 2^-85, plus the roundings
/// of p + c and of l -+ e (each below 2^-54 u^2 + 2^-106, as |p| <= 0.51 u^2 + 2^-34),
/// c^2/2 and the error of c: e = 2^-49.5 u^2 + 2^-84.
#[inline(always)]
pub(crate) fn log_w_fast<B: ExpfBackend>(wh: f64, c: f64, bias: i64, bk: &B) -> (f64, f64, f64) {
    let (h, p, u2) = log_fast(wh.to_bits(), bias, bk);
    let e = bk.fma(
        u2,
        f64::from_bits(0x3cd6a09e667f3bcd), // 2^-49.5
        f64::from_bits(0x3ab0000000000000), // 2^-84
    );
    (h, p + c, e)
}

/// x + x^3*(c1 + c2*y + y^2*q) for y = x*x = x2 (exact double-double) and q ~ Q(y),
/// as an unnormalized pair (hi, lo), plus x2.hi^3. Both x2*c1 and y^2*c2 are formed in
/// double-double, for |c2*y| <= |c1|/2: x2.hi^3 against y^3 (5 roundings) and the
/// products with q and x (2) give below 2^-50.1*|x*y^3*q|, plus |x*y^3| times the error
/// of q, plus 2^-102*|x|.
#[inline(always)]
pub(crate) fn odd_series2<B: ExpfBackend>(
    x: f64,
    x2: DoubleDouble,
    c1: DoubleDouble,
    c2: DoubleDouble,
    q: f64,
    bk: &B,
) -> (f64, f64, f64) {
    let y2 = bk.exact_mult(x2.hi, x2.hi);
    let y2h = y2.hi;
    let y2l = bk.fma(2.0 * x2.hi, x2.lo, y2.lo);
    let t1 = bk.exact_mult(x2.hi, c1.hi);
    let t1h = t1.hi;
    let t1l = t1.lo + bk.fma(x2.hi, c1.lo, x2.lo * c1.hi);
    let t2 = bk.exact_mult(y2h, c2.hi);
    let t2h = t2.hi;
    let t2l = t2.lo + bk.fma(y2h, c2.lo, y2l * c2.hi);
    let ch = t1h + t2h;
    let cerr = (t1h - ch) + t2h;
    let y3 = y2h * x2.hi;
    let cl = bk.fma(y3, q, (cerr + t1l) + t2l);
    let pp = bk.exact_mult(x, ch);
    let ph = pp.hi;
    let pl = bk.fma(x, cl, pp.lo);
    let s = x + ph;
    let lo = ((x - s) + ph) + pl;
    (s, lo, y3)
}
