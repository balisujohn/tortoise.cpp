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
use crate::common::{dd_fmla, f_fmla, is_odd_integer};
use crate::double_double::DoubleDouble;
use crate::gamma::lgamma_tables::{
    LGAMMA_COSPI_TAYLOR, LGAMMA_LOG_SINC, LGAMMA_NEG_ZEROS, LGAMMA_POLY, LGAMMA_SINPI_TAYLOR,
    LGAMMA_STIRLING, LGAMMA_TAYLOR_AT_2,
};
use crate::logs::{fast_log_d_to_dd, fast_log_dd, log_dd, log1p_dd};
use crate::polyeval::{f_polyeval4, f_polyeval8};
use crate::rounding::CpuFloor;
use crate::sincospi_tables::SINPI_K_PI_OVER_64;

#[cold]
fn lgamma_0p5_to_1(dx: f64, v_log: DoubleDouble) -> DoubleDouble {
    // Log[Gamma[x+1]]
    // <<FunctionApproximations`
    // ClearAll["Global`*"]
    // f[x_]:=LogGamma[x+1]
    // {err0,approx}=MiniMaxApproximation[f[z],{z,{0.5,0.99999999999999999},9,9},WorkingPrecision->90]
    // num=Numerator[approx][[1]];
    // den=Denominator[approx][[1]];
    // poly=den;
    // coeffs=CoefficientList[poly,z];
    // TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50},ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
    const P: [(u64, u64); 10] = [
        (0xb967217bfcc647c2, 0xbcc9b2c47481ff4f),
        (0xbc7eff78623354d7, 0xbfe2788cfc6fb552),
        (0xbc9886c6f42886e0, 0xbff3c6a7f676cf4c),
        (0x3c77ed956ff8e661, 0xbfdaf57ee2a64253),
        (0x3c8723f3a5de4fd5, 0x3feb961a3d8bbe89),
        (0x3c8848ddf2e2726f, 0x3fedc9f11015d4ca),
        (0xbc799f3b76da571b, 0x3fd7ac6e82c07787),
        (0xbc5cb131b054a5f5, 0x3fb103e7e288f4da),
        (0x3bfe93ab961d39a4, 0x3f74789410ab2cf5),
        (0x3babcb1e8a573475, 0x3f1d74e78621d316),
    ];

    let [p_num] = DoubleDouble::horner_pairs_f64(dx, [&P[0..=9]]);

    const Q: [(u64, u64); 10] = [
        (0x0000000000000000, 0x3ff0000000000000),
        (0xbca99871cf68ff41, 0x400c87945e972c56),
        (0xbc8292764aa01c02, 0x401477d734273be4),
        (0xbcaf0f1758e16cb3, 0x400e53c84c87f686),
        (0xbc901825b170e576, 0x3ff8c99df9c66865),
        (0x3c78af0564323160, 0x3fd629441413e902),
        (0x3c3293dd176164f3, 0x3fa42e466fd1464e),
        (0xbbf3fbc18666280b, 0x3f5f9cd4c60c4e7d),
        (0xbb4036ba7be37458, 0x3efb2d3ed43aab6f),
        (0xbaf7a3a7d5321f53, 0xbe665e3fadf143a6),
    ];

    let [mut p_den] = DoubleDouble::horner_pairs_f64(dx, [&Q[1..=9]]);
    p_den = DoubleDouble::mul_f64_add_f64(p_den, dx, f64::from_bits(0x3ff0000000000000));
    DoubleDouble::full_dd_sub(DoubleDouble::div(p_num, p_den), v_log)
}

#[cold]
fn lgamma_1_to_4(dx: f64, v_log: DoubleDouble) -> DoubleDouble {
    // Log[Gamma[x+1]]
    // <<FunctionApproximations`
    // ClearAll["Global`*"]
    // f[x_]:=LogGamma[x+1]
    // {err0,approx}=MiniMaxApproximation[f[z],{z,{1.0000000000000000001,4},13,13},WorkingPrecision->90]
    // num=Numerator[approx][[1]];
    // den=Denominator[approx][[1]];
    // poly=den;
    // coeffs=CoefficientList[poly,z];
    // TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50},ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
    const P: [(u64, u64); 14] = [
        (0x398e8eb32d541d21, 0xbcf55335b06a5df1),
        (0xbc60fc919ad95ffb, 0xbfe2788cfc6fb2c4),
        (0x3c98d8e5e64ea307, 0xbffb5e5c82450af5),
        (0x3c778a3bdabcdb1f, 0xbff824ecfcecbcd5),
        (0x3c77768d59db11a0, 0x3fd6a097c5fa0036),
        (0x3c9f4a74ad888f08, 0x3ff9297ba86cc14e),
        (0xbc97e1e1819d78bd, 0x3ff3dd0025109756),
        (0xbc6f1b00b6ce8a2a, 0x3fdfded97a03f2f3),
        (0xbc55487a80e322fe, 0x3fbd5639f2258856),
        (0x3bede86c7e0323ce, 0x3f8f7261ccd00da5),
        (0x3bcde1ee8e81b7b5, 0x3f52fbfb5a8c7221),
        (0x3ba8ed54c3db7fde, 0x3f07d48361a072b6),
        (0xbb4c30e2cdaa48f2, 0x3eaa8661f0313183),
        (0xbac575d303dd9b93, 0x3e3205d52df415e6),
    ];

    let [p_num] = DoubleDouble::horner_pairs_f64(dx, [&P[0..=13]]);

    const Q: [(u64, u64); 14] = [
        (0x0000000000000000, 0x3ff0000000000000),
        (0x3cbde8d771be8aba, 0x40118da297250deb),
        (0xbccdbba67547f5dc, 0x4020589156c4058c),
        (0x3caca498a3ea822e, 0x4020e9442d441e22),
        (0xbca6a7d3651d1b42, 0x40156480b1dc22fe),
        (0x3ca79ba727e70ad6, 0x40013006d1e5d08c),
        (0x3c8c2b824cfce390, 0x3fe1b0eb2f75de3f),
        (0xbc5208ab1ad4d8e0, 0x3fb709e145993376),
        (0xbc21d64934aab809, 0x3f825ee5a8799658),
        (0x3bc29531f5a4518d, 0x3f40ed532b6bffdd),
        (0x3b994fb11dace77e, 0x3ef052da92364c6d),
        (0xbb1f0fb3869f715e, 0x3e8b6bbbe7aae5eb),
        (0x3a81d8373548a8a8, 0x3e09b5304c6d77ba),
        (0x3992e1e6b163e1f7, 0xbd50eee2d9d4e7b9),
    ];

    let [mut p_den] = DoubleDouble::horner_pairs_f64(dx, [&Q[1..=13]]);
    p_den = DoubleDouble::mul_f64_add_f64(p_den, dx, f64::from_bits(0x3ff0000000000000));
    let mut k = DoubleDouble::div(p_num, p_den);
    k = DoubleDouble::from_exact_add(k.hi, k.lo);
    DoubleDouble::full_dd_sub(k, v_log)
}

/// Evaluates lgamma(c + t) = c0 + t * (c1 + t * (c2 + t * (c3 + ...)))
/// where c0, c1, c2 are double-double, and the tail is evaluated in double.
///
/// Relative error is below 2^-63.
#[inline(always)]
pub(crate) fn lgamma_poly(t: f64, c: &[u64; 15]) -> DoubleDouble {
    let t2 = t * t;
    let t4 = t2 * t2;
    let p0 = f_fmla(t, f64::from_bits(c[7]), f64::from_bits(c[6]));
    let p1 = f_fmla(t, f64::from_bits(c[9]), f64::from_bits(c[8]));
    let p2 = f_fmla(t, f64::from_bits(c[11]), f64::from_bits(c[10]));
    let p3 = f_fmla(t, f64::from_bits(c[13]), f64::from_bits(c[12]));
    let q0 = f_fmla(t2, p1, p0);
    let q1 = f_fmla(t2, p3, p2);
    let q2 = f_fmla(t4, f64::from_bits(c[14]), q1);
    let r = f_fmla(t4, q2, q0);
    // s2 = c2 + t * r
    let s2h = f64::from_bits(c[4]);
    let s2l = f_fmla(t, r, f64::from_bits(c[5]));
    // s1 = c1 + t * s2
    let ph = t * s2h;
    let pl = f_fmla(t, s2l, dd_fmla(t, s2h, -ph));
    let s1 = DoubleDouble::from_full_exact_add(f64::from_bits(c[2]), ph);
    let s1l = s1.lo + (f64::from_bits(c[3]) + pl);
    // s0 = c0 + t * s1
    let ph = t * s1.hi;
    let pl = f_fmla(t, s1l, dd_fmla(t, s1.hi, -ph));
    let s0 = DoubleDouble::from_full_exact_add(f64::from_bits(c[0]), ph);
    let s0l = s0.lo + (f64::from_bits(c[1]) + pl);
    DoubleDouble::from_exact_add(s0.hi, s0l)
}

/// Absolute error bound of [lgamma_poly].
///
/// Error is dominated by rounding of the tail that starts at c3*t^3.
#[inline(always)]
fn lgamma_poly_err(t: f64, c: &[u64; 15], r: DoubleDouble) -> f64 {
    let c3 = f64::from_bits(c[6] & 0x7fff_ffff_ffff_ffff);
    let t3 = (t * t) * f64::from_bits(t.to_bits() & 0x7fff_ffff_ffff_ffff);
    f_fmla(
        t3 * c3,
        f64::from_bits(0x3ce0000000000000),              // 2^-49
        r.hi.abs() * f64::from_bits(0x3bc0000000000000), // 2^-67
    )
}

/// sin(pi*x) for 0 < x <= 0.5 with relative error around 2^-100
#[inline]
fn sinpi_accurate(x: f64) -> DoubleDouble {
    let k = (x * 64. + 0.5) as usize;
    let y = f_fmla(k as f64, -1. / 64., x); // exact
    let y2 = DoubleDouble::from_exact_mult(y, y);

    let mut s = DoubleDouble::from_bit_pair(LGAMMA_SINPI_TAYLOR[7]);
    let mut c = DoubleDouble::from_bit_pair(LGAMMA_COSPI_TAYLOR[7]);
    for i in (0..7).rev() {
        s = DoubleDouble::mul_add(s, y2, DoubleDouble::from_bit_pair(LGAMMA_SINPI_TAYLOR[i]));
        c = DoubleDouble::mul_add(c, y2, DoubleDouble::from_bit_pair(LGAMMA_COSPI_TAYLOR[i]));
    }
    s = DoubleDouble::mult_f64(s, y);
    if k == 0 {
        return s;
    }
    let sin_k = DoubleDouble::from_bit_pair(SINPI_K_PI_OVER_64[k]);
    let cos_k = DoubleDouble::from_bit_pair(SINPI_K_PI_OVER_64[k + 32]);
    let a = DoubleDouble::mult(sin_k, c);
    let b = DoubleDouble::mult(cos_k, s);
    DoubleDouble::full_dd_add(a, b)
}

/// Computes log(pi / (x * |sin(pi*x)|)), x > 0 and x is not an integer
#[inline]
fn reflection_accurate(ax: f64) -> DoubleDouble {
    let y1 = ax.cpu_floor();
    let mut fraction = ax - y1;
    if fraction > 0.5 {
        fraction = 1. - fraction; // exact
    }
    let a = sinpi_accurate(fraction);
    let den = DoubleDouble::mult_f64(a, ax);
    let den = DoubleDouble::from_exact_add(den.hi, den.lo);
    let mut l = log_dd(den.hi);
    // log(hi + lo) = log(hi) + log(1 + lo/hi)
    l = DoubleDouble::full_add_f64(l, den.lo / den.hi);
    const LOG_PI: DoubleDouble =
        DoubleDouble::from_bit_pair((0x3c67abf2ad8d5088, 0x3ff250d048e7a1bd));
    DoubleDouble::full_dd_sub(LOG_PI, l)
}

/// lgamma(x) around its zeros at negative x.
///
/// lgamma(x0 + t) = a1*t + a2*t^2 + ...
/// `x0` is stored as triple-double, so `t` keeps full double-double precision
/// even if `x` is the closest floating point number to the root.
#[cold]
#[inline(never)]
fn lgamma_near_negative_zero(x: f64, ax: f64) -> DoubleDouble {
    let n = ax.cpu_floor();
    let fraction = ax - n;
    let n = n as usize;
    let split = if n == 2 { 0.6 } else { 0.5 };
    let idx = 2 * (n - 2) + (fraction > split) as usize;
    let z = &LGAMMA_NEG_ZEROS[idx];
    // x - x0.hi is exact since x is very close to x0
    let d = x - f64::from_bits(z[0]);
    let mut t = DoubleDouble::from_full_exact_add(d, -f64::from_bits(z[1]));
    t.lo -= f64::from_bits(z[2]);
    let t = DoubleDouble::from_exact_add(t.hi, t.lo);

    let p = f_polyeval4(
        t.hi,
        f64::from_bits(z[11]),
        f64::from_bits(z[12]),
        f64::from_bits(z[13]),
        f64::from_bits(z[14]),
    );
    let mut r = DoubleDouble::f64_mul_f64_add(
        p,
        t.hi,
        DoubleDouble::new(f64::from_bits(z[10]), f64::from_bits(z[9])),
    );
    r = DoubleDouble::mul_add(
        r,
        t,
        DoubleDouble::new(f64::from_bits(z[8]), f64::from_bits(z[7])),
    );
    r = DoubleDouble::mul_add(
        r,
        t,
        DoubleDouble::new(f64::from_bits(z[6]), f64::from_bits(z[5])),
    );
    r = DoubleDouble::mul_add(
        r,
        t,
        DoubleDouble::new(f64::from_bits(z[4]), f64::from_bits(z[3])),
    );
    let r = DoubleDouble::mult(r, t);
    DoubleDouble::from_exact_add(r.hi, r.lo)
}

/// lgamma(2 + u) for |u| <= 0.05 by Taylor series, keeps full relative accuracy around zero
#[inline]
fn lgamma_taylor_at_2(u: f64) -> DoubleDouble {
    let mut p = DoubleDouble::from_bit_pair(LGAMMA_TAYLOR_AT_2[21]);
    for i in (0..21).rev() {
        p = DoubleDouble::mul_f64_add(p, u, DoubleDouble::from_bit_pair(LGAMMA_TAYLOR_AT_2[i]));
    }
    let p = DoubleDouble::from_exact_add(p.hi, p.lo);
    DoubleDouble::mult_f64(p, u)
}

/// Stirling series for y >= 12
///
/// lgamma(y) = (y - 1/2) * log(y) - y + log(2*pi)/2 + sum(B(2k)/(2k*(2k-1)*y^(2k-1)))
#[inline]
fn stirling_accurate(y: DoubleDouble) -> DoubleDouble {
    let y_recip = y.recip();
    let y_sqr = DoubleDouble::mult(y_recip, y_recip);
    let mut p = DoubleDouble::from_bit_pair(LGAMMA_STIRLING[19]);
    for i in (0..19).rev() {
        p = DoubleDouble::mul_add(p, y_sqr, DoubleDouble::from_bit_pair(LGAMMA_STIRLING[i]));
    }
    let p = DoubleDouble::mult(p, y_recip);

    const LOG2_PI_OVER_2: DoubleDouble =
        DoubleDouble::from_bit_pair((0xbc865b5a1b7ff5df, 0x3fed67f1c864beb5));

    // log(hi + lo) = log(hi) + log(1 + lo/hi)
    let y_log = DoubleDouble::full_add_f64(log_dd(y.hi), y.lo / y.hi);
    // y - 1/2
    let mut ym = DoubleDouble::from_full_exact_add(y.hi, -0.5);
    ym.lo += y.lo;
    let ym = DoubleDouble::from_exact_add(ym.hi, ym.lo);

    let mut r = DoubleDouble::mult(ym, y_log);
    r = DoubleDouble::full_dd_sub(r, y);
    r = DoubleDouble::full_dd_add(r, LOG2_PI_OVER_2);
    DoubleDouble::full_dd_add(r, p)
}

/// lgamma(x) for 0 < x < 12 by the recurrence
///
/// lgamma(x) = lgamma(x + k) - log(x * (x + 1) * ... * (x + k - 1))
#[inline]
fn lgamma_shifted(ax: f64) -> DoubleDouble {
    let k = (12. - ax).ceil() as usize;
    let mut prod = DoubleDouble::new(0., ax);
    for j in 1..k {
        prod = DoubleDouble::mult(prod, DoubleDouble::from_full_exact_add(ax, j as f64));
        prod = DoubleDouble::from_exact_add(prod.hi, prod.lo);
    }
    let y = DoubleDouble::from_full_exact_add(ax, k as f64);
    let s = stirling_accurate(y);
    let p_log = DoubleDouble::full_add_f64(log_dd(prod.hi), prod.lo / prod.hi);
    DoubleDouble::full_dd_sub(s, p_log)
}

/// Slow path when fast one cannot decide rounding.
#[cold]
#[inline(never)]
fn lgamma_accurate(ax: f64, is_positive: bool) -> DoubleDouble {
    if ax < 0.05 {
        // lgamma(x) = lgamma(1 + x) - log(|x|) = lgamma(2 + x) - log(1 + x) - log(|x|)
        let x = if is_positive { ax } else { -ax };
        let v = DoubleDouble::full_dd_sub(lgamma_taylor_at_2(x), log1p_dd(x));
        return DoubleDouble::full_dd_sub(v, log_dd(ax));
    }
    let r = if ax <= 0.5 {
        lgamma_shifted(ax)
    } else if ax < 0.95 {
        lgamma_0p5_to_1(ax, log_dd(ax))
    } else if ax < 1.05 {
        // lgamma(x) = lgamma(x + 1) - log(x), where both terms have high relative
        // accuracy around 1
        let dx = ax - 1.; // exact
        DoubleDouble::full_dd_sub(lgamma_taylor_at_2(dx), log1p_dd(dx))
    } else if (ax - 2.).abs() < 0.05 {
        lgamma_taylor_at_2(ax - 2.)
    } else if ax <= 4. {
        lgamma_1_to_4(ax, log_dd(ax))
    } else if ax < 12. {
        lgamma_shifted(ax)
    } else {
        stirling_accurate(DoubleDouble::new(0., ax))
    };
    if is_positive {
        r
    } else {
        DoubleDouble::full_dd_sub(reflection_accurate(ax), r)
    }
}

#[inline]
pub(crate) fn lgamma_core(x: f64) -> (DoubleDouble, i32) {
    let (r, err, signgam) = lgamma_fast(x);
    let ub = r.hi + (r.lo + err);
    let lb = r.hi + (r.lo - err);
    if ub == lb {
        return (r, signgam);
    }
    let ax = f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff);
    (lgamma_accurate(ax, x.is_sign_positive()), signgam)
}

/// Stirling's approximation for x >= 12, returns approximation and its absolute error bound
///
/// lgamma(x) = (x - 1/2) * log(x) - x + log(2*pi)/2 + 1/(12*x) - 1/(360*x^3) + ...
///
/// With `half = 0.5` computes lgamma(x) + log(x) instead.
#[inline(always)]
pub(crate) fn lgamma_stirling_parts(ax: f64, half: f64) -> (DoubleDouble, f64) {
    let d_log = fast_log_d_to_dd(ax);
    // (x - 1/2) * log(x), x - 1/2 is exact for x < 2^52
    let xm = DoubleDouble::from_exact_add(ax, half);
    let ph = xm.hi * d_log.hi;
    let pl = f_fmla(
        xm.lo,
        d_log.hi,
        f_fmla(xm.hi, d_log.lo, dd_fmla(xm.hi, d_log.hi, -ph)),
    );
    // log(x) > 2.48, so |ph| > |x|
    let s0 = DoubleDouble::from_exact_sub(ph, ax);

    // y = 1/x in double-double
    let yh = 1. / ax;
    let yl = dd_fmla(-ax, yh, 1.) * yh;
    let y2 = yh * yh;
    // Bernoulli coefficients generated by SageMath:
    // var('x')
    // def bernoulli_terms(x, N):
    //     S = 0
    //     for k in range(1, N+1):
    //         B = bernoulli(2*k)
    //         term = (B / (2*k*(2*k-1))) * x**((2*k-1))
    //         S += term
    //     return S
    //
    // terms = bernoulli_terms(x, 9)
    let tail = f_polyeval8(
        y2,
        f64::from_bits(0xbf66c16c16c16c17),
        f64::from_bits(0x3f4a01a01a01a01a),
        f64::from_bits(0xbf43813813813814),
        f64::from_bits(0x3f4b951e2b18ff23),
        f64::from_bits(0xbf5f6ab0d9993c7d),
        f64::from_bits(0x3f7a41a41a41a41a),
        f64::from_bits(0xbf9e4286cb0f5398),
        f64::from_bits(0x3fc6fe96381e0680),
    ) * (y2 * yh);
    // y / 12
    const C12_HI: f64 = f64::from_bits(0x3fb5555555555555);
    const C12_LO: f64 = f64::from_bits(0x3c55555555555555);
    let ch = yh * C12_HI;
    let cl = f_fmla(yl, C12_HI, f_fmla(yh, C12_LO, dd_fmla(yh, C12_HI, -ch))) + tail;

    // log(2*pi)/2
    const LOG2_PI_OVER_2_HI: f64 = f64::from_bits(0x3fed67f1c864beb5);
    const LOG2_PI_OVER_2_LO: f64 = f64::from_bits(0xbc865b5a1b7ff5df);
    let s1 = DoubleDouble::from_exact_add(s0.hi, LOG2_PI_OVER_2_HI);
    let s2 = DoubleDouble::from_exact_add(s1.hi, ch);
    let lo = ((s0.lo + pl) + (s1.lo + s2.lo)) + (LOG2_PI_OVER_2_LO + cl);
    // not normalized: lo holds the tail of the series, |lo| < 2^-19
    let r = DoubleDouble::new(lo, s2.hi);

    // truncation error is bounded by the first omitted term B(20)/(20*19*x^19) < 1.4/x^19,
    // fast_log_d_to_dd relative error is 2^-73.5
    let y4 = y2 * y2;
    let y8 = y4 * y4;
    let y19 = (y8 * y8) * (y2 * yh);
    (r, y19 * 1.5)
}

/// Stirling series for x >= 12 with absolute error bound, see [lgamma_stirling_parts]
#[inline(always)]
fn lgamma_stirling_fast(ax: f64, half: f64) -> (DoubleDouble, f64) {
    let (r, trunc) = lgamma_stirling_parts(ax, half);
    let r = DoubleDouble::from_exact_add(r.hi, r.lo);
    let err = f_fmla(
        r.hi.abs(),
        f64::from_bits(0x3b70000000000000), // 2^-72
        trunc,
    );
    (r, err)
}

/// Fast path, returns approximation, its absolute error bound and sign of gamma(x)
#[inline(always)]
fn lgamma_fast(x: f64) -> (DoubleDouble, f64, i32) {
    let ax = f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff);

    if x.is_sign_positive() {
        if ax >= 12. {
            if ax >= f64::from_bits(0x7f5754d9278b51a6) {
                // x >= 0x1.006df1bfac84ep+1015, overflow
                return (DoubleDouble::new(0., f64::INFINITY), 0., 1);
            }
            let (r, err) = lgamma_stirling_fast(ax, -0.5);
            return (r, err, 1);
        }
        // lgamma(x) is approximated by polynomials around c = 1/2 + i/32 on [1/2; 1 - 1/32),
        // around c = 1 + i/16 on [1 - 1/32; 4), and around c = 4 + i/4 on [4, 12).
        // see notes/lgamma_tables.py
        if ax >= 0.5 {
            let (c, t) = if ax < 0.96875 {
                let i = (ax * 32. - 15.5) as usize;
                let t = f_fmla(i as f64, -0.03125, ax - 0.5); // exact
                (&LGAMMA_POLY[82 + i], t)
            } else if ax < 4. {
                let i = (ax * 16. - 15.5) as usize;
                let t = f_fmla(i as f64, -0.0625, ax - 1.); // exact
                (&LGAMMA_POLY[i], t)
            } else {
                let i = (ax * 4. - 15.5) as usize;
                let t = f_fmla(i as f64, -0.25, ax - 4.); // exact
                (&LGAMMA_POLY[49 + i], t)
            };
            let r = lgamma_poly(t, c);
            return (r, lgamma_poly_err(t, c, r), 1);
        }
        if ax == 0. {
            return (DoubleDouble::new(0., f64::INFINITY), 0., 1);
        }
        // lgamma(x) = lgamma(x + 1) - log(x)
        let i = (ax * 16. + 0.5) as usize;
        let t = f_fmla(i as f64, -0.0625, ax); // exact
        let c = &LGAMMA_POLY[i];
        let p = lgamma_poly(t, c);
        let d_log = fast_log_d_to_dd(ax);
        // fast_log_d_to_dd relative error is 2^-73.5 when x < 1/sqrt(2)
        let err = f_fmla(
            d_log.hi.abs(),
            f64::from_bits(0x3b60000000000000), // 2^-73
            lgamma_poly_err(t, c, p),
        );
        return (DoubleDouble::full_dd_sub(p, d_log), err, 1);
    }

    if ax < 1. {
        if ax == 0. {
            return (DoubleDouble::new(0., f64::INFINITY), 0., -1);
        }
        // lgamma(-x) = lgamma(2 - x) - log(x * (1 - x)), 0 < x < 1
        let u = DoubleDouble::from_full_exact_sub(1., ax);
        let i = (u.hi * 16. + 0.5) as usize;
        let t = f_fmla(i as f64, -0.0625, u.hi) + u.lo;
        let c = &LGAMMA_POLY[i];
        let p = lgamma_poly(t, c);
        let den = DoubleDouble::quick_mult_f64(u, ax);
        let den = DoubleDouble::from_exact_add(den.hi, den.lo);
        let d_log = fast_log_dd(den);
        // x * (1 - x) <= 0.25, hence fast_log_dd relative error is 2^-73.5
        let err = f_fmla(
            d_log.hi.abs(),
            f64::from_bits(0x3b60000000000000), // 2^-73
            lgamma_poly_err(t, c, p),
        );
        return (DoubleDouble::full_dd_sub(p, d_log), err, -1);
    }

    let y1 = ax.cpu_floor();
    if y1 == ax {
        // pole
        let is_odd = (!is_odd_integer(x)) as i32;
        return (DoubleDouble::new(0., f64::INFINITY), 0., 1 - (is_odd << 1));
    }
    // gamma(x) is negative in (-2n-1,-2n), thus when fx is odd
    let is_odd = (!is_odd_integer(y1)) as i32;
    let signgam = 1 - (is_odd << 1);

    let r;
    let err;
    if ax < 4. {
        // lgamma(x) = lgamma(x + k) - log(|x * (x + 1) * ... * (x + k - 1)|)
        // where 1 < x + k < 2.
        // All x + j are exact here, hence product keeps its relative accuracy near the poles.
        let k = y1 as usize + 2;
        let mut acc = [
            DoubleDouble::from_exact_mult(x, x + 1.),
            DoubleDouble::new(0., x + 2.),
        ];
        let mut j = 3usize;
        let mut w = 1usize;
        while j + 1 < k {
            let q = DoubleDouble::from_exact_mult(x + j as f64, x + (j + 1) as f64);
            acc[w] = DoubleDouble::quick_mult(acc[w], q);
            w ^= 1;
            j += 2;
        }
        if j < k {
            acc[w] = DoubleDouble::quick_mult_f64(acc[w], x + j as f64);
        }
        let prod = DoubleDouble::quick_mult(acc[0], acc[1]);
        let sgn = if prod.hi < 0. { -1. } else { 1. };
        let prod = DoubleDouble::from_exact_add(prod.hi * sgn, prod.lo * sgn);
        let d_log = fast_log_dd(prod);

        let z = x + k as f64; // exact
        let i = (z * 16. - 15.5) as usize;
        let t = f_fmla(i as f64, -0.0625, z - 1.); // exact
        let c = &LGAMMA_POLY[i];
        let p = lgamma_poly(t, c);
        // fast_log_dd relative error is 2^-73.5, 2^-67 if argument is around 1
        err = f_fmla(
            d_log.hi.abs(),
            f64::from_bits(0x3b60000000000000), // 2^-73
            lgamma_poly_err(t, c, p) + f64::from_bits(0x3bb0000000000000), // 2^-68
        );
        r = DoubleDouble::full_dd_sub(p, d_log);
    } else if ax < 12. {
        // Reflection formula, see below:
        // lgamma(x) = -log(f * |x|) - log(sinc(f)) - lgamma(|x|)
        let mut fraction = ax - y1; // excess over the boundary
        if fraction > 0.5 {
            fraction = 1. - fraction; // exact
        }
        let i = (fraction * 32. + 0.5) as usize;
        let t = f_fmla(i as f64, -0.03125, fraction); // exact
        let c = &LGAMMA_LOG_SINC[i];
        let p = lgamma_poly(t, c);

        let j = (ax * 4. - 15.5) as usize;
        let u = f_fmla(j as f64, -0.25, ax - 4.); // exact
        let cg = &LGAMMA_POLY[49 + j];
        let g = lgamma_poly(u, cg);

        let d_log = fast_log_dd(DoubleDouble::from_exact_mult(fraction, ax));
        // fast_log_dd relative error is 2^-73.5, 2^-67 if argument is around 1
        err = f_fmla(
            d_log.hi.abs(),
            f64::from_bits(0x3b60000000000000), // 2^-73
            (lgamma_poly_err(t, c, p) + lgamma_poly_err(u, cg, g))
                + f64::from_bits(0x3bb0000000000000), // 2^-68
        );
        let v = DoubleDouble::full_dd_add(DoubleDouble::full_dd_add(p, d_log), g);
        r = DoubleDouble::new(-v.lo, -v.hi);
    } else {
        // For negative x, since (G is gamma function)
        // -x*G(-x)*G(x) = pi/sin(pi*x),
        // we have
        // G(x) = pi/(sin(pi*x)*(-x)*G(-x))
        // since G(-x) is positive, sign(G(x)) = sign(sin(pi*x)) for x<0
        // Hence, for x<0, signgam = sign(sin(pi*x)) and
        // lgamma(x) = log(|Gamma(x)|) = log(pi/(|x*sin(pi*x)|)) - lgamma(-x);
        //
        // sin(pi*x) = pi * f * sinc(f), where f is distance to the nearest integer, then
        // lgamma(x) = -log(f) - log(sinc(f)) - (lgamma(-x) + log(-x))
        let mut fraction = ax - y1; // excess over the boundary
        if fraction > 0.5 {
            fraction = 1. - fraction; // exact
        }
        // log(sin(pi*f)/(pi*f)) is approximated by polynomials around c = i/32,
        // see notes/lgamma_tables.py
        let i = (fraction * 32. + 0.5) as usize;
        let t = f_fmla(i as f64, -0.03125, fraction); // exact
        let c = &LGAMMA_LOG_SINC[i];
        let p = lgamma_poly(t, c);
        let d_log = fast_log_d_to_dd(fraction);
        let (s, s_err) = lgamma_stirling_fast(ax, 0.5);
        // fast_log_d_to_dd relative error is 2^-73.5 since f <= 0.5
        err = f_fmla(
            d_log.hi.abs(),
            f64::from_bits(0x3b60000000000000), // 2^-73
            (s_err + lgamma_poly_err(t, c, p)) + f64::from_bits(0x3b90000000000000), // 2^-70
        );
        let v = DoubleDouble::full_dd_add(DoubleDouble::full_dd_add(p, d_log), s);
        r = DoubleDouble::new(-v.lo, -v.hi);
    }
    // lgamma(x) has two zeros in each interval (-n-1, -n) for n >= 2, where either
    // formula cancels out.
    if r.hi.abs() < f64::from_bits(0x3f10000000000000) && (2. ..15.).contains(&ax) {
        return (lgamma_near_negative_zero(x, ax), 0., signgam);
    }
    (r, err, signgam)
}

/// Computes log(gamma(x))
///
/// ulp 0.5
pub fn f_lgamma(x: f64) -> f64 {
    let nx = x.to_bits().wrapping_shl(1);
    if nx >= 0xfeaea9b24f16a34cu64 || nx == 0 {
        // |x| >= 0x1.006df1bfac84ep+1015, zero, inf or NaN
        if x.is_nan() {
            return f64::NAN;
        }
        return f64::INFINITY;
    }

    lgamma_core(x).0.to_f64()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_lgamma() {
        assert_eq!(f_lgamma(0.), f64::INFINITY);
        assert_eq!(f_lgamma(-0.), f64::INFINITY);
        assert_eq!(f_lgamma(-4.039410591125488), -0.001305303022594149);
        assert_eq!(f_lgamma(-2.000001907348633), 12.47664749001284);
        assert_eq!(
            f_lgamma(0.0000000000000006939032951805219),
            34.90419906721559
        );
        assert_eq!(f_lgamma(0.9743590354901843), 0.01534797880086699);
        assert_eq!(f_lgamma(1.9533844296518055), -0.019000687007583488);
        assert_eq!(f_lgamma(1.9614259600725743), -0.015824770893504085);
        assert_eq!(f_lgamma(1.961426168688831), -0.015824687947423532);
        assert_eq!(f_lgamma(2.0000000026484486), 0.0000000011197225706325235);
        assert_eq!(f_lgamma(f64::INFINITY), f64::INFINITY);
        assert!(f_lgamma(f64::NAN).is_nan());
        // assert_eq!(f_lgamma(1.2902249255008019e301),
        //            8932652024571557000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.);
        assert_eq!(
            f_lgamma(2.000000000000014),
            0.000000000000006008126761947661
        );
        assert_eq!(f_lgamma(-2.74999999558122), 0.004487888879321723);
        assert_eq!(
            f_lgamma(0.00000000000001872488985570349),
            31.608922747730112
        );
        assert_eq!(f_lgamma(-2.7484742253727745), 0.0015213685011468314);
        assert_eq!(f_lgamma(0.9759521409866919), 0.014362097695996162);
        assert_eq!(f_lgamma(1.), 0.);
        assert_eq!(f_lgamma(2.), 0.);
        assert_eq!(f_lgamma(-3.), f64::INFINITY);
        assert_eq!(f_lgamma(0.5), 0.5723649429247001);
        // around 1
        assert_eq!(f_lgamma(0.9999999999999989), 6.408381213480016e-16);
        assert_eq!(f_lgamma(0.9521390092413307), 0.029555520555017315);
        assert_eq!(f_lgamma(1.0312161805831888), -0.017228952849367898);
        // zeros at negative x
        assert_eq!(f_lgamma(-2.4570247382208006), 5.619192358950097e-17);
        assert_eq!(f_lgamma(-12.000000002087905), -0.00010981574949264991);
        assert_eq!(f_lgamma(-13.000000000160849), -0.0016094694163392275);
        assert_eq!(f_lgamma(5e-324), 744.4400719213812);
        assert_eq!(f_lgamma(-1e-300), 690.7755278982137);
        assert_eq!(f_lgamma(12.000000002087905), 17.50230785097393);
        assert_eq!(f_lgamma(-100.5), -364.90096830942736);
        assert_eq!(f_lgamma(1e300), 6.897755278982137e302);
        assert_eq!(f_lgamma(f64::MAX), f64::INFINITY);
        assert_eq!(f_lgamma(f64::NEG_INFINITY), f64::INFINITY);
    }
}
