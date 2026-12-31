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
// Close to a rounding boundary, repeat the computation with two words.
// Keep this code out of the hot path and share the arithmetic helpers.
use super::{INV_SQRT_2PI, central::correction};
use crate::double_double::DoubleDouble as D;
use crate::exponents::i0_exp_accurate;
use crate::gamma::lgamma_tables::LGAMMA_STIRLING;
use crate::logs::log_dd;

fn dd(t: f64) -> D {
    D::new(0., t)
}

#[inline(never)]
fn add(a: D, b: D) -> D {
    D::full_dd_add(a, b)
}

#[inline(never)]
fn mul(a: D, b: D) -> D {
    D::mult(a, b)
}

#[inline(never)]
fn div(a: D, b: D) -> D {
    let t = D::div(a, b);
    D::from_exact_add(t.hi, t.lo)
}

fn ln(t: D) -> D {
    D::full_add_f64(log_dd(t.hi), t.lo / t.hi)
}

fn exponential(x: D) -> D {
    mul(i0_exp_accurate(x.hi), D::from_exact_add(1., x.lo))
}

fn stirling(x: D) -> D {
    let r = div(dd(1.), x);
    let [p] = D::horner_pairs_px(mul(r, r), [&LGAMMA_STIRLING.0]);
    mul(p, r)
}

// R(t) = t*ln(t) - t - ln Gamma(t).
fn log_norm(mut t: D) -> D {
    let mut s = dd(0.);
    while t.hi < 12. {
        let next = add(t, dd(1.));
        s = add(s, add(dd(1.), mul(next, ln(div(t, next)))));
        t = next;
    }
    const HALF_LN_2PI: D = D::from_bit_pair((0xbc865b5a1b7ff5df, 0x3fed67f1c864beb5));
    add(s, add(mul(dd(0.5), ln(t)), -add(stirling(t), HALF_LN_2PI)))
}

fn loss(t: D, d: D, sx: D) -> D {
    let z = div(d, t);
    if z.hi.abs() >= 0.01 {
        return add(d, -mul(t, ln(div(sx, t))));
    }
    let mut p = dd(0.);
    for i in (2..=15).rev() {
        p = add(div(dd(1.), dd(i as f64)), -mul(p, z));
    }
    mul(mul(d, z), p)
}

fn fraction_dd(a: D, b: D, x: D, lambda: D) -> D {
    let s = add(a, b);
    let mut p0 = dd(0.);
    let mut q0 = dd(1.);
    let mut p = dd(1.);
    let mut q = add(lambda, p);
    let mut factor = mul(s, x);
    for i in 1..=2048 {
        let n = dd(i as f64);
        let an = add(a, dd((2 * i) as f64));
        let w = div(mul(n, mul(add(b, -n), x)), add(an, dd(-1.)));
        let den = add(add(lambda, dd((2 * i + 1) as f64)), mul(dd(2.), w));
        let num = mul(mul(w, factor), div(add(an, dd(1.)), an));
        let pn = add(mul(den, p), mul(num, p0));
        let qn = add(mul(den, q), mul(num, q0));
        let diff = add(mul(pn, q), -mul(qn, p));
        if diff.hi.abs() < 1e-24 * pn.hi * q.hi {
            p = pn;
            q = qn;
            break;
        }
        p0 = p;
        q0 = q;
        p = pn;
        q = qn;
        if q.hi > 1e100 {
            p = mul(p, dd(1e-100));
            q = mul(q, dd(1e-100));
            p0 = mul(p0, dd(1e-100));
            q0 = mul(q0, dd(1e-100));
        }
        factor = mul(mul(add(s, n), x), div(add(a, n), an));
    }
    div(mul(p, add(a, dd(1.))), mul(q, a))
}

// Compute the normal tail independently. Near zero, integrate its
// Taylor series. Elsewhere use Laplace's continued fraction.
fn central_dd(a: f64, b: f64, d: D, lambda: f64, c: D) -> D {
    const N: D = D::new(-2.4923272022777301e-17, INV_SQRT_2PI);
    let z = if d.hi == 0. {
        dd(0.)
    } else {
        mul(d, dd(2.)).fast_sqrt()
    };
    let e = mul(N, exponential(-d));
    let tail = if z.hi <= 2. {
        let mut p = dd(1.);
        for i in (1..=32).rev() {
            p = add(dd(1.), div(mul(p, mul(dd(2.), d)), dd((2 * i + 1) as f64)));
        }
        add(dd(0.5), -mul(mul(e, z), p))
    } else {
        let mut m = dd(0.);
        for i in (1..=256).rev() {
            m = div(dd(i as f64), add(z, m));
        }
        div(e, add(z, m))
    };
    let h = (a * b / (a + b)).sqrt();
    let v = correction(a, b, h, z.hi.copysign(-lambda));
    let normal = if lambda < 0. {
        add(dd(1.), -tail)
    } else {
        tail
    };
    add(normal, -mul(mul(e, exponential(c)), dd(v)))
}

#[cold]
#[inline(never)]
pub(super) fn refine(a: f64, b: f64, x: f64, inverse: bool) -> f32 {
    let original = (a, b, x);
    let y = D::from_exact_sub(1., x);
    if a == 1. {
        let u = if x < 0.015625 {
            log1p_small(dd(-x))
        } else {
            ln(y)
        };
        return rounded(-expm1_dd(mul(dd(b), u)), original);
    }
    if inverse && b < 0.0078125 {
        return rounded(complement_dd(dd(b), dd(a), y), original);
    }
    let (a, b, x, y) = if inverse {
        (dd(b), dd(a), y, dd(x))
    } else {
        (dd(a), dd(b), dd(x), y)
    };
    let s = add(a, b);
    let lambda = add(mul(a, y), -mul(b, x));
    let d = add(loss(a, -lambda, mul(s, x)), loss(b, lambda, mul(s, y)));
    let v = if a.hi.min(b.hi) > 1e5 {
        let c = add(stirling(s), -add(stirling(a), stirling(b)));
        central_dd(a.hi, b.hi, d, lambda.hi, c)
    } else {
        let w = add(add(log_norm(a), log_norm(b)), -add(log_norm(s), d));
        mul(exponential(w), fraction_dd(a, b, x, lambda))
    };
    let result = if inverse { add(dd(1.), -v) } else { v };

    rounded(result, original)
}

// Use the series below 1/64 so the leading term survives even when
// 1+t or exp(t) rounds to 1 in two-word arithmetic.
fn log1p_small(t: D) -> D {
    let mut p = dd(0.);
    for j in (1..=16).rev() {
        p = add(div(dd(1.), dd(j as f64)), -mul(t, p));
    }
    mul(p, t)
}

fn expm1_dd(t: D) -> D {
    if t.hi.abs() >= 0.015625 {
        return add(exponential(t), dd(-1.));
    }
    let mut p = dd(1.);
    for j in (2..=12).rev() {
        p = add(dd(1.), div(mul(t, p), dd(j as f64)));
    }
    mul(t, p)
}

// Difference log Gamma(t+a) - log Gamma(t) for small a.
// Use the recurrence up to 12 and a divided difference of Stirling's series.
fn delta_dd(mut t: D, a: D) -> D {
    let mut v = dd(0.);
    while t.hi < 12. {
        v = add(v, -log1p_small(div(a, t)));
        t = add(t, dd(1.));
    }
    let r = div(dd(1.), t);
    let u = div(dd(1.), add(t, a));
    let c = &LGAMMA_STIRLING.0;
    let mut p = D::from_bit_pair(c[19]);
    let mut q = p;
    for k in (1..19).rev() {
        p = add(mul(p, mul(r, r)), D::from_bit_pair(c[k]));
        q = add(mul(q, mul(u, u)), p);
    }
    p = add(mul(p, mul(r, r)), D::from_bit_pair(c[0]));
    let dc = add(p, mul(mul(u, add(u, r)), q));
    let w = add(ln(t), dd(-1.));
    v = add(v, mul(a, add(w, -mul(mul(u, r), dc))));
    add(v, mul(add(add(t, a), dd(-0.5)), log1p_small(mul(a, r))))
}

fn complement_dd(a: D, b: D, x: D) -> D {
    let mut term = dd(1.);
    let mut sum = dd(0.);
    for n in 1..=112 {
        let k = dd(n as f64);
        term = mul(term, div(mul(x, add(k, -b)), k));
        let t = div(term, add(k, a));
        sum = add(sum, t);
        if t.hi.abs() <= sum.hi.abs() * 1e-26 {
            break;
        }
    }
    let v = add(delta_dd(add(b, dd(1.)), a), -delta_dd(dd(1.), a));
    let w = expm1_dd(add(mul(a, ln(x)), v));
    let u = add(w, mul(add(dd(1.), w), mul(a, sum)));
    div(add(a, -mul(b, u)), add(a, b))
}

// A dyadic leading term x^a/(a B(a,b)) can be exactly halfway between
// two floats. For tiny x even two words may lose the next term. Check
// the leading term directly using the terminating gamma product.
fn leading(a: f64, b: f64, x: f64) -> Option<f64> {
    let (n, t) = if a == a.trunc() && a <= 128. {
        (a as usize, D::from_full_exact_sub(b, 1.))
    } else if b == b.trunc() && b <= 128. {
        (b as usize - 1, dd(a))
    } else {
        return None;
    };
    let mut base = x;
    let mut power = a;
    while power != power.trunc() {
        base = base.sqrt();
        // The root of a binary32 dyadic, if exact, has at most 12 bits.
        if base.to_bits().trailing_zeros() < 40 {
            return None;
        }
        power *= 2.;
    }
    if power > 256. {
        return None;
    }
    let mut p = dd(1.);
    for _ in 0..power as usize {
        p = mul(p, dd(base));
    }
    for j in 1..=n {
        let k = dd(j as f64);
        p = div(mul(p, add(t, k)), k);
    }
    if p.lo == 0. { Some(p.hi) } else { None }
}

fn rounded(p: D, (a, b, x): (f64, f64, f64)) -> f32 {
    let h = D::from_exact_add(p.hi, p.lo);
    let t = h.hi;
    let f = t as f32;
    let bits = f.to_bits();
    let other = f32::from_bits(if (f as f64) < t {
        bits + 1
    } else {
        bits.saturating_sub(1)
    });
    if 2. * t != f as f64 + other as f64 {
        return f;
    }
    if x < 1e-8 && b * x < 1e-12 && leading(a, b, x) == Some(t) {
        // (1-u)^(b-1) is strictly below 1 for b>1 and above it for b<1.
        return if b > 1. { f.min(other) } else { f.max(other) };
    }
    // Allow for rounding noise in exact ties of the terminating fraction.
    if h.lo.abs() <= t * 1e-21 {
        return f;
    }
    if h.lo < 0. {
        f.min(other)
    } else {
        f.max(other)
    }
}
