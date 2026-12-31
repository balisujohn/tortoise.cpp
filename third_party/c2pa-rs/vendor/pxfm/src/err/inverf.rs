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
use super::inverf_tables::{ANCHORS, INV_FACT, POLY, Polynomial};
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::exponents::{ExpfBackend, GenericExpfBackend};
use crate::pow_exec::pow_log_1_b;

/// sqrt(pi)/2, the derivative of erfinv at zero.
pub(crate) const SQRT_PI_OVER_2: DoubleDouble =
    DoubleDouble::from_bit_pair((0xbc8618f13eb7ca89, 0x3fec5bf891b4ef6b));

// Below 2^-56 the nonlinear correction is below 2^-59 ulp. The closest
// possible linear product to a midpoint is over 0.99 * 2^-53 ulp away.
// See notes/erfinv.py for the significand bound.
#[inline]
fn tiny(x: f64) -> f64 {
    if GenericExpfBackend::HAS_FMA {
        // The high product residual is exact, even if y is subnormal.
        // Scale it by 2^106 to keep the low part until the final FMA.
        const SCALE: f64 = f64::from_bits(0x4690_0000_0000_0000);
        let y = x * SQRT_PI_OVER_2.hi;
        let sx = x * SCALE;
        let r = sx.mul_add(SQRT_PI_OVER_2.hi, -y * SCALE);
        let d = sx.mul_add(SQRT_PI_OVER_2.lo, r);
        return d.mul_add(1. / SCALE, y);
    }

    // Multiply the significand by floor(2^128 * sqrt(pi)/2).
    // A subnormal uses the same grid as the first normal binade.
    const C: u128 = 0xe2df_c48d_a77b_553c_e1d8_2906_aedc_9c1f;
    let bits = x.to_bits();
    let exponent = (bits >> 52).saturating_sub(1);
    let m = (bits - (exponent << 52)) as u128;
    let p = m * (C >> 64) + ((m * (C & u64::MAX as u128)) >> 64);
    // Keep two guard bits. Use the second if the product drops a binade.
    let top = (p >> 62) as u64;
    let down = u64::from((exponent > 0) & (top < 1 << 54));
    let rounded = ((top >> (1 - down)) + 1) >> 1;
    f64::from_bits(((exponent - down) << 52) + rounded)
}

// Compare erf at the exact midpoint of adjacent candidates with the input.
// Anchor at c=j/4 and let h = midpoint - c, so |h| <= 1/8 up to a rounding error.
// erf(c+h)-erf(c) = erf'(c)*h*integral_0^1 exp(a*t + b*t^2/2) dt,
// a=-2*c*h, b=-2*h^2. If d_k is the kth derivative of the integrand
// at 0, d_k = a*d_(k-1) + (k-1)*b*d_(k-2). Sum d_k/(k+1)! backwards.
// Use 128 significant bits here. Two binary64 words can lose the sign
// of the residual even for arguments very close to zero.
#[cold]
#[inline(never)]
fn refine(input: f64, complement: bool, lower: f64, upper: f64) -> f64 {
    debug_assert_eq!(upper.to_bits(), lower.to_bits() + 1);
    // Keep the wide arithmetic out of line to share it across the loop
    // and the reductions on either side.
    #[inline(never)]
    fn add(x: DyadicFloat128, y: DyadicFloat128) -> DyadicFloat128 {
        x + y
    }
    #[inline(never)]
    fn mul(x: DyadicFloat128, y: DyadicFloat128) -> DyadicFloat128 {
        x * y
    }
    let wide = DyadicFloat128::new_from_f64;
    let j = (lower * 4. + 0.5) as usize;
    let c = j as f64 * 0.25;
    let h = add(add(wide(lower), wide(-c)), wide((upper - lower) * 0.5));
    let a = mul(wide(-2. * c), h);
    let b = mul(mul(wide(-2.), h), h);
    // The positive majorant exp(|a|*R+|b|*R^2/2)/R^(n+1)
    // bounds the integral tail. See notes/erfinv.py.
    let n = if j <= 2 {
        32
    } else if j <= 24 {
        48
    } else {
        72
    };
    let mut next = INV_FACT.get(n);
    let mut next2 = DyadicFloat128::zero();
    for k in (0..n).rev() {
        let q = add(
            add(INV_FACT.get(k), mul(a, next)),
            mul(mul(b, wide((k + 1) as f64)), next2),
        );
        next2 = next;
        next = q;
    }
    let value = ANCHORS.get(2 * j);
    let derivative = ANCHORS.get(2 * j + 1);
    // The tail stores erfc(c) directly. Compare it with the exact
    // complement instead of subtracting nearly equal values around 1.
    let x = if (j <= 2) == complement {
        add(wide(1.), wide(-input))
    } else {
        wide(input)
    };
    let base = if j <= 2 {
        add(value, x.negated())
    } else {
        add(x, value.negated())
    };
    if add(base, mul(mul(derivative, h), next)).sign == DyadicSign::Pos {
        lower
    } else {
        upper
    }
}

// Split a+b*t. On every cell |b*t| < 0.4*a, so a-h is exact
// by Sterbenz and the unfused version can use FastTwoSum.
#[inline(always)]
fn step<B: ExpfBackend>(a: f64, b: f64, t: f64, bk: &B) -> DoubleDouble {
    if B::HAS_FMA {
        let h = bk.fma(b, t, a);
        DoubleDouble::new(bk.fma(b, t, a - h), h)
    } else {
        let p = bk.exact_mult(t, b);
        let s = DoubleDouble::from_exact_add(a, p.hi);
        DoubleDouble::new(s.lo + p.lo, s.hi)
    }
}

// Taylor series of erfinv(x)/x in z=x^2, through z^4 or z^9.
// At x < 0.01 the leading product needs a residual. Up to 1/16
// also keep the low part of z and the linear coefficient.
#[inline(always)]
fn small<B: ExpfBackend>(x: f64, bk: &B) -> (DoubleDouble, f64) {
    const C: [u64; 8] = [
        0x3fc053c2c0ab91c5,
        0x3fb62847c47dda48,
        0x3fb0a13189c6ef7a,
        0x3faa7c85c89bb08b,
        0x3fa5eeb1d488e312,
        0x3fa2aba98b98c6bc,
        0x3fa0398a906bd082,
        0x3f9ca6f47e062dc7,
    ];
    const C1: DoubleDouble = DoubleDouble::from_bit_pair((0xbc33ea2ef8dde075, 0x3fcdb29fb2fee5e4));
    if x < 0.01 {
        let t = x * x;
        let p = bk.fma(
            t * t,
            bk.fma(t, f64::from_bits(C[2]), f64::from_bits(C[1])),
            bk.fma(t, f64::from_bits(C[0]), C1.hi),
        );
        let h = bk.exact_mult(x, SQRT_PI_OVER_2.hi);
        let lo = bk.fma(x, bk.fma(t, p, SQRT_PI_OVER_2.lo), h.lo);
        let err = x * bk.fma(
            t,
            f64::from_bits(0x3cb0000000000000), // 2^-52
            f64::from_bits(0x3ab0000000000000), // 2^-84
        );
        return (DoubleDouble::new(lo, h.hi), err);
    }
    let z = bk.exact_mult(x, x);
    let t = z.hi;
    let t2 = t * t;
    let pair = |i: usize| bk.fma(t, f64::from_bits(C[i + 1]), f64::from_bits(C[i]));
    let p = bk.fma(
        t2 * t2,
        bk.fma(t2, pair(6), pair(4)),
        bk.fma(t2, pair(2), pair(0)),
    );
    let v = step(SQRT_PI_OVER_2.hi, C1.hi, t, bk);
    let lo = bk.fma(
        t2,
        p,
        bk.fma(z.lo, C1.hi, bk.fma(t, C1.lo, v.lo + SQRT_PI_OVER_2.lo)),
    );
    let y = bk.quick_mult_f64(DoubleDouble::new(lo, v.hi), x);
    let err = x * bk.fma(
        t2,
        f64::from_bits(0x3cc0000000000000), // 2^-51
        f64::from_bits(0x3ad0000000000000), // 2^-82
    );
    (y, err)
}

#[inline(always)]
fn polynomial<B: ExpfBackend, const LOG: bool>(
    row: &Polynomial,
    dx: DoubleDouble,
    bk: &B,
) -> (DoubleDouble, f64) {
    let t = dx.hi;
    let t2 = t * t;
    let t4 = t2 * t2;
    let c = |i: usize| f64::from_bits(row.hi[i]);
    let l = |i: usize| f64::from_bits(row.lo[i]);
    let pair = |i| bk.fma(t, c(i + 1), c(i));
    let quad = |i| bk.fma(t2, pair(i + 2), pair(i));
    let tail = bk.fma(t4, bk.fma(t4, quad(11), quad(7)), quad(3));
    // Coefficients 0..=2 have a second word. Start their Horner steps
    // independently of the Estrin tree for degrees 3..=14.
    let p = step(c(1), c(2), t, bk);
    let q = step(c(0), p.hi, t, bk);
    let mut pl = p.lo + l(1);
    let mut ql = q.lo + l(0);
    if LOG {
        pl = bk.fma(dx.lo, c(2), pl);
        ql = bk.fma(dx.lo, p.hi, ql);
    }
    let lo = bk.fma(t, bk.fma(t, bk.fma(t, tail, l(2)), pl), ql);
    // Allow 16u on the cubic term for rounding the tail and the low
    // word, plus a relative allowance for the fit and log reduction.
    let err = bk.fma(
        (t2 * t * c(3)).abs(),
        f64::from_bits(0x3ce0000000000000),        // 2^-49
        q.hi * f64::from_bits(0x3bc0000000000000), // 2^-67
    );
    (DoubleDouble::new(lo, q.hi), err)
}

#[inline(always)]
fn approximation<B: ExpfBackend, const COMPLEMENT: bool>(
    input: f64,
    bk: &B,
) -> (DoubleDouble, f64) {
    let (x, q) = if COMPLEMENT {
        (1. - input, input)
    } else {
        (input, 1. - input)
    };
    if x < 0.0625 {
        return small(x, bk);
    }
    // Split each binade into eight equal cells. At q <= 1/64,
    // interpolate erfcinv(exp(-z)) in z=-log(q) to cover the entire
    // tail, including q=2^-1074. Here 4 < z < 768.
    if q <= 0.015625 {
        let l = -pow_log_1_b(q, bk).0;
        let z = DoubleDouble::from_exact_add(l.hi, l.lo);
        let i = ((z.hi.to_bits() - 4f64.to_bits()) >> 49) as usize;
        let row = &POLY[47 + i];
        let t = DoubleDouble::from_exact_add(z.hi - row.center, z.lo);
        return polynomial::<B, true>(row, t, bk);
    }
    // Index by q=1-x, but form the remainder from the original input.
    // Both subtractions below are exact. Rounding q for x<1/2 can
    // only select a neighboring cell at a boundary.
    let i = ((1f64.to_bits() - q.to_bits()) >> 49) as usize;
    let row = &POLY[i - 1];
    let t = if COMPLEMENT {
        (1. - row.center) - q
    } else {
        x - row.center
    };
    polynomial::<B, false>(row, DoubleDouble::new(0., t), bk)
}

#[inline(always)]
fn run<B: ExpfBackend, const COMPLEMENT: bool>(input: f64, bk: &B) -> f64 {
    let (r, err) = approximation::<B, COMPLEMENT>(input, bk);
    let lower = r.hi + (r.lo - err);
    let upper = r.hi + (r.lo + err);
    if lower == upper {
        return lower;
    }
    refine(input, COMPLEMENT, lower, upper)
}

#[inline]
pub(super) fn inverf_core<const COMPLEMENT: bool>(x: f64) -> f64 {
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        #[target_feature(enable = "avx", enable = "fma")]
        unsafe fn fused<const COMPLEMENT: bool>(x: f64) -> f64 {
            run::<_, COMPLEMENT>(x, &crate::exponents::FmaBackend {})
        }
        if std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX and FMA are present.
            return unsafe { fused::<COMPLEMENT>(x) };
        }
    }
    run::<_, COMPLEMENT>(x, &GenericExpfBackend {})
}

/// Inverse error function.
///
/// ulp 0.5
pub fn f_erfinv(x: f64) -> f64 {
    let a = x.abs();
    let bits = a.to_bits();
    if bits >= 1f64.to_bits() {
        return if a == 1. {
            f64::INFINITY.copysign(x)
        } else {
            f64::NAN
        };
    }
    if bits < 0x3c70_0000_0000_0000 {
        return tiny(a).copysign(x);
    }
    inverf_core::<false>(a).copysign(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_boundaries() {
        // The first four results lie within 2^-50 ulp of a rounding midpoint.
        for (input, expected) in [
            (0x3ccc_b73f_f9dd_252c, 0x3cc9_72e0_2780_955f),
            (0x3cab_8686_241a_f59c, 0x3ca8_64d1_bcf3_0dda),
            (0x000d_8a20_39f9_11e3, 0x000b_ffc6_2a7e_fd85),
            (0x3c6b_3a57_aeaa_69b8, 0x3c68_214e_224f_abfa),
            (0x3c70_24b6_bd91_d9ee, 0x3c6c_9d0b_6729_2bea),
            (0x3f84_7ae1_47ad_94ce, 0x3f82_2680_c94c_3cab),
            (0x3fb1_50be_6644_ea00, 0x3fae_ba44_89ce_2b30),
            (0x3fee_eec0_5a7c_e434, 0x3ff8_12b3_9d7b_1947),
            (0x3fef_fff0_0000_002e, 0x4009_50f7_c43d_5453),
        ] {
            for sign in [0, 1u64 << 63] {
                let x = f64::from_bits(input | sign);
                assert_eq!(f_erfinv(x).to_bits(), expected | sign, "{x:?}");
            }
        }
        assert_eq!(f_erfinv(1.), f64::INFINITY);
        assert_eq!(f_erfinv(-1.), f64::NEG_INFINITY);
        assert!(f_erfinv(f64::from_bits(1f64.to_bits() + 1)).is_nan());
    }

    #[test]
    fn test_erfinv() {
        assert_eq!(f_erfinv(-0.0).to_bits(), (-0.0f64).to_bits());
        assert!(f_erfinv(f64::NEG_INFINITY).is_nan());
        assert!(f_erfinv(f64::INFINITY).is_nan());
        assert!(f_erfinv(f64::NAN).is_nan());
        assert_eq!(f_erfinv(f64::EPSILON), 1.9678190753608283e-16);
        assert_eq!(f_erfinv(-0.5435340000000265), -0.5265673336010599);
        assert_eq!(f_erfinv(0.5435340000000265), 0.5265673336010599);
        assert_eq!(f_erfinv(0.001000000000084706), 0.0008862271575416209);
        assert_eq!(f_erfinv(-0.001000000000084706), -0.0008862271575416209);
        assert_eq!(f_erfinv(0.71), 0.7482049711849852);
        assert_eq!(f_erfinv(-0.71), -0.7482049711849852);
        assert_eq!(f_erfinv(0.41), 0.381014610957532);
        assert_eq!(f_erfinv(-0.41), -0.381014610957532);
        assert_eq!(f_erfinv(0.32), 0.29165547581744206);
        assert_eq!(f_erfinv(-0.32), -0.29165547581744206);
        assert_eq!(f_erfinv(0.82), 0.9480569762323499);
        assert_eq!(f_erfinv(-0.82), -0.9480569762323499);
        assert_eq!(f_erfinv(0.05), 0.044340387910005497);
        assert_eq!(f_erfinv(-0.05), -0.044340387910005497);
        assert_eq!(f_erfinv(0.99), 1.8213863677184494);
        assert_eq!(f_erfinv(-0.99), -1.8213863677184494);
        assert_eq!(f_erfinv(0.9900000000867389), 1.8213863698392927);
        assert_eq!(f_erfinv(-0.9900000000867389), -1.8213863698392927);
        assert_eq!(f_erfinv(0.99999), 3.123413274341571);
        assert_eq!(f_erfinv(-0.99999), -3.123413274341571);
        // Once misrounded
        assert_eq!(f_erfinv(-0.25601639256598263), -0.23092876947816485);
        assert_eq!(f_erfinv(-0.24417071599334395), -0.21988354912525493);
        assert_eq!(f_erfinv(0.2358568287556122), 0.2121635386982157);
        assert_eq!(f_erfinv(0.062455130884058276), 0.055406062208926174);
        assert_eq!(f_erfinv(0.11898062019755978), 0.10583768914883288);
        assert_eq!(f_erfinv(0.05640673454966942), 0.050030879519991994);
        assert_eq!(f_erfinv(4.6826303477496394e-141), 4.149873096117942e-141);
        assert_eq!(f_erfinv(1.5e-308), 1.329340388179137e-308);
        assert_eq!(f_erfinv(5e-324), 5e-324);
    }
}
