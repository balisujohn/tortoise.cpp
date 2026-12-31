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

#![allow(clippy::excessive_precision)]

use crate::bessel::alpha1::{bessel_1_asympt_alpha_fast, bessel_1_asympt_alpha_hard};
use crate::bessel::beta1::{bessel_1_asympt_beta_fast, bessel_1_asympt_beta_hard};
use crate::bessel::i0::bessel_rsqrt_hard;
use crate::bessel::j1_coeffs::{J1_COEFFS, J1_ZEROS, J1_ZEROS_VALUE};
use crate::bessel::j1_coeffs_taylor::J1_COEFFS_TAYLOR;
use crate::common::f_fmla;
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::polyeval::{f_polyeval9, f_polyeval19};
use crate::rounding::CpuCeil;
use crate::rounding::CpuRound;
use crate::sin_helper::{sin_dd_small_fast, sin_f128_small};

/// Normalized jinc 2*J1(PI\*x)/(pi\*x)
pub fn f_jincpi(x: f64) -> f64 {
    let ux = x.to_bits().wrapping_shl(1);

    if ux >= 0x7ffu64 << 53 || ux <= 0x7960000000000000u64 {
        // |x| <= f64::EPSILON, |x| == inf, x == NaN
        if ux <= 0x7960000000000000u64 {
            // |x| <= f64::EPSILON
            return 1.0;
        }
        if x.is_infinite() {
            return 0.;
        }
        return x + f64::NAN; // x = NaN
    }

    let ax: u64 = x.to_bits() & 0x7fff_ffff_ffff_ffff;

    if ax < 0x4052a6784230fcf8u64 {
        // |x| < 74.60109
        if ax < 0x3fd3333333333333 {
            // |x| < 0.3
            return jincpi_near_zero(f64::from_bits(ax));
        }
        let scaled_pix = f64::from_bits(ax) * std::f64::consts::PI; // just test boundaries
        if scaled_pix < 74.60109 {
            return jinc_small_argument_fast(f64::from_bits(ax));
        }
    }

    jinc_asympt_fast(f64::from_bits(ax))
}

/*
   Evaluates:
   J1 = sqrt(2/(PI*x)) * beta(x) * cos(x - 3*PI/4 - alpha(x))
   discarding 1*PI/2 using identities gives:
   J1 = sqrt(2/(PI*x)) * beta(x) * sin(x - PI/4 - alpha(x))

   to avoid squashing small (-PI/4 - alpha(x)) into a large x actual expansion is:

   J1 = sqrt(2/(PI*x)) * beta(x) * sin((x mod 2*PI) - PI/4 - alpha(x))
*/
#[inline]
fn jinc_asympt_fast(ox: f64) -> f64 {
    if ox >= f64::from_bits(0x6cb0000000000000) {
        // |x| >= 2^716: the result, 0.2 * x^-1.5 at most, underflows to zero.
        // Such x is an even integer, so the sine is sin(-PI / 4 - alpha) < 0.
        // This also keeps products of x away from overflow.
        return -0.0;
    }

    const PI: DoubleDouble = DoubleDouble::new(
        f64::from_bits(0x3ca1a62633145c07),
        f64::from_bits(0x400921fb54442d18),
    );

    // 2^(3/2)/(Pi^2)
    // reduce argument 2*sqrt(2/(PI*(x*PI))) = 2*sqrt(2)/PI
    // adding additional pi from division then 2*sqrt(2)/PI^2
    const Z2_3_2_OVER_PI_SQR: DoubleDouble =
        DoubleDouble::from_bit_pair((0xbc76213a285b8094, 0x3fd25751e5614413));

    // The argument is a multiple of PI, so the reduction is done before
    // multiplying by PI, where it is exact:
    // k = round(x), q = (x - k) - 1/4, then
    // sin(x * PI - PI / 4 - alpha) = (-1)^k * sin(q * PI - alpha).
    // Reducing by 2 instead would leave sin(PI + tiny) for odd k, which
    // loses the accuracy next to zeros at x = k + 1/4.
    let kd = ox.cpu_round();
    let q = (ox - kd) - 0.25;
    // Parity of k: any double above 2^53 is an even integer, so k is clamped
    // to keep the conversion in range.
    let k = unsafe { kd.min(4611686018427387904.).to_int_unchecked::<i64>() };
    let sign = (k as u64 & 1) << 63;
    let angle = DoubleDouble::quick_mult_f64(PI, q);

    // 1 / x, and 1 / (PI * x) from it: one division for the whole expansion
    const INV_PI: DoubleDouble = DoubleDouble::new(
        f64::from_bits(0xbc76b01ec5417056),
        f64::from_bits(0x3fd45f306dc9c883),
    );
    let ox_recip = DoubleDouble::from_quick_recip(ox);
    let recip = DoubleDouble::quick_mult(ox_recip, INV_PI);

    let alpha = bessel_1_asympt_alpha_fast(recip);
    let beta = bessel_1_asympt_beta_fast(recip);

    // Without full subtraction cancellation happens sometimes
    let r0 = DoubleDouble::full_dd_sub(angle, alpha);

    let m_sin = sin_dd_small_fast(r0);
    let z0 = DoubleDouble::quick_mult(beta, m_sin);
    // 1 / sqrt(x) = sqrt(x) / x, where the correction of sqrt(x) uses
    // 1 / (2 * sqrt(x)) = sqrt(x) / (2 * x) to avoid dividing again.
    let s = ox.sqrt();
    let s2 = DoubleDouble::from_exact_mult(s, s);
    let s_lo = ((ox - s2.hi) - s2.lo) * (0.5 * s * ox_recip.hi);
    let dx_sqrt = DoubleDouble::quick_mult(DoubleDouble::new(s_lo, s), ox_recip);
    let scale = DoubleDouble::quick_mult(Z2_3_2_OVER_PI_SQR, dx_sqrt);
    let p = DoubleDouble::quick_mult(scale, z0);

    if ox >= f64::from_bits(0x6590000000000000) {
        // |x| >= 2^602: the result is close to the subnormal range or in it.
        return f64::from_bits(jinc_asympt_tiny(p, ox_recip).to_bits() ^ sign);
    }

    let v = DoubleDouble::quick_mult(p, ox_recip);

    // 2^-65 relative, as for J1 in its asymptotic expansion. Next to zeros
    // q * PI and alpha cancel, and what is left of their errors is absolute:
    // 2^-100 * |q| and 2^-77 * |alpha| in the sine, scaled as the result is.
    let err_r0 = f_fmla(
        alpha.hi.abs(),
        f64::from_bits(0x3b20000000000000),           // 2^-77
        q.abs() * f64::from_bits(0x39b0000000000000), // 2^-100
    );
    let err = f_fmla(
        v.hi.abs(),
        f64::from_bits(0x3be0000000000000), // 2^-65
        err_r0 * (scale.hi * ox_recip.hi),
    );
    let ub = v.hi + (v.lo + err);
    let lb = v.hi + (v.lo - err);
    if ub == lb {
        return f64::from_bits(ub.to_bits() ^ sign);
    }
    f64::from_bits(jinc_asympt_hard(ox, q).to_bits() ^ sign)
}

/// The asymptotic expansion in 128 bits, for results too close to a rounding
/// boundary. `q` is the exactly reduced argument, see [jinc_asympt_fast].
#[cold]
#[inline(never)]
fn jinc_asympt_hard(x: f64, q: f64) -> f64 {
    // PI = PI_HI + PI_LO
    const PI_HI: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -126,
        mantissa: 0xc90fdaa2_2168c234_c4c6628b_80dc1cd1_u128,
    };
    const PI_LO: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -256,
        mantissa: 0xa4093822_299f31d0_082efa98_ec4e6c89_u128,
    };
    const INV_PI: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -129,
        mantissa: 0xa2f9836e_4e441529_fc2757d1_f534ddc1_u128,
    };
    // 2^(3/2) / PI^2
    const Z2_3_2_OVER_PI_SQR: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -129,
        mantissa: 0x92ba8f2b_0a20953b_d8baf48f_ed7d110e_u128,
    };

    let recip_x = DyadicFloat128::accurate_reciprocal(x);
    // 1 / (PI * x)
    let recip = recip_x * INV_PI;

    let alpha = bessel_1_asympt_alpha_hard(recip);
    let beta = bessel_1_asympt_beta_hard(recip);

    // q * PI - alpha, with q * PI in two parts: next to a zero they cancel
    let r0 = if q == 0. {
        alpha.negated()
    } else {
        let dq = DyadicFloat128::new_from_f64(q);
        (dq * PI_HI - alpha) + dq * PI_LO
    };

    let m_sin = sin_f128_small(r0);

    let z0 = beta * m_sin;
    let r_sqrt = bessel_rsqrt_hard(x, recip_x);
    let scale = Z2_3_2_OVER_PI_SQR * r_sqrt * recip_x;
    (scale * z0).fast_as_f64()
}

/// Last product of the asymptotic expansion when the result may be subnormal:
/// it is done scaled by 2^512 and then rounded once to the grid of subnormals.
#[cold]
#[inline(never)]
fn jinc_asympt_tiny(p: DoubleDouble, ox_recip: DoubleDouble) -> f64 {
    const TWO_P512: f64 = f64::from_bits(0x5ff0000000000000);
    const TWO_M512: f64 = f64::from_bits(0x1ff0000000000000);
    let r = DoubleDouble::new(ox_recip.lo * TWO_P512, ox_recip.hi * TWO_P512);
    let v = DoubleDouble::quick_mult(p, r);
    // 2^-510: below it the scaled result is subnormal after scaling back
    const C: f64 = f64::from_bits(0x2010000000000000);
    if v.hi.abs() >= C {
        return v.to_f64() * TWO_M512;
    }
    // In [2^-510, 2^-509) doubles are spaced by 2^-562, the scaled spacing of
    // subnormals: adding C rounds to that grid, and the rest goes in one
    // more addition, so the sum is rounded only once.
    let c = f64::copysign(C, v.hi);
    let s = c + v.hi;
    let e = v.hi - (s - c);
    let t = s + (e + v.lo);
    f64::copysign((t - c) * TWO_M512, v.hi)
}

#[inline]
pub(crate) fn jincpi_near_zero(x: f64) -> f64 {
    // Polynomial Generated by Wolfram Mathematica:
    // <<FunctionApproximations`
    // ClearAll["Global`*"]
    // f[x_]:=2*BesselJ[1,x*Pi]/(x*Pi)
    // {err,approx}=MiniMaxApproximation[f[z],{z,{2^-23,0.3},7,7},WorkingPrecision->60]
    // poly=Numerator[approx][[1]];
    // coeffs=CoefficientList[poly,z];
    // TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50},ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
    // poly=Denominator[approx][[1]];
    // coeffs=CoefficientList[poly,z];
    // TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50},ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
    const P: [(u64, u64); 8] = [
        (0xbb3bddffe9450ca6, 0x3ff0000000000000),
        (0x3c4b0b0a7393eccb, 0xbfde4cd3c3c87615),
        (0xbc8f9f784e0594a6, 0xbff043283b1e383f),
        (0xbc7af77bca466875, 0x3fdee46673cf919f),
        (0xbc1b62837b038ea8, 0x3fd0b7cc55c9a4af),
        (0x3c6c08841871f124, 0xbfc002b65231dcdd),
        (0xbc36cf2d89ea63bc, 0xbf949022a7a0712b),
        (0xbbf535d492c0ac1c, 0x3f840b48910d5105),
    ];

    const Q: [(u64, u64); 8] = [
        (0x0000000000000000, 0x3ff0000000000000),
        (0x3c4aba6577f3253e, 0xbfde4cd3c3c87615),
        (0x3c52f58f82e3438c, 0x3fcbd0a475006cf9),
        (0x3c36e496237d6b49, 0xbfb9f4cea13b06e9),
        (0xbbbbf3e4ef3a28fe, 0x3f967ed0cee85392),
        (0x3c267ac442bb3bcf, 0xbf846e192e22f862),
        (0x3bd84e9888993cb0, 0x3f51e0fff3cfddee),
        (0x3bd7c0285797bd8e, 0xbf3ea7a621fa1c8c),
    ];

    let [p_num, p_den] = DoubleDouble::estrin_pairs_f64(x, [&P, &Q]);

    let v = DoubleDouble::div(p_num, p_den);

    // The rational approximation and its evaluation are good to about 2^-75.
    let err = v.hi * f64::from_bits(0x3bb0000000000000); // 2^-68
    let ub = v.hi + (v.lo + err);
    let lb = v.hi + (v.lo - err);
    if ub == lb {
        return ub;
    }
    jincpi_near_zero_hard(x)
}

/// Taylor series of 2 * J1(PI * x) / (PI * x) at zero in 128 bits:
/// sum of (-1)^k * (PI / 2)^(2k) / (k! * (k + 1)!) * x^(2k), for |x| < 0.3.
///
/// Generated in Python with mpmath.
#[cold]
#[inline(never)]
fn jincpi_near_zero_hard(x: f64) -> f64 {
    static C: [DyadicFloat128; 17] = [
        DyadicFloat128 {
            sign: DyadicSign::Pos,
            exponent: -127,
            mantissa: 0x80000000_00000000_00000000_00000000_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Neg,
            exponent: -127,
            mantissa: 0x9de9e64d_f22ef2d2_56e26cd9_808c1ac7_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Pos,
            exponent: -128,
            mantissa: 0x81e0f840_dad61d9a_9980f007_d76d129c_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Neg,
            exponent: -131,
            mantissa: 0xd5a45cee_5f7fc3db_51cc9747_ac518eef_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Pos,
            exponent: -134,
            mantissa: 0xd2db32db_fc1b1cae_c25a7f3d_df026b0c_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Neg,
            exponent: -137,
            mantissa: 0x8abce39d_29875d3a_b081e2c3_fad01bf4_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Pos,
            exponent: -141,
            mantissa: 0x826889a2_47baa289_19a90fca_8dcfd7f4_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Neg,
            exponent: -146,
            mantissa: 0xb7de4fb5_873867be_91c2b6b2_bee7cf81_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Pos,
            exponent: -151,
            mantissa: 0xc9a25f59_f104a154_f8228305_76fb1100_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Neg,
            exponent: -156,
            mantissa: 0xb0e4b422_71adbd9a_e8b2c075_d36c39b2_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Pos,
            exponent: -162,
            mantissa: 0xfdf1c2f2_fdc54f4b_3c3e9c5b_aae064a8_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Neg,
            exponent: -167,
            mantissa: 0x97e61943_dcfe191c_edecd675_c32d3b0b_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Pos,
            exponent: -173,
            mantissa: 0x99c31e7a_68df09be_f8a8aa38_58f7b95d_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Neg,
            exponent: -179,
            mantissa: 0x8569b4e6_957798f1_c99f3e89_c34232e0_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Pos,
            exponent: -186,
            mantissa: 0xc8a51dae_b2256fc2_d8905418_3e7f854c_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Neg,
            exponent: -192,
            mantissa: 0x8404e441_b28fdaf0_e8c57598_91df6bf2_u128,
        },
        DyadicFloat128 {
            sign: DyadicSign::Pos,
            exponent: -199,
            mantissa: 0x994a9517_c70bc807_e05a8202_91ad03bd_u128,
        },
    ];
    let dx = DyadicFloat128::new_from_f64(x);
    let x2 = dx * dx;
    let p = DyadicFloat128::horner(x2, &C[..17]);
    p.fast_as_f64()
}

/// This method on small range searches for nearest zero or extremum.
/// Then picks stored series expansion at the point end evaluates the poly at the point.
#[inline]
pub(crate) fn jinc_small_argument_fast(x: f64) -> f64 {
    const PI: DoubleDouble = DoubleDouble::new(
        f64::from_bits(0x3ca1a62633145c07),
        f64::from_bits(0x400921fb54442d18),
    );

    // let avg_step = 74.60109 / 47.0;
    // let inv_step = 1.0 / avg_step;

    let dx = DoubleDouble::quick_mult_f64(PI, x);

    const INV_STEP: f64 = 0.6300176043004198;

    let fx = dx.hi * INV_STEP;
    const J1_ZEROS_COUNT: f64 = (J1_ZEROS.len() - 1) as f64;
    let idx0 = unsafe { fx.min(J1_ZEROS_COUNT).to_int_unchecked::<usize>() };
    let idx1 = unsafe {
        fx.cpu_ceil()
            .min(J1_ZEROS_COUNT)
            .to_int_unchecked::<usize>()
    };

    let found_zero0 = DoubleDouble::from_bit_pair(J1_ZEROS[idx0]);
    let found_zero1 = DoubleDouble::from_bit_pair(J1_ZEROS[idx1]);

    let dist0 = (found_zero0.hi - dx.hi).abs();
    let dist1 = (found_zero1.hi - dx.hi).abs();

    let (found_zero, idx, dist) = if dist0 < dist1 {
        (found_zero0, idx0, dist0)
    } else {
        (found_zero1, idx1, dist1)
    };

    if idx == 0 {
        return jincpi_near_zero(x);
    }

    let r = DoubleDouble::quick_dd_sub(dx, found_zero);

    // We hit exact zero, value, better to return it directly
    if dist == 0. {
        return DoubleDouble::quick_mult_f64(
            DoubleDouble::from_f64_div_dd(f64::from_bits(J1_ZEROS_VALUE[idx]), dx),
            2.,
        )
        .to_f64();
    }

    let is_zero_too_close = dist.abs() < 1e-3;

    let c = if is_zero_too_close {
        &J1_COEFFS_TAYLOR[idx - 1]
    } else {
        &J1_COEFFS[idx - 1]
    };

    let p = f_polyeval19(
        r.hi,
        f64::from_bits(c[5].1),
        f64::from_bits(c[6].1),
        f64::from_bits(c[7].1),
        f64::from_bits(c[8].1),
        f64::from_bits(c[9].1),
        f64::from_bits(c[10].1),
        f64::from_bits(c[11].1),
        f64::from_bits(c[12].1),
        f64::from_bits(c[13].1),
        f64::from_bits(c[14].1),
        f64::from_bits(c[15].1),
        f64::from_bits(c[16].1),
        f64::from_bits(c[17].1),
        f64::from_bits(c[18].1),
        f64::from_bits(c[19].1),
        f64::from_bits(c[20].1),
        f64::from_bits(c[21].1),
        f64::from_bits(c[22].1),
        f64::from_bits(c[23].1),
    );

    let [mut z] = DoubleDouble::horner_pairs_px_from(r, [p], [&c[..=4]]);

    // 2 / (PI * x)
    const TWO_OVER_PI: DoubleDouble = DoubleDouble::new(
        f64::from_bits(0xbc86b01ec5417056),
        f64::from_bits(0x3fe45f306dc9c883),
    );
    let scale = DoubleDouble::quick_mult(DoubleDouble::from_quick_recip(x), TWO_OVER_PI);
    z = DoubleDouble::quick_mult(z, scale);

    // Only the tail of the series, p * r^5, is evaluated in double precision.
    // Its terms cancel each other, so the error is relative to the leading
    // coefficients and not to p: 16 ulp of them is taken. The rest is in
    // double-double, below 2^-96 for the series and 2^-98 relative for
    // the scaling.
    let r2 = r.hi * r.hi;
    let tail =
        (f64::from_bits(c[5].1).abs() + f64::from_bits(c[6].1).abs()) * (r2 * r2 * r.hi).abs();
    let err_series = f_fmla(
        tail,
        f64::from_bits(0x3ce0000000000000), // 2^-49
        f64::from_bits(0x39f0000000000000), // 2^-96
    );
    let err = f_fmla(
        z.hi.abs(),
        f64::from_bits(0x39d0000000000000), // 2^-98
        err_series * scale.hi,
    );
    let ub = z.hi + (z.lo + err);
    let lb = z.hi + (z.lo - err);

    if ub == lb {
        return ub;
    }

    j1_small_argument_dd(r, c, dx)
}

fn j1_small_argument_dd(r: DoubleDouble, c0: &[(u64, u64); 24], inv_scale: DoubleDouble) -> f64 {
    let c = &c0[15..];

    let p0 = f_polyeval9(
        r.to_f64(),
        f64::from_bits(c[0].1),
        f64::from_bits(c[1].1),
        f64::from_bits(c[2].1),
        f64::from_bits(c[3].1),
        f64::from_bits(c[4].1),
        f64::from_bits(c[5].1),
        f64::from_bits(c[6].1),
        f64::from_bits(c[7].1),
        f64::from_bits(c[8].1),
    );

    let c = c0;

    let mut p_e = DoubleDouble::mul_f64_add(r, p0, DoubleDouble::from_bit_pair(c[14]));
    p_e = DoubleDouble::mul_add(p_e, r, DoubleDouble::from_bit_pair(c[13]));
    p_e = DoubleDouble::mul_add(p_e, r, DoubleDouble::from_bit_pair(c[12]));
    p_e = DoubleDouble::mul_add(p_e, r, DoubleDouble::from_bit_pair(c[11]));
    p_e = DoubleDouble::mul_add(p_e, r, DoubleDouble::from_bit_pair(c[10]));
    p_e = DoubleDouble::mul_add(p_e, r, DoubleDouble::from_bit_pair(c[9]));
    p_e = DoubleDouble::mul_add(p_e, r, DoubleDouble::from_bit_pair(c[8]));
    p_e = DoubleDouble::mul_add(p_e, r, DoubleDouble::from_bit_pair(c[7]));
    p_e = DoubleDouble::mul_add(p_e, r, DoubleDouble::from_bit_pair(c[6]));
    p_e = DoubleDouble::mul_add(p_e, r, DoubleDouble::from_bit_pair(c[5]));
    p_e = DoubleDouble::mul_add(p_e, r, DoubleDouble::from_bit_pair(c[4]));
    p_e = DoubleDouble::mul_add(p_e, r, DoubleDouble::from_bit_pair(c[3]));
    p_e = DoubleDouble::mul_add(p_e, r, DoubleDouble::from_bit_pair(c[2]));
    p_e = DoubleDouble::mul_add(p_e, r, DoubleDouble::from_bit_pair(c[1]));
    p_e = DoubleDouble::mul_add(p_e, r, DoubleDouble::from_bit_pair(c[0]));

    let p = DoubleDouble::from_exact_add(p_e.hi, p_e.lo);
    let mut z = DoubleDouble::div(p, inv_scale);
    z.hi *= 2.;
    z.lo *= 2.;
    z.to_f64()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_jincpi() {
        assert_eq!(f_jincpi(f64::EPSILON), 1.0);
        assert_eq!(f_jincpi(0.000043242121), 0.9999999976931268);
        assert_eq!(f_jincpi(0.5000000000020244), 0.7217028449014163);
        assert_eq!(f_jincpi(73.81695991658546), -0.0004417546638317049);
        assert_eq!(f_jincpi(0.01), 0.9998766350182722);
        assert_eq!(f_jincpi(0.9), 0.28331697846510623);
        assert_eq!(f_jincpi(3.831705970207517), -0.036684415010255086);
        assert_eq!(f_jincpi(-3.831705970207517), -0.036684415010255086);
        assert_eq!(
            f_jincpi(0.000000000000000000000000000000000000008827127),
            1.0
        );
        assert_eq!(
            f_jincpi(-0.000000000000000000000000000000000000008827127),
            1.0
        );
        assert_eq!(f_jincpi(5.4), -0.010821736808448256);
        // x = k + 1/4 with a large odd k
        assert_eq!(
            f_jincpi(f64::from_bits(0x42eaa612b7eaa9e8)),
            f64::from_bits(0xb82bacaf2fcb696a)
        );
        // next to a zero in the asymptotic range
        assert_eq!(
            f_jincpi(f64::from_bits(0x40439fe0478d5f57)),
            f64::from_bits(0xbcf0aa40900dedc5)
        );
        // mid range, the result is close to -0.0039
        assert_eq!(
            f_jincpi(f64::from_bits(0x402af8b3b22b7d74)),
            f64::from_bits(0xbf70262030154b31)
        );
        // tiny argument
        assert_eq!(
            f_jincpi(f64::from_bits(0x3e501af810222d8e)),
            f64::from_bits(0x3feffffffffffffe)
        );
        // near zero path
        assert_eq!(
            f_jincpi(f64::from_bits(0x3fc1866afdc82f9b)),
            f64::from_bits(0x3fef4400b72edf9f)
        );
        // subnormal result
        assert_eq!(
            f_jincpi(f64::from_bits(0x6bb1234567891234)),
            f64::from_bits(0x80000000002ecc0b)
        );
        assert_eq!(
            f_jincpi(77.743162408196766932633181568235159),
            -0.00041799098646950523
        );
        assert_eq!(
            f_jincpi(84.027189586293545175976760219782591),
            -0.00023927934929850555
        );
        // underflow, and no NaN from intermediate overflow
        assert_eq!(f_jincpi(1e300).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_jincpi(-f64::MAX).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_jincpi(f64::NEG_INFINITY), 0.0);
        assert_eq!(f_jincpi(f64::INFINITY), 0.0);
        assert!(f_jincpi(f64::NAN).is_nan());
    }
}
