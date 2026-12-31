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
use crate::common::f_fmla;
use crate::double_double::DoubleDouble;
use crate::err::erf::erf_accurate;
use crate::err::erfc::erfc_asympt_accurate_dd;
use crate::err::erfcx::core_erfcx;
use crate::err::f_erfcx;
use crate::err::inverf::{SQRT_PI_OVER_2, inverf_core};
use crate::exponents::ldexp;
use crate::logs::{fast_log_d_to_dd, fast_log_dd};

#[inline]
fn inverf_asympt_small(z: DoubleDouble, zeta_sqrt: DoubleDouble) -> DoubleDouble {
    // Generated in Wolfram Mathematica:
    // <<FunctionApproximations`
    // ClearAll["Global`*"]
    // f[x_]:=InverseErf[Exp[-1/(x^2)]*(-1+Exp[1/(x^2)])]/(Sqrt[-Log[1-(Exp[-1/(x^2)]*(-1+Exp[1/(x^2)]))]] )
    // {err0, approx,err1}=MiniMaxApproximation[f[z],{z,{0.2,0.9999999},10,10},WorkingPrecision->90]
    // num=Numerator[approx];
    // den=Denominator[approx];
    // poly=num;
    // coeffs=CoefficientList[poly,z];
    // TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50}, ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
    const P: [(u64, u64); 11] = [
        (0x3c936555853a8b2c, 0x3ff0001df06a2515),
        (0x3cea488e802db3c3, 0x404406ba373221da),
        (0xbce27d42419754e3, 0x407b0442e38a9597),
        (0xbd224a407624cbdf, 0x409c9277e31ef446),
        (0x3d4f16ce65d6fea0, 0x40aec3ec005b1d8a),
        (0x3d105bc37bc61b58, 0x40b46be8f860f4d9),
        (0x3d5ca133dcdecaa0, 0x40b3826e6a32dad7),
        (0x3d1d52013ba8aa38, 0x40aae93a603cf3ea),
        (0xbd07a75306df0fc3, 0x4098ab8357dc2e51),
        (0x3d1bb6770bb7a27e, 0x407ebead00879010),
        (0xbbfcbff4a9737936, 0x3f8936117ccbff83),
    ];

    // See numerator generation above:
    // poly=den;
    // coeffs=CoefficientList[poly,z];
    // TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50}, ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
    const Q: [(u64, u64); 11] = [
        (0x0000000000000000, 0x3ff0000000000000),
        (0xbc75b1109d4a3262, 0x40440782efaab17f),
        (0x3d1f7775b207d84f, 0x407b2da74b0d39f2),
        (0xbd3291fdbab49501, 0x409dac8d9e7c90b2),
        (0xbd58d8fdd27707a9, 0x40b178dfeffa3192),
        (0xbd57fc74ad705ce0, 0x40bad19b686f219f),
        (0x3d4075510031f2cd, 0x40be70a598208cea),
        (0xbd5442e109152efb, 0x40b9683ef36ae330),
        (0x3d5398192933962e, 0x40b04b7c4c3ca8ee),
        (0x3d2d04d03598e303, 0x409bd0080799fbf1),
        (0x3d2a988eb552ef44, 0x40815a46f12bafe3),
    ];

    let [num, den] = DoubleDouble::estrin_pairs_cx(z, [&P, &Q]);
    let r = DoubleDouble::div(num, den);
    DoubleDouble::quick_mult(r, zeta_sqrt)
}

// branch for |x| > 0.9999 for extreme tail
#[cold]
fn inverf_asympt_long(z: DoubleDouble, zeta_sqrt: DoubleDouble) -> DoubleDouble {
    // First step rational approximant is generated, but it's ill-conditioned, thus
    // we're using taylor expansion to create Newton form at the point.
    // Generated in Wolfram Mathematica:
    // <<FunctionApproximations`
    // ClearAll["Global`*"]
    // f[x_]:=InverseErf[Exp[-1/(x^2)]*(-1+Exp[1/(x^2)])]/(Sqrt[-Log[1-(Exp[-1/(x^2)]*(-1+Exp[1/(x^2)]))]] )
    // {err0, approx}=MiniMaxApproximation[f[z],{z,{0.2,0.9999999},13,13},WorkingPrecision->90]
    // num=Numerator[approx][[1]];
    // den=Denominator[approx][[1]];
    // poly=num;
    // coeffs=CoefficientList[poly,z];
    // TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50}, ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
    const P: [(u64, u64); 14] = [
        (0x3c97612f9b24a614, 0x3ff0000ba84cc7a5),
        (0xbcee8fe2da463412, 0x40515246546f5d88),
        (0x3d2fa4a2b891b526, 0x40956b6837159b11),
        (0x3d5d673ffad4f817, 0x40c5a1aa3be58652),
        (0x3d8867a1e5506f88, 0x40e65ebb1e1e7c75),
        (0xbd9bbc0764ed8f5b, 0x40fd2064a652e5c2),
        (0xbda78e569c0d237f, 0x410a385c627c461c),
        (0xbdab3123ebc465d7, 0x4110f05ca2b65fe5),
        (0x3d960def35955192, 0x4110bb079af2fe08),
        (0xbd97904816054836, 0x410911c24610c11c),
        (0xbd937745e9192593, 0x40fc603244adca35),
        (0xbd65fbc476d63050, 0x40e6399103188c21),
        (0xbd61016ef381cce6, 0x40c6482b44995b89),
        (0x3c326105c49e5a1a, 0xbfab44bd8b4e3138),
    ];

    // See numerator generation above:
    // poly=den;
    // coeffs=CoefficientList[poly,z];
    // TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50}, ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
    const Q: [(u64, u64); 14] = [
        (0x0000000000000000, 0x3ff0000000000000),
        (0xbcfc7b886ee61417, 0x405152838f711f3c),
        (0xbd33f933c14e831a, 0x409576cb78cab36e),
        (0x3d33fb09e2c4898a, 0x40c5e8a2c7602ced),
        (0x3d7be430c664bf7e, 0x40e766fdc8c7638c),
        (0x3dac662e74cdfc0e, 0x4100276b5f47b5f1),
        (0x3da67d06e82a8495, 0x410f843887f8a24a),
        (0x3dbbf2e22fc2550a, 0x4116d04271703e08),
        (0xbdb2fb3aed100853, 0x4119aff4ed32b74b),
        (0x3dba75e7b7171c3c, 0x4116b5eb8bf386bd),
        (0x3dab2d8b8c1937eb, 0x410f71c38e84cb34),
        (0xbda4e2e8a50b7370, 0x4100ca04b0f36b94),
        (0xbd86ed6df34fdaf9, 0x40e9151ded4cf4b7),
        (0x3d6938ea702c0328, 0x40c923ee1ab270c4),
    ];

    let [num, den] = DoubleDouble::estrin_pairs(z, [&P, &Q]);
    let r = DoubleDouble::div(num, den);

    DoubleDouble::quick_mult(r, zeta_sqrt)
}

/// Rounds k, an approximation of erfcinv(c) with relative error below `rel`,
/// to nearest, or calls [inverfc_newton_accurate] when that is not safe.
#[inline(always)]
fn inverfc_round(k: DoubleDouble, c: f64, rel: f64) -> f64 {
    let err = k.hi * rel;
    let ub = k.hi + (k.lo + err);
    let lb = k.hi + (k.lo - err);
    if ub == lb {
        return ub;
    }
    inverfc_newton_accurate(c, k.to_f64())
}

/// Rounds erfcinv(c) to nearest for 0 < c < 0.25, from y within a few ulps
/// of it.
///
/// One Newton step on erfc(y) = c with the accurate erfc of CORE-MATH,
/// written as 2^e * v so that it does not underflow. Since erfc''/erfc' = -2y,
/// the step d1 is corrected to d1 + y*d1^2, which leaves an error of order
/// y^2*d1^3, far below 2^-100. Correct rounding is expected but not proven:
/// no misrounding is known.
#[cold]
#[inline(never)]
fn inverfc_newton_accurate(c: f64, y: f64) -> f64 {
    let (v, e) = if y <= f64::from_bits(0x3ffb59ffb450828c) {
        // erfc(y) >= 2^-6: 1 - erf(y), where 1 - w.hi is exact as w.hi > 1/2
        let w = erf_accurate(y);
        (DoubleDouble::new(-w.lo, 1.0 - w.hi), 0)
    } else {
        erfc_asympt_accurate_dd(y)
    };
    // v.hi * 2^e is within a few ulps of c, so v.hi - c * 2^-e is exact.
    let r = (v.hi - ldexp(c, -e)) + v.lo;
    // d/dc erfcinv(c) = -sqrt(pi)/2 * exp(y^2) = -sqrt(pi)/2 * erfcx(y) / erfc(y),
    // and erfc(y) = v * 2^e, where the 2^e cancels with the one in r.
    let d = r * (SQRT_PI_OVER_2.hi * f_erfcx(y) / v.hi);
    let d = f_fmla(y * d, d, d);
    DoubleDouble::from_exact_add(y, d).to_f64()
}

/// erfcinv(c) rounded to nearest, for 0 < c < 0.25.
pub(crate) fn inverfc_tail(c: f64) -> f64 {
    let mut zeta = fast_log_d_to_dd(c);
    zeta = DoubleDouble::from_exact_add(zeta.hi, zeta.lo);
    zeta = -zeta;
    let zeta_sqrt = zeta.fast_sqrt();
    let rz = zeta_sqrt.recip();

    if c >= 1.4e-11 {
        // Measured against MPFR: relative error below 2^-66 for c >= 1e-4
        // and below 2^-80 below it.
        return if c >= 0.0001 {
            inverfc_round(
                inverf_asympt_small(rz, zeta_sqrt),
                c,
                f64::from_bits(0x3c00000000000000), // 2^-63
            )
        } else {
            inverfc_round(
                inverf_asympt_long(rz, zeta_sqrt),
                c,
                f64::from_bits(0x3b30000000000000), // 2^-76
            )
        };
    }

    // The rational fit ends at roughly exp(-25) and is only good to about
    // 2^-27 below it. Refine it with Newton steps on
    // log(erfc(y)) = log(erfcx(y)) - y^2 = log(c), whose derivative is
    // -2 / (sqrt(pi) * erfcx(y)): one in double precision, to about 2^-55,
    // then one with double-double erfcx and logarithms.
    let mut y = inverf_asympt_long(rz, zeta_sqrt).to_f64();
    let scaled = f_erfcx(y);
    let log_scaled = fast_log_d_to_dd(scaled);
    let residual = DoubleDouble::sub(zeta, DoubleDouble::from_exact_mult(y, y));
    let residual = DoubleDouble::add(residual, log_scaled).to_f64();
    y = f_fmla(residual, scaled * SQRT_PI_OVER_2.hi, y);

    let scaled = core_erfcx(y);
    let log_scaled = fast_log_dd(scaled);
    let residual = DoubleDouble::sub(zeta, DoubleDouble::from_exact_mult(y, y));
    let residual = DoubleDouble::add(residual, log_scaled).to_f64();
    let k = DoubleDouble::from_exact_add(y, residual * (scaled.hi * SQRT_PI_OVER_2.hi));
    inverfc_round(k, c, f64::from_bits(0x3b30000000000000)) // 2^-76
}

/// Complementary inverse error function
pub fn f_erfcinv(x: f64) -> f64 {
    let ix = x.to_bits();

    if ix >= 0x4000000000000000u64 || ix == 0 {
        // |x| == NaN, x == inf, |x| == 0, x < 0
        if ix.wrapping_shl(1) == 0 {
            return f64::INFINITY;
        }
        if ix == 0x4000000000000000u64 {
            return f64::NEG_INFINITY;
        }
        return f64::NAN; // x == NaN, x == Inf, x > 2
    }

    if x == 1. {
        return 0.;
    }

    // erfcinv(x) = -erfcinv(2 - x), where 2 - x is exact for 1 < x < 2
    let (c, sign) = if x > 1. { (2. - x, -1.) } else { (x, 1.) };

    if c < 0.25 {
        return inverfc_tail(c) * sign;
    }

    // erfcinv(c) = erfinv(1 - c), with 1 - c <= 0.75
    let mut dx = DoubleDouble::full_add_f64(DoubleDouble::new(0., -c), 1.);
    dx = DoubleDouble::from_exact_add(dx.hi, dx.lo);
    inverf_core::<false>(dx) * sign
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inverfc() {
        assert_eq!(f_erfcinv(0.12), 1.0993909519492193);
        assert_eq!(f_erfcinv(1.0000000000027623e-13), 5.261512368864527);
        assert_eq!(f_erfcinv(1.0001200000182189), -0.00010634724760131264);
        assert_eq!(f_erfcinv(0.7001200000182189), 0.2723481758403576);
        assert_eq!(f_erfcinv(1.5231200000182189), -0.502985998867995);
        assert_eq!(f_erfcinv(1.99545434324323243), -2.0064739778442213);
        assert_eq!(f_erfcinv(1.), 0.);
        // Once misrounded
        assert_eq!(f_erfcinv(0.7439836074340174), 0.23092876947816485);
        assert_eq!(f_erfcinv(1.2358568287556122), -0.2121635386982157);
        assert_eq!(f_erfcinv(0.9320508408719219), 0.060291348740468945);
        assert_eq!(f_erfcinv(1.0089851180418878), -0.007963021844877606);
        assert!(f_erfcinv(2.05).is_nan());
        assert!(f_erfcinv(-0.01).is_nan());
        assert!(f_erfcinv(f64::NAN).is_nan());
        assert!(f_erfcinv(f64::NEG_INFINITY).is_nan());
        assert!(f_erfcinv(f64::INFINITY).is_nan());
    }

    #[test]
    fn test_inverfc_tail() {
        assert_eq!(f_erfcinv(1e-20), 6.601580622355143);
        assert_eq!(f_erfcinv(1e-30), 8.148616223169865);
        assert_eq!(f_erfcinv(1e-80), 13.454826697932685);
        assert_eq!(f_erfcinv(1e-300), 26.209469960516124);
        assert_eq!(f_erfcinv(f64::from_bits(1)), 27.21329321081295);
    }
}
