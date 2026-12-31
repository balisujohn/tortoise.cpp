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
use crate::compound::compound_core::{
    compound_exact, compound_is_special, compound_log1p, compound_log1p_dyadic, compound_special,
    one_plus,
};
use crate::double_double::DoubleDouble;
use crate::dyadic_float::DyadicFloat128;
use crate::pow_exec::{POW_EXP_RHO0, POW_EXP_RHO3, exp_dyadic, pow_exp_core, round_scaled_dd};

/// Relative error of the exp evaluation in `pow_exp_core` for an exact
/// argument, 1.25 * 2^-64 (see notes/compound_bounds.py).
const ERR_EXP: f64 = f64::from_bits(0x3bf4_0000_0000_0000);

/// Relative error per unit of |r| (the log, the product with y and the
/// reduction), without and with cancellation: 2^-73 and 1.96875 * 2^-68.
static ERR_SLOPE: [u64; 2] = [0x3b60_0000_0000_0000, 0x3bbf_8000_0000_0000];

/// Computes (1+x)^y
///
/// Correctly rounded. Follows IEEE 754-2019 compound for integer y, and
/// CORE-MATH compoundf for the rest: NaN for x < -1, 1 for y = 0 (x >= -1 or
/// NaN) and for x = +-0.
pub fn f_compound(x: f64, y: f64) -> f64 {
    if compound_is_special(x, y) {
        return compound_special(x, y);
    }
    let u = one_plus(x);
    if u.lo == 0.0 {
        // 1 + x is exact: compound(x, y) = pow(1 + x, y).
        return crate::f_pow(u.hi, y);
    }
    if y == 1.0 {
        return u.hi;
    }
    let (l, cancel) = compound_log1p(x, u);
    let r = DoubleDouble::quick_mult_f64(l, y);
    if !(r.hi >= POW_EXP_RHO0 && r.hi <= POW_EXP_RHO3) {
        // (1 + x)^y overflows, or is below 2^-1075 and rounds to +0.
        return if r.hi > 0.0 { f64::INFINITY } else { 0.0 };
    }
    let (res, m) = pow_exp_core(r);
    let err = f_fmla(
        f64::from_bits(ERR_SLOPE[cancel as usize]),
        r.hi.abs(),
        ERR_EXP,
    );
    let res_min = res.hi + f_fmla(err, -res.hi, res.lo);
    let res_max = res.hi + f_fmla(err, res.hi, res.lo);
    if res_min == res_max {
        if m.unsigned_abs() <= 1021 {
            return f64::from_bits(res_max.to_bits().wrapping_add((m as u64) << 52));
        }
        if let Some(result) = round_scaled_dd(res, m, err, 1.0) {
            return result;
        }
    }
    compound_slow(x, y, u)
}

#[cold]
#[inline(never)]
fn compound_slow(x: f64, y: f64, u: DoubleDouble) -> f64 {
    if let Some(result) = compound_exact(u, y, false) {
        return result.fast_as_f64();
    }
    let l = compound_log1p_dyadic(x, u) * DyadicFloat128::new_from_f64(y);
    exp_dyadic(l).fast_as_f64()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_compound() {
        assert_eq!(f_compound(4831835136., -13.),0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000012780345669344118 );
        assert_eq!(
            f_compound(11468322278342656., 2.9995136260713475),
            1481455956234813000000000000000000000000000000000.
        );
        assert_eq!(f_compound(0.9999999999999999, 3.), 7.999999999999999);
        assert_eq!(
            f_compound(1.0039215087890625, 10.000000000349134),
            1044.2562119607103
        );
        assert_eq!(f_compound(10., 18.0), 5559917313492231000.0);
        assert_eq!(
            f_compound(131071.65137729312, 2.000001423060894),
            17180328027.532265
        );
        assert_eq!(f_compound(2., 5.), 243.);
        assert_eq!(f_compound(126.4324324, 126.4324324), 1.4985383310514043e266);
        assert_eq!(f_compound(0.4324324, 126.4324324), 5.40545942023447e19);
        assert_eq!(f_compound(-0.4324324, 126.4324324), 7.94047109949906e-32);
        assert!(f_compound(-1.4324324, 126.4324324).is_nan());
        assert_eq!(f_compound(0.0, 0.0), 1.0);
        assert_eq!(f_compound(0.0, -1. / 2.), 1.0);
        assert_eq!(f_compound(-1., -1. / 2.), f64::INFINITY);
        assert_eq!(f_compound(f64::INFINITY, -1. / 2.), 0.0);
        assert_eq!(f_compound(f64::INFINITY, 1. / 2.), f64::INFINITY);
        assert_eq!(f_compound(46.3828125, 46.3828125), 5.248159634773675e77);
    }

    #[test]
    fn test_compound_exotic_cases() {
        assert_eq!(f_compound(0.9999999850987819, -1.), 0.5000000037253046);
        assert_eq!(
            f_compound(22427285907987670000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.,
                       -1.),
            0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000004458854290718438
        );
        assert_eq!(f_compound(0.786438105629145,  607.999512419221),
                   1616461095392737200000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.);
        assert_eq!(f_compound( 1.0000002381857613, 960.8218657970428),
                   17228671476562465000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.);
        assert_eq!(f_compound(1., 1.0000000000000284), 2.0000000000000395);
        assert_eq!(f_compound(1., f64::INFINITY), f64::INFINITY);
        assert_eq!(
            f_compound(10.000000000000007, -8.),
            0.00000000466507380209731
        );
    }
}
