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
use crate::bessel::i_hankel::i0e_hankel;
use crate::bessel::i_large::{I0_LARGE, i_large};
use crate::bessel::i0::{
    eval_small_hard_3p6_to_7p5, i0_0_to_3p6_dd, i0_0_to_3p6_hard, i0_3p6_to_7p5_dd,
};
use crate::common::f_fmla;
use crate::double_double::DoubleDouble;
use crate::exponents::i0_exp;
use crate::exponents::i0_exp_accurate;

/// Modified exponentially scaled Bessel of the first kind of order 0
///
/// Computes exp(-|x|)*I0(x)
pub fn f_i0e(x: f64) -> f64 {
    let ux = x.to_bits().wrapping_shl(1);

    if ux >= 0x7ffu64 << 53 || ux <= 0x7960000000000000u64 {
        // |x| <= f64::EPSILON, |x| == inf, x == NaN
        if ux <= 0x760af31dc4611874u64 {
            // |x| <= 2.2204460492503131e-24f64
            return 1.;
        }
        if ux <= 0x7960000000000000u64 {
            // |x| <= f64::EPSILON
            // Power series of I0(x)Exp[-|x|] ~ 1 - |x| + 3/4 x^2 + O(x^3)
            let ax = x.abs();
            return f_fmla(ax, f_fmla(0.75, ax, -1.), 1.);
        }
        if x.is_infinite() {
            return 0.;
        }
        return x + f64::NAN; // x = NaN
    }

    let xb = x.to_bits() & 0x7fff_ffff_ffff_ffff;

    if xb <= 0x401e000000000000u64 {
        // |x| <= 7.5
        if xb <= 0x400ccccccccccccdu64 {
            // |x| <= 3.6
            return i0e_0_to_3p6_exec(f64::from_bits(xb));
        }
        return i0e3p6_to_7p5(f64::from_bits(xb));
    }

    if xb >= 0x4086000000000000u64 {
        // |x| >= 704
        return i0e_hankel(f64::from_bits(xb));
    }

    // 7.5 < x < 704
    i_large(f64::from_bits(xb), &I0_LARGE, true)
}

/**
Computes I0 on interval [-7.5; -3.6], [3.6; 7.5]
**/
#[inline]
fn i0e3p6_to_7p5(x: f64) -> f64 {
    let mut r = i0_3p6_to_7p5_dd(x);

    let v_exp = i0_exp(-x);
    r = DoubleDouble::quick_mult(r, v_exp);

    let err = f_fmla(
        r.hi,
        f64::from_bits(0x3c56a09e667f3bcd), // 2^-57.5
        f64::from_bits(0x3c00000000000000), // 2^-63
    );
    let ub = r.hi + (r.lo + err);
    let lb = r.hi + (r.lo - err);
    if ub == lb {
        return ub;
    }
    let v = eval_small_hard_3p6_to_7p5(x);
    let v_exp_accurate = i0_exp_accurate(-x);
    DoubleDouble::quick_mult(v, v_exp_accurate).to_f64()
}

#[inline]
fn i0e_0_to_3p6_exec(x: f64) -> f64 {
    let mut r = i0_0_to_3p6_dd(x);

    let v_exp = i0_exp(-x);
    r = DoubleDouble::quick_mult(r, v_exp);

    let err = f_fmla(
        r.hi,
        f64::from_bits(0x3c40000000000000), // 2^-59
        f64::from_bits(0x3be0000000000000), // 2^-66
    );
    let ub = r.hi + (r.lo + err);
    let lb = r.hi + (r.lo - err);
    if ub == lb {
        return ub;
    }
    let v = i0_0_to_3p6_hard(x);
    let v_exp_accurate = i0_exp_accurate(-x);
    DoubleDouble::quick_mult(v, v_exp_accurate).to_f64()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_i0e() {
        assert_eq!(f_i0e(0.00000000000000000000000000052342), 1.0);
        assert_eq!(f_i0e(f64::EPSILON), 0.9999999999999998);
        assert_eq!(f_i0e(9.500000000005492,), 0.13125126081422883);
        assert!(f_i0e(f64::NAN).is_nan());
        assert_eq!(f_i0e(f64::INFINITY), 0.);
        assert_eq!(f_i0e(f64::NEG_INFINITY), 0.);
        assert_eq!(f_i0e(7.500000000788034), 0.14831583006929877);
        assert_eq!(f_i0e(715.), 0.014922205745802662);
        assert_eq!(f_i0e(12.), 0.11642622121344044);
        assert_eq!(f_i0e(16.), 0.10054412736125203);
        assert_eq!(f_i0e(18.432), 0.09357372647647);
        assert_eq!(f_i0e(26.432), 0.07797212360059241);
        assert_eq!(f_i0e(0.2), 0.8269385516343293);
        assert_eq!(f_i0e(7.5), 0.14831583007739552);
        assert_eq!(f_i0e(-1.5), 0.36743360905415834);
        assert_eq!(f_i0e(18.432), 0.09357372647647);
    }
}
