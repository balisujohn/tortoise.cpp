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
use crate::common::{f_fmla, is_integer};
use crate::compound::compound_core::{
    COMPOUND_LOG_ERR, Exponent, compound_exact, compound_is_special, compound_log1p,
    compound_log1p_dyadic, compound_m1_small_dyadic, compound_special, one_plus,
    rootn_m1_subnormal_midpoint,
};
use crate::compound::powm1::{
    EXPM1_LOWER, expm1_dyadic_f64, expm1_poly, powm1_expm1_core, powm1_powi,
};
use crate::double_double::DoubleDouble;
use crate::pow::POWI_MAX_POS;
use crate::pow_exec::{POW_EXP_RHO3, round_scaled_dd};

/// The relative error of w is below ERR_SLOPE * (1 + |r|): the log and
/// the product with y (COMPOUND_LOG_ERR) plus the expm1 evaluation
/// (see notes/compound_bounds.py).
static ERR_SLOPE: [u64; 2] = [0x3b60_8000_0000_0000, 0x3bbf_8000_0000_0000];

/// Computes (1+x)^y - 1
///
/// Correctly rounded. Special cases are those of [crate::f_compound] minus 1.
pub fn f_compound_m1(x: f64, y: f64) -> f64 {
    if compound_is_special(x, y) {
        return compound_special(x, y) - 1.0;
    }
    let u = one_plus(x);
    if u.lo == 0.0 {
        // 1 + x is exact: compound(x, y) - 1 = powm1(1 + x, y). Small
        // integer y with 1 + x >= 2 squares instead.
        if y.to_bits() <= POWI_MAX_POS && u.hi >= 2.0 && is_integer(y) {
            if let Some(result) = powm1_powi(u.hi, y) {
                return result;
            }
        }
        return crate::f_powm1(u.hi, y);
    }
    if y == 1.0 {
        crate::common::cold_path();
        return x;
    }
    let (l, cancel) = compound_log1p(x, u);
    let r = DoubleDouble::quick_mult_f64(l, y);
    compound_m1_core(x, Exponent::Real(y), u, l, r, cancel)
}

/// expm1(r) for r = e log(1 + x) with the error bound ERR_SLOPE, shared by
/// f_compound_m1 (e = y) and f_compound_rootn_m1 (e = 1/n, where r is
/// l / n rounded as l y is: see notes/compound_bounds.py).
#[inline(always)]
pub(crate) fn compound_m1_core(
    x: f64,
    e: Exponent,
    u: DoubleDouble,
    l: DoubleDouble,
    r: DoubleDouble,
    cancel: bool,
) -> f64 {
    let a = f64::from_bits(ERR_SLOPE[cancel as usize]);

    let ar = r.hi.abs();
    if ar < f64::from_bits(0x3b30_0000_0000_0000) {
        crate::common::cold_path();
        // |r| < 2^-76: expm1(r) = r * (1 + r/2 + ...), and r/2 is below
        // 2^-77, inside the error bound.
        if ar < f64::from_bits(0x0360_0000_0000_0000) {
            return compound_m1_tiny(x, e, u, l, cancel);
        }
        let w = DoubleDouble::from_exact_add(r.hi, r.lo);
        let res_min = w.hi + f_fmla(a, -w.hi, w.lo);
        let res_max = w.hi + f_fmla(a, w.hi, w.lo);
        if res_min == res_max {
            // |w| > 2^-970: normal.
            return res_max;
        }
        if let Exponent::Real(y) = e {
            if let Some(result) = compound_m1_midpoint(x, y) {
                return result;
            }
        }
        return compound_m1_slow(x, e, u, w, 0, a);
    }

    if !(r.hi >= EXPM1_LOWER && r.hi <= POW_EXP_RHO3) {
        crate::common::cold_path();
        // Overflow, or (1 + x)^y < 2^-54 and the result rounds to -1.
        return if r.hi > 0.0 { f64::INFINITY } else { -1.0 };
    }

    let (w, m) = if ar < f64::from_bits(0x3f10_0000_0000_0000) {
        // |r| < 2^-14: the reduction would give k = 0 anyway. Normalize r.
        (expm1_poly(DoubleDouble::from_exact_add(r.hi, r.lo)), 0)
    } else {
        powm1_expm1_core(r)
    };
    let err = f_fmla(a, ar, a);
    let res_min = w.hi + f_fmla(err, -w.hi, w.lo);
    let res_max = w.hi + f_fmla(err, w.hi, w.lo);
    if res_min == res_max && m < 1024 {
        // -55 <= m <= 1023 and the scaled result is normal or overflows.
        return res_max * f64::from_bits(((m + 1023) as u64) << 52);
    }
    compound_m1_slow(x, e, u, w, m, err)
}

/// For |x| < 2^-12 and |x (y - 1)| < 2^-55: when y x is a binary64
/// midpoint, the result rounds by the sign of t = (1 + x)^y - 1 - y x, which
/// is that of y (y - 1) since t = y (y - 1) x^2/2 (1 + (y - 2) x/3 + ...)
/// with |(y - 2) x| < 2^-11. Then |t| < 2^-55.9 |y x|, less than the
/// distance 2^-54 |y x| from the midpoint to the binary64 numbers next to
/// it. Returns None otherwise.
#[inline(never)]
fn compound_m1_midpoint(x: f64, y: f64) -> Option<f64> {
    // 2^-900 < |x| < 2^-12 and |y| < 2^900 keep the product exact, also
    // with Dekker's splitting, once |y x| > 2^-900.
    let (ax, ay) = (x.abs(), y.abs());
    if !(ax < f64::from_bits(0x3f30_0000_0000_0000)
        && ax > f64::from_bits(0x07b0_0000_0000_0000)
        && ay < f64::from_bits(0x7830_0000_0000_0000)
        && (x * (y - 1.0)).abs() < f64::from_bits(0x3c80_0000_0000_0000))
    {
        return None;
    }
    let p = DoubleDouble::from_exact_mult(y, x);
    if p.hi.abs() < f64::from_bits(0x07b0_0000_0000_0000) {
        return None;
    }
    let p = DoubleDouble::from_exact_add(p.hi, p.lo);
    if p.lo == 0.0 {
        return None;
    }
    // p.hi + 2 p.lo is the other neighbour exactly when p is a midpoint.
    let s = p.hi + 2.0 * p.lo;
    if s - p.hi != 2.0 * p.lo {
        return None;
    }
    let t_positive = (y > 1.0) || (y < 0.0);
    Some(if t_positive == (p.lo > 0.0) { s } else { p.hi })
}

/// |y log(1 + x)| < 2^-969: the result is r rounded, possibly subnormal.
#[cold]
#[inline(never)]
fn compound_m1_tiny(x: f64, e: Exponent, u: DoubleDouble, l: DoubleDouble, cancel: bool) -> f64 {
    // Recompute r scaled by 2^200, which keeps its low part normal.
    const S: f64 = f64::from_bits(0x4c70_0000_0000_0000);
    let (rs, negative_e) = match e {
        Exponent::Real(y) => (DoubleDouble::quick_mult_f64(l, y * S), y < 0.0),
        Exponent::InvN(n) => (
            DoubleDouble::div_dd_f64(DoubleDouble::new(l.lo * S, l.hi * S), n as f64),
            n < 0,
        ),
    };
    let rs = DoubleDouble::from_exact_add(rs.hi, rs.lo);
    if rs.hi.abs() < f64::from_bits(0x0010_0000_0000_0000) {
        // |r| < 2^-1222 (1 + 2^-70): the result rounds to zero, with the
        // sign of e log(1 + x).
        return if (x < 0.0) != negative_e { -0.0 } else { 0.0 };
    }
    let ex = ((rs.hi.to_bits() >> 52) & 0x7ff) as i64 - 1023;
    let norm = f64::from_bits(((1023 - ex) as u64) << 52);
    let v = DoubleDouble::new(rs.lo.abs() * norm, rs.hi.abs() * norm);
    let v = if rs.hi.is_sign_negative() == rs.lo.is_sign_negative() {
        v
    } else {
        DoubleDouble::new(-v.lo, v.hi)
    };
    // expm1(r) = r (1 + r/2 + ...) with |r| < 2^-969.
    let err =
        f64::from_bits(COMPOUND_LOG_ERR[cancel as usize]) + f64::from_bits(0x3a50_0000_0000_0000);
    let s = if rs.hi.is_sign_negative() { -1.0 } else { 1.0 };
    if let Some(result) = round_scaled_dd(v, ex - 200, err, s) {
        return result;
    }
    compound_m1_slow(x, e, u, rs, 0, 0.0)
}

#[cold]
#[inline(never)]
fn compound_m1_slow(
    x: f64,
    e: Exponent,
    u: DoubleDouble,
    w: DoubleDouble,
    m: i64,
    err: f64,
) -> f64 {
    if m == 1024 && w.hi.abs() >= 0.5 {
        // Results above 2^1023: scale in two steps.
        if let Some(result) = round_scaled_dd(w, m, err, 1.0) {
            return result;
        }
    }
    match e {
        Exponent::Real(y) => {
            if let Some(result) = compound_exact(u, y, true) {
                return result.fast_as_f64();
            }
            if x.abs() < f64::from_bits(0x3f30_0000_0000_0000)
                && (x * y).abs() < f64::from_bits(0x3f80_0000_0000_0000)
            {
                return compound_m1_small_dyadic(x, y).fast_as_f64();
            }
        }
        Exponent::InvN(n) => {
            // Exact results are binary64 numbers, which the 128-bit value
            // rounds to; only x/n on a subnormal midpoint needs care.
            if let Some(result) = rootn_m1_subnormal_midpoint(x, n, -1075) {
                return result;
            }
        }
    }
    let l = compound_log1p_dyadic(x, u) * e.to_dyadic();
    expm1_dyadic_f64(l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compound_exotic() {
        assert_eq!(
            f_compound_m1(0.000152587890625, -8.484374999999998),
            -0.0012936766014690006
        );
        assert_eq!(
            f_compound_m1(
                0.00000000000000799360578102344,
                -0.000000000000000000000001654361225106131
            ),
            -0.000000000000000000000000000000000000013224311452909338
        );
        assert_eq!(
            f_compound_m1( 4.517647064592699, 0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000055329046628180653),
            0.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000009449932890153435
        );
        assert_eq!(f_compound_m1(
    11944758478933760000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.,
                -1242262631503757300000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.,
            ), -1.);
    }

    #[test]
    fn test_compound_m1() {
        assert_eq!(
            f_compound_m1(0.0000000000000009991998751296936, -4.),
            -0.000000000000003996799500518764
        );
        assert_eq!(f_compound_m1(-0.003173828125, 25.), -0.0763960132649781);
        assert_eq!(f_compound_m1(3., 2.8927001953125), 54.154259038961406);
        assert_eq!(
            f_compound_m1(-0.43750000000000044, 19.),
            -0.9999821216263793
        );
        assert_eq!(
            f_compound_m1(127712., -2.0000000000143525),
            -0.9999999999386903
        );
        assert_eq!(
            f_compound_m1(-0.11718749767214207, 2893226081485815000000000000000.),
            -1.
        );
        assert_eq!(
            f_compound_m1(2418441935074801400000000., 512.),
            f64::INFINITY
        );
        assert_eq!(
            f_compound_m1(32.50198364245834, 128000.00000000093),
            f64::INFINITY
        );
        assert_eq!(
            f_compound_m1(1.584716796877785, 0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000004168916810703412),
            0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003958869879428553
        );
        assert_eq!(
            f_compound_m1(
                -0.000000000000000000000000000000001997076793037533,
                366577337071337140000000000000000f64
            ),
            -0.5190938261758579
        );
        assert_eq!(f_compound_m1(2.1075630259863374, 0.5), 00.7628281328553664);
        assert_eq!(f_compound_m1(2.1078916412661783, 0.5), 0.7629213372315222);
        assert_eq!(f_compound_m1(3.0000000000001115, -0.5), -0.500000000000007);
        assert_eq!(
            f_compound_m1(0.0004873839215895903, 3.),
            0.0014628645098045245
        );

        assert_eq!(f_compound_m1(-0.483765364602732, 3.), -0.862424399516842);
        assert_eq!(f_compound_m1(3.0000001192092896, -2.), -0.9375000037252902);
        assert_eq!(f_compound_m1(29.38323424607434, -1.), -0.9670871115332561);

        assert_eq!(f_compound_m1(-0.4375, 4.), -0.8998870849609375);
        assert_eq!(
            f_compound_m1(-0.0039033182037826464, 3.),
            -0.011664306402886494
        );
        assert_eq!(
            f_compound_m1(0.000000000000000000000000000000000000007715336350455947,
                          -262034087537726030000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.),
            -1.,
        );
        assert_eq!(f_compound_m1(10.000000059604645, 10.), 25937426005.44638);
        assert_eq!(f_compound_m1(10., -308.25471555814863), -1.0);
        assert_eq!(
            f_compound_m1(5.4172231599824623E-312, 9.4591068440831498E+164),
            5.124209266851586e-147
        );
        assert_eq!(
            f_compound_m1(5.8776567263633397E-39, 3.4223548116804511E-310),
            0.0
        );
        assert_eq!(
            f_compound_m1(5.8639503496997932E-148, -7.1936801558778956E+305),
            -1.0
        );
        assert_eq!(
            f_compound_m1(0.9908447265624999,
                          -19032028850336152000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.),
            -1.
        );
        assert_eq!(
            f_compound_m1(0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000006952247559980936,
                          5069789834563405000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.),
            3.524643400695958e-163
        );
        assert_eq!(
            f_compound_m1(1.000000000000341,
                          -69261261804788370000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.),
            -1.
        );
        assert_eq!(
            f_compound_m1(
                0.0000000000000001053438024827798,
                0.0000000000000001053438024827798
            ),
            0.000000000000000000000000000000011097316721530923
        );
        assert_eq!(
            f_compound_m1(
                0.00000000000000010755285551056508,
                0.00000000000000010755285551056508
            ),
            0.00000000000000000000000000000001156761672847649
        );

        assert_eq!(f_compound_m1(2.4324324, 1.4324324), 4.850778380908823);
        assert_eq!(f_compound_m1(2., 5.), 242.);
        assert_eq!(f_compound_m1(0.4324324, 126.4324324), 5.40545942023447e19);
        assert_eq!(f_compound_m1(-0.4324324, 126.4324324), -1.0);
        assert!(f_compound_m1(-1.4324324, 126.4324324).is_nan());
        assert_eq!(f_compound_m1(0.0, 0.0), 0.0);
        assert_eq!(f_compound_m1(0.0, -1. / 2.), 0.0);
        assert_eq!(f_compound_m1(-1., -1. / 2.), f64::INFINITY);
        assert_eq!(f_compound_m1(f64::INFINITY, -1. / 2.), -1.0);
        assert_eq!(f_compound_m1(f64::INFINITY, 1. / 2.), f64::INFINITY);
        assert_eq!(f_compound_m1(46.3828125, 46.3828125), 5.248159634773675e77);
    }
}
