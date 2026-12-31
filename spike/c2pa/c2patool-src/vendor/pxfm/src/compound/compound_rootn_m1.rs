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
use crate::compound::compound_core::{
    Exponent, compound_is_special, compound_log1p, compound_special, one_plus,
};
use crate::compound::compound_m1::compound_m1_core;
use crate::double_double::DoubleDouble;
use crate::f_compound_m1;

#[cold]
#[inline(never)]
fn rootn_m1_special(x: f64, n: i32) -> f64 {
    if n == 0 {
        return f64::NAN;
    }
    compound_special(x, 1.0 / n as f64) - 1.0
}

/// Computes (1 + x)^(1/n) - 1
///
/// Converts a rate x over one period into the rate over 1/n of it, for
/// example an annual rate into a monthly one with n = 12. Unlike
/// `f_compound_m1(x, 1.0 / n as f64)`, the exponent 1/n is exact, so the
/// result is correctly rounded for every n.
///
/// Special cases follow [crate::f_compound_m1] with y = 1/n:
/// NaN for n = 0, x < -1 or NaN x; -1 for x = -1 and n > 0, +inf for
/// x = -1 and n < 0; +0 for x = +-0; +inf for x = +inf and n > 0, -1 for
/// x = +inf and n < 0.
pub fn f_compound_rootn_m1(x: f64, n: i32) -> f64 {
    // compound_is_special with y = 1 checks x only.
    if compound_is_special(x, 1.0) || n == 0 {
        return rootn_m1_special(x, n);
    }
    if n.unsigned_abs().is_power_of_two() {
        // 1/n is a binary64 number.
        return f_compound_m1(x, 1.0 / n as f64);
    }
    let u = one_plus(x);
    let (l, cancel) = compound_log1p(x, u);
    // l / n with the same error bound as the product l y of f_compound_m1
    // (see notes/compound_bounds.py). |l| < 745 and |n| >= 3 keep
    // |r| < 249: no overflow, and r < -37.43 rounds to -1.
    let r = DoubleDouble::div_dd_f64(l, n as f64);
    compound_m1_core(x, Exponent::InvN(n), u, l, r, cancel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compound_rootn_m1() {
        // Annual 5% to monthly: 1.05^(1/12) - 1.
        assert_eq!(f_compound_rootn_m1(0.05, 12), 0.0040741237836483014);
        assert_eq!(f_compound_rootn_m1(7.0, 3), 1.0);
        assert_eq!(f_compound_rootn_m1(26.0, -3), -0.6666666666666666);
        assert_eq!(f_compound_rootn_m1(3.0, 2), 1.0);
        assert_eq!(f_compound_rootn_m1(0.0, 5), 0.0);
        assert_eq!(f_compound_rootn_m1(-1.0, 5), -1.0);
        assert_eq!(f_compound_rootn_m1(-1.0, -5), f64::INFINITY);
        assert_eq!(f_compound_rootn_m1(f64::INFINITY, -5), -1.0);
        assert_eq!(f_compound_rootn_m1(1e300, -3), -1.0);
        assert!(f_compound_rootn_m1(0.5, 0).is_nan());
        assert!(f_compound_rootn_m1(-1.5, 3).is_nan());
        // x/6 = 2^-1075 is a midpoint; the exact value is just below.
        let d = f64::from_bits(1);
        assert_eq!(f_compound_rootn_m1(3.0 * d, 6), 0.0);
        assert_eq!(f_compound_rootn_m1(-3.0 * d, 6), -d);
        assert_eq!(
            f_compound_rootn_m1(3.0 * d, -6).to_bits(),
            (-0.0f64).to_bits()
        );
        assert_eq!(f_compound_rootn_m1(-3.0 * d, -6), d);
    }
}
