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
    Exponent, compound_f32_slow, compound_special, f32_round_ulps_normal,
};
use crate::compound::compound_m1f::compound_m1f_edge;
use crate::compound::compoundf::compoundf_log2p1;
use crate::compound::powm1f::{POWM1F_ULPS, powm1_exp2m1_fast};
use crate::f_compound_m1f;

#[cold]
#[inline(never)]
fn rootn_m1f_special(x: f32, n: i32) -> f32 {
    if n == 0 {
        return f32::NAN;
    }
    (compound_special(x as f64, 1.0 / n as f64) - 1.0) as f32
}

/// Computes (1 + x)^(1/n) - 1
///
/// Converts a rate x over one period into the rate over 1/n of it, for
/// example an annual rate into a monthly one with n = 12. Unlike
/// `f_compound_m1f(x, 1.0 / n as f32)`, the exponent 1/n is exact, so the
/// result is correctly rounded for every n.
///
/// Special cases follow [crate::f_compound_m1f] with y = 1/n:
/// NaN for n = 0, x < -1 or NaN x; -1 for x = -1 and n > 0, +inf for
/// x = -1 and n < 0; +0 for x = +-0; +inf for x = +inf and n > 0, -1 for
/// x = +inf and n < 0.
pub fn f_compound_rootn_m1f(x: f32, n: i32) -> f32 {
    let mone = (-1.0f32).to_bits();
    let nx = x.to_bits();
    let ax: u32 = nx.wrapping_shl(1);
    // x <= -1, x zero, infinite or NaN, or n zero.
    if nx >= mone || ax.wrapping_sub(1) >= (0xffu32 << 24) - 1 || n == 0 {
        return rootn_m1f_special(x, n);
    }
    let a = n.unsigned_abs();
    if a.is_power_of_two() {
        // 1/n is a binary32 number: |n| <= 2^31.
        return f_compound_m1f(x, 1.0 / n as f32);
    }

    let xd = x as f64;
    // t = log2(1 + x) / n rounded once: the same relative error bound as
    // y log2(1 + x) in f_compound_m1f (see notes/compound_bounds.py).
    let l = compoundf_log2p1(xd);
    let t = l / n as f64;

    // |log2(1 + x)| <= 128 and |n| >= 3 give |t| < 43: only tiny t leave the
    // range of f_compound_m1f.
    const T_MIN: u64 = 0x39b0_0000_0000_0000; // 2^-100
    const T_MAX: u64 = 0x4060_0000_0000_0000; // 128
    if (t.to_bits() << 1).wrapping_sub(T_MIN << 1) >= (T_MAX << 1) - (T_MIN << 1) {
        return compound_m1f_edge(xd, Exponent::InvN(n), t);
    }

    let v = powm1_exp2m1_fast(t);
    if let Some(r) = f32_round_ulps_normal::<POWM1F_ULPS>(v) {
        return r;
    }
    compound_f32_slow(xd, Exponent::InvN(n), true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compound_rootn_m1f() {
        // Annual 5% to monthly: 1.05^(1/12) - 1.
        assert_eq!(f_compound_rootn_m1f(0.05, 12), 0.0040741237);
        assert_eq!(f_compound_rootn_m1f(7.0, 3), 1.0);
        assert_eq!(f_compound_rootn_m1f(26.0, -3), -0.6666667);
        assert_eq!(f_compound_rootn_m1f(3.0, 2), 1.0);
        assert_eq!(f_compound_rootn_m1f(0.0, 5), 0.0);
        assert_eq!(f_compound_rootn_m1f(-1.0, 5), -1.0);
        assert_eq!(f_compound_rootn_m1f(-1.0, -5), f32::INFINITY);
        assert_eq!(f_compound_rootn_m1f(f32::INFINITY, -5), -1.0);
        assert!(f_compound_rootn_m1f(0.5, 0).is_nan());
        assert!(f_compound_rootn_m1f(-1.5, 3).is_nan());
        // x/6 = 2^-150 is a midpoint; the exact value is just below.
        assert_eq!(f_compound_rootn_m1f(3.0 * f32::from_bits(1), 6), 0.0);
        assert_eq!(
            f_compound_rootn_m1f(-3.0 * f32::from_bits(1), 6),
            -f32::from_bits(1)
        );
        assert_eq!(
            f_compound_rootn_m1f(3.0 * f32::from_bits(1), -6).to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(
            f_compound_rootn_m1f(-3.0 * f32::from_bits(1), -6),
            f32::from_bits(1)
        );
    }
}
