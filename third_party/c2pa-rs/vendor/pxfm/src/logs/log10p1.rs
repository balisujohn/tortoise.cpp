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
use crate::common::*;
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::exponents::ExpfBackend;
use crate::logs::log1p::{log1p_dyadic, log1pb_mid, log1pb_small, log1pb_table};
use crate::logs::log10p1_tables::{LOG10P1_EXACT_INT_S_TABLE, LOG10P1_EXACT_INT_TABLE};

const INV_LOG10_DD: DoubleDouble = DoubleDouble::new(
    f64::from_bits(0x3c695355baaafad3),
    f64::from_bits(0x3fdbcb7b1526e50e),
);

/* deal with |x| < 2^-900, then log10p1(x) ~ x/log(10) */
#[cold]
fn log10p1_accurate_tiny(x: f64) -> f64 {
    /* first scale x to avoid truncation of l in the underflow region */
    let sx = x * f64::from_bits(0x4690000000000000);
    let mut px = DoubleDouble::quick_f64_mult(sx, INV_LOG10_DD);

    let res = px.to_f64() * f64::from_bits(0x3950000000000000); // expected result
    px.lo += dd_fmla(-res, f64::from_bits(0x4690000000000000), px.hi);
    // the correction to apply to res is l*2^-106
    /* For RNDN, we have underflow for |x| <= 0x1.26bb1bbb55515p-1021,
    and for rounding away, for |x| < 0x1.26bb1bbb55515p-1021. */

    dyad_fmla(px.lo, f64::from_bits(0x3950000000000000), res)
}

/// Computes log10(x+1)
///
/// Correctly rounded (to nearest).
pub fn f_log10p1(x: f64) -> f64 {
    let x_u = x.to_bits();
    let e = (((x_u >> 52) & 0x7ff) as i32).wrapping_sub(0x3ff);
    if e == 0x400 || x == 0. || x <= -1.0 {
        /* case NaN/Inf, +/-0 or x <= -1 */
        if e == 0x400 && x.to_bits() != 0xfffu64 << 52 {
            /* NaN or + Inf*/
            return x + x;
        }
        if x <= -1.0
        /* we use the fact that NaN < -1 is false */
        {
            /* log2p(x<-1) is NaN, log2p(-1) is -Inf and raises DivByZero */
            return if x < -1.0 {
                f64::NAN
            } else {
                // x=-1
                f64::NEG_INFINITY
            };
        }
        return x + x; /* +/-0 */
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        log10p1_gen(x, crate::exponents::GenericExpfBackend {})
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "fma"
    ))]
    {
        log10p1_gen(x, crate::exponents::FmaBackend {})
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                log10p1_fma_impl
            } else {
                fn def_log10p1(x: f64) -> f64 {
                    log10p1_gen(x, crate::exponents::GenericExpfBackend {})
                }
                def_log10p1
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn log10p1_fma_impl(x: f64) -> f64 {
    use crate::exponents::FmaBackend;
    log10p1_gen(x, FmaBackend {})
}

/// 1/log(10) as a double-double, within 2^-107 relative.
const INV_LN10: DoubleDouble =
    DoubleDouble::from_bit_pair((0x3c695355baaafad3, 0x3fdbcb7b1526e50e));
/// Above INV_LN10.hi + INV_LN10.lo.
const INV_LN10_K: f64 = f64::from_bits(0x3fdbcb7b15300000);

/// log1p(x)/log(10) for finite x > -1, x != 0: the exact cases, then the first stage
/// of log1p scaled by 1/log(10) in double-double, then `log10p1_mid`.
#[inline(always)]
fn log10p1_gen<B: ExpfBackend>(x: f64, bk: B) -> f64 {
    let x_u = x.to_bits();
    let ax = x_u.wrapping_shl(1);
    let (rh, rl, e) = if ax < 0x7f40000000000000u64 {
        // |x| < 2^-5: no exact cases
        if ax < 0x0f60000000000000u64 {
            // |x| < 2^-900
            return log10p1_accurate_tiny(x);
        }
        log1pb_small(x, INV_LN10, &bk)
    } else {
        let e = ((x_u >> 52) & 0x7ff) as i32 - 0x3ff;
        /* check x=10^n-1 for 1 <= n <= 15, where log10p1(x) is exact,
        and we shouldn't raise the inexact flag */
        // e clamped to the table: an entry is zero or lies in binade e, so it never
        // equals x from another binade, and the one rarely taken branch predicts well
        let i = e.clamp(0, 49) as usize;
        if x == f64::from_bits(LOG10P1_EXACT_INT_TABLE[i]) {
            return LOG10P1_EXACT_INT_S_TABLE[i] as f64;
        }
        log1pb_table(x, INV_LN10, INV_LN10_K, &bk)
    };
    let ub = rh + (rl + e);
    let lb = rh + (rl - e);
    if ub != lb {
        return log10p1_mid(x);
    }
    lb
}

#[cold]
#[inline(never)]
fn log10p1_mid(x: f64) -> f64 {
    log1pb_mid(x, INV_LN10, INV_LN10_K, log10p1_hard)
}

/// The correctly rounded result from `log1p_dyadic` (about 2^-118 relative).
#[cold]
#[inline(never)]
fn log10p1_hard(x: f64) -> f64 {
    const INV_LN10_F128: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -129,
        mantissa: 0xde5b_d8a9_3728_7195_355b_aaaf_ad33_dc32_u128,
    };
    (log1p_dyadic(x) * INV_LN10_F128).fast_as_f64()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log10p1() {
        assert_eq!(f_log10p1(0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000013904929147106097),
                   0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000006038833999843867 );
        assert!(f_log10p1(-2.0).is_nan());
        assert_eq!(f_log10p1(9.0), 1.0);
        assert_eq!(f_log10p1(2.0), 0.47712125471966244);
        assert_eq!(f_log10p1(-0.5), -0.3010299956639812);
    }

    /// Correctly rounded results from MPFR: CORE-MATH worst cases, subnormal and
    /// path-boundary inputs.
    #[test]
    fn f_log10p1_correctly_rounded() {
        const CASES: [(u64, u64); 5] = [
            (0x51d0735f8000c0a0, 0x405586d33b2b8be6),
            (0x4fdce501c5af9248, 0x40532df8df605b4a),
            (0xb9d679b32c4dd2f0, 0xb9c38599a8a698f3),
            (0x4058c00000000000, 0x4000000000000000),
            (0x4340000000000001, 0x402fe8bffd88220e),
        ];
        for (x, r) in CASES {
            let v = f_log10p1(f64::from_bits(x));
            assert_eq!(v.to_bits(), r, "x = {x:#018x}: got {v:e}");
        }
    }
}
