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
use crate::common::{dd_fmla, dyad_fmla};
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::exponents::ExpfBackend;
use crate::logs::log1p::{log1p_dyadic, log1pb_mid, log1pb_small, log1pb_table};
use crate::logs::log2p1_tables::LOG2P1_EXACT;

const INV_LOG2_DD: DoubleDouble = DoubleDouble::new(
    f64::from_bits(0x3c7777d0ffda0d24),
    f64::from_bits(0x3ff71547652b82fe),
);

/* deal with |x| < 2^-900, then log2p1(x) ~ x/log(2) */
#[cold]
fn log2p1_accurate_tiny(x: f64) -> f64 {
    static OPQ_K: crate::common::Opq<[f64; 3]> = crate::common::Opq([
        f64::from_bits(0x0002c316a14459d8),
        f64::from_bits(0x0003fc1ce8b1583f),
        f64::from_bits(0x8003fc1ce8b1583f),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    // exceptional values
    if x.abs() == opq_k[0] {
        return if x > 0. {
            dd_fmla(
                f64::from_bits(0x1a70000000000000),
                f64::from_bits(0x1a70000000000000),
                opq_k[1],
            )
        } else {
            dd_fmla(
                f64::from_bits(0x9a70000000000000),
                f64::from_bits(0x1a70000000000000),
                opq_k[2],
            )
        };
    }

    /* first scale x to avoid truncation of l in the underflow region */
    let sx = x * f64::from_bits(0x4690000000000000);
    let mut zh = DoubleDouble::quick_f64_mult(sx, INV_LOG2_DD);

    let res = zh.to_f64() * f64::from_bits(0x3950000000000000); // expected result
    zh.lo += dd_fmla(-res, f64::from_bits(0x4690000000000000), zh.hi);
    // the correction to apply to res is l*2^-106
    /* For all rounding modes, we have underflow
    for |x| <= 0x1.62e42fefa39eep-1023 */
    dyad_fmla(zh.lo, f64::from_bits(0x3950000000000000), res)
}

/// Computes log2(x+1)
///
/// Correctly rounded (to nearest).
pub fn f_log2p1(x: f64) -> f64 {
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

    /* now x > -1 */

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        log2p1_gen(x, crate::exponents::GenericExpfBackend {})
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "fma"
    ))]
    {
        log2p1_gen(x, crate::exponents::FmaBackend {})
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
                log2p1_fma_impl
            } else {
                fn def_log2p1(x: f64) -> f64 {
                    log2p1_gen(x, crate::exponents::GenericExpfBackend {})
                }
                def_log2p1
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
unsafe fn log2p1_fma_impl(x: f64) -> f64 {
    use crate::exponents::FmaBackend;
    log2p1_gen(x, FmaBackend {})
}

/// 1/log(2) as a double-double, within 2^-107 relative.
const INV_LN2: DoubleDouble = DoubleDouble::from_bit_pair((0x3c7777d0ffda0d24, 0x3ff71547652b82fe));
/// Above INV_LN2.hi + INV_LN2.lo.
const INV_LN2_K: f64 = f64::from_bits(0x3ff7154765300000);

/// log1p(x)/log(2) for finite x > -1, x != 0: the exact cases, then the first stage
/// of log1p scaled by 1/log(2) in double-double, then `log2p1_mid`.
#[inline(always)]
fn log2p1_gen<B: ExpfBackend>(x: f64, bk: B) -> f64 {
    let x_u = x.to_bits();
    let ax = x_u.wrapping_shl(1);
    let (rh, rl, e) = if ax < 0x7f40000000000000u64 {
        // |x| < 2^-5: no exact cases
        if ax < 0x0f60000000000000u64 {
            // |x| < 2^-900
            return log2p1_accurate_tiny(x);
        }
        log1pb_small(x, INV_LN2, &bk)
    } else {
        let e = ((x_u >> 52) & 0x7ff) as i32 - 0x3ff;
        /* check x=2^n-1 for 0 <= n <= 53, where log2p1(x) is exact,
        and we shouldn't raise the inexact flag */
        /* T[e]=2^(e+1)-1, i.e., the unique value of the form 2^n-1
        in the interval [2^e, 2^(e+1)). With e clamped to the table, an entry from
        another binade never equals x, and the one rarely taken branch predicts well. */
        let i = e.clamp(0, 52);
        if x == f64::from_bits(LOG2P1_EXACT[i as usize]) {
            return (i + 1) as f64;
        }

        /* For x=2^k-1, -53 <= k <= -1, log2p1(x) = k is also exact: -1 < x <= -1/2,
        where 1+x is exact, and 1+x = 2^k. Both tests are combined into the one rarely
        taken branch (the sign and the binade alone are unpredictable). */
        let w = (1.0 + x).to_bits();
        if (x_u >> 52 == 0xbfe) & (w.wrapping_shl(12) == 0) {
            let k: i32 = ((w >> 52) as i32).wrapping_sub(0x3ff);
            return k as f64;
        }
        log1pb_table(x, INV_LN2, INV_LN2_K, &bk)
    };
    let ub = rh + (rl + e);
    let lb = rh + (rl - e);
    if ub != lb {
        return log2p1_mid(x);
    }
    lb
}

#[cold]
#[inline(never)]
fn log2p1_mid(x: f64) -> f64 {
    log1pb_mid(x, INV_LN2, INV_LN2_K, log2p1_hard)
}

/// The correctly rounded result from `log1p_dyadic` (about 2^-118 relative).
#[cold]
#[inline(never)]
fn log2p1_hard(x: f64) -> f64 {
    const INV_LN2_F128: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0xb8aa_3b29_5c17_f0bb_be87_fed0_691d_3e89_u128,
    };
    (log1p_dyadic(x) * INV_LN2_F128).fast_as_f64()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_log2p1() {
        assert_eq!(f_log2p1(0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000008344095884546873),
                   0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000012037985753337781);
        assert_eq!(f_log2p1(0.00006669877554532304), 0.00009622278377734607);
        assert_eq!(f_log2p1(1.00006669877554532304), 1.0000481121941047);
        assert_eq!(f_log2p1(-0.90006669877554532304), -3.322890675865049);
    }

    /// Correctly rounded results from MPFR: CORE-MATH worst cases, subnormal and
    /// path-boundary inputs.
    #[test]
    fn f_log2p1_correctly_rounded() {
        const CASES: [(u64, u64); 7] = [
            (0xbfec2ffeaa1f5ea2, 0xc0088dd58a39fe96),
            (0xbfd03dd186c12115, 0xbfdb0730270eab6a),
            (0x5f4c5d5a442572e9, 0x407f5d376377e113),
            (0xbfe0000000000000, 0xbff0000000000000),
            (0x4008000000000000, 0x4000000000000000),
            (0x432fffffffffffff, 0x404a000000000000),
            (0x4340000000000001, 0x404a800000000000),
        ];
        for (x, r) in CASES {
            let v = f_log2p1(f64::from_bits(x));
            assert_eq!(v.to_bits(), r, "x = {x:#018x}: got {v:e}");
        }
    }
}
