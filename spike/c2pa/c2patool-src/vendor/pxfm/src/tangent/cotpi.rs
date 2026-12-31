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
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::sincospi::{GenSinCosPiBackend, SinCosPiBackend, reduce_pi_64};
use crate::tangent::tanpi::{tanpi_accurate, tanpi_eval, tanpi_eval_128};
use crate::tangent::tanpi_table::{TAN_K_PI_OVER_128, TANPI_K_PI_OVER_64};

/// cotpi(x) for 0 < |x| <= 2^-52 from 128-bit arithmetic: the last resort.
///
/// `dx = x * sc` with sc a power of two, and `corr = pi*x/3 / sc`, which may
/// underflow when it is far below the result.
/// Returns cotpi(x) / sc = 1/(pi dx) - corr, the next term of the expansion,
/// (pi x)^3/45, being below 2^-200 of the result.
#[cold]
#[inline(never)]
fn cotpi_tiny_dyadic(dx: f64, corr: f64) -> f64 {
    const PI: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -126,
        mantissa: 0xc90f_daa2_2168_c234_c4c6_628b_80dc_1cd1_u128,
    };
    let u = DyadicFloat128::new_from_f64(dx).quick_mul(&PI);
    let r = u.reciprocal();
    if corr == 0.0 {
        return r.fast_as_f64();
    }
    (r - DyadicFloat128::new_from_f64(corr)).fast_as_f64()
}

/// cotpi(x) for 0 < |x| <= 2^-52: 1/(pi x) - pi x/3, the next term being
/// below 2^-200 of the result.
#[inline(always)]
fn cotpi_tiny<B: SinCosPiBackend>(x: f64, ax: u64, backend: &B) -> f64 {
    const ONE_OVER_PI: DoubleDouble =
        DoubleDouble::from_bit_pair((0xbc76b01ec5417056, 0x3fd45f306dc9c883));
    const PI_OVER_3: f64 = f64::from_bits(0x3ff0c152382d7365);
    // Scale x to [1/2, 1), or up by 2^1021 when subnormal, so that 1/x can
    // not overflow; the result is scaled back by a power of two, which is
    // exact or overflows correctly.
    let e = (ax >> 52).max(1);
    let sc = f64::from_bits((2045 - e) << 52); // 2^(1022 - e)
    let inv_sc = f64::from_bits((e + 1) << 52); // 2^(e - 1022)
    let dx = x * sc;
    // pi*x/3 / sc, below 2^-100 of the result: it may underflow then.
    let corr = PI_OVER_3 * x * inv_sc;
    let q = backend.quick_mult(
        ONE_OVER_PI,
        if B::HAS_FMA {
            let h = 1.0 / dx;
            DoubleDouble::new(backend.fma(h, -dx, 1.) * h, h)
        } else {
            DoubleDouble::from_quick_recip(dx)
        },
    );
    let lo = q.lo - corr;
    // 1/pi, the reciprocal and the product are each within 2^-104 relative.
    let err = q.hi.abs() * f64::from_bits(0x39b0000000000000); // 2^-100
    let ub = q.hi + (lo + err);
    let lb = q.hi + (lo - err);
    if ub == lb {
        return ub * sc;
    }
    cotpi_tiny_dyadic(dx, corr) * sc
}

#[inline(always)]
fn cotpi_gen_impl<B: SinCosPiBackend>(x: f64, backend: B) -> f64 {
    // cotpi(x) = 1/tanpi(x), down to the signs of its zeros and infinities.
    let ax = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    if ax <= 0x3cb0000000000000 {
        // |x| <= 2^-52
        if ax == 0 {
            return 1. / x;
        }
        return cotpi_tiny(x, ax, &backend);
    }
    if ax >= 0x4330000000000000 {
        // |x| >= 2^52
        if ax >= (0x7ffu64 << 52) {
            if ax > (0x7ffu64 << 52) {
                return x + x;
            } // NaN
            return f64::NAN; // x=Inf
        }
        // x = n is an integer: cotpi(n) = sign(x) (-1)^n inf.
        let odd = ax < 0x4340000000000000 && (ax & 1) != 0;
        let z = f64::copysign(f64::INFINITY, x);
        return if odd { -z } else { z };
    }

    // x = k/128 + y, |y| <= 1/256, exactly.
    let (y2, k) = backend.arg_reduce_pi_64_even(x + x);
    let y = y2 * 0.5;

    if y == 0.0 {
        match k & 127 {
            0 => {
                // x = n: cotpi(n) = sign(x) (-1)^n inf
                let z = f64::copysign(f64::INFINITY, x);
                return if ((k >> 7) & 1) != 0 { -z } else { z };
            }
            64 => {
                // x = n + 1/2: cotpi(x) = (-1)^n 0
                return if (((k - 64) >> 7) & 1) != 0 {
                    -0.0
                } else {
                    0.0
                };
            }
            32 => return 1.0,  // cotpi(n + 1/4) = 1
            96 => return -1.0, // cotpi(n + 3/4) = -1
            _ => {}
        }
    }

    let tan_k = DoubleDouble::from_bit_pair(TAN_K_PI_OVER_128[((k as u64) & 255) as usize]);

    // cot(a + b) = (1 - tan(a) tan(b)) / (tan(a) + tan(b))
    let tan_y = tanpi_eval_128(y, &backend);
    // |tan(k*pi/128)| > |tan(y*pi)| unless it is zero: the fast two-sum is exact.
    let mut num = DoubleDouble::from_exact_add(tan_k.hi, tan_y.hi);
    num.lo += tan_k.lo + tan_y.lo;
    // |tan(y*pi)*tan(k*pi/128)| <= 0.994 except next to 1/2, where the table
    // holds -2^150 and the product exceeds 2^89: the fast two-sum is exact or
    // drops only a relative 2^-89.
    let h = backend.quick_mult(tan_y, -tan_k);
    let den_s = DoubleDouble::from_exact_add(1.0, h.hi);
    let den = DoubleDouble::new(den_s.lo + h.lo, den_s.hi);
    let cot_value = backend.div(den, num);

    // y is exact, so the relative error of tanpi(y) carries over to cotpi(x)
    // amplified by at most about 1, as for tanpi.
    let err = cot_value.hi.abs() * f64::from_bits(0x3bf0000000000000); // 2^-64
    let ub = cot_value.hi + (cot_value.lo + err);
    let lb = cot_value.hi + (cot_value.lo - err);
    if ub == lb {
        return cot_value.to_f64();
    }
    tanpi_accurate::<B, true>(x, y, k, &backend)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn cotpi_fma_impl(x: f64) -> f64 {
    use crate::sincospi::FmaSinCosPiBackend;
    cotpi_gen_impl(x, FmaSinCosPiBackend {})
}

/// Computes cotangent 1/tan(PI*x)
///
/// ulp 0.5
pub fn f_cotpi(x: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        cotpi_gen_impl(x, GenSinCosPiBackend {})
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                cotpi_fma_impl
            } else {
                fn def_cotpi(x: f64) -> f64 {
                    cotpi_gen_impl(x, GenSinCosPiBackend {})
                }
                def_cotpi
            }
        });
        unsafe { q(x) }
    }
}

#[inline]
#[allow(dead_code)]
pub(crate) fn cotpi_core(x: f64) -> DoubleDouble {
    // argument reduction
    let (y, k) = reduce_pi_64(x);

    let tan_k = DoubleDouble::from_bit_pair(TANPI_K_PI_OVER_64[((k as u64) & 127) as usize]);

    // Computes tan(pi*x) through identities.
    // tan(a+b) = (tan(a) + tan(b)) / (1 - tan(a)tan(b)) = (tan(y*pi/64) + tan(k*pi/64)) / (1 - tan(y*pi/64)*tan(k*pi/64))
    let tan_y = tanpi_eval(y, &GenSinCosPiBackend {});
    // num = tan(y*pi/64) + tan(k*pi/64)
    let num = DoubleDouble::add(tan_k, tan_y);
    // den = 1 - tan(y*pi/64)*tan(k*pi/64)
    let den = DoubleDouble::mul_add_f64(tan_y, -tan_k, 1.);
    // cot = den / num
    DoubleDouble::div(den, num)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cotpi() {
        assert_eq!(f_cotpi(3.382112265043898e-306), 9.411570676518013e304);
        assert_eq!(f_cotpi(0.0431431231), 7.332763436038805);
        assert_eq!(f_cotpi(-0.0431431231), -7.332763436038805);
        assert_eq!(f_cotpi(0.52324), -0.07314061937774036);
        // cotpi(x) = 1/tanpi(x), signs of zeros and infinities included.
        assert_eq!(f_cotpi(1.0), f64::NEG_INFINITY);
        assert_eq!(f_cotpi(-1.0), f64::INFINITY);
        assert_eq!(f_cotpi(2.0), f64::INFINITY);
        assert_eq!(f_cotpi(7119681148991743.0), f64::NEG_INFINITY);
        assert_eq!(f_cotpi(-7119681148991743.0), f64::INFINITY);
        assert_eq!(f_cotpi(0.0), f64::INFINITY);
        assert_eq!(f_cotpi(-0.0), f64::NEG_INFINITY);
        assert_eq!(f_cotpi(0.5).to_bits(), 0.0f64.to_bits());
        assert_eq!(f_cotpi(-0.5).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_cotpi(1.5).to_bits(), (-0.0f64).to_bits());
        assert_eq!(f_cotpi(0.25), 1.0);
        assert_eq!(f_cotpi(-0.25), -1.0);
        assert_eq!(f_cotpi(0.75), -1.0);
        assert_eq!(f_cotpi(5e-324), f64::INFINITY);
        assert_eq!(f_cotpi(-1e-310), f64::NEG_INFINITY);
        assert_eq!(f_cotpi(1e-300), 3.1830988618379066e299);
        assert_eq!(f_cotpi(2.5e-308), 1.2732395447351629e307);
        assert_eq!(f_cotpi(1e-17), 3.1830988618379064e16);
        assert_eq!(f_cotpi(-3e-20), -1.0610329539459688e19);
        assert!(f_cotpi(f64::INFINITY).is_nan());
        assert!(f_cotpi(f64::NAN).is_nan());
        assert!(f_cotpi(f64::NEG_INFINITY).is_nan());
    }
}
