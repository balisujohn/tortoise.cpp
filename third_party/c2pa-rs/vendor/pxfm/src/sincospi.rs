/*
 * // Copyright (c) Radzivon Bartoshyk 6/2025. All rights reserved.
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
use crate::common::{dd_fmla, dyad_fmla, f_fmla};
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
#[cfg(feature = "gamma")]
use crate::polyeval::{f_polyeval3, f_polyeval4};
use crate::rounding::CpuRound;
use crate::sin::SinCos;
use crate::sincospi_tables::SINPI_K_PI_OVER_64;

pub(crate) const PI: DoubleDouble =
    DoubleDouble::from_bit_pair((0x3ca1a62633145c07, 0x400921fb54442d18));
pub(crate) const PI_128: DyadicFloat128 = DyadicFloat128 {
    sign: DyadicSign::Pos,
    exponent: -126,
    mantissa: 0xc90f_daa2_2168_c234_c4c6_628b_80dc_1cd1_u128,
};

// For nonzero |x| <= 2^-54, sin(pi*x) rounds to pi*x. This holds
// for tan(pi*x) through 2^-56. See notes/tan_reduction_bounds.py.
#[inline(always)]
pub(crate) fn tiny_pi_product<B: SinCosPiBackend>(x: f64, ax: u64, b: &B) -> f64 {
    if B::HAS_FMA {
        // Scale the residual by 2^106 so the final FMA rounds directly
        // onto the output grid even for subnormal results.
        let scale = f64::from_bits(0x4690_0000_0000_0000);
        let sx = x * scale;
        let h = PI.hi * x;
        let r = b.fma(PI.hi, sx, -h * scale);
        let l = b.fma(PI.lo, sx, r);
        return b.fma(l, f64::from_bits(0x3950_0000_0000_0000), h);
    }
    // Multiply the integer significand by floor(pi * 2^126).
    let e = (ax >> 52).saturating_sub(1);
    let m = u128::from(ax - (e << 52)); // |x| = m * 2^(e - 1074)
    let factor = PI_128.mantissa;
    let top = m * (factor >> 64) + ((m * u128::from(factor as u64)) >> 64);
    // In units of 2^(e - 1074), the output spacing is 1, 2 or 4.
    // The exact result cannot tie, so only the rounding bit is needed.
    let twice = (top >> 61) as u64;
    let shift = (twice >> 54).min(2);
    let rounded = ((twice >> shift) + 1) >> 1;
    f64::from_bits(((e + shift) << 52) + rounded).copysign(x)
}

// Return k = round(64*x) and y = x - k/64, with |y| <= 1/128.
#[inline]
pub(crate) fn reduce_pi_64(x: f64) -> (f64, i64) {
    let kd = (x * 64.).cpu_round();
    let y = dd_fmla(kd, -1. / 64., x);
    (y, unsafe {
        kd.to_int_unchecked::<i64>() // indeterminate values is always filtered out before this call, as well only lowest bits are used
    })
}

// Return k = round(64*x) and y = x - k/64, with |y| <= 1/128.
#[inline(always)]
#[allow(unused)]
pub(crate) fn reduce_pi_64_fma(x: f64) -> (f64, i64) {
    let kd = (x * 64.).round();
    let y = f64::mul_add(kd, -1. / 64., x);
    (y, unsafe {
        kd.to_int_unchecked::<i64>() // indeterminate values is always filtered out before this call, as well only lowest bits are used
    })
}

// Return k = round(64*x) and y = x - k/64, with |y| <= 1/128.
//
// Ties may go either way here: |y| = 1/128 is inside the range of the kernel
// polynomials for both choices of k, so rounding to even is used, which is
// one instruction where a rounding instruction exists and a cheap add/sub pair
// where it does not.
// 64*x and k/64 are exact, and so is x - k/64, as y is a multiple of ulp(x)
// not exceeding 1/128; no simulated FMA is needed for it.
#[inline(always)]
pub(crate) fn reduce_pi_64_even(x: f64) -> (f64, i64) {
    let v = x * 64.;
    #[cfg(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse4.1"
        ),
        target_arch = "aarch64"
    ))]
    let kd = {
        use crate::rounding::CpuRoundTiesEven;
        v.cpu_round_ties_even()
    };
    #[cfg(not(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse4.1"
        ),
        target_arch = "aarch64"
    )))]
    let kd = {
        // Adding and subtracting 1.5 * 2^52 rounds to an integer when |v| < 2^51.
        // x87 keeps excess precision, which breaks this.
        #[cfg(not(all(target_arch = "x86", not(target_feature = "sse2"))))]
        {
            const SHIFT: f64 = f64::from_bits(0x4338000000000000);
            if v.abs() < f64::from_bits(0x4320000000000000) {
                (v + SHIFT) - SHIFT
            } else {
                v.cpu_round()
            }
        }
        #[cfg(all(target_arch = "x86", not(target_feature = "sse2")))]
        {
            v.cpu_round()
        }
    };
    let y = f_fmla(kd, -1. / 64., x);
    (y, unsafe {
        kd.to_int_unchecked::<i64>() // indeterminate values is always filtered out before this call, as well only lowest bits are used
    })
}

// See [reduce_pi_64_even].
#[inline(always)]
#[allow(unused)]
pub(crate) fn reduce_pi_64_even_fma(x: f64) -> (f64, i64) {
    let kd = (x * 64.).round_ties_even();
    let y = f64::mul_add(kd, -1. / 64., x);
    (y, unsafe {
        kd.to_int_unchecked::<i64>() // indeterminate values is always filtered out before this call, as well only lowest bits are used
    })
}

pub(crate) trait SinCosPiBackend {
    /// Whether `fma` is a fused multiply-add instruction.
    const HAS_FMA: bool;
    fn fma(&self, x: f64, y: f64, z: f64) -> f64;
    fn dyad_fma(&self, x: f64, y: f64, z: f64) -> f64;
    fn polyeval3(&self, x: f64, a0: f64, a1: f64, a2: f64) -> f64;
    fn arg_reduce_pi_64_even(&self, x: f64) -> (f64, i64);
    fn quick_mult_f64(&self, x: DoubleDouble, y: f64) -> DoubleDouble;
    fn quick_mult(&self, x: DoubleDouble, y: DoubleDouble) -> DoubleDouble;
    fn div(&self, x: DoubleDouble, y: DoubleDouble) -> DoubleDouble;
    fn mul_add(&self, a: DoubleDouble, b: DoubleDouble, c: DoubleDouble) -> DoubleDouble;
    fn exact_mult(&self, x: f64, y: f64) -> DoubleDouble;
    /// Horner's scheme with `DoubleDouble::quick_mul_add(x, p, c[i])`, out of
    /// line: for slow paths only.
    fn horner_quick(&self, x: DoubleDouble, c: &[(u64, u64)]) -> DoubleDouble;
}

pub(crate) struct GenSinCosPiBackend {}

impl SinCosPiBackend for GenSinCosPiBackend {
    const HAS_FMA: bool = cfg!(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "fma"
        ),
        target_arch = "aarch64"
    ));
    #[inline(always)]
    fn fma(&self, x: f64, y: f64, z: f64) -> f64 {
        f_fmla(x, y, z)
    }
    #[inline(always)]
    fn dyad_fma(&self, x: f64, y: f64, z: f64) -> f64 {
        dyad_fmla(x, y, z)
    }
    #[inline(always)]
    fn polyeval3(&self, x: f64, a0: f64, a1: f64, a2: f64) -> f64 {
        use crate::polyeval::f_polyeval3;
        f_polyeval3(x, a0, a1, a2)
    }
    #[inline(always)]
    fn arg_reduce_pi_64_even(&self, x: f64) -> (f64, i64) {
        reduce_pi_64_even(x)
    }
    #[inline(always)]
    fn quick_mult_f64(&self, x: DoubleDouble, y: f64) -> DoubleDouble {
        DoubleDouble::quick_mult_f64(x, y)
    }
    #[inline(always)]
    fn quick_mult(&self, x: DoubleDouble, y: DoubleDouble) -> DoubleDouble {
        DoubleDouble::quick_mult(x, y)
    }

    #[inline(always)]
    fn div(&self, x: DoubleDouble, y: DoubleDouble) -> DoubleDouble {
        DoubleDouble::div(x, y)
    }

    #[inline(always)]
    fn mul_add(&self, a: DoubleDouble, b: DoubleDouble, c: DoubleDouble) -> DoubleDouble {
        DoubleDouble::mul_add(a, b, c)
    }

    #[inline(always)]
    fn exact_mult(&self, x: f64, y: f64) -> DoubleDouble {
        DoubleDouble::from_exact_mult(x, y)
    }

    #[inline(always)]
    fn horner_quick(&self, x: DoubleDouble, c: &[(u64, u64)]) -> DoubleDouble {
        DoubleDouble::horner_pairs_quick(x, [c])[0]
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) struct FmaSinCosPiBackend {}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl SinCosPiBackend for FmaSinCosPiBackend {
    const HAS_FMA: bool = true;
    #[inline(always)]
    fn fma(&self, x: f64, y: f64, z: f64) -> f64 {
        f64::mul_add(x, y, z)
    }
    #[inline(always)]
    fn dyad_fma(&self, x: f64, y: f64, z: f64) -> f64 {
        f64::mul_add(x, y, z)
    }
    #[inline(always)]
    fn polyeval3(&self, x: f64, a0: f64, a1: f64, a2: f64) -> f64 {
        use crate::polyeval::d_polyeval3;
        d_polyeval3(x, a0, a1, a2)
    }
    #[inline(always)]
    fn arg_reduce_pi_64_even(&self, x: f64) -> (f64, i64) {
        reduce_pi_64_even_fma(x)
    }
    #[inline(always)]
    fn quick_mult_f64(&self, x: DoubleDouble, y: f64) -> DoubleDouble {
        DoubleDouble::quick_mult_f64_fma(x, y)
    }
    #[inline(always)]
    fn quick_mult(&self, x: DoubleDouble, y: DoubleDouble) -> DoubleDouble {
        DoubleDouble::quick_mult_fma(x, y)
    }

    #[inline(always)]
    fn div(&self, x: DoubleDouble, y: DoubleDouble) -> DoubleDouble {
        DoubleDouble::div_fma(x, y)
    }

    #[inline(always)]
    fn horner_quick(&self, x: DoubleDouble, c: &[(u64, u64)]) -> DoubleDouble {
        // SAFETY: this backend is only constructed inside functions compiled with
        // `#[target_feature(enable = "avx", enable = "fma")]`, which run only after
        // runtime detection of both features.
        unsafe { DoubleDouble::horner_pairs_quick_fma(x, [c])[0] }
    }

    #[inline(always)]
    fn mul_add(&self, a: DoubleDouble, b: DoubleDouble, c: DoubleDouble) -> DoubleDouble {
        DoubleDouble::mul_add_fma(a, b, c)
    }

    #[inline(always)]
    fn exact_mult(&self, x: f64, y: f64) -> DoubleDouble {
        DoubleDouble::from_exact_mult_fma(x, y)
    }
}

// Reduced sine and cosine corrections, |x| <= 1/128. Keep cos(pi*x)-1
// separate for the angle addition. See notes/sinpi_kernel_bounds.py.
#[inline(always)]
fn tight_parts<B: SinCosPiBackend>(x: f64, x2: f64, backend: &B) -> (f64, f64, f64) {
    static OPQ_K: crate::common::Opq<[f64; 9]> = crate::common::Opq([
        f64::from_bits(0xc014abbce625be4d),
        f64::from_bits(0x400466bc6767f259),
        f64::from_bits(0xbfe32d176b0b3baf),
        f64::from_bits(0x400921fb54442d18),
        f64::from_bits(0x3ca1a5c04563817a),
        f64::from_bits(0xc013bd3cc9be45cf),
        f64::from_bits(0x40103c1f08085ad1),
        f64::from_bits(0xbff55d1e43463fc3),
        f64::from_bits(0xbbdf72adefec0800),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    let sin_lop = backend.polyeval3(x2, opq_k[0], opq_k[1], opq_k[2]) * x2;
    // x * PI_hi as an exact product
    let pi_x = backend.exact_mult(x, opq_k[3]);
    let sin_lo = backend.fma(x, sin_lop + opq_k[4], pi_x.lo);

    let p = backend.polyeval3(x2, opq_k[5], opq_k[6], opq_k[7]);
    let cos_lo = backend.fma(p, x2, opq_k[8]);

    (pi_x.hi, sin_lo, cos_lo)
}

#[inline(always)]
pub(crate) fn sincospi_eval_dd<B: SinCosPiBackend>(x: f64, backend: &B) -> SinCos {
    let x2 = backend.exact_mult(x, x);
    // Sin coeffs
    // poly sin(pi*x) generated by Sollya:
    // d = [0, 1/128];
    // f_sin = sin(y*pi)/y;
    // Q = fpminimax(f_sin, [|0, 2, 4, 6, 8, 10, 12|], [|107...|], d, relative, floating);
    // Relative approximation error below 2^-109.7 (5 terms gave only 2^-87.7).
    // see ./notes/sinpi_dd.sollya
    const SC: [(u64, u64); 7] = [
        (0x3ca1a62633145c07, 0x400921fb54442d18),
        (0x3cb05511c68409d0, 0xc014abbce625be53),
        (0xbc96dc09571c781c, 0x400466bc6775aae2),
        (0x3c7523b20dc796e8, 0xbfe32d2cce62bd86),
        (0x3c57029d5caf718d, 0x3fb50783487f353f),
        (0x3c0e90c353064132, 0xbf7e3075f6aa4679),
        (0x3bc26dc126a39420, 0x3f3fc160e1e63fd6),
    ];

    let mut sin_y = backend.horner_quick(x2, &SC[..=6]);
    sin_y = backend.quick_mult_f64(sin_y, x);

    // Cos coeffs
    // d = [0, 1/128];
    // f_cos = cos(y*pi);
    // Q = fpminimax(f_cos, [|0, 2, 4, 6, 8, 10, 12|], [|107...|], d, relative, floating);
    // Relative approximation error below 2^-123 (5 terms gave only 2^-84.3).
    // See ./notes/cospi_dd.sollya
    const CC: [(u64, u64); 7] = [
        (0x0000000000000000, 0x3ff0000000000000),
        (0xbcb692b71366cc03, 0xc013bd3cc9be45de),
        (0xbcb32b33f88583b1, 0x40103c1f081b5ac4),
        (0x3c4d5c6813353420, 0xbff55d3c7e3cbffa),
        (0xbc14fcfe640cb9e0, 0x3fce1f506891bab8),
        (0x3c33044cfde0312d, 0xbf9a6d1f2a17c54d),
        (0x3be65aef5c3d1f06, 0x3f5f9d2047ed720a),
    ];

    let cos_y = backend.horner_quick(x2, &CC[..=6]);
    SinCos {
        v_sin: sin_y,
        v_cos: cos_y,
        err: 0.,
    }
}

// Extended evaluation for the double-double sine kernel, accurate to 2^-84.
#[cfg(feature = "gamma")]
#[inline]
fn sincospi_eval_extended(x: f64) -> SinCos {
    let x2 = DoubleDouble::from_exact_mult(x, x);
    static OPQ_K: crate::common::Opq<[f64; 6]> = crate::common::Opq([
        f64::from_bits(0x400466bc67763662),
        f64::from_bits(0xbfe32d2cce5aad86),
        f64::from_bits(0x3fb5077099a1f35b),
        f64::from_bits(0x40103c1f081b5abf),
        f64::from_bits(0xbff55d3c7e2edd89),
        f64::from_bits(0x3fce1f2fd9d79484),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    /*
        sinpi(pi*x) poly generated by Sollya:
        d = [0, 0.0078128];
        f_sin = sin(y*pi)/y;
        Q = fpminimax(f_sin, [|0, 2, 4, 6, 8|], [|107, 107, D...|], d, relative, floating);
        See ./notes/sinpi.sollya
    */
    let sin_lop = f_polyeval3(x2.hi, opq_k[0], opq_k[1], opq_k[2]);
    let mut v_sin = DoubleDouble::mul_f64_add(
        x2,
        sin_lop,
        DoubleDouble::from_bit_pair((0x3cb0553d6ee5e8ec, 0xc014abbce625be53)),
    );
    v_sin = DoubleDouble::mul_add(
        x2,
        v_sin,
        DoubleDouble::from_bit_pair((0x3ca1a626330dd130, 0x400921fb54442d18)),
    );
    v_sin = DoubleDouble::quick_mult_f64(v_sin, x);

    /*
       cospi(pi*x) poly generated by Sollya:
       d = [0, 0.015625];
       f_cos = cos(y*pi);
       Q = fpminimax(f_cos, [|0, 2, 4, 6, 8|], [|107, 107, D...|], d, relative, floating);
       See ./notes/cospi_fast_dd.sollya
    */
    let p = f_polyeval3(x2.hi, opq_k[3], opq_k[4], opq_k[5]);

    let mut v_cos = DoubleDouble::mul_f64_add(
        x2,
        p,
        DoubleDouble::from_bit_pair((0xbcb69236a9b3ed73, 0xc013bd3cc9be45de)),
    );
    v_cos = DoubleDouble::mul_add_f64(x2, v_cos, f64::from_bits(0x3ff0000000000000));

    SinCos {
        v_sin: DoubleDouble::from_exact_add(v_sin.hi, v_sin.lo),
        v_cos: DoubleDouble::from_exact_add(v_cos.hi, v_cos.lo),
        err: 0.,
    }
}

#[cfg(feature = "gamma")]
pub(crate) fn f_fast_sinpi_dd(x: f64) -> DoubleDouble {
    let ix = x.to_bits();
    let ax = ix & 0x7fff_ffff_ffff_ffff;
    if ax == 0 {
        crate::common::cold_path();
        return DoubleDouble::new(0., 0.);
    }
    let e: i32 = (ax >> 52) as i32;
    let m0 = (ix & 0x000fffffffffffff) | (1u64 << 52);
    let sgn: i64 = (ix as i64) >> 63;
    let m = ((m0 as i64) ^ sgn).wrapping_sub(sgn);
    let mut s: i32 = 1063i32.wrapping_sub(e);
    if s < 0 {
        crate::common::cold_path();
        s = -s - 1;
        if s > 10 {
            return DoubleDouble::new(0., f64::copysign(0.0, x));
        }
        let iq: u64 = (m as u64).wrapping_shl(s as u32);
        if (iq & 2047) == 0 {
            return DoubleDouble::new(0., f64::copysign(0.0, x));
        }
    }
    static OPQ_K: crate::common::Opq<[f64; 4]> = crate::common::Opq([
        f64::from_bits(0xbfe32d2cce62bd85),
        f64::from_bits(0x3fb50783487eb73d),
        f64::from_bits(0xbf7e3074f120ad1f),
        f64::from_bits(0x3f3e8d9011340e5a),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    if ax <= 0x3fa2000000000000u64 {
        // |x| <= 0.03515625
        const PI: DoubleDouble = DoubleDouble::new(
            f64::from_bits(0x3ca1a62633145c07),
            f64::from_bits(0x400921fb54442d18),
        );

        if ax < 0x3c90000000000000 {
            crate::common::cold_path();
            // for x near zero, sinpi(x) = pi*x + O(x^3), thus worst cases are those
            // of the function pi*x, and if x is a worst case, then 2*x is another
            // one in the next binade. For this reason, worst cases are only included
            // for the binade [2^-1022, 2^-1021). For larger binades,
            // up to [2^-54,2^-53), worst cases should be deduced by multiplying
            // by some power of 2.
            if ax < 0x0350000000000000 {
                let t = x * f64::from_bits(0x4690000000000000);
                let z = DoubleDouble::quick_mult_f64(PI, t);
                let r = z.to_f64();
                let rs = r * f64::from_bits(0x3950000000000000);
                let rt = rs * f64::from_bits(0x4690000000000000);
                return DoubleDouble::new(
                    0.,
                    dyad_fmla((z.hi - rt) + z.lo, f64::from_bits(0x3950000000000000), rs),
                );
            }
            let z = DoubleDouble::quick_mult_f64(PI, x);
            return z;
        }

        /*
           Poly generated by Sollya:
           d = [0, 0.03515625];
           f_sin = sin(y*pi)/y;
           Q = fpminimax(f_sin, [|0, 2, 4, 6, 8, 10|], [|107, 107, D...|], d, relative, floating);

           See ./notes/sinpi_zero_fast_dd.sollya
        */

        let x2 = DoubleDouble::from_exact_mult(x, x);

        const C_PI: DoubleDouble =
            DoubleDouble::from_bit_pair((0x3ca1a626331457a4, 0x400921fb54442d18));

        let p = f_polyeval4(x2.hi, opq_k[0], opq_k[1], opq_k[2], opq_k[3]);
        let mut r = DoubleDouble::mul_f64_add(
            x2,
            p,
            DoubleDouble::from_bit_pair((0xbc96dd7ae221e58c, 0x400466bc6775aae2)),
        );
        r = DoubleDouble::mul_add(
            x2,
            r,
            DoubleDouble::from_bit_pair((0x3cb05511c8a6c478, 0xc014abbce625be53)),
        );
        r = DoubleDouble::mul_add(r, x2, C_PI);
        r = DoubleDouble::quick_mult_f64(r, x);
        let k = DoubleDouble::from_exact_add(r.hi, r.lo);
        return k;
    }

    let si = e.wrapping_sub(1011);
    if si >= 0 && (m0.wrapping_shl(si.wrapping_add(1) as u32)) == 0 {
        crate::common::cold_path();
        // x is integer or half-integer
        if (m0.wrapping_shl(si as u32)) == 0 {
            return DoubleDouble::new(0., f64::copysign(0.0, x)); // x is integer
        }
        let t = (m0.wrapping_shl((si - 1) as u32)) >> 63;
        // t = 0 if |x| = 1/2 mod 2, t = 1 if |x| = 3/2 mod 2
        return DoubleDouble::new(
            0.,
            if t == 0 {
                f64::copysign(1.0, x)
            } else {
                -f64::copysign(1.0, x)
            },
        );
    }

    let (y, k) = reduce_pi_64(x);

    // // cos(k * pi/64) = sin(k * pi/64 + pi/2) = sin((k + 32) * pi/64).
    let sin_k = DoubleDouble::from_bit_pair(SINPI_K_PI_OVER_64.0[((k as u64) & 127) as usize]);
    let cos_k = DoubleDouble::from_bit_pair(
        SINPI_K_PI_OVER_64.0[((k as u64).wrapping_add(32) & 127) as usize],
    );

    let r_sincos = sincospi_eval_extended(y);

    let sin_k_cos_y = DoubleDouble::quick_mult(sin_k, r_sincos.v_cos);
    let cos_k_sin_y = DoubleDouble::quick_mult(cos_k, r_sincos.v_sin);

    // sin_k_cos_y is always >> cos_k_sin_y
    let mut rr = DoubleDouble::from_exact_add(sin_k_cos_y.hi, cos_k_sin_y.hi);
    rr.lo += sin_k_cos_y.lo + cos_k_sin_y.lo;
    DoubleDouble::from_exact_add(rr.hi, rr.lo)
}

// The double-double evaluation can land exactly on a binary64 midpoint
// with the true value slightly to one side. Guard that last addition too.
#[inline(always)]
fn rounded(x: f64, r: DoubleDouble, cosine: bool) -> f64 {
    let tol = r.hi.abs() * f64::from_bits(0x39f0_0000_0000_0000); // 2^-96
    let lo = r.hi + (r.lo - tol);
    let hi = r.hi + (r.lo + tol);
    if lo == hi { lo } else { refine(x, cosine) }
}

// Last retry for a component whose double-double interval straddles a
// rounding boundary. Reflect into [0, 1/2] exactly and evaluate just
// that sine. The coefficient and truncation checks are in
// notes/sinpi_kernel_bounds.py.
#[cold]
#[inline(never)]
fn refine(x: f64, cosine: bool) -> f64 {
    refine_wide(x, cosine).fast_as_f64()
}

// Retain the wide numerator through normalization in sincpi.
#[cold]
#[inline(never)]
pub(crate) fn refine_wide(x: f64, cosine: bool) -> DyadicFloat128 {
    use crate::dyadic_float::mulhi_u128;
    // The dispatch bounds 2^-54 <= |x| < 2^52 make the shift 21..=126.
    // In units of 2^-127 the high bit is the parity of the integer
    // part. Adding 1/2 turns sine into cosine before the reflection.
    let ax = x.abs().to_bits();
    debug_assert!((0x3c90000000000000..0x4330000000000000).contains(&ax));
    let m = (ax & ((1 << 52) - 1)) | (1 << 52);
    let phase = (m as u128) << ((ax >> 52) - 948);
    let phase = phase.wrapping_add((cosine as u128) << 126);
    let negative = (phase >> 127 != 0) ^ (!cosine && x.is_sign_negative());
    let whole = 1u128 << 127;
    let frac = phase & (whole - 1);
    let t = frac.min(whole - frac);
    if t == 0 {
        return DyadicFloat128::new_from_f64(if cosine { 0. } else { 0f64.copysign(x) });
    }

    // C[i] = RN(2^125 * pi^(2i+1)/(2i+1)!). Horner on the
    // alternating series for sin(pi*t)/t. Each difference is positive.
    static C: [u128; 19] = [
        0x6487_ed51_10b4_611a_6263_3145_c06e_0e69,
        0xa55d_e731_2df2_95f5_5dc7_2f71_2af2_4826,
        0x519a_f19d_d6ab_8749_1f9a_1127_81e8_c30b,
        0x132d_2cce_62bd_85be_65ee_17f6_465c_1625,
        0x02a0_f069_0fdc_f037_20f5_8c8b_bd5b_1e95,
        0x003c_60e9_fbd1_0e3e_c477_901d_8519_ac1a,
        0x0003_d1e8_69a0_31ac_6651_a0ac_95c4_98cb,
        0x0000_2df5_b73e_2aae_8722_a341_d7a5_997d,
        0x0000_01aa_ec32_af93_3592_9fca_a0a1_caed,
        0x0000_000c_5202_108f_caa3_82da_8498_0c40,
        0x0000_0000_4a1d_c083_54b3_be36_24ce_2664,
        0x0000_0000_0172_15f8_79e1_ac89_74ce_980f,
        0x0000_0000_0006_1671_652e_915c_ca32_232c,
        0x0000_0000_0000_15e9_1aac_4928_dab2_45f4,
        0x0000_0000_0000_0044_2d49_0b89_5b2f_dd38,
        0x0000_0000_0000_0000_b938_fc93_8d69_8855,
        0x0000_0000_0000_0000_01bb_2b5e_a2ca_e7f7,
        0x0000_0000_0000_0000_0003_acf0_f882_5a19,
        0x0000_0000_0000_0000_0000_06f8_d5b2_458c,
    ];
    // t/2^127 <= 1/2, hence the square z fits in 128 fractional bits.
    let z = mulhi_u128(t << 1, t << 1);
    let mut p = C[18];
    for &c in C[..18].iter().rev() {
        p = c - mulhi_u128(p, z);
    }
    // Normalize t before the product to retain relative accuracy close
    // to zero. mulhi removes 128 of the 125+127 fractional bits.
    let shift = t.leading_zeros();
    let magnitude = mulhi_u128(p, t << shift);
    let sign = if negative {
        DyadicSign::Neg
    } else {
        DyadicSign::Pos
    };
    DyadicFloat128::new(sign, -124 - shift as i16, magnitude)
}

#[inline(always)]
fn table(k: u64) -> DoubleDouble {
    DoubleDouble::from_bit_pair(SINPI_K_PI_OVER_64.0[(k & 127) as usize])
}

// Redo the exact reduction on a retry. The small and table paths share
// one polynomial and one final rounding test per component.
#[inline(always)]
fn accurate_impl<B: SinCosPiBackend>(x: f64, b: &B) -> (f64, f64) {
    // Below 2^-42 cosine rounds to one. The fixed-point sine error
    // fits the midpoint separation in notes/sinpi_tiny_certificate.py.
    if x.abs() < f64::from_bits(0x3d50_0000_0000_0000) {
        return (refine(x, false), 1.);
    }
    let (y, k) = b.arg_reduce_pi_64_even(x);
    let sc = sincospi_eval_dd(y, b);
    let k = k as u64;
    let (s, c) = if k & 127 == 0 {
        (sc.v_sin, sc.v_cos)
    } else {
        let a = table(k);
        let d = table(k.wrapping_add(32));
        (
            b.mul_add(a, sc.v_cos, b.quick_mult(d, sc.v_sin)),
            b.mul_add(d, sc.v_cos, b.quick_mult(-a, sc.v_sin)),
        )
    };
    (rounded(x, s, false), rounded(x, c, true))
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[cold]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn accurate_fma(x: f64) -> (f64, f64) {
    accurate_impl(x, &FmaSinCosPiBackend {})
}

#[cold]
#[inline(never)]
fn accurate<B: SinCosPiBackend>(x: f64) -> (f64, f64) {
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    if B::HAS_FMA {
        // SAFETY: the FMA backend requires AVX and FMA at dispatch.
        return unsafe { accurate_fma(x) };
    }
    accurate_impl(x, &GenSinCosPiBackend {})
}

#[inline(always)]
fn small<B: SinCosPiBackend, const SIN: bool, const COS: bool>(x: f64, b: &B) -> (f64, f64) {
    // |x| <= 9/256. Both polynomials use the same powers.
    let z = x * x;
    let w = z * z;
    let (s_lo, s_hi) = if SIN {
        // Minimax for sin(pi*x)/x, see notes/sinpi_zero.sollya.
        const C_PI: DoubleDouble =
            DoubleDouble::from_bit_pair((0x3ca1a67088eb1a46, 0x400921fb54442d18));
        static S: crate::common::Opq<[f64; 4]> = crate::common::Opq([
            f64::from_bits(0x400466bc67754b46),
            f64::from_bits(0xc014abbce625be51),
            f64::from_bits(0x3fb5060540058476),
            f64::from_bits(0xbfe32d2cc12a51f4),
        ]);
        let a = crate::common::opaque_consts(&S);
        let p = b.fma(w, b.fma(z, a[2], a[3]), b.fma(z, a[0], a[1]));
        let mut s = b.quick_mult_f64(C_PI, x);
        s.lo = b.fma(z * x, p, s.lo);
        let err = x.abs()
            * b.fma(
                z,
                f64::from_bits(0x3d00000000000000),
                f64::from_bits(0x3bd0000000000000),
            );
        (s.hi + (s.lo - err), s.hi + (s.lo + err))
    } else {
        (0., 0.)
    };
    let (c_lo, c_hi) = if COS {
        // Taylor through degree ten. Keep the constant term separate
        // until the final interval test.
        static C: crate::common::Opq<[f64; 5]> = crate::common::Opq([
            f64::from_bits(0xc013bd3cc9be45de),
            f64::from_bits(0x40103c1f081b5ac4),
            f64::from_bits(0xbff55d3c7e3cbffa),
            f64::from_bits(0x3fce1f506891babb),
            f64::from_bits(0xbf9a6d1f2a204a8c),
        ]);
        let a = crate::common::opaque_consts(&C);
        let p = b.fma(
            w,
            b.fma(w, a[4], b.fma(z, a[3], a[2])),
            b.fma(z, a[1], a[0]),
        ) * z;
        let err = z * f64::from_bits(0x3cf0000000000000);
        (1. + (p - err), 1. + (p + err))
    } else {
        (0., 0.)
    };
    if (s_lo == s_hi) & (c_lo == c_hi) {
        (s_lo, c_lo)
    } else {
        accurate::<B>(x)
    }
}

// A*cos(pi*y) + B*sin(pi*y). Compute A.hi + B.hi*s with a residual.
// For A != 0 the second term has magnitude less than |A.hi|/2, so
// A.hi-h is exact by Sterbenz. Subtraction from zero is exact too.
#[inline(always)]
fn reconstruct<B: SinCosPiBackend>(
    a: DoubleDouble,
    d: DoubleDouble,
    parts: (f64, f64, f64),
    b: &B,
) -> DoubleDouble {
    let (s, l, c) = parts;
    let (h, e) = if B::HAS_FMA {
        let h = b.fma(d.hi, s, a.hi);
        (h, b.fma(d.hi, s, a.hi - h))
    } else {
        let p = b.exact_mult(d.hi, s);
        let r = DoubleDouble::from_exact_add(a.hi, p.hi);
        (r.hi, r.lo + p.lo)
    };
    // The low table terms can be evaluated independently of the residual.
    let low = b.fma(d.lo, s, a.lo);
    let lo = b.fma(d.hi, l, b.fma(a.hi, c, low + e));
    DoubleDouble::new(lo, h)
}

// sincpi divides this unrounded sum by pi*x. The second result is the
// weight of the sine terms in its absolute error bound.
#[inline(always)]
pub(crate) fn unrounded_sine<B: SinCosPiBackend>(
    k: u64,
    y: f64,
    z: f64,
    b: &B,
) -> (DoubleDouble, f64) {
    let a = table(k);
    let d = table(k.wrapping_add(32));
    (
        reconstruct(a, d, tight_parts(y, z, b), b),
        a.hi.abs() + y.abs(),
    )
}

#[inline(always)]
fn combine<B: SinCosPiBackend>(
    a: DoubleDouble,
    d: DoubleDouble,
    y: f64,
    parts: (f64, f64, f64),
    scale: f64,
    b: &B,
) -> (f64, f64) {
    let DoubleDouble { hi: h, lo } = reconstruct(a, d, parts, b);
    let err = (a.hi.abs() + y.abs()) * scale;
    (h + (lo - err), h + (lo + err))
}

#[inline(always)]
fn run<B: SinCosPiBackend, const SIN: bool, const COS: bool>(x: f64, b: B) -> (f64, f64) {
    // evaluate has already excluded nonfinite arguments and |x| >= 2^46.
    debug_assert!(x.abs() < f64::from_bits(0x42d0000000000000));
    let ax = x.abs().to_bits();
    if ax <= 0x3fa2000000000000 {
        // 9/256
        if SIN && ax <= 0x3c90000000000000 {
            if ax == 0 {
                return (x, 1.);
            }
            return (tiny_pi_product(x, ax, &b), 1.);
        }
        // Last positive argument whose cosine rounds to one.
        if !SIN && ax <= 0x3e2ccf6429be6621 {
            return (0., 1.);
        }
        return small::<_, SIN, COS>(x, &b);
    }
    // x = k/64 + y exactly, |y| <= 1/128.
    let (y, k) = if cfg!(target_arch = "x86_64") && SIN != COS {
        // Avoid a float-to-integer conversion on the scalar x86 path.
        // Since |64*x| < 2^52, adding a same-sign 2^52 rounds it to
        // an integer. The low bits encode |k|, so restore its sign.
        let bias = f64::from_bits(0x4330000000000000).copysign(x);
        let code = b.fma(x, 64., bias);
        let mask = ((code.to_bits() as i64) >> 63) as u64;
        let k = (code.to_bits() ^ mask).wrapping_sub(mask);
        (b.fma(code - bias, -1. / 64., x), k)
    } else {
        let (y, k) = b.arg_reduce_pi_64_even(x);
        (y, k as u64)
    };
    if (y == 0.) & (k & 31 == 0) {
        let parity = if k & 64 != 0 { -1. } else { 1. };
        if k & 32 == 0 {
            return (0f64.copysign(x), parity);
        }
        return (parity, 0.);
    }
    let a = table(k);
    let d = table(k.wrapping_add(32));
    let z = y * y;
    let parts = tight_parts(y, z, &b);
    // The guard is (|A.hi|+|y|)*(2^-65 + n*u*y²), u=2^-53.
    // For A=0 it scales with |y| down to the neighbors of the axes.
    // See notes/sinpi_kernel_bounds.py for the reconstruction bounds.
    let factor = if B::HAS_FMA {
        f64::from_bits(0x3cf8000000000000) // 48u
    } else {
        f64::from_bits(0x3d00000000000000) // 64u
    };
    let scale = b.fma(z, factor, f64::from_bits(0x3be0000000000000));
    let (s_lo, s_hi) = if SIN {
        combine(a, d, y, parts, scale, &b)
    } else {
        (0., 0.)
    };
    let (c_lo, c_hi) = if COS {
        combine(d, -a, y, parts, scale, &b)
    } else {
        (0., 0.)
    };
    if (s_lo == s_hi) & (c_lo == c_hi) {
        (s_lo, c_lo)
    } else {
        accurate::<B>(x)
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn fused<const SIN: bool, const COS: bool>(x: f64) -> (f64, f64) {
    run::<_, SIN, COS>(x, FmaSinCosPiBackend {})
}

#[inline(always)]
fn evaluate<const SIN: bool, const COS: bool>(x: f64) -> (f64, f64) {
    let ax = x.abs().to_bits();
    // At |x| >= 2^46 every input lies exactly on the 1/64 grid.
    // Only the low seven bits of 64*|x| matter. At |x| >= 2^53 every
    // finite input is an even integer and no lookup is necessary.
    if ax >= 0x42d0000000000000 {
        if ax >= 0x4340000000000000 {
            if !x.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            return (0f64.copysign(x), 1.);
        }
        let k = ax << ((ax >> 52) - 1069);
        let s = table(k).hi.to_bits() ^ (x.to_bits() & (1 << 63));
        return (f64::from_bits(s), table(k.wrapping_add(32)).hi);
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        type Kernel = unsafe fn(f64) -> (f64, f64);
        // Statics inside a generic function are shared by all instances.
        static ENTRIES: [OnceLock<Kernel>; 3] = [const { OnceLock::new() }; 3];
        fn generic<const SIN: bool, const COS: bool>(x: f64) -> (f64, f64) {
            run::<_, SIN, COS>(x, GenSinCosPiBackend {})
        }
        let f = ENTRIES[SIN as usize + 2 * COS as usize - 1].get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                fused::<SIN, COS>
            } else {
                generic::<SIN, COS>
            }
        });
        // SAFETY: the specialized entry requires both detected features.
        unsafe { f(x) }
    }
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    run::<_, SIN, COS>(x, GenSinCosPiBackend {})
}

/// Computes sin(πx), rounded to nearest. Integer inputs return zero with the sign of x.
#[inline]
pub fn f_sinpi(x: f64) -> f64 {
    evaluate::<true, false>(x).0
}

/// Computes cos(πx), rounded to nearest. Half-integers return positive zero.
#[inline]
pub fn f_cospi(x: f64) -> f64 {
    evaluate::<false, true>(x).1
}

/// Computes (sin(πx), cos(πx)), rounded to nearest.
#[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline)]
pub fn f_sincospi(x: f64) -> (f64, f64) {
    evaluate::<true, true>(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sincospi_rounding() {
        // Directed MPFR enclosures. Each row contains x, sinpi(x), cospi(x).
        #[rustfmt::skip]
        let cases = [
            (0x3d5a65dab603e8b2, 0x3d74bb9b3c2de143, 0x3ff0000000000000),
            (0x3daa8851b86f2c07, 0x3dc4d6accf7c6949, 0x3ff0000000000000),
            (0x3db52f224a74f956, 0x3dd0a351c705ff79, 0x3ff0000000000000),
            (0x3dd1b3e699a79fd3, 0x3debceb16f204709, 0x3ff0000000000000),
            (0x3e6c6b0698c28d70, 0x3e8651cab876c205, 0x3fefffffffffff83),
            (0x3e99d9ce0957f1c8, 0x3eb44d9c9c413b89, 0x3fefffffffffe63d),
            (0x3ebf9a45ce01134f, 0x3ed8d215d6387c5c, 0x3feffffffffd97ef),
            (0x3eec215eafd4639d, 0x3f0617f152b96589, 0x3fefffffff85f812),
            (0x3eec4aa20c681596, 0x3f063859c498cb79, 0x3fefffffff84910b),
            // More hard midpoints above the old paired small-angle cutoff.
            (0x3f52872cd25f2925, 0x3f6d1a8bdc22d6bd, 0x3feffff2c3e38108),
            (0x3f5731f6c0520517, 0x3f7237a68a0b6f69, 0x3fefffeb420100b8),
            // Cutoffs in the tiny and small argument paths.
            (0x3c90000000000000, 0x3ca921fb54442d18, 0x3ff0000000000000),
            (0x3cdf339ab57731d3, 0x3cf88173243fb0f4, 0x3ff0000000000000),
            (0x3d50000000000000, 0x3d6921fb54442d18, 0x3ff0000000000000),
            (0x3e2ccf6429be6621, 0x3e46a09e667f3bcc, 0x3ff0000000000000),
            (0x3e2ccf6429be6622, 0x3e46a09e667f3bcd, 0x3fefffffffffffff),
            (0x3fa2000000000000, 0x3fbc3785c79ec2d5, 0x3fefce15fd6da67b),
            (0x3fa2000000000001, 0x3fbc3785c79ec2d7, 0x3fefce15fd6da67b),
            // Immediate neighbors of a half-integer and an integer.
            (0x3fdfffffffffffff, 0x3ff0000000000000, 0x3ca921fb54442d18),
            (0x3fe0000000000001, 0x3ff0000000000000, 0xbcb921fb54442d18),
            (0x3fefffffffffffff, 0x3cb921fb54442d18, 0xbff0000000000000),
            (0x3ff0000000000001, 0xbcc921fb54442d18, 0xbff0000000000000),
        ];
        for (bits, s, c) in cases {
            for sign in [0, 1 << 63] {
                let x = f64::from_bits(bits ^ sign);
                let expected = (s ^ sign, c);
                let scalar = (f_sinpi(x), f_cospi(x));
                let pair = f_sincospi(x);
                let generic = run::<_, true, true>(x, GenSinCosPiBackend {});
                // Exercise both retries even if the fast pass succeeds.
                let dd = accurate::<GenSinCosPiBackend>(x);
                let fixed = (refine(x, false), refine(x, true));
                for (a, b) in [scalar, pair, generic, dd, fixed] {
                    assert_eq!((a.to_bits(), b.to_bits()), expected, "x={x:e}");
                }
            }
        }
    }

    #[test]
    fn test_sincospi_signed_axes() {
        for (x, s, c) in [
            (0., 0., 1.),
            (0.5, 1., 0.),
            (1., 0., -1.),
            (1.5, -1., 0.),
            (2251799813685247.5, -1., 0.),
            (4503599627370495.5, -1., 0.),
            (4503599627370497., 0., -1.),
            (f64::MAX, 0., 1.),
        ] {
            for (x, s) in [(x, s), (-x, -s)] {
                let (a, b) = f_sincospi(x);
                assert_eq!(a.to_bits(), f64::to_bits(s));
                assert_eq!(b.to_bits(), f64::to_bits(c));
                assert_eq!(a.to_bits(), f_sinpi(x).to_bits());
                assert_eq!(b.to_bits(), f_cospi(x).to_bits());
            }
        }
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let (s, c) = f_sincospi(x);
            assert!(s.is_nan() && c.is_nan());
            assert!(f_sinpi(x).is_nan() && f_cospi(x).is_nan());
        }
    }

    #[test]
    fn test_sinpi() {
        let x = f64::from_bits(0x3c90_2384_eefb_fa2a);
        let expected = f64::from_bits(0x3ca9_59c6_79cb_41ff);
        assert_eq!(f_sinpi(x), expected);
        assert_eq!(f_sinpi(-x), -expected);
        assert_eq!(f_sincospi(x).0, expected);
        assert_eq!(f_sincospi(-x).0, -expected);
        assert_eq!(f_sinpi(262143.50006870925), -0.9999999767029883);
        assert_eq!(f_sinpi(7124076477593855.), 0.);
        assert_eq!(f_sinpi(-11235582092889474000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.), -0.);
        assert_eq!(f_sinpi(-2.7430620343968443e303), -0.0);
        assert_eq!(f_sinpi(0.00003195557007273919), 0.00010039138401316004);
        assert_eq!(f_sinpi(-0.038357843137253766), -0.12021328061499763);
        assert_eq!(f_sinpi(1.0156097449358867), -0.04901980680173724);
        assert_eq!(f_sinpi(74.8593852519989), 0.42752597787896457);
        assert_eq!(f_sinpi(0.500091552734375), 0.9999999586369661);
        assert_eq!(f_sinpi(0.5307886532952182), 0.9953257438106751);
        assert_eq!(f_sinpi(3.1415926535897936), -0.43030121700009316);
        assert_eq!(f_sinpi(-0.5305172747685276), -0.9954077178320563);
        assert_eq!(f_sinpi(-0.03723630312089732), -0.1167146713267927);
        assert_eq!(
            f_sinpi(0.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000022946074000077123),
            0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000007208721750737005
        );
        assert_eq!(
            f_sinpi(0.000000000000000000000000000000000000007413093439574428),
            2.3288919890141717e-38
        );
        assert_eq!(f_sinpi(0.0031909299901270445), 0.0100244343161398578);
        assert_eq!(f_sinpi(0.11909245901270445), 0.36547215190661003);
        assert_eq!(f_sinpi(0.99909245901270445), 0.0028511202357662186);
        assert!(f_sinpi(f64::INFINITY).is_nan());
        assert!(f_sinpi(f64::NEG_INFINITY).is_nan());
        assert!(f_sinpi(f64::NAN).is_nan());
    }

    #[test]
    fn test_sincospi_reduction_ties() {
        // 64 * x is half-way between two integers, or very large
        for (x, sin, cos) in [
            (
                0x3fa4000000000000u64,
                0x3fbf564e56a9730eu64,
                0x3fefc26470e19fd3u64,
            ),
            (0x3fac000000000000, 0x3fc5e214448b3fc6, 0x3fef8764fa714ba9),
            (0xbfd2800000000000, 0xbfe93a22499263fb, 0x3fe3affa292050b9),
            (0x401f480000000000, 0xbfe11eb3541b4b23, 0x3feb090a58150200),
            (0x42b0000000000006, 0x3fb2d52092ce19f6, 0x3fefe9cdad01883a),
            (0x42d0000000000021, 0x3feff621e3796d7e, 0xbfa91f65f10dd814),
        ] {
            let x = f64::from_bits(x);
            assert_eq!(f_sinpi(x).to_bits(), sin);
            assert_eq!(f_cospi(x).to_bits(), cos);
            let (s, c) = f_sincospi(x);
            assert_eq!((s.to_bits(), c.to_bits()), (sin, cos));
        }
    }

    #[test]
    fn test_sincospi_large_exact_points() {
        let two41 = (1u64 << 41) as f64;
        let two52 = (1u64 << 52) as f64;
        let two53 = (1u64 << 53) as f64;
        let two63 = (1u64 << 63) as f64;
        for (x, expected_cos) in [
            (two41, 1.0),
            (two41 + 1.0, -1.0),
            (two52, 1.0),
            (two52 + 1.0, -1.0),
            (two53 - 1.0, -1.0),
            (two53, 1.0),
            (two63, 1.0),
            (f64::MAX, 1.0),
        ] {
            for x in [x, -x] {
                let (sin, cos) = f_sincospi(x);
                assert_eq!(sin.to_bits(), 0.0f64.copysign(x).to_bits());
                assert_eq!(cos, expected_cos);
            }
        }
        for (x, expected_sin) in [(two41 + 0.5, 1.0), (two41 + 1.5, -1.0)] {
            assert_eq!(f_sincospi(x), (expected_sin, 0.0));
            assert_eq!(f_sincospi(-x), (-expected_sin, 0.0));
        }
    }

    #[test]
    fn test_sincospi() {
        let v0 = f_sincospi(1.0156097449358867);
        assert_eq!(v0.0, f_sinpi(1.0156097449358867));
        assert_eq!(v0.1, f_cospi(1.0156097449358867));

        let v1 = f_sincospi(4503599627370496.);
        assert_eq!(v1.0, f_sinpi(4503599627370496.));
        assert_eq!(v1.1, f_cospi(4503599627370496.));

        let v1 = f_sincospi(-108.);
        assert_eq!(v1.0, f_sinpi(-108.));
        assert_eq!(v1.1, f_cospi(-108.));

        let v1 = f_sincospi(3.);
        assert_eq!(v1.0, f_sinpi(3.));
        assert_eq!(v1.1, f_cospi(3.));

        let v1 = f_sincospi(13.5);
        assert_eq!(v1.0, f_sinpi(13.5));
        assert_eq!(v1.1, f_cospi(13.5));

        let v1 = f_sincospi(7124076477593855.);
        assert_eq!(v1.0, f_sinpi(7124076477593855.));
        assert_eq!(v1.1, f_cospi(7124076477593855.));

        let v1 = f_sincospi(2533419148247186.5);
        assert_eq!(v1.0, f_sinpi(2533419148247186.5));
        assert_eq!(v1.1, f_cospi(2533419148247186.5));

        let v1 = f_sincospi(2.2250653705240375E-308);
        assert_eq!(v1.0, f_sinpi(2.2250653705240375E-308));
        assert_eq!(v1.1, f_cospi(2.2250653705240375E-308));

        let v1 = f_sincospi(2533420818956351.);
        assert_eq!(v1.0, f_sinpi(2533420818956351.));
        assert_eq!(v1.1, f_cospi(2533420818956351.));

        let v1 = f_sincospi(2533822406803233.5);
        assert_eq!(v1.0, f_sinpi(2533822406803233.5));
        assert_eq!(v1.1, f_cospi(2533822406803233.5));

        let v1 = f_sincospi(-3040685725640478.5);
        assert_eq!(v1.0, f_sinpi(-3040685725640478.5));
        assert_eq!(v1.1, f_cospi(-3040685725640478.5));

        let v1 = f_sincospi(2533419148247186.5);
        assert_eq!(v1.0, f_sinpi(2533419148247186.5));
        assert_eq!(v1.1, f_cospi(2533419148247186.5));

        let v1 = f_sincospi(2533420819267583.5);
        assert_eq!(v1.0, f_sinpi(2533420819267583.5));
        assert_eq!(v1.1, f_cospi(2533420819267583.5));

        let v1 = f_sincospi(6979704728846336.);
        assert_eq!(v1.0, f_sinpi(6979704728846336.));
        assert_eq!(v1.1, f_cospi(6979704728846336.));

        let v1 = f_sincospi(7124076477593855.);
        assert_eq!(v1.0, f_sinpi(7124076477593855.));
        assert_eq!(v1.1, f_cospi(7124076477593855.));

        let v1 = f_sincospi(-0.00000000002728839192371484);
        assert_eq!(v1.0, f_sinpi(-0.00000000002728839192371484));
        assert_eq!(v1.1, f_cospi(-0.00000000002728839192371484));

        let v1 = f_sincospi(0.00002465398569495569);
        assert_eq!(v1.0, f_sinpi(0.00002465398569495569));
        assert_eq!(v1.1, f_cospi(0.00002465398569495569));
    }

    #[test]
    fn test_cospi() {
        assert_eq!(0.9999497540959953, f_cospi(0.0031909299901270445));
        assert_eq!(0.9308216542079669, f_cospi(0.11909299901270445));
        assert_eq!(-0.1536194873288318, f_cospi(0.54909299901270445));
        assert!(f_cospi(f64::INFINITY).is_nan());
        assert!(f_cospi(f64::NEG_INFINITY).is_nan());
        assert!(f_cospi(f64::NAN).is_nan());
    }
}
