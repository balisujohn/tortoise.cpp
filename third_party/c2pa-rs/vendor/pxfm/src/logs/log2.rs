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
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::exponents::ExpfBackend;
use crate::logs::log::{log_special, logb_mid};
use crate::logs::log_dyadic;

pub(crate) static LOG_RANGE_REDUCTION: [u64; 128] = [
    0x3ff0000000000000,
    0x3fefc00000000000,
    0x3fef800000000000,
    0x3fef400000000000,
    0x3fef000000000000,
    0x3feec00000000000,
    0x3fee800000000000,
    0x3fee400000000000,
    0x3fee000000000000,
    0x3fede00000000000,
    0x3feda00000000000,
    0x3fed600000000000,
    0x3fed400000000000,
    0x3fed000000000000,
    0x3fecc00000000000,
    0x3feca00000000000,
    0x3fec600000000000,
    0x3fec400000000000,
    0x3fec000000000000,
    0x3febe00000000000,
    0x3feba00000000000,
    0x3feb800000000000,
    0x3feb400000000000,
    0x3feb200000000000,
    0x3feae00000000000,
    0x3feac00000000000,
    0x3fea800000000000,
    0x3fea600000000000,
    0x3fea400000000000,
    0x3fea000000000000,
    0x3fe9e00000000000,
    0x3fe9c00000000000,
    0x3fe9800000000000,
    0x3fe9600000000000,
    0x3fe9400000000000,
    0x3fe9200000000000,
    0x3fe9000000000000,
    0x3fe8c00000000000,
    0x3fe8a00000000000,
    0x3fe8800000000000,
    0x3fe8600000000000,
    0x3fe8400000000000,
    0x3fe8000000000000,
    0x3fe7e00000000000,
    0x3fe7c00000000000,
    0x3fe7a00000000000,
    0x3fe7800000000000,
    0x3fe7600000000000,
    0x3fe7400000000000,
    0x3fe7200000000000,
    0x3fe7000000000000,
    0x3fe6e00000000000,
    0x3fe6c00000000000,
    0x3fe6a00000000000,
    0x3fe6800000000000,
    0x3fe6600000000000,
    0x3fe6400000000000,
    0x3fe6200000000000,
    0x3fe6000000000000,
    0x3fe5e00000000000,
    0x3fe5c00000000000,
    0x3fe5a00000000000,
    0x3fe5800000000000,
    0x3fe5600000000000,
    0x3fe5400000000000,
    0x3fe5400000000000,
    0x3fe5200000000000,
    0x3fe5000000000000,
    0x3fe4e00000000000,
    0x3fe4c00000000000,
    0x3fe4a00000000000,
    0x3fe4a00000000000,
    0x3fe4800000000000,
    0x3fe4600000000000,
    0x3fe4400000000000,
    0x3fe4200000000000,
    0x3fe4000000000000,
    0x3fe4000000000000,
    0x3fe3e00000000000,
    0x3fe3c00000000000,
    0x3fe3a00000000000,
    0x3fe3a00000000000,
    0x3fe3800000000000,
    0x3fe3600000000000,
    0x3fe3400000000000,
    0x3fe3400000000000,
    0x3fe3200000000000,
    0x3fe3000000000000,
    0x3fe3000000000000,
    0x3fe2e00000000000,
    0x3fe2c00000000000,
    0x3fe2c00000000000,
    0x3fe2a00000000000,
    0x3fe2800000000000,
    0x3fe2800000000000,
    0x3fe2600000000000,
    0x3fe2400000000000,
    0x3fe2400000000000,
    0x3fe2200000000000,
    0x3fe2000000000000,
    0x3fe2000000000000,
    0x3fe1e00000000000,
    0x3fe1c00000000000,
    0x3fe1c00000000000,
    0x3fe1a00000000000,
    0x3fe1a00000000000,
    0x3fe1800000000000,
    0x3fe1600000000000,
    0x3fe1600000000000,
    0x3fe1400000000000,
    0x3fe1400000000000,
    0x3fe1200000000000,
    0x3fe1000000000000,
    0x3fe1000000000000,
    0x3fe0e00000000000,
    0x3fe0e00000000000,
    0x3fe0c00000000000,
    0x3fe0c00000000000,
    0x3fe0a00000000000,
    0x3fe0a00000000000,
    0x3fe0800000000000,
    0x3fe0800000000000,
    0x3fe0600000000000,
    0x3fe0600000000000,
    0x3fe0400000000000,
    0x3fe0400000000000,
    0x3fe0200000000000,
    0x3fe0000000000000,
];

pub(crate) static LOG_CD: [u64; 128] = [
    0x0000000000000000,
    0xbf10000000000000,
    0xbf30000000000000,
    0xbf42000000000000,
    0xbf50000000000000,
    0xbf59000000000000,
    0xbf62000000000000,
    0xbf68800000000000,
    0xbf70000000000000,
    0xbf49000000000000,
    0xbf5f000000000000,
    0xbf69c00000000000,
    0xbf30000000000000,
    0xbf5c000000000000,
    0xbf6b000000000000,
    0xbf45000000000000,
    0xbf64000000000000,
    0x3f10000000000000,
    0xbf60000000000000,
    0x3f3a000000000000,
    0xbf5e000000000000,
    0x3f38000000000000,
    0xbf61000000000000,
    0xbf00000000000000,
    0xbf66000000000000,
    0xbf4a000000000000,
    0xbf6e000000000000,
    0xbf5f800000000000,
    0xbf30000000000000,
    0xbf6c000000000000,
    0xbf5f000000000000,
    0xbf3c000000000000,
    0xbf70000000000000,
    0xbf65400000000000,
    0xbf56000000000000,
    0xbf24000000000000,
    0x3f50000000000000,
    0xbf68800000000000,
    0xbf60800000000000,
    0xbf52000000000000,
    0xbf30000000000000,
    0x3f42000000000000,
    0xbf70000000000000,
    0xbf6ac00000000000,
    0xbf66000000000000,
    0xbf61c00000000000,
    0xbf5c000000000000,
    0xbf55800000000000,
    0xbf50000000000000,
    0xbf47000000000000,
    0xbf40000000000000,
    0xbf36000000000000,
    0xbf30000000000000,
    0xbf2c000000000000,
    0xbf30000000000000,
    0xbf36000000000000,
    0xbf40000000000000,
    0xbf47000000000000,
    0xbf50000000000000,
    0xbf55800000000000,
    0xbf5c000000000000,
    0xbf61c00000000000,
    0xbf66000000000000,
    0xbf6ac00000000000,
    0xbf70000000000000,
    0x3f55000000000000,
    0x3f42000000000000,
    0xbf30000000000000,
    0xbf52000000000000,
    0xbf60800000000000,
    0xbf68800000000000,
    0x3f60c00000000000,
    0x3f50000000000000,
    0xbf24000000000000,
    0xbf56000000000000,
    0xbf65400000000000,
    0xbf70000000000000,
    0x3f50000000000000,
    0xbf3c000000000000,
    0xbf5f000000000000,
    0xbf6c000000000000,
    0x3f56800000000000,
    0xbf30000000000000,
    0xbf5f800000000000,
    0xbf6e000000000000,
    0x3f51000000000000,
    0xbf4a000000000000,
    0xbf66000000000000,
    0x3f60000000000000,
    0xbf00000000000000,
    0xbf61000000000000,
    0x3f64800000000000,
    0x3f38000000000000,
    0xbf5e000000000000,
    0x3f66000000000000,
    0x3f3a000000000000,
    0xbf60000000000000,
    0x3f64800000000000,
    0x3f10000000000000,
    0xbf64000000000000,
    0x3f60000000000000,
    0xbf45000000000000,
    0xbf6b000000000000,
    0x3f51000000000000,
    0xbf5c000000000000,
    0x3f65400000000000,
    0xbf30000000000000,
    0xbf69c00000000000,
    0x3f52000000000000,
    0xbf5f000000000000,
    0x3f63000000000000,
    0xbf49000000000000,
    0xbf70000000000000,
    0x3f30000000000000,
    0xbf68800000000000,
    0x3f52800000000000,
    0xbf62000000000000,
    0x3f5f000000000000,
    0xbf59000000000000,
    0x3f64c00000000000,
    0xbf50000000000000,
    0x3f69000000000000,
    0xbf42000000000000,
    0x3f6c400000000000,
    0xbf30000000000000,
    0x3f6e800000000000,
    0xbf10000000000000,
    0xbf70000000000000,
];

pub(crate) const LOG_COEFFS: [u64; 6] = [
    0xbfdfffffffffffff,
    0x3fd5555555554a9b,
    0xbfd0000000094567,
    0x3fc99999dcc9823c,
    0xbfc55550ac2e537a,
    0x3fc21a02c4e624d7,
];

/// Log2(x)
///
/// Correctly rounded (to nearest).
pub fn f_log2(x: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        log2_gen(x, crate::exponents::GenericExpfBackend {})
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "fma"
    ))]
    {
        log2_gen(x, crate::exponents::FmaBackend {})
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
                ln2_fma_impl
            } else {
                fn def_ln2(x: f64) -> f64 {
                    log2_gen(x, crate::exponents::GenericExpfBackend {})
                }
                def_ln2
            }
        });
        unsafe { q(x) }
    }
}

/// 1/log(2) as a double-double, within 2^-107 relative.
const INV_LN2: DoubleDouble = DoubleDouble::from_bit_pair((0x3c7777d0ffda0d24, 0x3ff71547652b82fe));
/// Above INV_LN2.hi + INV_LN2.lo.
const INV_LN2_K: f64 = f64::from_bits(0x3ff7154765300000);

/// log2(x) as h + p with |h + p - log2(x)| < 2^-50 u^2 + 2^-90, for a positive normal
/// x = 2^(e - bias) m given by its bits (bias 1023, or 1075 for x scaled by 2^52).
///
/// The reduction of `log_fast`: r from LOG_RANGE_REDUCTION, u = r*m - 1 exact,
/// -2^-8 <= u <= 2^-7, E the exponent (raised by one for index 127). Then
/// log2(x) = E + T + u/log(2) + u^2*Q(u), with T = -log2(r) (- 1 for index 127):
/// - T is LOG2_T[i].hi + LOG2_T[i].lo within 2^-97, its high part a multiple of
///   2^-42, so that hi = E + T.hi is exact (|hi| < 2^11);
/// - u/log(2) = uh + ul + u*INV_LN2.lo, with uh + ul = u*INV_LN2.hi exactly;
/// - hi + uh = r1.hi + r1.lo exactly by a fast two-sum, as hi = 0 or |hi| >= 0.0112
///   has an exponent at least that of |uh| < 1.45*2^-7;
/// - Q is a degree-5 fit of (log2(1 + u) - u/log(2))/u^2, within 2^-51.4 relative
///   (|Q| < 0.73).
///
/// Error: Q and its evaluation, the rounding of u^2 and of the u^2 term in p are below
/// (2^-51.9 + 2^-52.5 + 2*2^-53.5) u^2 < 0.62*2^-50 u^2; T, the sums in lo (each below
/// 2^-42 in magnitude) and p add at most 2^-93.
#[inline(always)]
fn log2_fast<B: ExpfBackend>(x_u: u64, bias: i64, bk: &B) -> (f64, f64, f64) {
    let index = ((x_u >> 45) & 0x7f) as usize;
    let r = f64::from_bits(LOG_RANGE_REDUCTION[index]);
    let e = (x_u.wrapping_add(1 << 45) >> 52) as i64 - bias;
    let t = LOG2_T.0[index];
    let hi = e as f64 + f64::from_bits(t.1);
    let x_m = (x_u & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000;
    let m = f64::from_bits(x_m);
    let u = if B::HAS_FMA {
        bk.fma(r, m, -1.0)
    } else {
        let c = f64::from_bits(x_m & 0x3FFF_E000_0000_0000);
        bk.fma(r, m - c, f64::from_bits(LOG_CD[index]))
    };
    let u_sq = u * u;
    static OPQ_K: crate::common::Opq<[f64; 8]> = crate::common::Opq([
        f64::from_bits(0x3fdec709dc39f4a7),
        f64::from_bits(0xbfe71547652b82fd),
        f64::from_bits(0x3fd2776c81a60f0a),
        f64::from_bits(0xbfd71547653b0bba),
        f64::from_bits(0x3fca1c6c48d5ea4f),
        f64::from_bits(0xbfcec7005d97e4cd),
        f64::from_bits(0x3ff71547652b82fe),
        f64::from_bits(0x3c7777d0ffda0d24),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    let p0 = bk.fma(u, opq_k[0], opq_k[1]);
    let p1 = bk.fma(u, opq_k[2], opq_k[3]);
    let p2 = bk.fma(u, opq_k[4], opq_k[5]);
    let q = bk.fma(u_sq, p2, p1);
    let q = bk.fma(u_sq, q, p0);
    let uh = bk.exact_mult(u, opq_k[6]);
    let r1 = DoubleDouble::from_exact_add(hi, uh.hi);
    let lo = f64::from_bits(t.0) + r1.lo + bk.fma(u, opq_k[7], uh.lo);
    let p = bk.fma(u_sq, q, lo);
    (r1.hi, p, u_sq)
}

#[inline(always)]
fn log2_gen<B: ExpfBackend>(x: f64, bk: B) -> f64 {
    let mut x_u = x.to_bits();
    let mut bias = 1023;
    // not a positive normal number
    if x_u.wrapping_sub(0x0010_0000_0000_0000) >= 0x7ff0_0000_0000_0000 - 0x0010_0000_0000_0000 {
        crate::exponents::unlikely();
        // zero, negative, infinity or NaN
        if x_u.wrapping_sub(1) >= 0x7ff0_0000_0000_0000 - 1 {
            return log_special(x);
        }
        // subnormal: x*2^k as a normal number with its leading bit moved to bit 52,
        // in integer arithmetic (no subnormal floating-point operand)
        let k = x_u.leading_zeros() as i64 - 11;
        x_u <<= k;
        bias = 1023 + k;
    }
    let (h, p, u_sq) = log2_fast(x_u, bias, &bk);
    let err = bk.fma(
        u_sq,
        f64::from_bits(0x3cd0000000000000), // 2^-50
        f64::from_bits(0x3a50000000000000), // 2^-90
    );
    let ub = h + (p + err);
    let lb = h + (p - err);
    if ub != lb {
        return ln2_mid(x);
    }
    lb
}

/// -log2(r) for r in LOG_RANGE_REDUCTION (minus 1 for the last entry, where the
/// exponent is raised by one), as (lo, hi) with hi a multiple of 2^-42 and
/// |hi + lo - (-log2(r))| < 2^-97.
pub(crate) static LOG2_T: crate::common::Al16<[(u64, u64); 128]> = crate::common::Al16([
    (0x0000000000000000, 0x0000000000000000),
    (0xbd319b14945cf6ba, 0x3f872c7ba2100000),
    (0x3d2aab1b2a41b090, 0x3f9743ee861f0000),
    (0xbd2507d6dc1f27ef, 0x3fa184b8e4c58000),
    (0xbd3395510d1e3f81, 0x3fa77394c9d98000),
    (0xbd2401fbaaa67e3c, 0x3fad6ebd1f200000),
    (0x3d349d0cc62a295e, 0x3fb1bb32a6004000),
    (0xbd3077f1f5f0cc83, 0x3fb4c560fe68c000),
    (0xbd12ce6312ebb81d, 0x3fb7d60496cfc000),
    (0xbd206c243749114c, 0x3fb960caf9abc000),
    (0xbd2c760bc9b188c4, 0x3fbc7b528b710000),
    (0x3d3164e932b2d51c, 0x3fbf9c95dc1d0000),
    (0x3d2924ae921f7eca, 0x3fc097e38ce60000),
    (0xbd36d25a5b8a19b2, 0x3fc22dadc2ab4000),
    (0xbd0af5e9bb5386c2, 0x3fc3c6fb650ce000),
    (0xbcf968ab16b0d7ba, 0x3fc494f863b8e000),
    (0xbd18f7aac147fdc1, 0x3fc633a8bf438000),
    (0xbceed0798d1aa217, 0x3fc7046031c7a000),
    (0xbd166cccab240e90, 0x3fc8a8980abfc000),
    (0xbd03f7a55cd2af4c, 0x3fc97c1cb13c8000),
    (0xbd3974e6432d9ee8, 0x3fcb2602497d6000),
    (0xbd3667f21fa8423f, 0x3fcbfc67a8000000),
    (0x3d0d2fe4574e09b9, 0x3fcdac22d3e44000),
    (0xbd39308437e74325, 0x3fce857d3d362000),
    (0x3d1d45da26510033, 0x3fd01d9bbcfa6000),
    (0xbd37204f55bbf90d, 0x3fd08bce0d960000),
    (0x3d15872350f805d6, 0x3fd169c05363f000),
    (0x3d3c20d74c0211bf, 0x3fd1d982c9d52000),
    (0xbd249d97df07e357, 0x3fd249cd2b13d000),
    (0xbd1979a5db68721d, 0x3fd32bfee370f000),
    (0xbd02101a9685c779, 0x3fd39de8e155a000),
    (0xbd2aeb8cb1ac05cd, 0x3fd4106017c3f000),
    (0x3d3661e393a16b95, 0x3fd4f6fbb2cec000),
    (0xbd3c6d8d86531d56, 0x3fd56b22e6b58000),
    (0xbd1f1bbd2926f164, 0x3fd5dfdcf1eeb000),
    (0x3d23bb5921006679, 0x3fd6552b49986000),
    (0xbd3c57f2495fb7fa, 0x3fd6cb0f6865d000),
    (0xbd354b383b0e8a55, 0x3fd7b89f02cf3000),
    (0xbce66ae2a7ada553, 0x3fd8304d90c12000),
    (0xbd266cccab240e90, 0x3fd8a8980abfc000),
    (0xbd262404772a151d, 0x3fd921800924e000),
    (0x3d3ac9bca36fd02e, 0x3fd99b072a96c000),
    (0xbd36879fa00b120a, 0x3fda8ff971811000),
    (0xbd3fc02bc277071d, 0x3fdb0b67f4f47000),
    (0x3cfbfbf899cf2b3c, 0x3fdb877c57b1b000),
    (0xbd22642415d47384, 0x3fdc043859e30000),
    (0xbcdbc76a2753b99b, 0x3fdc819dc2d46000),
    (0x3d12b628e2d05d76, 0x3fdcffae611ad000),
    (0x3d35e30f52d6ae75, 0x3fdd7e6c0abc3000),
    (0xbd1d4f639bb5cdf6, 0x3fddfdd89d587000),
    (0xbd3532c412ba94db, 0x3fde7df5fe539000),
    (0xbcfea92d9e0e8ac2, 0x3fdefec61b012000),
    (0xbd27f33943464056, 0x3fdf804ae8d0d000),
    (0x3cf9518ce032f41d, 0x3fe0014332be0000),
    (0xbd3b3b3864c60011, 0x3fe042bd4b9a8000),
    (0xbd2103e8f00d41c8, 0x3fe08494c66b9000),
    (0xbd33483146784bd2, 0x3fe0c6caaf0c5800),
    (0xbd39313aec658458, 0x3fe1096015dee800),
    (0x3d37c407050799bf, 0x3fe14c560fe68800),
    (0x3d3e0cda8bd74461, 0x3fe18fadb6e2d000),
    (0x3d32a606046ad444, 0x3fe1d368296b5000),
    (0xbce855a216719009, 0x3fe217868b0c3800),
    (0xbd250520a377c7ec, 0x3fe25c0a0463c000),
    (0x3d06e3cb71b554e7, 0x3fe2a0f3c3407000),
    (0xbcf4275f1035e5e8, 0x3fe2e644fac05000),
    (0xbcf4275f1035e5e8, 0x3fe2e644fac05000),
    (0xbd2979a5db68721d, 0x3fe32bfee370f000),
    (0xbd3c22d2cad415ae, 0x3fe37222bb707800),
    (0xbd212d25b3252647, 0x3fe3b8b1c68fa800),
    (0x3d2d5e6a8a4fb059, 0x3fe3ffad4e74f000),
    (0x3d33106e404cabb7, 0x3fe44716a2c08000),
    (0x3d33106e404cabb7, 0x3fe44716a2c08000),
    (0x3d290d43956fa5d8, 0x3fe48eef19317800),
    (0x3d31646b761c48de, 0x3fe4d7380dcc4000),
    (0xbd3a1e7e802c4828, 0x3fe51ff2e3021800),
    (0xbd3acdf73d83987f, 0x3fe5692101d9b800),
    (0x3d31d406db502403, 0x3fe5b2c3da197000),
    (0x3d31d406db502403, 0x3fe5b2c3da197000),
    (0xbd3125d6cbcd1095, 0x3fe5fcdce2728000),
    (0x3d20993376649b50, 0x3fe6476d98ad9800),
    (0x3d354243b21709ce, 0x3fe6927781d93000),
    (0x3d354243b21709ce, 0x3fe6927781d93000),
    (0xbd3ce60916e52e91, 0x3fe6ddfc2a790000),
    (0xbcfc14a31ce1b7e3, 0x3fe729fd26b70800),
    (0x3d3228d3da3e961b, 0x3fe7767c12967800),
    (0x3d3228d3da3e961b, 0x3fe7767c12967800),
    (0xbcc2de0634d33aa9, 0x3fe7c37a9227e800),
    (0xbd30144751b3314f, 0x3fe810fa51bf6800),
    (0xbd30144751b3314f, 0x3fe810fa51bf6800),
    (0xbd34998f93e7aa3c, 0x3fe85efd062c6800),
    (0x3d2a40dc2d2a6bf7, 0x3fe8ad846cf36800),
    (0x3d2a40dc2d2a6bf7, 0x3fe8ad846cf36800),
    (0xbd3bdc81c4db3134, 0x3fe8fc924c89b000),
    (0xbd3927dfc23d9780, 0x3fe94c287492c800),
    (0xbd3927dfc23d9780, 0x3fe94c287492c800),
    (0x3d3e41fa0a62e6ae, 0x3fe99c48be206000),
    (0xbd1d97ee9124773b, 0x3fe9ecf50bf44000),
    (0xbd1d97ee9124773b, 0x3fe9ecf50bf44000),
    (0xbd13f94e00e7d6bc, 0x3fea3e2f4ac44000),
    (0x3d32f0c0bfe9dbec, 0x3fea8ff971810800),
    (0x3d32f0c0bfe9dbec, 0x3fea8ff971810800),
    (0x3d31659d8e2d7d38, 0x3feae255819f0000),
    (0xbd3c343ea3e580eb, 0x3feb35458761d800),
    (0xbd3c343ea3e580eb, 0x3feb35458761d800),
    (0xbd36f6bd48a860f0, 0x3feb88cb9a2ab800),
    (0xbd36f6bd48a860f0, 0x3feb88cb9a2ab800),
    (0x3d2871a7610e40bd, 0x3febdce9dcc96000),
    (0x3d3a4de3424a2624, 0x3fec31a27dd00800),
    (0x3d3a4de3424a2624, 0x3fec31a27dd00800),
    (0x3d34459c4d3a591b, 0x3fec86f7b7ea4800),
    (0x3d34459c4d3a591b, 0x3fec86f7b7ea4800),
    (0x3d294aa31b9b6d65, 0x3fecdcebd2373800),
    (0xbd33167ccc538261, 0x3fed338120a6e000),
    (0xbd33167ccc538261, 0x3fed338120a6e000),
    (0x3d2c7a4ff65ddbc9, 0x3fed8aba045b0000),
    (0x3d2c7a4ff65ddbc9, 0x3fed8aba045b0000),
    (0xbd3f9ab3cf74baba, 0x3fede298ec0bb000),
    (0xbd3f9ab3cf74baba, 0x3fede298ec0bb000),
    (0xbd35af7a7c7c34f3, 0x3fee3b20546f5800),
    (0xbd35af7a7c7c34f3, 0x3fee3b20546f5800),
    (0x3cf3c6764fc87b4a, 0x3fee9452c8a71000),
    (0x3cf3c6764fc87b4a, 0x3fee9452c8a71000),
    (0xbd3a0976c0a2827d, 0x3feeee32e2aed000),
    (0xbd3a0976c0a2827d, 0x3feeee32e2aed000),
    (0x3d26eb3ac8ec0ef7, 0x3fef48c34bd1e800),
    (0x3d26eb3ac8ec0ef7, 0x3fef48c34bd1e800),
    (0x3d3ef5d00e390a00, 0x3fefa406bd244000),
    (0x0000000000000000, 0x0000000000000000),
]);

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn ln2_fma_impl(x: f64) -> f64 {
    use crate::exponents::FmaBackend;
    log2_gen(x, FmaBackend {})
}

#[cold]
#[inline(never)]
fn ln2_mid(x: f64) -> f64 {
    logb_mid(x, INV_LN2, INV_LN2_K, ln2_hard)
}

/// The correctly rounded result from `log_dyadic` (about 2^-119 relative).
#[cold]
#[inline(never)]
fn ln2_hard(x: f64) -> f64 {
    const INV_LN2_F128: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0xb8aa_3b29_5c17_f0bb_be87_fed0_691d_3e89_u128,
    };
    (log_dyadic(x) * INV_LN2_F128).fast_as_f64()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log2d() {
        assert_eq!(f_log2(0.7500000000000461), -0.4150374992787552);
        assert_eq!(f_log2(1.99999999779061), 0.999999998406262);
        assert_eq!(f_log2(0.7812499981882864), -0.35614381357087554);
        assert_eq!(f_log2(0.5937499997089616), -0.7520724872635803);
        assert_eq!(f_log2(0.9983015060407214), -0.0024524921736992287);
        assert_eq!(f_log2(0.2284926469437778), -2.129780355811612);
        assert_eq!(f_log2(24.), 4.584962500721156181453738943);
        assert!((f_log2(0.35) - 0.35f64.log2()).abs() < 1e-8);
        assert!((f_log2(0.9) - 0.9f64.log2()).abs() < 1e-8);
        assert_eq!(f_log2(0.), f64::NEG_INFINITY);
        assert!(f_log2(-1.).is_nan());
        assert!(f_log2(f64::NAN).is_nan());
        assert!(f_log2(f64::NEG_INFINITY).is_nan());
        assert_eq!(f_log2(f64::INFINITY), f64::INFINITY);
    }

    #[test]
    fn test_log2_control_values() {
        assert_eq!(
            f_log2(f64::from_bits(0x3ff1406d79e1b574)),
            0.10866415915666149
        );
        assert_eq!(
            f_log2(f64::from_bits(0x3ffb4ebe40c95a01)),
            0.7712301192941611
        );
        assert_eq!(
            f_log2(f64::from_bits(0x3ff0b541b6746bd1)),
            0.062470074690080965
        );
        assert_eq!(
            f_log2(f64::from_bits(0x3ff68d778f076021)),
            0.4952222169409832
        );
        assert_eq!(
            f_log2(f64::from_bits(0x3ff67eaf07ce24d1)),
            0.4915233709893074
        );
        assert_eq!(
            f_log2(f64::from_bits(0x3ff0b53197bd66c8)),
            0.062448835548542664
        );
        assert_eq!(
            f_log2(f64::from_bits(0x3fe6b015f8d9a784)),
            -0.496152942566177
        );
        assert_eq!(
            f_log2(f64::from_bits(0x3ff160732376ad7f)),
            0.11908694357502585
        );
        assert_eq!(
            f_log2(f64::from_bits(0x3ff0b53f741fb8c4)),
            0.062467098188572705
        );
    }

    /// Correctly rounded results from MPFR: CORE-MATH worst cases, subnormal and
    /// path-boundary inputs.
    #[test]
    fn f_log2_correctly_rounded() {
        const CASES: [(u64, u64); 5] = [
            (0x3ffb28675634172b, 0x3fe86cec02dcad7d),
            (0x1fe8337faca541c5, 0xc08003395598b281),
            (0x3faf9011789569be, 0xc010145318a27980),
            (0x0000000000000003, 0xc090c1a8ff971811),
            (0x3ff0000000000001, 0x3cb71547652b82fd),
        ];
        for (x, r) in CASES {
            let v = f_log2(f64::from_bits(x));
            assert_eq!(v.to_bits(), r, "x = {x:#018x}: got {v:e}");
        }
    }
}
