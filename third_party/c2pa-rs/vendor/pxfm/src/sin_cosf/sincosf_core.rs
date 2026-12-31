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

//! Binary32 sine and cosine. Evaluate small arguments directly. For
//! the rest, write x = n π/32 + r and combine the two short polynomials
//! in r with one period of sine and an extra quarter period for cosine.

use crate::common::{Al64, Opq, opaque_consts};

// Entry j approximates sin((j+8) π/32). Starting at π/4 lets the
// sine and cosine near the axes use independently rounded entries.
// For k = (n-8) mod 64, read sine at k and cosine at k+16.
//
// Round to nearest binary64, taking the exact zeros at j=24,56.
// Adjust the raw words at indices [20,28,69,71,73,75] by
// [-1,-1,+2,-2,-2,+2]. These shifts resolve binary32 midpoints for
// |x| with bits 46199998, 6115cb11 and 5f18b878. They were chosen
// by testing neighboring words against MPFR for both arithmetic paths.
// Recheck all binary32 inputs if changing the table or evaluation order.
#[rustfmt::skip]
static SINE: Al64<[u64; 80]> = Al64([
    0x3fe6a09e667f3bcd, 0x3fe8bc806b151741, 0x3fea9b66290ea1a3, 0x3fec38b2f180bdb1,
    0x3fed906bcf328d46, 0x3fee9f4156c62dda, 0x3fef6297cff75cb0, 0x3fefd88da3d12526,
    0x3ff0000000000000, 0x3fefd88da3d12526, 0x3fef6297cff75cb0, 0x3fee9f4156c62dda,
    0x3fed906bcf328d46, 0x3fec38b2f180bdb1, 0x3fea9b66290ea1a3, 0x3fe8bc806b151741,
    0x3fe6a09e667f3bcd, 0x3fe44cf325091dd6, 0x3fe1c73b39ae68c8, 0x3fde2b5d3806f63b,
    0x3fd87de2a6aea962, 0x3fd294062ed59f06, 0x3fc8f8b83c69a60b, 0x3fb917a6bc29b42c,
    0x0000000000000000, 0xbfb917a6bc29b42c, 0xbfc8f8b83c69a60b, 0xbfd294062ed59f06,
    0xbfd87de2a6aea962, 0xbfde2b5d3806f63b, 0xbfe1c73b39ae68c8, 0xbfe44cf325091dd6,
    0xbfe6a09e667f3bcd, 0xbfe8bc806b151741, 0xbfea9b66290ea1a3, 0xbfec38b2f180bdb1,
    0xbfed906bcf328d46, 0xbfee9f4156c62dda, 0xbfef6297cff75cb0, 0xbfefd88da3d12526,
    0xbff0000000000000, 0xbfefd88da3d12526, 0xbfef6297cff75cb0, 0xbfee9f4156c62dda,
    0xbfed906bcf328d46, 0xbfec38b2f180bdb1, 0xbfea9b66290ea1a3, 0xbfe8bc806b151741,
    0xbfe6a09e667f3bcd, 0xbfe44cf325091dd6, 0xbfe1c73b39ae68c8, 0xbfde2b5d3806f63b,
    0xbfd87de2a6aea963, 0xbfd294062ed59f06, 0xbfc8f8b83c69a60b, 0xbfb917a6bc29b42c,
    0x0000000000000000, 0x3fb917a6bc29b42c, 0x3fc8f8b83c69a60b, 0x3fd294062ed59f06,
    0x3fd87de2a6aea963, 0x3fde2b5d3806f63b, 0x3fe1c73b39ae68c8, 0x3fe44cf325091dd6,
    0x3fe6a09e667f3bcd, 0x3fe8bc806b151741, 0x3fea9b66290ea1a3, 0x3fec38b2f180bdb1,
    0x3fed906bcf328d46, 0x3fee9f4156c62ddc, 0x3fef6297cff75cb0, 0x3fefd88da3d12524,
    0x3ff0000000000000, 0x3fefd88da3d12524, 0x3fef6297cff75cb0, 0x3fee9f4156c62ddc,
    0x3fed906bcf328d46, 0x3fec38b2f180bdb1, 0x3fea9b66290ea1a3, 0x3fe8bc806b151741,
]);

// Interpolate sin(√z)/√z and cos(√z) at Chebyshev nodes in z.
// Store ascending powers starting with z, fixing both constants at 1.
// To regenerate using mpmath at 330 bits, for each function g use
//     chebyfit(g, [0, h*h], n)[::-1][1:]
// REDUCED uses h = π/64, n = 4. SMALL uses h = 1/5, n = 5.
static REDUCED: Opq<[f64; 6]> = Opq([
    f64::from_bits(0xbfc55555555553fa),
    f64::from_bits(0x3f81111110612733),
    f64::from_bits(0xbf2a012e0745e8cb),
    f64::from_bits(0xbfdffffffffff9e5),
    f64::from_bits(0x3fa5555553c98806),
    f64::from_bits(0xbf56c0ebc1e688bf),
]);

static SMALL: Opq<[f64; 8]> = Opq([
    f64::from_bits(0xbfc5555555555474),
    f64::from_bits(0x3f81111111060e2b),
    f64::from_bits(0xbf2a019f594bf295),
    f64::from_bits(0x3ec71882f720912d),
    f64::from_bits(0xbfdffffffffffb28),
    f64::from_bits(0x3fa5555555370e38),
    f64::from_bits(0xbf56c16b0dce6446),
    f64::from_bits(0x3ef9fa3b4f2c5209),
]);

// Little-endian floor((2/π) 2^223), padded with three high zero bytes.
static TWO_OVER_PI: [u8; 31] = [
    0xd5, 0xb1, 0x28, 0xff, 0x20, 0xc8, 0x21, 0x9e, 0xcc, 0x4a, 0xb1, 0x6d, 0xe0, 0x6e, 0x9a, 0xfa,
    0xe8, 0xab, 0x13, 0xfe, 0x94, 0x0a, 0x22, 0x27, 0xb7, 0xc1, 0x7c, 0x51, 0x00, 0x00, 0x00,
];

// Reduce finite |x| >= 4096. Write x = m 2^(e-23) with signed m.
// For j = floor(e/8) the window starting at byte 15-j holds
// floor((2/π) 2^(103+8j)) modulo 2^128. One wrapping product gives
// x/(2π) modulo 1 with 128 fractional bits. The truncated constant
// costs less than 2^(24+7-128) turns.
#[inline(always)]
fn reduce_large(x: f32, ax: u32) -> (f64, usize) {
    let e = (ax >> 23) - 127;
    let m = ((ax & 0x007f_ffff) | 0x0080_0000) as i64;
    let m = if x.is_sign_negative() { -m } else { m };
    let i = 15 - ((e >> 3) & 15) as usize;
    let w = u128::from_le_bytes(TWO_OVER_PI[i..i + 16].try_into().unwrap());
    let p = w.wrapping_mul((m << (e & 7)) as u128);

    // The top seven bits encode 64ths of a turn and a rounding bit.
    // Add one to round and 2*56 to shift the index by -8 modulo 64.
    let k = ((p >> 121) as usize + 1 + 2 * 56) >> 1;
    // Interpret the next 64 bits as a signed fraction. Its sign bit
    // subtracts one when k rounded up. The scale is (π/32) 2^-64.
    let fraction = ((p << 6) >> 64) as i64;
    let r = fraction as f64 * f64::from_bits(0x3bb9_21fb_5444_2d18);
    (r, k)
}

// Round x*scale to n and return the corresponding sine table index.
// The caller guarantees |x*scale| <= 2^28.
#[inline(always)]
pub(crate) fn round_step(x: f64, scale: f64, _fma: impl Fn(f64, f64, f64) -> f64) -> (f64, usize) {
    // Adding 1.5*2^52 - 8 rounds to an integer and supplies the
    // table offset in the low six bits. x87 can keep extra bits.
    #[cfg(not(all(target_arch = "x86", not(target_feature = "sse2"))))]
    let (n, k) = {
        const SHIFT: f64 = f64::from_bits(0x4337_ffff_ffff_fff8);
        let v = _fma(x, scale, SHIFT);
        (v - SHIFT, v.to_bits() as usize)
    };
    #[cfg(all(target_arch = "x86", not(target_feature = "sse2")))]
    let (n, k) = {
        let n = (x * scale).round_ties_even();
        (n, (n as i32 - 8) as usize)
    };
    (n, k)
}

/// Reduce x to n π/32 + r, returning r and the shifted table index.
#[inline(always)]
pub(crate) fn reduce(x: f32, ax: u32, fma: impl Fn(f64, f64, f64) -> f64) -> Option<(f64, usize)> {
    if ax < 0x4580_0000 {
        // |x| < 4096
        let x = x as f64;
        const INV_STEP: f64 = f64::from_bits(0x4024_5f30_6dc9_c883); // 32/π
        let (n, k) = round_step(x, INV_STEP, &fma);
        // HI = floor((π/32) 2^41) 2^-41 has 35 significant bits.
        // |n| < 2^16, so n*HI is exact even without FMA.
        const HI: f64 = f64::from_bits(0x3fb9_21fb_5444_0000);
        const LO: f64 = f64::from_bits(0x3d46_8c23_4c4c_6629);
        Some((fma(-n, LO, fma(-n, HI, x)), k))
    } else {
        if ax >= 0x7f80_0000 {
            return None;
        }
        Some(reduce_large(x, ax))
    }
}

#[inline(always)]
fn kernel(x: f32, fma: impl Fn(f64, f64, f64) -> f64) -> (f32, f32) {
    let ax = x.abs().to_bits();
    if ax < 0x3e4c_cccd {
        // |x| < 1/5
        // Below 2^-12, |sin(x)-x| <= |x|^3/6 and 1-cos(x) <= x^2/2
        // are below half a step. This also preserves negative zero.
        if ax < 0x3980_0000 {
            return (x, 1.0);
        }
        let p = opaque_consts(&SMALL);
        let x = x as f64;
        let z = x * x;
        let z2 = z * z;
        let sp = fma(z2, fma(z, p[3], p[2]), fma(z, p[1], p[0]));
        let cp = fma(z2, fma(z, p[7], p[6]), fma(z, p[5], p[4]));
        return (fma(x * z, sp, x) as f32, fma(z, cp, 1.0) as f32);
    }

    let Some((r, k)) = reduce(x, ax, &fma) else {
        let nan = x + f32::NAN;
        return (nan, nan);
    };
    let k = k & 63;
    let s = f64::from_bits(SINE.0[k]);
    let c = f64::from_bits(SINE.0[k + 16]);
    let p = opaque_consts(&REDUCED);
    let z = r * r;
    let z2 = z * z;
    let sp = fma(z2, fma(z, p[2], p[1]), fma(z, p[0], 1.0));
    let cp = fma(z2, fma(z, p[5], p[4]), fma(z, p[3], 1.0));
    // Multiply r by the center first, in parallel with sp and cp.
    (
        fma(r * c, sp, s * cp) as f32,
        fma(-r * s, sp, c * cp) as f32,
    )
}

// Specialize the result before the indirect call on generic x86 so
// scalar callers need only one of the two angle additions.
macro_rules! trig_entry {
    ($name:ident, $kernel:path) => {
        trig_entry!($name, $kernel, f32, core::convert::identity);
    };
    ($name:ident, $kernel:path, $result:ty, $select:expr) => {
        #[inline(always)]
        pub(super) fn $name(x: f32) -> $result {
            #[cfg(not(all(
                any(target_arch = "x86", target_arch = "x86_64"),
                not(target_feature = "fma")
            )))]
            {
                ($select)($kernel(x, $crate::common::f_fmla))
            }
            #[cfg(all(
                any(target_arch = "x86", target_arch = "x86_64"),
                not(target_feature = "fma")
            ))]
            {
                use std::sync::OnceLock;
                #[target_feature(enable = "avx", enable = "fma")]
                unsafe fn fused(x: f32) -> $result {
                    ($select)($kernel(x, f64::mul_add))
                }

                static EXECUTOR: OnceLock<unsafe fn(f32) -> $result> = OnceLock::new();
                let f = EXECUTOR.get_or_init(|| {
                    if std::arch::is_x86_feature_detected!("avx")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        fused
                    } else {
                        |x| ($select)($kernel(x, $crate::common::f_fmla))
                    }
                });
                // SAFETY: Both features were checked before selecting fused.
                unsafe { f(x) }
            }
        }
    };
}

pub(crate) use trig_entry;

trig_entry!(sin, kernel, f32, |(s, _)| s);
trig_entry!(cos, kernel, f32, |(_, c)| c);
trig_entry!(sincos, kernel, (f32, f32), core::convert::identity);

#[cfg(test)]
mod tests {
    use crate::{f_cosf, f_sincosf, f_sinf};

    #[test]
    fn rounding_boundaries() {
        // Input, sine and cosine bits from MPFR rounded to binary32.
        for (u, s, c) in [
            // The former misroundings and other near-midpoint inputs.
            (0x46199998, 0xbeb1fa5d, 0xbf70090b),
            (0x5922aa80, 0xbf587522, 0x3f08aebf),
            (0x5f18b878, 0x3dad60f7, 0x3f7f14bb),
            (0x6115cb11, 0xbe7cc1e1, 0x3f78142f),
            (0x73243f06, 0x3e943a84, 0xbf750971),
            (0x55cafb2a, 0xbf7e7a17, 0x3ddf11f4),
            (0x67a9242b, 0xbf7fab81, 0xbd4fee38),
            (0x59443c0a, 0x3f269965, 0x3f425f62),
            (0x7a4b1a27, 0xbe2cbc24, 0x3f7c54da),
            (0x3c107fe6, 0x3c107f6b, 0x3f7ffd74),
            // Signed zero, subnormals and both sides of each path change.
            (0x00000000, 0x00000000, 0x3f800000),
            (0x00000001, 0x00000001, 0x3f800000),
            (0x397fffff, 0x397fffff, 0x3f800000),
            (0x39800000, 0x39800000, 0x3f800000),
            (0x39800001, 0x39800001, 0x3f7fffff),
            (0x3e4ccccc, 0x3e4b6ff8, 0x3f7ae5a5),
            (0x3e4ccccd, 0x3e4b6ff9, 0x3f7ae5a5),
            (0x3e4cccce, 0x3e4b6ffa, 0x3f7ae5a5),
            (0x3fc90fdb, 0x3f800000, 0xb33bbd2e),
            (0x40490fdb, 0xb3bbbd2e, 0xbf800000),
            (0x457fffff, 0xbf184752, 0x3f4dc8d0),
            (0x45800000, 0xbf183a75, 0x3f4dd254),
            (0x45800001, 0xbf1820ba, 0x3f4de55a),
            // Large arguments close to a multiple of π/32 and f32::MAX.
            (0x6d79be45, 0x3f61c598, 0xbef15aea),
            (0x6f79be45, 0x3f800000, 0xb0ddeea9),
            (0x7f7fffff, 0xbf0599b3, 0x3f5a5f96),
        ] {
            for sign in [0, 1 << 31] {
                let x = f32::from_bits(u | sign);
                let expected = (s ^ sign, c);
                let pair = f_sincosf(x);
                assert_eq!(f_sinf(x).to_bits(), expected.0, "sin({x:e})");
                assert_eq!(f_cosf(x).to_bits(), expected.1, "cos({x:e})");
                assert_eq!(
                    (pair.0.to_bits(), pair.1.to_bits()),
                    expected,
                    "sincos({x:e})"
                );
                let plain = super::kernel(x, |a, b, c| a * b + c);
                assert_eq!(
                    (plain.0.to_bits(), plain.1.to_bits()),
                    expected,
                    "unfused({x:e})"
                );
            }
        }
    }
}
