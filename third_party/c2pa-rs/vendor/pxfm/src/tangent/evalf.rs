/*
 * // Copyright (c) Radzivon Bartoshyk 9/2025. All rights reserved.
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

//! Binary32 tangent and cotangent. Reduce to n π/32 and a small
//! remainder, then combine the two tangents with one division.

use crate::common::{Al64, Opq, opaque_consts};
use crate::sin_cosf::{reduce, round_step, trig_entry};

// Entry k = (n - 8) mod 32 holds tan(n π/32) rounded to binary64.
// At the pole use 2^128 as a finite stand-in for infinity. For this
// center the smallest possible nonzero |r| exceeds 2^-68 (even one
// unit of the large reducer is π/32 * 2^-64). Thus the two small
// addends in the angle addition round away, giving exactly the same
// quotient as swapping the factors and negating. Handle exact poles
// separately, before the division.
#[rustfmt::skip]
static TANGENT: Al64<[u64; 32]> = Al64([
    0x3ff0000000000000, 0x3ff37efd8d87607e, 0x3ff7f218e25a7461, 0x3ffdef13b73c1406,
    0x4003504f333f9de6, 0x400a5f59e90600dd, 0x40141bfee2424771, 0x40244e6c595afdcc,
    0x47f0000000000000, 0xc0244e6c595afdcc, 0xc0141bfee2424771, 0xc00a5f59e90600dd,
    0xc003504f333f9de6, 0xbffdef13b73c1406, 0xbff7f218e25a7461, 0xbff37efd8d87607e,
    0xbff0000000000000, 0xbfea43002ae42850, 0xbfe561b82ab7f990, 0xbfe11ab7190834ec,
    0xbfda827999fcef32, 0xbfd36a08355c63dc, 0xbfc975f5e0553158, 0xbfb936bb8c5b2da2,
    0x0000000000000000, 0x3fb936bb8c5b2da2, 0x3fc975f5e0553158, 0x3fd36a08355c63dc,
    0x3fda827999fcef32, 0x3fe11ab7190834ec, 0x3fe561b82ab7f990, 0x3fea43002ae42850,
]);

// tan(r) ≈ r P(r²)/Q(r²), degrees 1 and 2, |r| <= π/64.
// Interpolate P(z) = Q(z) tan(√z)/√z with Q(0) = 1 at the four
// Chebyshev roots z_j = (π/64)² (1 + cos((2j+1)π/8))/2, j = 0..3.
// For π-scaled inputs substitute πr before rounding the coefficients.
// Multiply P and Q by a common scale (73/64 for radians, 5/4 for π)
// at 300 bits, then round to binary64 in ascending order, P first.
// These scales cancel in the quotient and were selected by checking
// both fused and unfused rounding near binary32 midpoints.
static RADIANS: Opq<[f64; 5]> = Opq([
    73.0 / 64.0,
    f64::from_bits(0xbfbb_cf66_c619_a293),
    73.0 / 64.0,
    f64::from_bits(0xbfdf_492f_06db_c0ce),
    f64::from_bits(0x3f86_3fd3_7f39_011f),
]);

static SCALED: Opq<[f64; 5]> = Opq([
    f64::from_bits(0x400f_6a7a_2955_385e),
    f64::from_bits(0xc00d_87cc_8cc7_8838),
    5.0 / 4.0,
    f64::from_bits(0xc015_2635_e984_76aa),
    f64::from_bits(0x3ff2_8e37_5712_cee4),
]);

#[inline(always)]
fn quotient<const COT: bool>(
    r: f64,
    k: usize,
    coeffs: &Opq<[f64; 5]>,
    fma: impl Fn(f64, f64, f64) -> f64,
) -> f64 {
    let t = f64::from_bits(TANGENT.0[k & 31]);
    let a = opaque_consts(coeffs);
    let z = r * r;
    let u = r * fma(z, a[1], a[0]);
    let q = fma(z, fma(z, a[4], a[3]), a[2]);
    // For a remainder angle θ with tan θ ≈ u/q, use
    // tan(nπ/32 + θ) = (t + tan θ) / (1 - t tan θ).
    let num = fma(t, q, u);
    let den = fma(-t, u, q);
    if COT { den / num } else { num / den }
}

#[inline(always)]
fn radians<const COT: bool>(x: f32, fma: impl Fn(f64, f64, f64) -> f64) -> f32 {
    let ax = x.abs().to_bits();
    // Below 2^-12 tan rounds to x. Below 2^-26 cot rounds to the
    // reciprocal. A binary32 midpoint B cannot satisfy x*B = 1, and
    // the product has at most 49 significant bits. Thus |1 - x*B|
    // is at least 2^-49, while 1 - x*cot(x) < x²/2.
    // Keep the cutoff comparison in floating point. LLVM 23 on arm64
    // miscompiled the integer comparison in an inlined unfused loop.
    let tiny = if COT { 0x3280_0000 } else { 0x3980_0000 };
    if x.abs() < f32::from_bits(tiny) {
        // Scaling both operands by two keeps LLVM from narrowing the
        // division to binary32, which is slow for subnormals on x86.
        return if COT {
            (2.0 / (2.0 * x as f64)) as f32
        } else {
            x
        };
    }
    let Some((r, k)) = reduce(x, ax, &fma) else {
        return x + f32::NAN;
    };
    quotient::<COT>(r, k, &RADIANS, fma) as f32
}

// Subtract n/32 exactly. The index k = n - 8 modulo 64 includes
// the offset of the shared sine/cosine range reduction.
#[inline(always)]
fn reduced_pi<const COT: bool>(x: f64, fma: impl Fn(f64, f64, f64) -> f64) -> f64 {
    let (n, k) = round_step(x, 32.0, &fma);
    let r = fma(n, -1.0 / 32.0, x);
    if r == 0.0 {
        crate::common::cold_path();
        if k & 15 == 8 {
            let pole = (k & 16 == 0) ^ COT;
            return if pole { f64::INFINITY } else { 0.0 }.copysign(x);
        }
    }
    quotient::<COT>(r, k, &SCALED, fma)
}

#[inline(always)]
fn scaled<const COT: bool>(x: f32, fma: impl Fn(f64, f64, f64) -> f64) -> f32 {
    let ax = x.abs().to_bits();
    if ax < 0x3280_0000 {
        // |x| < 2^-26, including signed zeros.
        let x = x as f64;
        return if COT {
            core::f64::consts::FRAC_1_PI / x
        } else {
            core::f64::consts::PI * x
        } as f32;
    }
    if ax >= 0x4b00_0000 {
        if ax >= 0x7f80_0000 {
            return x + f32::NAN;
        }
        // All finite binary32 values here are integers.
        return if COT { f32::INFINITY } else { 0.0 }.copysign(x);
    }
    reduced_pi::<COT>(x as f64, fma) as f32
}

// The digamma reflection formula needs the quotient before rounding.
// Its input is the magnitude of a nonintegral binary32 argument.
#[cfg(feature = "gamma")]
#[inline]
pub(crate) fn cotpif_core(x: f64) -> f64 {
    reduced_pi::<true>(x, crate::common::f_fmla)
}

trig_entry!(tan, radians::<false>);
trig_entry!(cot, radians::<true>);
trig_entry!(tanpi, scaled::<false>);
trig_entry!(cotpi, scaled::<true>);

#[cfg(test)]
mod tests {
    use crate::{f_cotf, f_cotpif, f_tanf, f_tanpif};

    #[test]
    fn rounding_boundaries() {
        // MPFR results in order tan, cot, tanpi, cotpi. Include both
        // sides of overflow, the path changes, and near-midpoint cases.
        for (bits, expected) in [
            (0x00000001, [0x00000001, 0x7f800000, 0x00000003, 0x7f800000]),
            (0x000a2f98, [0x000a2f98, 0x7f800000, 0x001fffff, 0x7f800000]),
            (0x000a2f99, [0x000a2f99, 0x7f800000, 0x00200002, 0x7f7fffec]),
            (0x00200000, [0x00200000, 0x7f800000, 0x006487ed, 0x7ea2f983]),
            (0x00200001, [0x00200001, 0x7f7ffff8, 0x006487f0, 0x7ea2f97e]),
            (0x3240a608, [0x3240a608, 0x4caa1795, 0x33174e4b, 0x4bd89169]),
            (0x327fffff, [0x327fffff, 0x4c800001, 0x33490fda, 0x4ba2f984]),
            (0x32800000, [0x32800000, 0x4c800000, 0x33490fdb, 0x4ba2f983]),
            (0x32800001, [0x32800001, 0x4c7ffffe, 0x33490fdc, 0x4ba2f982]),
            (0x32c0a608, [0x32c0a608, 0x4c2a1795, 0x33974e4b, 0x4b589168]),
            (0x3339ebda, [0x3339ebda, 0x4bb03f23, 0x341205b2, 0x4ae06777]),
            (0x33839c0d, [0x33839c0d, 0x4b78fa96, 0x344ebb5a, 0x4a9e813e]),
            (0x33de86a9, [0x33de86a9, 0x4b134133, 0x34aec583, 0x4a3b7d91]),
            (0x397fffff, [0x397fffff, 0x45800000, 0x3a490fdc, 0x44a2f982]),
            (0x39800000, [0x39800000, 0x45800000, 0x3a490fdd, 0x44a2f981]),
            (0x39800001, [0x39800001, 0x457ffffe, 0x3a490fdf, 0x44a2f980]),
            (0x3b51b720, [0x3b51b74f, 0x439c3fd7, 0x3c24b731, 0x42c6efd5]),
            (0x3bb47e19, [0x3bb47e91, 0x43358bba, 0x3c8dc5cf, 0x4267216c]),
            (0x3bf38c7c, [0x3bf38da2, 0x43068a9a, 0x3cbf5149, 0x422b4686]),
            (0x3c34402d, [0x3c34420a, 0x42b5c8b0, 0x3d0d9ffd, 0x41e75f24]),
            (0x3c6596b6, [0x3c659a8f, 0x428eb727, 0x3d346f65, 0x41b59afe]),
            (0x3cf5197f, [0x3cf52c3a, 0x4205a717, 0x3dc111d8, 0x4129b89a]),
            (0x3effffff, [0x3f0bda7a, 0x3fea4d6d, 0x4b22f983, 0x33c90fdb]),
            (0x3f000001, [0x3f0bda7c, 0x3fea4d6a, 0xcaa2f983, 0xb4490fdb]),
            (0x3fc90fda, [0x4b4a1bda, 0x33a22169, 0xc08d7f09, 0xbe679508]),
            (0x3fc90fdb, [0xcbae8a4a, 0xb33bbd2e, 0xc08d7ef9, 0xbe679522]),
            (0x457fffff, [0xbf3d700a, 0xbfacf9a1, 0xba490fdd, 0xc4a2f981]),
            (0x45800000, [0xbf3d5749, 0xbfad103f, 0x00000000, 0x7f800000]),
            (0x45800001, [0xbf3d25cc, 0xbfad3d86, 0x3ac90fe5, 0x4422f97b]),
            (0x5ffd33a4, [0x3fd06c8c, 0x3f1d37cd, 0x00000000, 0x7f800000]),
            (0x5e48484f, [0xbf9a5a0a, 0xbf544b5c, 0x00000000, 0x7f800000]),
            (0x6f79be45, [0xce13a60e, 0xb0ddeea9, 0x00000000, 0x7f800000]),
            (0x7f7fffff, [0xbf1c9eca, 0xbfd1382b, 0x00000000, 0x7f800000]),
        ] {
            for sign in [0, 1 << 31] {
                let x = f32::from_bits(bits | sign);
                let want = expected.map(|b| b ^ sign);
                let got = [f_tanf(x), f_cotf(x), f_tanpif(x), f_cotpif(x)];
                assert_eq!(got.map(f32::to_bits), want, "input {x:e}");

                let plain = |a, b, c| a * b + c;
                let unfused = [
                    super::radians::<false>(x, plain),
                    super::radians::<true>(x, plain),
                    super::scaled::<false>(x, plain),
                    super::scaled::<true>(x, plain),
                ];
                assert_eq!(unfused.map(f32::to_bits), want, "unfused input {x:e}");
            }
        }
    }

    #[test]
    fn signed_zeros_and_poles() {
        for sign in [1.0f32, -1.0] {
            let zero = 0.0f32.copysign(sign);
            let inf = f32::INFINITY.copysign(sign);
            assert_eq!(f_tanf(zero).to_bits(), zero.to_bits());
            assert_eq!(f_cotf(zero), inf);
            for n in [0.0, 1.0, 8388607.0, 8388608.0, 16777216.0, f32::MAX] {
                let x = sign * n;
                assert_eq!(f_tanpif(x).to_bits(), zero.to_bits());
                assert_eq!(f_cotpif(x), inf);
            }
            for n in [0.5, 1.5, 8388607.5] {
                let x = sign * n;
                assert_eq!(f_tanpif(x), inf);
                assert_eq!(f_cotpif(x).to_bits(), zero.to_bits());
            }
            for (x, y) in [(0.25, 1.0), (0.75, -1.0), (4194303.75, -1.0)] {
                assert_eq!(f_tanpif(sign * x), sign * y);
                assert_eq!(f_cotpif(sign * x), sign * y);
            }
            for f in [f_tanf, f_cotf, f_tanpif, f_cotpif] {
                assert!(f(inf).is_nan());
                assert!(f(f32::NAN.copysign(sign)).is_nan());
            }
        }
    }
}
