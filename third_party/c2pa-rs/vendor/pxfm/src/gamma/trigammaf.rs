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
use crate::common::{Opq, f_fmla, opaque_consts};
use crate::polyeval::{f_estrin_polyeval5, f_estrin_polyeval8, f_estrin_polyeval9};
use crate::sin_cosf::round_small;

// Rational interpolation of ψ₁(1+x) on [0, 16]. Shifting away from
// the pole lets both signs use the same approximation. See
// notes/trigammaf.py for the interpolation nodes and coefficients.
//
// In the SSE2 build, sharing a single copy of this kernel is both
// smaller and faster than inlining it into both sign branches.
#[cfg_attr(
    all(target_feature = "sse2", not(target_feature = "avx")),
    inline(never)
)]
#[cfg_attr(
    not(all(target_feature = "sse2", not(target_feature = "avx"))),
    inline(always)
)]
fn regular(x: f64) -> f64 {
    static P: Opq<[f64; 8]> = Opq([
        f64::from_bits(0x3ffa_51a6_6253_07d3),
        f64::from_bits(0x4014_8746_3a5e_42df),
        f64::from_bits(0x401b_f8ff_cc30_7a73),
        f64::from_bits(0x4015_826d_b22d_5ccd),
        f64::from_bits(0x4004_2cb9_cc12_4e85),
        f64::from_bits(0x3fe7_2883_6631_1aa4),
        f64::from_bits(0x3fbe_4ab6_4f33_ecde),
        f64::from_bits(0x3f81_8f4d_b77f_5ede),
    ]);
    static Q: Opq<[f64; 9]> = Opq([
        f64::from_bits(0x3ff0_0000_0000_0000),
        f64::from_bits(0x4012_536d_1eec_028a),
        f64::from_bits(0x4021_f25b_181c_371d),
        f64::from_bits(0x4023_b948_5f9d_58b5),
        f64::from_bits(0x401a_c64d_f1d7_3a81),
        f64::from_bits(0x4007_2540_b9aa_0293),
        f64::from_bits(0x3fe9_1309_3a68_7504),
        f64::from_bits(0x3fbf_63ab_2aaa_5c05),
        f64::from_bits(0x3f81_8f4d_b77f_85b9),
    ]);
    let p = opaque_consts(&P);
    let q = opaque_consts(&Q);
    let n = f_estrin_polyeval8(x, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
    let d = f_estrin_polyeval9(x, q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8]);
    n / d
}

// Center the asymptotic expansion halfway between consecutive poles.
// ψ₁(x + 1/2) ~ t + Σ B₂ₖ(1/2) t^(2k+1), t = 1/x, x >= 15.5.
#[inline(always)]
fn large(x: f64) -> f64 {
    let t = 1. / x;
    let z = t * t;
    let p = f_fmla(z, -2555. / 33792., 127. / 3840.);
    let p = f_fmla(z, p, -31. / 1344.);
    let p = f_fmla(z, p, 7. / 240.);
    let p = f_fmla(z, p, -1. / 12.);
    f_fmla(z * t, p, t)
}

// With z = d², interpolate π²/sin²(πd) - 1/z on [0, 1/4].
// Restore the pole in the numerator to use just one division.
#[inline(always)]
fn reflection(d: f64) -> f64 {
    static S: Opq<[f64; 10]> = Opq([
        f64::from_bits(0x400a_51a6_6253_07d4),
        f64::from_bits(0xbfff_ffe4_84af_87ff),
        f64::from_bits(0x3fea_381b_1b69_ad6d),
        f64::from_bits(0xbfb4_861b_9557_d9d6),
        f64::from_bits(0x3f4b_168a_ec07_a1b4),
        f64::from_bits(0x3ff0_0000_0000_0000),
        f64::from_bits(0xc004_a79b_bcf4_9bc5),
        f64::from_bits(0x4002_063e_08f2_79e4),
        f64::from_bits(0xbfe8_56c1_252a_f15b),
        f64::from_bits(0x3fb6_e1e2_a769_58fe),
    ]);
    let c = opaque_consts(&S);
    let z = d * d;
    let p = f_estrin_polyeval5(z, c[0], c[1], c[2], c[3], c[4]);
    let q = f_estrin_polyeval5(z, c[5], c[6], c[7], c[8], c[9]);
    f_fmla(z, p, q) / (z * q)
}

// A midpoint of normal binary32 values has exactly 28 trailing zeros
// in its binary64 significand. Only then do we need the residual.
#[inline(always)]
fn rounded(y: f64, residual: impl FnOnce() -> f64) -> f32 {
    let bits = y.to_bits();
    if (bits & 0x1fff_ffff) == 0x1000_0000 {
        let e = residual();
        if e > 0. {
            return f64::from_bits(bits + 1) as f32;
        }
        if e < 0. {
            return f64::from_bits(bits - 1) as f32;
        }
    }
    y as f32
}

/// Computes the trigamma function ψ₁(x).
///
/// The trigamma function is the second derivative of the logarithm of the gamma function.
///
/// Maximum error 0.5 ULP in round-to-nearest mode.
pub fn f_trigammaf(x: f32) -> f32 {
    let ax = x.to_bits() & 0x7fff_ffff;
    if ax <= 0x3980_0000 {
        // |x| <= 2^-12. The pole overflows through |x| = 2^-64.
        if ax <= 0x1f80_0000 {
            return f32::INFINITY;
        }
        // ψ₁(1+x) = ζ(2) - 2ζ(3)x + 3ζ(4)x² + O(x³).
        let t = x as f64;
        let p = f_fmla(t, 3.2469697011334146, -2.4041138063191885);
        let tail = f_fmla(t, p, 1.6449340668482264);
        let pole = 1. / (t * t);
        let y = pole + tail;
        return rounded(y, || tail - (y - pole));
    }
    if x > 0. {
        let a = x as f64;
        if ax >= 0x4b80_0000 {
            // x >= 2^24. At a midpoint, y has 25 significant bits so
            // y*x is exact. Recover the reciprocal residual and include
            // the leading correction, both scaled by x - 1/2.
            let y = 1. / (a - 0.5);
            return rounded(y, || ((1. - y * a) + 0.5 * y) - y * y / 12.);
        }
        if a >= 16. {
            return large(a - 0.5) as f32;
        }
        return (1. / (a * a) + regular(a)) as f32;
    }
    if ax >= 0x4b00_0000 {
        // All finite binary32 values at or below -2^23 are poles.
        if x.is_nan() {
            return x + x;
        }
        if x == f32::NEG_INFINITY {
            return f32::NEG_INFINITY;
        }
        return f32::INFINITY;
    }
    // ψ₁(-a) = π²/sin²(πa) - ψ₁(1+a). The distance to the nearest
    // integer is exact and its square determines the reflection term.
    let a = -(x as f64);
    let d = a - round_small(a);
    if d == 0. {
        return f32::INFINITY;
    }
    let y = if a >= 16. { large(a + 0.5) } else { regular(a) };
    (reflection(d) - y) as f32
}

#[cfg(test)]
mod tests {
    use crate::f_trigammaf;

    #[test]
    fn test_trigammaf_rounding() {
        // Directed MPFR bounds for both signs near zero.
        for (bits, expected) in [
            (0x1f80_0000, 0x7f80_0000),
            (0x1f80_0001, 0x7f7f_fffc),
            (0x3251_da38, 0x59be_7c4b),
            (0x32d1_da38, 0x58be_7c4b),
            (0x3351_da38, 0x57be_7c4b),
            (0x33d1_da38, 0x56be_7c4b),
            (0x33b4_79ca, 0x5700_c5b1),
        ] {
            let x = f32::from_bits(bits);
            assert_eq!(f_trigammaf(x).to_bits(), expected, "x = {x:e}");
            assert_eq!(f_trigammaf(-x).to_bits(), expected, "x = -{x:e}");
        }
        // Branch boundaries, reflected arguments and near-midpoint results.
        for (bits, expected) in [
            (0x397f_ffff, 0x4b80_0002),
            (0x3980_0000, 0x4b80_0001),
            (0x3980_0001, 0x4b7f_fffe),
            (0xb980_0001, 0x4b7f_fffe),
            (0x4180_0000, 0x3d84_1551),
            (0x417f_ffff, 0x3d84_1552),
            (0xc17f_ffff, 0x5380_0000),
            (0xc180_0001, 0x5280_0000),
            (0xbff3_e3ee, 0x42e5_54b0),
            (0xc18d_3ba7, 0x4148_b7cd),
            (0xc524_53b8, 0x41b1_78ec),
            (0x430d_09e9, 0x3be9_28b3),
            (0x4b7f_ffff, 0x3380_0001),
            (0x4b80_0000, 0x3380_0000),
            (0x4d52_986d, 0x319b_98d1),
            (0x4e6e_f28a, 0x3089_2281),
            (0x50e6_81c5, 0x2e0e_2801),
            (0xcaff_ffff, 0x411d_e9e6),
            (0x7e80_0000, 0x0080_0000),
            (0x7e80_0001, 0x007f_ffff),
            (0x7f7f_ffff, 0x0020_0000),
        ] {
            let x = f32::from_bits(bits);
            assert_eq!(f_trigammaf(x).to_bits(), expected, "x = {x:e}");
        }
    }

    #[test]
    fn test_trigamma() {
        assert_eq!(f_trigammaf(-27.058018), 300.35904);
        assert_eq!(f_trigammaf(27.058018), 0.037648965);
        assert_eq!(f_trigammaf(8.058018), 0.13211797);
        assert_eq!(f_trigammaf(-8.058018), 300.27863);
        assert_eq!(f_trigammaf(2.23432), 0.56213206);
        assert_eq!(f_trigammaf(-2.4653), 9.653673);
        assert_eq!(f_trigammaf(0.123541), 66.911285);
        assert_eq!(f_trigammaf(-0.54331), 9.154416);
        assert_eq!(f_trigammaf(-5.), f32::INFINITY);
        assert_eq!(f_trigammaf(-0.), f32::INFINITY);
        assert_eq!(f_trigammaf(0.), f32::INFINITY);
        assert_eq!(f_trigammaf(f32::INFINITY), 0.0);
        assert_eq!(f_trigammaf(f32::NEG_INFINITY), f32::NEG_INFINITY);
        assert!(f_trigammaf(f32::NAN).is_nan());
    }
}
