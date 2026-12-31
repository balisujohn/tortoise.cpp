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
use crate::bessel::j1_coeffs::J1_ZEROS;
use crate::bessel::j1f_coeffs::J1F_COEFFS;
use crate::common::{Opq, opaque_consts};
use crate::sincospi::{GenSinCosPiBackend, SinCosPiBackend};
use crate::sincospi_tables::SINPI_K_PI_OVER_64;

// Chebyshev interpolation of 2*J1(pi*sqrt(z))/(pi*sqrt(z)) on [0,(9/8)^2]
// at 11 nodes. Store the nonconstant coefficients and set c0 = 1.
static SMALL: Opq<[f64; 10]> = Opq([
    f64::from_bits(0xbff3_bd3c_c9be_45d9),
    f64::from_bits(0x3fe0_3c1f_081b_5975),
    f64::from_bits(0xbfba_b48b_9dcb_6ed3),
    f64::from_bits(0x3f8a_5b66_5b65_f8b7),
    f64::from_bits(0xbf51_579c_70b2_64d7),
    f64::from_bits(0x3f10_4d10_c790_d23b),
    f64::from_bits(0xbec6_fbb5_d367_bf0f),
    f64::from_bits(0x3e79_31e5_33d3_9ad7),
    f64::from_bits(0xbe25_eee1_5161_f400),
    f64::from_bits(0x3dcb_dc6d_0a66_8703),
]);

// Hankel coefficients a0 = 1, a_k/a_(k-1) = (4 - (2k-1)^2)/(8*k*pi).
// P omits a0 and stores (-1)^j a_(2j), Q stores (-1)^j a_(2j+1).
static P: Opq<[f64; 5]> = Opq([
    f64::from_bits(0x3f88_512c_6c00_9aae),
    f64::from_bits(0xbf58_40dd_b69b_c03a),
    f64::from_bits(0x3f47_0f9c_ff34_d88b),
    f64::from_bits(0xbf47_c5eb_fed0_b155),
    f64::from_bits(0x3f55_461e_c64b_6151),
]);
static Q: Opq<[f64; 6]> = Opq([
    f64::from_bits(0x3fbe_8ec8_a4ae_acc4),
    f64::from_bits(0xbf6b_175e_b5fe_958b),
    f64::from_bits(0x3f4d_b8ec_1b09_e47f),
    f64::from_bits(0xbf45_a0dd_790b_b397),
    f64::from_bits(0x3f4d_f41e_8c55_9ea9),
    f64::from_bits(0xbf60_d055_e685_dcc7),
]);

#[inline(always)]
fn near_zero(x: f64, b: &impl SinCosPiBackend) -> f32 {
    let c = opaque_consts(&SMALL);
    let z = x * x;
    let w = z * z;
    let v = w * w;
    let t0 = b.fma(z, c[1], c[0]);
    let t1 = b.fma(z, c[3], c[2]);
    let t2 = b.fma(z, c[5], c[4]);
    let t3 = b.fma(z, c[7], c[6]);
    let t4 = b.fma(z, c[9], c[8]);
    let p = b.fma(v, b.fma(v, t4, b.fma(w, t3, t2)), b.fma(w, t1, t0));
    b.fma(z, p, 1.) as f32
}

#[inline(always)]
fn middle(x: f64, b: &impl SinCosPiBackend) -> f32 {
    // Each half-unit interval selects the nearby zero or extremum of J1.
    // These interval boundaries differ from j1f's. Check all f32 inputs
    // in both arithmetic modes when changing the shared coefficients.
    let k = (2. * x) as u32 as usize;
    let (lo, hi) = J1_ZEROS.0[k];
    // The high product is exact for f32 x. Keep the low part of pi*x
    // until after subtraction to preserve precision close to a root.
    let a = x * f64::from_bits(0x4009_21fb_5400_0000) - f64::from_bits(hi);
    let r = a + (x * f64::from_bits(0x3e21_0b46_11a6_2633) - f64::from_bits(lo));
    let c = &J1F_COEFFS.0[k - 1];
    let pair = |i: usize| b.fma(r, f64::from_bits(c[i + 1]), f64::from_bits(c[i]));
    let z = r * r;
    let w = z * z;
    let t0 = b.fma(z, pair(2), pair(0));
    let t1 = b.fma(z, pair(6), pair(4));
    let t2 = b.fma(z, pair(10), pair(8));
    let p = b.fma(w * w, b.fma(w, pair(12), t2), b.fma(w, t1, t0));
    (p / (x * std::f64::consts::FRAC_PI_2)) as f32
}

#[inline(always)]
fn tail(x: f64, b: &impl SinCosPiBackend) -> f32 {
    let inv = 1. / x;
    let z = inv * inv;
    let w = z * z;
    let a = opaque_consts(&P);
    let c = opaque_consts(&Q);
    let p = b.fma(
        z,
        b.fma(
            w,
            b.fma(w, a[4], b.fma(z, a[3], a[2])),
            b.fma(z, a[1], a[0]),
        ),
        1.,
    );
    let q = inv
        * b.fma(
            w,
            b.fma(w, b.fma(z, c[5], c[4]), b.fma(z, c[3], c[2])),
            b.fma(z, c[1], c[0]),
        );
    // For theta = pi*(x - 1/4), the phase factor is P*sin(theta) + Q*cos(theta).
    // Reduce to the nearest 1/64 so the residual angle is at most pi/128.
    let (y, grid) = if cfg!(all(target_arch = "x86", not(target_feature = "sse2"))) {
        // x87 may retain excess precision after adding the bias.
        let (y, k) = b.arg_reduce_pi_64_even(x);
        (y, k as u64)
    } else {
        // Adding 2^52 rounds 64*x and leaves the grid index in the low bits.
        let bias = f64::from_bits(0x4330_0000_0000_0000);
        let code = b.fma(x, 64., bias);
        (b.fma(code - bias, -1. / 64., x), code.to_bits())
    };
    let k = grid - 16;
    let s = f64::from_bits(SINPI_K_PI_OVER_64.0[(k & 127) as usize].1);
    let d = f64::from_bits(SINPI_K_PI_OVER_64.0[((k + 32) & 127) as usize].1);
    let u = y * std::f64::consts::PI;
    let r = u * u;
    let l = u * b.fma(r, b.polyeval3(r, -1. / 6., 1. / 120., -1. / 5040.), 1.);
    let h = b.fma(r, b.polyeval3(r, -0.5, 1. / 24., -1. / 720.), 1.);
    let sin = b.fma(s, h, d * l);
    let cos = b.fma(d, h, -s * l);
    let v = b.fma(p, sin, q * cos);
    // 2*sqrt(2)/(pi^2*x^(3/2))
    let scale = f64::from_bits(0x3fd2_5751_e561_4413) * x.sqrt() * z;
    (v * scale) as f32
}

#[inline(always)]
fn integer(ax: u32, x: f64, b: &impl SinCosPiBackend) -> f32 {
    // Every f32 >= 2^23 is integral, and from 2^24 onward all are even.
    // The phase reduces to (-1)^(x+1)*(P-Q)/sqrt(2). Keep through x^-2.
    let inv = 1. / x;
    let p = b.fma(
        inv,
        b.fma(inv, opaque_consts(&P)[0], -opaque_consts(&Q)[0]),
        1.,
    );
    let scale = f64::from_bits(0x3fc9_f02f_6222_c720) * x.sqrt() * (inv * inv);
    let y = (scale * p) as f32;
    if (ax < 0x4b80_0000) & (ax & 1 == 1) {
        y
    } else {
        -y
    }
}

#[inline(always)]
fn run(input: f32, b: impl SinCosPiBackend) -> f32 {
    let ax = input.to_bits() & 0x7fff_ffff;
    if ax <= 0x3f90_0000 {
        // Return 1 well inside the constant region to avoid widening
        // subnormals. This keeps the branch predictable for small inputs.
        if ax <= 0x3300_0000 {
            return 1.;
        }
        return near_zero(input as f64, &b);
    }
    let x = input.abs() as f64;
    if ax < 0x41c0_0000 {
        return middle(x, &b);
    }
    if ax < 0x4b00_0000 {
        return tail(x, &b);
    }
    // First finite magnitude for which the integer tail rounds to -0.
    if ax >= 0x70b0_a3f4 {
        if ax >= 0x7f80_0000 {
            return if input.is_infinite() {
                0.
            } else {
                input + f32::NAN
            };
        }
        return -0.;
    }
    integer(ax, x, &b)
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn fused(x: f32) -> f32 {
    run(x, crate::sincospi::FmaSinCosPiBackend {})
}

/// Normalized jinc `2*J1(π*x)/(π*x)`, with value 1 at zero.
pub fn f_jincpif(x: f32) -> f32 {
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        static KERNEL: OnceLock<unsafe fn(f32) -> f32> = OnceLock::new();
        fn generic(x: f32) -> f32 {
            run(x, GenSinCosPiBackend {})
        }
        let f = KERNEL.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                fused
            } else {
                generic
            }
        });
        // SAFETY: the specialized kernel requires both detected features.
        unsafe { f(x) }
    }
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    run(x, GenSinCosPiBackend {})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_jincpif_boundaries() {
        // Rounded with MPFR at the unity, polynomial, integer and underflow boundaries.
        for (bits, expected) in [
            (0x3922_f983, 0x3f80_0000),
            (0x3922_f984, 0x3f7f_ffff),
            (0x3f80_0000, 0x3e39_8a55),
            (0x3f80_0001, 0x3e39_8a4d),
            (0x3f90_0000, 0x3d8e_8ae8),
            (0x3f90_0001, 0x3d8e_8adb),
            (0x41bf_ffff, 0xbae0_c946),
            (0x41c0_0000, 0xbae0_c8eb),
            (0x4aff_ffff, 0xad12_ba90),
            (0x4b00_0000, 0xad12_ba8f),
            (0x4b00_0001, 0x2d12_ba8d),
            (0x4b7f_ffff, 0x2c4f_817c),
            (0x4b80_0000, 0xac4f_817b),
            (0x70b0_a3f3, 0x8000_0001),
            (0x70b0_a3f4, 0x8000_0000),
            (0x7f7f_ffff, 0x8000_0000),
            (0x7f80_0000, 0x0000_0000),
        ] {
            let x = f32::from_bits(bits);
            assert_eq!(f_jincpif(x).to_bits(), expected, "x = {x:e}");
            assert_eq!(f_jincpif(-x).to_bits(), expected, "x = -{x:e}");
        }
    }

    #[test]
    fn test_jincpif() {
        assert_eq!(f_jincpif(-102.59484), 0.00024380769);
        assert_eq!(f_jincpif(102.59484), 0.00024380769);
        assert_eq!(f_jincpif(100.08199), -0.00014386141);
        assert_eq!(f_jincpif(0.27715185), 0.9081822);
        assert_eq!(f_jincpif(0.007638072), 0.99992806);
        assert_eq!(f_jincpif(-f32::EPSILON), 1.0);
        assert_eq!(f_jincpif(f32::EPSILON), 1.0);
        assert_eq!(
            f_jincpif(0.000000000000000000000000000000000000008827127),
            1.0
        );
        assert_eq!(f_jincpif(5.4), -0.010821743);
        // x = k + 1/4, next to a zero of J1(PI * x)
        assert_eq!(f_jincpif(18073.25), f32::from_bits(0xab5b44ad));
        assert_eq!(f_jincpif(-31505.25), f32::from_bits(0xaa5a9c0b));
        assert_eq!(
            f_jincpif(f32::from_bits(0x4153f4e3)),
            f32::from_bits(0xb6414cc1)
        );
        assert_eq!(
            f_jincpif(f32::from_bits(0x41920c38)),
            f32::from_bits(0x38c2c721)
        );
        assert_eq!(
            f_jincpif(77.743162408196766932633181568235159),
            -0.00041799102
        );
        assert_eq!(
            f_jincpif(-77.743162408196766932633181568235159),
            -0.00041799102
        );
        assert_eq!(
            f_jincpif(84.027189586293545175976760219782591),
            -0.00023927793
        );
        assert_eq!(f_jincpif(f32::INFINITY), 0.);
        assert_eq!(f_jincpif(f32::NEG_INFINITY), 0.);
        assert!(f_jincpif(f32::NAN).is_nan());
        assert_eq!(f_jincpif(-1.7014118e38), -0.0);
    }
}
