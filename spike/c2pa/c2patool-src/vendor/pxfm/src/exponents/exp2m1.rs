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
use crate::exponents::expf::{ExpfBackend, GenericExpfBackend};
use crate::exponents::fast_ldexp;
use crate::pow_exec::exp_dyadic;
use crate::rounding::CpuRoundTiesEven;

const LN2H: f64 = f64::from_bits(0x3fe62e42fefa39ef);
const LN2L: f64 = f64::from_bits(0x3c7abc9e3b39803f);

/* For 0 <= i < 64, T1[i] = (h,l) such that h+l is the best double-double
approximation of 2^(i/64). The approximation error is bounded as follows:
|h + l - 2^(i/64)| < 2^-107. */
pub(crate) static EXP_M1_2_TABLE1: [(u64, u64); 64] = [
    (0x0000000000000000, 0x3ff0000000000000),
    (0xbc719083535b085d, 0x3ff02c9a3e778061),
    (0x3c8d73e2a475b465, 0x3ff059b0d3158574),
    (0x3c6186be4bb284ff, 0x3ff0874518759bc8),
    (0x3c98a62e4adc610b, 0x3ff0b5586cf9890f),
    (0x3c403a1727c57b53, 0x3ff0e3ec32d3d1a2),
    (0xbc96c51039449b3a, 0x3ff11301d0125b51),
    (0xbc932fbf9af1369e, 0x3ff1429aaea92de0),
    (0xbc819041b9d78a76, 0x3ff172b83c7d517b),
    (0x3c8e5b4c7b4968e4, 0x3ff1a35beb6fcb75),
    (0x3c9e016e00a2643c, 0x3ff1d4873168b9aa),
    (0x3c8dc775814a8495, 0x3ff2063b88628cd6),
    (0x3c99b07eb6c70573, 0x3ff2387a6e756238),
    (0x3c82bd339940e9d9, 0x3ff26b4565e27cdd),
    (0x3c8612e8afad1255, 0x3ff29e9df51fdee1),
    (0x3c90024754db41d5, 0x3ff2d285a6e4030b),
    (0x3c86f46ad23182e4, 0x3ff306fe0a31b715),
    (0x3c932721843659a6, 0x3ff33c08b26416ff),
    (0xbc963aeabf42eae2, 0x3ff371a7373aa9cb),
    (0xbc75e436d661f5e3, 0x3ff3a7db34e59ff7),
    (0x3c8ada0911f09ebc, 0x3ff3dea64c123422),
    (0xbc5ef3691c309278, 0x3ff4160a21f72e2a),
    (0x3c489b7a04ef80d0, 0x3ff44e086061892d),
    (0x3c73c1a3b69062f0, 0x3ff486a2b5c13cd0),
    (0x3c7d4397afec42e2, 0x3ff4bfdad5362a27),
    (0xbc94b309d25957e3, 0x3ff4f9b2769d2ca7),
    (0xbc807abe1db13cad, 0x3ff5342b569d4f82),
    (0x3c99bb2c011d93ad, 0x3ff56f4736b527da),
    (0x3c96324c054647ad, 0x3ff5ab07dd485429),
    (0x3c9ba6f93080e65e, 0x3ff5e76f15ad2148),
    (0xbc9383c17e40b497, 0x3ff6247eb03a5585),
    (0xbc9bb60987591c34, 0x3ff6623882552225),
    (0xbc9bdd3413b26456, 0x3ff6a09e667f3bcd),
    (0xbc6bbe3a683c88ab, 0x3ff6dfb23c651a2f),
    (0xbc816e4786887a99, 0x3ff71f75e8ec5f74),
    (0xbc90245957316dd3, 0x3ff75feb564267c9),
    (0xbc841577ee04992f, 0x3ff7a11473eb0187),
    (0x3c705d02ba15797e, 0x3ff7e2f336cf4e62),
    (0xbc9d4c1dd41532d8, 0x3ff82589994cce13),
    (0xbc9fc6f89bd4f6ba, 0x3ff868d99b4492ed),
    (0x3c96e9f156864b27, 0x3ff8ace5422aa0db),
    (0x3c85cc13a2e3976c, 0x3ff8f1ae99157736),
    (0xbc675fc781b57ebc, 0x3ff93737b0cdc5e5),
    (0xbc9d185b7c1b85d1, 0x3ff97d829fde4e50),
    (0x3c7c7c46b071f2be, 0x3ff9c49182a3f090),
    (0xbc9359495d1cd533, 0x3ffa0c667b5de565),
    (0xbc9d2f6edb8d41e1, 0x3ffa5503b23e255d),
    (0x3c90fac90ef7fd31, 0x3ffa9e6b5579fdbf),
    (0x3c97a1cd345dcc81, 0x3ffae89f995ad3ad),
    (0xbc62805e3084d708, 0x3ffb33a2b84f15fb),
    (0xbc75584f7e54ac3b, 0x3ffb7f76f2fb5e47),
    (0x3c823dd07a2d9e84, 0x3ffbcc1e904bc1d2),
    (0x3c811065895048dd, 0x3ffc199bdd85529c),
    (0x3c92884dff483cad, 0x3ffc67f12e57d14b),
    (0x3c7503cbd1e949db, 0x3ffcb720dcef9069),
    (0xbc9cbc3743797a9c, 0x3ffd072d4a07897c),
    (0x3c82ed02d75b3707, 0x3ffd5818dcfba487),
    (0x3c9c2300696db532, 0x3ffda9e603db3285),
    (0xbc91a5cd4f184b5c, 0x3ffdfc97337b9b5f),
    (0x3c839e8980a9cc8f, 0x3ffe502ee78b3ff6),
    (0xbc9e9c23179c2893, 0x3ffea4afa2a490da),
    (0x3c9dc7f486a4b6b0, 0x3ffefa1bee615a27),
    (0x3c99d3e12dd8a18b, 0x3fff50765b6e4540),
    (0x3c874853f3a5931e, 0x3fffa7c1819e90d8),
];

/* For 0 <= i < 64, T2[i] = (h,l) such that h+l is the best double-double
approximation of 2^(i/2^12). The approximation error is bounded as follows:
|h + l - 2^(i/2^12)| < 2^-107. */
pub(crate) static EXP_M1_2_TABLE2: [(u64, u64); 64] = [
    (0x0000000000000000, 0x3ff0000000000000),
    (0x3c9ae8e38c59c72a, 0x3ff000b175effdc7),
    (0xbc57b5d0d58ea8f4, 0x3ff00162f3904052),
    (0x3c94115cb6b16a8e, 0x3ff0021478e11ce6),
    (0xbc8d7c96f201bb2f, 0x3ff002c605e2e8cf),
    (0x3c984711d4c35e9f, 0x3ff003779a95f959),
    (0xbc80484245243777, 0x3ff0042936faa3d8),
    (0xbc94b237da2025f9, 0x3ff004dadb113da0),
    (0xbc75e00e62d6b30d, 0x3ff0058c86da1c0a),
    (0x3c9a1d6cedbb9481, 0x3ff0063e3a559473),
    (0xbc94acf197a00142, 0x3ff006eff583fc3d),
    (0xbc6eaf2ea42391a5, 0x3ff007a1b865a8ca),
    (0x3c7da93f90835f75, 0x3ff0085382faef83),
    (0xbc86a79084ab093c, 0x3ff00905554425d4),
    (0x3c986364f8fbe8f8, 0x3ff009b72f41a12b),
    (0xbc882e8e14e3110e, 0x3ff00a6910f3b6fd),
    (0xbc84f6b2a7609f71, 0x3ff00b1afa5abcbf),
    (0xbc7e1a258ea8f71b, 0x3ff00bcceb7707ec),
    (0x3c74362ca5bc26f1, 0x3ff00c7ee448ee02),
    (0x3c9095a56c919d02, 0x3ff00d30e4d0c483),
    (0xbc6406ac4e81a645, 0x3ff00de2ed0ee0f5),
    (0x3c9b5a6902767e09, 0x3ff00e94fd0398e0),
    (0xbc991b2060859321, 0x3ff00f4714af41d3),
    (0x3c8427068ab22306, 0x3ff00ff93412315c),
    (0x3c9c1d0660524e08, 0x3ff010ab5b2cbd11),
    (0xbc9e7bdfb3204be8, 0x3ff0115d89ff3a8b),
    (0x3c8843aa8b9cbbc6, 0x3ff0120fc089ff63),
    (0xbc734104ee7edae9, 0x3ff012c1fecd613b),
    (0xbc72b6aeb6176892, 0x3ff0137444c9b5b5),
    (0x3c7a8cd33b8a1bb3, 0x3ff01426927f5278),
    (0x3c72edc08e5da99a, 0x3ff014d8e7ee8d2f),
    (0x3c857ba2dc7e0c73, 0x3ff0158b4517bb88),
    (0x3c9b61299ab8cdb7, 0x3ff0163da9fb3335),
    (0xbc990565902c5f44, 0x3ff016f0169949ed),
    (0x3c870fc41c5c2d53, 0x3ff017a28af25567),
    (0x3c94b9a6e145d76c, 0x3ff018550706ab62),
    (0xbc7008eff5142bf9, 0x3ff019078ad6a19f),
    (0xbc977669f033c7de, 0x3ff019ba16628de2),
    (0xbc909bb78eeead0a, 0x3ff01a6ca9aac5f3),
    (0x3c9371231477ece5, 0x3ff01b1f44af9f9e),
    (0x3c75e7626621eb5b, 0x3ff01bd1e77170b4),
    (0xbc9bc72b100828a5, 0x3ff01c8491f08f08),
    (0xbc6ce39cbbab8bbe, 0x3ff01d37442d5070),
    (0x3c816996709da2e2, 0x3ff01de9fe280ac8),
    (0xbc8c11f5239bf535, 0x3ff01e9cbfe113ef),
    (0x3c8e1d4eb5edc6b3, 0x3ff01f4f8958c1c6),
    (0xbc9afb99946ee3f0, 0x3ff020025a8f6a35),
    (0xbc98f06d8a148a32, 0x3ff020b533856324),
    (0xbc82bf310fc54eb6, 0x3ff02168143b0281),
    (0xbc9c95a035eb4175, 0x3ff0221afcb09e3e),
    (0xbc9491793e46834d, 0x3ff022cdece68c4f),
    (0xbc73e8d0d9c49091, 0x3ff02380e4dd22ad),
    (0xbc9314aa16278aa3, 0x3ff02433e494b755),
    (0x3c848daf888e9651, 0x3ff024e6ec0da046),
    (0x3c856dc8046821f4, 0x3ff02599fb483385),
    (0x3c945b42356b9d47, 0x3ff0264d1244c719),
    (0xbc7082ef51b61d7e, 0x3ff027003103b10e),
    (0x3c72106ed0920a34, 0x3ff027b357854772),
    (0xbc9fd4cf26ea5d0f, 0x3ff0286685c9e059),
    (0xbc909f8775e78084, 0x3ff02919bbd1d1d8),
    (0x3c564cbba902ca27, 0x3ff029ccf99d720a),
    (0x3c94383ef231d207, 0x3ff02a803f2d170d),
    (0x3c94a47a505b3a47, 0x3ff02b338c811703),
    (0x3c9e47120223467f, 0x3ff02be6e199c811),
];

// Approximation for the accurate path of exp(z) for z=zh+zl,
// with |z| < 0.000130273 < 2^-12.88 and |zl| < 2^-42.6
// (assuming x^y does not overflow or underflow)
#[inline(always)]
pub(crate) fn q_2<B: ExpfBackend>(dz: DoubleDouble, backend: &B) -> DoubleDouble {
    /* Let q[0]..q[7] be the coefficients of degree 0..7 of Q_2.
    The ulp of q[7]*z^7 is at most 2^-155, thus we can compute q[7]*z^7
    in double precision only.
    The ulp of q[6]*z^6 is at most 2^-139, thus we can compute q[6]*z^6
    in double precision only.
    The ulp of q[5]*z^5 is at most 2^-124, thus we can compute q[5]*z^5
    in double precision only. */

    /* The following is a degree-7 polynomial generated by Sollya for exp(z)
    over [-0.000130273,0.000130273] with absolute error < 2^-113.218
    (see file exp_accurate.sollya). Since we use this code only for
    |x| > 0.125 in exp2m1(x), the corresponding relative error for exp2m1
    is about 2^-113.218/|exp2m1(-0.125)| which is about 2^-110. */
    const Q_2: [u64; 9] = [
        0x3ff0000000000000,
        0x3ff0000000000000,
        0x3fe0000000000000,
        0x3fc5555555555555,
        0x3c655555555c4d26,
        0x3fa5555555555555,
        0x3f81111111111111,
        0x3f56c16c3fbb4213,
        0x3f2a01a023ede0d7,
    ];

    let z = dz.to_f64();
    let mut q = backend.dd_fma(f64::from_bits(Q_2[8]), dz.hi, f64::from_bits(Q_2[7]));
    q = backend.dd_fma(q, z, f64::from_bits(Q_2[6]));
    q = backend.dd_fma(q, z, f64::from_bits(Q_2[5]));

    // multiply q by z and add Q_2[3] + Q_2[4]

    let mut p = backend.exact_mult(q, z);
    let r0 = DoubleDouble::from_exact_add(f64::from_bits(Q_2[3]), p.hi);
    p.hi = r0.hi;
    p.lo += r0.lo + f64::from_bits(Q_2[4]);

    // multiply hi+lo by zh+zl and add Q_2[2]

    p = backend.quick_mult(p, dz);
    let r1 = DoubleDouble::from_exact_add(f64::from_bits(Q_2[2]), p.hi);
    p.hi = r1.hi;
    p.lo += r1.lo;

    // multiply hi+lo by zh+zl and add Q_2[1]
    p = backend.quick_mult(p, dz);
    let r1 = DoubleDouble::from_exact_add(f64::from_bits(Q_2[1]), p.hi);
    p.hi = r1.hi;
    p.lo += r1.lo;

    // multiply hi+lo by zh+zl and add Q_2[0]
    p = backend.quick_mult(p, dz);
    let r1 = DoubleDouble::from_exact_add(f64::from_bits(Q_2[0]), p.hi);
    p.hi = r1.hi;
    p.lo += r1.lo;
    p
}

// returns a double-double approximation hi+lo of exp(x*log(2)) for |x| < 745
#[inline(always)]
fn exp_2<B: ExpfBackend>(x: f64, backend: &B) -> DoubleDouble {
    let k = backend.round_ties_even(x * f64::from_bits(0x40b0000000000000));
    // since |x| <= 745 we have k <= 3051520

    let yhh = backend.fma(-k, f64::from_bits(0x3f30000000000000), x); // exact, |yh| <= 2^-13

    /* now x = k + yh, thus 2^x = 2^k * 2^yh, and we multiply yh by log(2)
    to use the accurate path of exp() */
    let ky = backend.quick_f64_mult(yhh, DoubleDouble::new(LN2L, LN2H));

    let ik: i64 = unsafe {
        k.to_int_unchecked::<i64>() // k is already integer, this is just a conversion
    };
    let im = (ik >> 12).wrapping_add(0x3ff);
    let i2 = (ik >> 6) & 0x3f;
    let i1 = ik & 0x3f;

    let t1 = DoubleDouble::from_bit_pair(EXP_M1_2_TABLE1[i2 as usize]);
    let t2 = DoubleDouble::from_bit_pair(EXP_M1_2_TABLE2[i1 as usize]);

    let p = backend.quick_mult(t2, t1);

    let mut q = q_2(ky, backend);
    q = backend.quick_mult(p, q);
    let mut ud: u64 = (im as u64).wrapping_shl(52);

    if im == 0x7ff {
        q.hi *= 2.0;
        q.lo *= 2.0;
        ud = (im.wrapping_sub(1) as u64).wrapping_shl(52);
    }
    q.hi *= f64::from_bits(ud);
    q.lo *= f64::from_bits(ud);
    q
}

/// exp2m1(x) for |x| <= 0.125 as a double-double, measured within
/// 2^-104.7 relative.
#[inline(always)]
fn exp2m1_accurate_tiny_dd<B: ExpfBackend>(x: f64, backend: &B) -> DoubleDouble {
    let x2 = x * x;
    let x4 = x2 * x2;
    const Q: [u64; 22] = [
        0x3fe62e42fefa39ef,
        0x3c7abc9e3b398040,
        0x3fcebfbdff82c58f,
        0xbc65e43a53e44dcf,
        0x3fac6b08d704a0c0,
        0xbc4d331627517168,
        0x3f83b2ab6fba4e77,
        0x3c14e65df0779f8c,
        0x3f55d87fe78a6731,
        0x3bd0717fbf4bd050,
        0x3f2430912f86c787,
        0x3bcbd2bdec9bcd42,
        0x3eeffcbfc588b0c7,
        0xbb8e60aa6d5e4aa9,
        0x3eb62c0223a5c824,
        0x3e7b5253d395e7d4,
        0x3e3e4cf5158b9160,
        0x3dfe8cac734c6058,
        0x3dbc3bd64f17199d,
        0x3d78161a17e05651,
        0x3d33150b3d792231,
        0x3cec184260bfad7e,
    ];
    let mut c13 = backend.dd_fma(f64::from_bits(Q[20]), x, f64::from_bits(Q[19])); // degree 13
    let c11 = backend.dd_fma(f64::from_bits(Q[18]), x, f64::from_bits(Q[17])); // degree 11
    c13 = backend.dd_fma(f64::from_bits(Q[21]), x2, c13); // degree 13
    // add Q[16]*x+c11*x2+c13*x4 to Q[15] (degree 9)
    let mut p = DoubleDouble::from_exact_add(
        f64::from_bits(Q[15]),
        backend.fma(f64::from_bits(Q[16]), x, backend.fma(c11, x2, c13 * x4)),
    );
    // multiply h+l by x and add Q[14] (degree 8)
    p = backend.quick_f64_mult(x, p);
    let p0 = DoubleDouble::from_exact_add(f64::from_bits(Q[14]), p.hi);
    p.lo += p0.lo;
    p.hi = p0.hi;

    // multiply h+l by x and add Q[12]+Q[13] (degree 7)
    p = backend.quick_f64_mult(x, p);
    let p0 = DoubleDouble::from_exact_add(f64::from_bits(Q[12]), p.hi);
    p.lo += p0.lo + f64::from_bits(Q[13]);
    p.hi = p0.hi;
    // multiply h+l by x and add Q[10]+Q[11] (degree 6)
    p = backend.quick_f64_mult(x, p);
    let p0 = DoubleDouble::from_exact_add(f64::from_bits(Q[10]), p.hi);
    p.lo += p0.lo + f64::from_bits(Q[11]);
    p.hi = p0.hi;
    // multiply h+l by x and add Q[8]+Q[9] (degree 5)
    p = backend.quick_f64_mult(x, p);
    let p0 = DoubleDouble::from_exact_add(f64::from_bits(Q[8]), p.hi);
    p.lo += p0.lo + f64::from_bits(Q[9]);
    p.hi = p0.hi;
    // multiply h+l by x and add Q[6]+Q[7] (degree 4)
    p = backend.quick_f64_mult(x, p);
    let p0 = DoubleDouble::from_exact_add(f64::from_bits(Q[6]), p.hi);
    p.lo += p0.lo + f64::from_bits(Q[7]);
    p.hi = p0.hi;
    // multiply h+l by x and add Q[4]+Q[5] (degree 3)
    p = backend.quick_f64_mult(x, p);
    let p0 = DoubleDouble::from_exact_add(f64::from_bits(Q[4]), p.hi);
    p.lo += p0.lo + f64::from_bits(Q[5]);
    p.hi = p0.hi;
    // multiply h+l by x and add Q[2]+Q[3] (degree 2)
    p = backend.quick_f64_mult(x, p);
    let p0 = DoubleDouble::from_exact_add(f64::from_bits(Q[2]), p.hi);
    p.lo += p0.lo + f64::from_bits(Q[3]);
    p.hi = p0.hi;
    // multiply h+l by x and add Q[0]+Q[1] (degree 2)
    p = backend.quick_f64_mult(x, p);
    let p0 = DoubleDouble::from_exact_add(f64::from_bits(Q[0]), p.hi);
    p.lo += p0.lo + f64::from_bits(Q[1]);
    p.hi = p0.hi;
    // multiply h+l by x
    backend.quick_f64_mult(x, p)
}

/// Second step: double-double with a rounding test, then [exp2m1_dyadic].
#[cold]
#[inline(never)]
fn exp2m1_accurate<B: ExpfBackend>(x: f64, backend: &B) -> f64 {
    let t = x.to_bits();
    let ux = t;
    let ax = ux & 0x7fffffffffffffffu64;

    let (p, err) = if ax <= 0x3fc0000000000000u64 {
        // |x| <= 0.125
        let p = exp2m1_accurate_tiny_dd(x, backend);
        // The error is measured below 2^-104.7 relative.
        (p, p.hi.abs() * f64::from_bits(0x39a0000000000000)) // 2^-101
    } else {
        let mut p = exp_2(x, backend);
        let e = p.hi;
        let zf: DoubleDouble = DoubleDouble::from_full_exact_add(p.hi, -1.0);
        p.lo += zf.lo;
        p.hi = zf.hi;
        // 2^x is measured within 2^-103.1 relative: allow 2^-100 of it, plus
        // 2^-104 of the result for the subtraction.
        let err = backend.fma(
            e.abs(),
            f64::from_bits(0x39b0000000000000), // 2^-100
            p.hi.abs() * f64::from_bits(0x3970000000000000), // 2^-104
        );
        (p, err)
    };
    let ub = p.hi + (p.lo + err);
    let lb = p.hi + (p.lo - err);
    if ub == lb {
        return ub;
    }
    exp2m1_dyadic(x)
}

/// ln(2) in 128 bits.
pub(crate) const LN2_F128: DyadicFloat128 = DyadicFloat128 {
    sign: DyadicSign::Pos,
    exponent: -128,
    mantissa: 0xb172_17f7_d1cf_79ab_c9e3_b398_03f2_f6af_u128,
};

/// a / n for 2 <= n < 2^32, within 2^-127 relative.
#[inline]
pub(crate) fn dyadic_div_small(a: DyadicFloat128, n: u64) -> DyadicFloat128 {
    let a = DyadicFloat128::new(a.sign, a.exponent, a.mantissa);
    if a.mantissa == 0 {
        return a;
    }
    let n = n as u128;
    let q = a.mantissa / n;
    let r = a.mantissa % n;
    // 64 more quotient bits; r < n < 2^32
    let q2 = (r << 64) / n;
    let s = q.leading_zeros(); // below 32 as a.mantissa >= 2^127
    let mantissa = if s == 0 {
        q
    } else {
        (q << s) | (q2 >> (64 - s))
    };
    DyadicFloat128 {
        sign: a.sign,
        exponent: a.exponent - s as i16,
        mantissa,
    }
}

/// expm1(u) for |u| <= 0.15 from its Taylor series to degree 24, whose
/// remainder is below 2^-130 relative: the result is within about 2^-122.
pub(crate) fn expm1_dyadic_small(u: DyadicFloat128) -> DyadicFloat128 {
    let one = DyadicFloat128::new_from_f64(1.0);
    let mut s = one;
    for n in (2..=24u64).rev() {
        // s = 1 + u/n * s
        s = one + dyadic_div_small(u * s, n);
    }
    u * s
}

/// 2^(k/4096) * exp(u) - 1 rounded to double, for an integer k with
/// |k| < 2^23 and |u| <= 2^-12, within about 2^-120 relative.
pub(crate) fn exp_m1_dyadic_reduced(k: i64, u: DyadicFloat128) -> f64 {
    // 2^(k/4096) exp(u) = 2^(k >> 12) exp(u + (k & 4095) ln(2)/4096),
    // whose argument stays below ln(2) for exp_dyadic.
    let mut c = LN2_F128.mul_int64(k & 4095);
    c.exponent -= 12;
    let mut e = exp_dyadic(u + c);
    e.exponent += (k >> 12) as i16;
    (e - DyadicFloat128::new_from_f64(1.0)).fast_as_f64()
}

/// Correctly rounded exp2m1(x) from 128-bit arithmetic: the last resort.
#[cold]
#[inline(never)]
fn exp2m1_dyadic(x: f64) -> f64 {
    if x.abs() <= 0.125 {
        // No subtraction of 1, which would cancel bits.
        let u = DyadicFloat128::new_from_f64(x) * LN2_F128;
        return expm1_dyadic_small(u).fast_as_f64();
    }
    // x = k/4096 + z/4096, both exact as |x| < 1024
    let sx = x * 4096.0;
    let k = sx.cpu_round_ties_even();
    let z = sx - k;
    let mut u = DyadicFloat128::new_from_f64(z) * LN2_F128;
    u.exponent -= 12;
    exp_m1_dyadic_reduced(k as i64, u)
}

#[inline(always)]
fn exp2m1_gen<B: ExpfBackend>(d: f64, backend: B) -> f64 {
    let mut x = d;
    let t = x.to_bits();
    let ux = t;
    let ax = ux & 0x7fffffffffffffffu64;

    if ux >= 0xc04b000000000000u64 {
        // x = -NaN or x <= -54
        if (ux >> 52) == 0xfff {
            // -NaN or -Inf
            return if ux > 0xfff0000000000000u64 {
                x + x
            } else {
                -1.0
            };
        }
        // for x <= -54, exp2m1(x) rounds to -1 to nearest
        return -1.0 + f64::from_bits(0x3c90000000000000);
    } else if ax >= 0x4090000000000000u64 {
        // x = +NaN or x >= 1024
        if (ux >> 52) == 0x7ff {
            // +NaN
            return x + x;
        }
        /* for x >= 1024, exp2m1(x) rounds to +Inf to nearest,
        but for RNDZ/RNDD, we should have no overflow for x=1024 */
        return backend.fma(
            x,
            f64::from_bits(0x7bffffffffffffff),
            f64::from_bits(0x7fefffffffffffff),
        );
    } else if ax <= 0x3cc0527dbd87e24du64
    // |x| <= 0x1.0527dbd87e24dp-51
    /* then the second term of the Taylor expansion of 2^x-1 at x=0 is
    smaller in absolute value than 1/2 ulp(first term):
    log(2)*x + log(2)^2*x^2/2 + ... */
    {
        /* we use special code when log(2)*|x| is very small, in which case
        the double-double approximation h+l has its lower part l
        "truncated" */
        return if ax <= 0x3970000000000000u64
        // |x| <= 2^-104
        {
            // special case for 0
            if x == 0. {
                return x;
            }
            // scale x by 2^106
            x *= f64::from_bits(0x4690000000000000);
            let z = backend.quick_mult_f64(DoubleDouble::new(LN2L, LN2H), x);
            let mut h2 = z.to_f64(); // round to 53-bit precision
            // scale back, hoping to avoid double rounding
            h2 *= f64::from_bits(0x3950000000000000);
            // now subtract back h2 * 2^106 from h to get the correction term
            let mut h = backend.dd_fma(-h2, f64::from_bits(0x4690000000000000), z.hi);
            // add l
            h += z.lo;
            /* add h2 + h * 2^-106. Warning: when h=0, 2^-106*h2 might be exact,
            thus no underflow will be raised. We have underflow for
            0 < x <= 0x1.71547652b82fep-1022 for RNDZ, and for
            0 < x <= 0x1.71547652b82fdp-1022 for RNDN/RNDU. */
            backend.dyad_fma(h, f64::from_bits(0x3950000000000000), h2)
        } else {
            const C2: f64 = f64::from_bits(0x3fcebfbdff82c58f); // log(2)^2/2
            let mut z = backend.exact_mult(LN2H, x);
            z.lo = backend.dyad_fma(LN2L, x, z.lo);
            /* h+l approximates the first term x*log(2) */
            /* we add C2*x^2 last, so that in case there is a cancellation in
            LN2L*x+l, it will contribute more bits */
            z.lo = backend.fma(C2, x * x, z.lo);
            z.to_f64()
        };
    }

    /* now -54 < x < -0x1.0527dbd87e24dp-51
    or 0x1.0527dbd87e24dp-51 < x < 1024 */

    /* 2^x-1 is exact for x integer, -53 <= x <= 53, and a midpoint for x = 54 */
    if ux.wrapping_shl(17) == 0 {
        let i = unsafe { backend.floor(x).to_int_unchecked::<i32>() };
        // 2^54 - 1 is the midpoint between 2^54 - 2 and 2^54: a conversion
        // rounds it to even, 2^54, as an approximation could not.
        if x == i as f64 && -53 <= i && i <= 54 {
            return if i >= 0 {
                ((1u64 << i) - 1) as f64
            } else {
                -1.0 + fast_ldexp(1.0, i)
            };
        }
    }

    if ax <= 0x3fc0000000000000u64 {
        // |x| <= 0.125
        const L: DoubleDouble =
            DoubleDouble::from_bit_pair((0x3bfabc9e3b39803f, 0x3f662e42fefa39ef)); // ln(2)/256
        let r = expm1_tab_small::<_, 65, false>(x, 256.0, L, &EXP2M1_TZ, &backend);
        // r is within 2^-69.3 relative
        let eps = r.hi.abs() * f64::from_bits(0x3bc0000000000000); // 2^-67
        let ub = r.hi + (r.lo + eps);
        let lb = r.hi + (r.lo - eps);
        if ub != lb {
            return exp2m1_accurate(x, &backend);
        }
        return ub;
    }

    // now -54 < x < -0.125 or 0.125 < x < 1024.
    // 2^x = 2^(t/4096) * exp(dx) with t = round(4096 x) and
    // dx = (x - t/4096) ln(2) = z ln(2)/4096, z = 4096 x - t exact, |z| <= 1/2.
    let sx = x * 4096.0;
    let t = backend.round_ties_even(sx);
    let z = sx - t;
    // ln(2)/4096 = L2H + L2L: dx within 2^-53 |dx| (2^-52 without fma) + 2^-117
    const L2H: f64 = f64::from_bits(0x3f262e42fefa39ef);
    const L2L: f64 = f64::from_bits(0x3bbabc9e3b39803f);
    let dx = backend.fma(z, L2H, z * L2L);
    match exp_m1_table(t, dx, f64::from_bits(0x3990000000000000), &backend) {
        Some(v) => v,
        None => exp2m1_accurate(x, &backend),
    }
}

/// 2^(t/4096) exp(dx) - 1 for an integer t with -56*4096 <= t <= 1024*4096
/// and |dx| <= ln(2)/8192 (a little more is fine) given within
/// 2^-52 |dx| + d, where floor >= d + 2^-102, or [None] when the result is
/// not certainly correctly rounded.
///
/// This is expm1's evaluation with the reduction left to the caller.
#[inline(always)]
pub(crate) fn exp_m1_table<B: ExpfBackend>(
    t: f64,
    dx: f64,
    floor: f64,
    backend: &B,
) -> Option<f64> {
    let jt: i64 = unsafe {
        t.to_int_unchecked::<i64>() // t is already integer, this is just a conversion
    };
    if jt >= 4194304 {
        // 2^(t/4096) = 2^1024: leave the overflow boundary to the accurate path.
        return None;
    }
    let i0 = (jt >> 6) & 0x3f;
    let i1 = jt & 0x3f;
    let ie = jt >> 12;
    let t0 = DoubleDouble::from_bit_pair(EXP_M1_2_TABLE1[i0 as usize]);
    let t1 = DoubleDouble::from_bit_pair(EXP_M1_2_TABLE2[i1 as usize]);
    // bt = 2^((t mod 4096)/4096) within 2^-104 relative
    let bt = backend.quick_mult(t0, t1);

    let dx2 = dx * dx;
    // p ~ expm1(dx)/dx = 1 + dx/2 + dx^2/6 + dx^3/24, as in expm1
    const CH: [u64; 4] = [
        0x3ff0000000000000,
        0x3fe0000000000000,
        0x3fc55555557e54ff,
        0x3fa55555553a12f4,
    ];
    let p0 = backend.fma(dx, f64::from_bits(CH[3]), f64::from_bits(CH[2]));
    let p1 = backend.fma(dx, f64::from_bits(CH[1]), f64::from_bits(CH[0]));
    let p = backend.fma(dx2, p0, p1);
    // 2^(x - ie) ~ fh + fl
    let mut fh = bt.hi;
    let tx = bt.hi * dx;
    let mut fl = backend.fma(tx, p, bt.lo);
    // The error of fh + fl is below |bt| (1.5 * 2^-50 |dx| + floor): with
    // fma, dx 2^-53, p 2^-52, tx, fl, the missing bt.lo dx and the addition
    // of e below 2^-53 each, 7 * 2^-53 |bt dx| in all; 9 * 2^-53 without
    // fma, which rounds dx, p1, p and fl twice. The floor, at least 2^-102,
    // covers bt and the polynomial.
    let eps = bt.hi
        * backend.fma(
            dx.abs(),
            f64::from_bits(0x3cd8000000000000), // 1.5 * 2^-50
            floor,
        );

    // Subtract 1, that is 2^-ie at this scale: off = -2^-ie.
    let off: u64 = ((2048i64 + 1023i64).wrapping_sub(ie) as u64).wrapping_shl(52);
    let e: f64;
    if ie < 53 {
        let flz = DoubleDouble::from_exact_add(f64::from_bits(off), fh);
        e = flz.lo;
        fh = flz.hi;
    } else if ie < 75 {
        let flz = DoubleDouble::from_exact_add(fh, f64::from_bits(off));
        e = flz.lo;
        fh = flz.hi;
    } else {
        e = 0.;
    }
    fl += e;
    // That addition rounds within 2^-53 |fl + e|, |e| <= 2^-53 |fh|: the
    // part of |fl| is in eps already, the other is 2^-106 |fh|, which
    // exceeds eps when 1 dominates (x < -12).
    let eps = backend.fma(fh.abs(), f64::from_bits(0x3970000000000000), eps); // 2^-104
    let ub = fh + (fl + eps);
    let lb = fh + (fl - eps);
    if ub != lb {
        return None;
    }
    Some(fast_ldexp(lb, ie as i32))
}

/// b^x - 1 for |x| <= (N/2)/scale, from a table of
/// (b^(i/scale) - 1, b^(i/scale)) for -N/2 <= i <= N/2 and l = ln(b)/scale,
/// within 2^-68.2 relative, with |l| <= 2^-6.7 when DEG7 (Taylor to
/// degree 7) and |l| <= 2^-8.5 otherwise (degree 6).
///
/// With i = round(scale x) and z = scale x - i, exact,
/// b^x - 1 = t + f (1 + t) for t = b^(i/scale) - 1 and f = expm1(w),
/// w = z l. Unless i = 0, |f (1 + t)| < |t|/1.9, so the result is above
/// |t|/2.1 and no bits cancel. This is expm1's small-argument evaluation,
/// with w a double-double as l is not a power of 2.
#[inline(always)]
pub(crate) fn expm1_tab_small<B: ExpfBackend, const N: usize, const DEG7: bool>(
    x: f64,
    scale: f64,
    l: DoubleDouble,
    table: &[(u64, u64, u64, u64); N],
    backend: &B,
) -> DoubleDouble {
    let sx = x * scale;
    let fx = backend.round_ties_even(sx);
    let z = sx - fx;
    let i: i64 = unsafe {
        fx.to_int_unchecked::<i64>() // fx is already integer, this is just a conversion
    };
    let e = table[(i + (N as i64 >> 1)) as usize];
    let t = DoubleDouble::from_bit_pair((e.0, e.1));
    let t1 = DoubleDouble::from_bit_pair((e.2, e.3));
    // w = wh + wl within 2^-105 |w|, |w| <= 2^-7.7
    let w = backend.exact_mult(z, l.hi);
    let wh = w.hi;
    let wl = backend.fma(z, l.lo, w.lo);
    // expm1(w) ~ wh + wh^2/2 + wh^3 q(wh) + wl (1 + wh): Taylor's remainder
    // is below w^7/40320 < 2^-69.9 |w| (DEG7) or w^6/5040 < 2^-69.5 |w|,
    // the omitted wl terms below 2^-120 |w|.
    let w2 = backend.exact_mult(wh, wh);
    let s = DoubleDouble::from_exact_add(wh, w2.hi * 0.5);
    const C: [u64; 5] = [
        0x3fc5555555555555, // 1/6
        0x3fa5555555555555, // 1/24
        0x3f81111111111111, // 1/120
        0x3f56c16c16c16c17, // 1/720
        0x3f2a01a01a01a01a, // 1/5040
    ];
    let q0 = backend.fma(wh, f64::from_bits(C[1]), f64::from_bits(C[0]));
    let mut q1 = backend.fma(wh, f64::from_bits(C[3]), f64::from_bits(C[2]));
    if DEG7 {
        q1 = backend.fma(w2.hi, f64::from_bits(C[4]), q1);
    }
    let q = backend.fma(w2.hi, q1, q0);
    let w3 = w2.hi * wh;
    // w^3 q < 2^-18.2 |w| dominates lo: the roundings of q (2^-52 of it),
    // w3, the coefficients and the last fma add below 2^-69.4 |w|, so with
    // Taylor's remainder f is within 2^-68.3 relative (2^-69.3 for ln(2)/256).
    // The small terms are summed apart, off the path of q.
    let lo = backend.fma(wl, wh, backend.fma(w2.lo, 0.5, wl)) + s.lo;
    let lo = backend.fma(w3, q, lo);
    let f = DoubleDouble::new(lo, s.hi);
    let ft = backend.quick_mult(f, t1);
    let mut r = DoubleDouble::from_exact_add(t.hi, ft.hi);
    r.lo = (r.lo + t.lo) + ft.lo; // ft.lo comes last
    r
}

/// (2^(i/256) - 1, 2^(i/256)) for -32 <= i <= 32 as double-doubles (lo, hi).
static EXP2M1_TZ: [(u64, u64, u64, u64); 65] = [
    (
        0x3c476816bad9b837,
        0xbfb53f391822dbc7,
        0x3c72ed02d75b3707,
        0x3fed5818dcfba487,
    ),
    (
        0x3c4fe87a4a8165a0,
        0xbfb49c48bce8c968,
        0x3c4fe87a4a8165a0,
        0x3fed6c76e862e6d3,
    ),
    (
        0xbc41ec18beddfe82,
        0xbfb3f8e749b3e342,
        0xbc811ec18beddfe8,
        0x3fed80e316c98398,
    ),
    (
        0x3c50296ddcd7b5f2,
        0xbfb355147004fc55,
        0x3c8a052dbb9af6be,
        0x3fed955d71ff6075,
    ),
    (
        0xbc5ee7fcb492566d,
        0xbfb2b0cfe1266bd4,
        0x3c8c2300696db532,
        0x3feda9e603db3285,
    ),
    (
        0xbc5bb78c935c5f22,
        0xbfb20c194e2be75b,
        0xbc8b76f1926b8be4,
        0x3fedbe7cd63a8315,
    ),
    (
        0x3c56d2bbc780c614,
        0xbfb166f067f25cfe,
        0x3c82da5778f018c3,
        0x3fedd321f301b460,
    ),
    (
        0x3c5ad56b8c322b89,
        0xbfb0c154df1fcd44,
        0xbc8ca5528e79ba8f,
        0x3fede7d5641c0658,
    ),
    (
        0xbc4a5cd4f184b5b9,
        0xbfb01b466423250a,
        0xbc81a5cd4f184b5c,
        0x3fedfc97337b9b5f,
    ),
    (
        0xbc35a94deae3fa1e,
        0xbfaee9894e682e91,
        0xbc62b529bd5c7f44,
        0x3fee11676b197d17,
    ),
    (
        0x3c22761fa17ada64,
        0xbfad9b9eb0a5ed76,
        0xbc87b627817a1496,
        0x3fee264614f5a129,
    ),
    (
        0xbc4f4a431fdc68aa,
        0xbfac4ccc4e911ee6,
        0xbc89f4a431fdc68b,
        0x3fee3b333b16ee12,
    ),
    (
        0x3c4cf44c054e647a,
        0xbfaafd11874c009e,
        0x3c739e8980a9cc8f,
        0x3fee502ee78b3ff6,
    ),
    (
        0x3c3c0078add48cb2,
        0xbfa9ac6db98928a3,
        0xbc763ff87522b735,
        0x3fee653924676d76,
    ),
    (
        0xbc42add35f3721e6,
        0xbfa85ae0438b37cb,
        0x3c82d522ca0c8de2,
        0x3fee7a51fbc74c83,
    ),
    (
        0xbc4089480b054b0e,
        0xbfa7086883248c04,
        0xbc81089480b054b1,
        0x3fee8f7977cdb740,
    ),
    (
        0x3c463dce863d76cc,
        0xbfa5b505d5b6f268,
        0xbc8e9c23179c2893,
        0x3feea4afa2a490da,
    ),
    (
        0x3c3065e4527c9e33,
        0xbfa460b79833591b,
        0x3c84832f2293e4f2,
        0x3feeb9f4867cca6e,
    ),
    (
        0xbc327e768235b188,
        0xbfa30b7d271980f7,
        0xbc8c93f3b411ad8c,
        0x3feecf482d8e67f1,
    ),
    (
        0x3c4c68da487568d1,
        0xbfa1b555de77aefc,
        0x3c81c68da487568d,
        0x3feee4aaa2188510,
    ),
    (
        0x3c4c7f486a4b6b08,
        0xbfa05e4119ea5d89,
        0x3c8dc7f486a4b6b0,
        0x3feefa1bee615a27,
    ),
    (
        0x3c3bbff35cfc5756,
        0xbf9e0c7c6937daca,
        0xbc83220065181d45,
        0x3fef0f9c1cb6412a,
    ),
    (
        0xbc2796903c9c6f2b,
        0xbf9b5a991288ad16,
        0x3c83a1a5bf0d8e43,
        0x3fef252b376bba97,
    ),
    (
        0xbc25a5a3ed837ddf,
        0xbf98a6d6e451b183,
        0xbc695a5a3ed837de,
        0x3fef3ac948dd7274,
    ),
    (
        0xbc160f6913af3a8a,
        0xbf95f134923757f3,
        0x3c89d3e12dd8a18b,
        0x3fef50765b6e4540,
    ),
    (
        0xbc272132b1b2f074,
        0xbf9339b0cef760f0,
        0x3c8fa37b3539343e,
        0x3fef6632798844f8,
    ),
    (
        0x3c213b4bfe72bd96,
        0xbf90804a4c683d8f,
        0xbc8dbb12d006350a,
        0x3fef7bfdad9cbe14,
    ),
    (
        0xbc12ea8a779f6896,
        0xbf8b89ff76f0ddc2,
        0xbc512ea8a779f689,
        0x3fef91d802243c89,
    ),
    (
        0xbc26f5818b4d9c3e,
        0xbf860f9f985bc9f4,
        0x3c774853f3a5931e,
        0x3fefa7c1819e90d8,
    ),
    (
        0xbc2677315098eb59,
        0xbf8091725b4abb06,
        0xbc69677315098eb6,
        0x3fefbdba3692d514,
    ),
    (
        0xbc1148b699a8618b,
        0xbf761eea3847077b,
        0x3c52eb74966579e7,
        0x3fefd3c22b8f71f1,
    ),
    (
        0xbc067f22ef408739,
        0xbf662694d5dc26eb,
        0x3c64a6037442fde3,
        0x3fefe9d96b2a23d9,
    ),
    (
        0x0000000000000000,
        0x0000000000000000,
        0x0000000000000000,
        0x3ff0000000000000,
    ),
    (
        0x3bf29ab13ec11dc9,
        0x3f6635f4b5797dac,
        0xbc84f6b2a7609f71,
        0x3ff00b1afa5abcbf,
    ),
    (
        0xbc1ed665473248c8,
        0x3f763da9fb33356e,
        0x3c9b61299ab8cdb7,
        0x3ff0163da9fb3335,
    ),
    (
        0x3c2033bc0eac529a,
        0x3f80b40a1d81406d,
        0xbc82bf310fc54eb6,
        0x3ff02168143b0281,
    ),
    (
        0x3c1bdf2b293de8a7,
        0x3f864d1f3bc03077,
        0xbc719083535b085d,
        0x3ff02c9a3e778061,
    ),
    (
        0x3c26811eeade11a4,
        0x3f8bea1708dde605,
        0x3c656811eeade11a,
        0x3ff037d42e11bbcc,
    ),
    (
        0x3c3738f9a20da47e,
        0x3f90c57a1b9fe12f,
        0xbc90a31c1977c96e,
        0x3ff04315e86e7f85,
    ),
    (
        0x3c386f27541a1190,
        0x3f9397dcbd952c4a,
        0x3c84c3793aa0d08d,
        0x3ff04e5f72f654b1,
    ),
    (
        0xbc3183ab7149735c,
        0x3f966c34c5615d0f,
        0x3c8d73e2a475b465,
        0x3ff059b0d3158574,
    ),
    (
        0x3c2a4254331e34a8,
        0x3f9942838f07e22a,
        0xbc95cb7b5799c397,
        0x3ff0650a0e3c1f89,
    ),
    (
        0xbc323bfc562784d8,
        0x3f9c1aca777db772,
        0xbc8c91dfe2b13c27,
        0x3ff0706b29ddf6de,
    ),
    (
        0xbc3b9975774f2003,
        0x3f9ef50adcaa0d8a,
        0x3c83233454458700,
        0x3ff07bd42b72a836,
    ),
    (
        0x3c286be4bb284ff4,
        0x3fa0e8a30eb37901,
        0x3c6186be4bb284ff,
        0x3ff0874518759bc8,
    ),
    (
        0xbc400c700147fa1f,
        0x3fa257beccc0fbf5,
        0xbc968063800a3fd1,
        0x3ff092bdf66607e0,
    ),
    (
        0xbc46f0fcf9d3d94a,
        0x3fa3c7d958de7069,
        0x3c91487818316136,
        0x3ff09e3ecac6f383,
    ),
    (
        0x3c4d16c873d1d379,
        0x3fa538f363e72325,
        0x3c85d16c873d1d38,
        0x3ff0a9c79b1f3919,
    ),
    (
        0x3c44c5c95b8c2155,
        0x3fa6ab0d9f3121ec,
        0x3c98a62e4adc610b,
        0x3ff0b5586cf9890f,
    ),
    (
        0x3c4f3120da439de1,
        0x3fa81e28bc8d90aa,
        0x3c94f98906d21cef,
        0x3ff0c0f145e46c85,
    ),
    (
        0x3c1edc16e24f717a,
        0x3fa992456e48fee8,
        0x3c901edc16e24f71,
        0x3ff0cc922b7247f7,
    ),
    (
        0x3c2f590de0674af5,
        0x3fab0764672bbd72,
        0xbc9bc14de43f316a,
        0x3ff0d83b23395dec,
    ),
    (
        0x3c403a1727c57b53,
        0x3fac7d865a7a3440,
        0x3c403a1727c57b53,
        0x3ff0e3ec32d3d1a2,
    ),
    (
        0xbc43b7378a80436f,
        0x3fadf4abfbf53896,
        0xbc949db9bc54021b,
        0x3ff0efa55fdfa9c5,
    ),
    (
        0x3c419048eec50a13,
        0x3faf6cd5ffda635e,
        0xbc6b9bedc44ebd7b,
        0x3ff0fb66affed31b,
    ),
    (
        0xbc55c8a74b681156,
        0x3fb073028d7233e4,
        0x3c8d46eb1692fdd5,
        0x3ff1073028d7233e,
    ),
    (
        0x3c53aefc6bb64c63,
        0x3fb1301d0125b50a,
        0xbc96c51039449b3a,
        0x3ff11301d0125b51,
    ),
    (
        0xbc448a9ee07f6e3f,
        0x3fb1edbab5e2ab59,
        0xbc9ca454f703fb72,
        0x3ff11edbab5e2ab6,
    ),
    (
        0xbc51b514b36ca5c7,
        0x3fb2abdc06c31cc0,
        0xbc51b514b36ca5c7,
        0x3ff12abdc06c31cc,
    ),
    (
        0x3c51dee08b6e4621,
        0x3fb36a814f204aaf,
        0xbc67108fba48dcf0,
        0x3ff136a814f204ab,
    ),
    (
        0x3c4a080ca1d92c37,
        0x3fb429aaea92ddfb,
        0xbc932fbf9af1369e,
        0x3ff1429aaea92de0,
    ),
    (
        0xbc5c8f41cdfa255b,
        0x3fb4e95934f312dd,
        0xbc8b91e839bf44ab,
        0x3ff14e95934f312e,
    ),
    (
        0x3c520355cf75584f,
        0x3fb5a98c8a58e512,
        0x3c82406ab9eeab0a,
        0x3ff15a98c8a58e51,
    ),
    (
        0x3c58f23b82ea1a32,
        0x3fb66a45471c3c20,
        0x3c58f23b82ea1a32,
        0x3ff166a45471c3c2,
    ),
    (
        0xbc49041b9d78a75b,
        0x3fb72b83c7d517ae,
        0xbc819041b9d78a76,
        0x3ff172b83c7d517b,
    ),
];

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn exp2m1_fma_impl(x: f64) -> f64 {
    use crate::exponents::expf::FmaBackend;
    exp2m1_gen(x, FmaBackend {})
}

/// Computes 2^x - 1
///
/// Max found ULP 0.5
pub fn f_exp2m1(d: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        exp2m1_gen(d, GenericExpfBackend {})
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                exp2m1_fma_impl
            } else {
                fn def_exp2m1(x: f64) -> f64 {
                    exp2m1_gen(x, GenericExpfBackend {})
                }
                def_exp2m1
            }
        });
        unsafe { q(d) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exp2m1() {
        assert_eq!(f_exp2m1(5.4172231599824623E-312), 3.75493295981e-312);
        assert_eq!(f_exp2m1( 0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000017800593653177087), 0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000012338431302992956);
        assert_eq!(3., f_exp2m1(2.0));
        assert_eq!(4.656854249492381, f_exp2m1(2.5));
        assert_eq!(-0.30801352040368324, f_exp2m1(-0.5311842449009418));
        // exact, and 2^54 - 1, a midpoint rounding to even
        assert_eq!(f_exp2m1(53.0), 9007199254740991.0);
        assert_eq!(f_exp2m1(54.0), 18014398509481984.0);
        assert_eq!(f_exp2m1(-54.0), -1.0);
        assert_eq!(f_exp2m1(-53.0), -1.0 + f64::EPSILON / 2.0);
    }

    #[test]
    fn test_exp2m1_paths() {
        // (x, exp2m1(x)) from MPFR, through every path
        for (x, expected) in [
            (0x3ddb7cdfd9d7bdbbu64, 0x3dd30d96f4242212u64), // 1e-10
            (0xbe94cdc26b1f07d8, 0xbe8cd711ca8c5ce6),       // -3.1e-7
            (0x3fb1eb851eb851ec, 0x3fa9747714740bd4),       // 0.07
            (0xbfb999999999999a, 0xbfb124bff742a770),       // -0.1
            (0x3fd3333333333333, 0x3fcd9623dffc1947),       // 0.3
            (0xc01d000000000000, 0xbfefca2ec0cd4a59),       // -7.25
            (0x4059200000000000, 0x4636a09e667f3bcd),       // 100.5
            (0xc04af33333333333, 0xbfefffffffffffff),       // -53.9
            (0x408fffffcb923a2a, 0x7fefff6ea43bd988),       // 1023.9999
            (0x408ffffffffea867, 0x7feffffffc475853),       // 1023.99999999
        ] {
            let x = f64::from_bits(x);
            assert_eq!(f_exp2m1(x).to_bits(), expected, "x = {x}");
            let b = GenericExpfBackend {};
            assert_eq!(exp2m1_gen(x, GenericExpfBackend {}).to_bits(), expected);
            assert_eq!(exp2m1_accurate(x, &b).to_bits(), expected);
            assert_eq!(exp2m1_dyadic(x).to_bits(), expected);
        }
        // the largest double below 1024, finite
        assert_eq!(
            f_exp2m1(f64::from_bits(0x408fffffffffffff)).to_bits(),
            0x7feffffffffffd3a
        );
        assert_eq!(f_exp2m1(1024.0), f64::INFINITY);
    }
}
