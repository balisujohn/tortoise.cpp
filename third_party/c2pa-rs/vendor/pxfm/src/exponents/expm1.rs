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
use crate::exponents::exp_f128::rational128_exp;
use crate::exponents::exp_table;
use crate::exponents::expf::{ExpfBackend, GenericExpfBackend};

/// 1/(k+1)!, k = 0..17, rounded to nearest.
static EXPM1_TAYLOR: [DyadicFloat128; 18] = [
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0x80000000000000000000000000000000_u128,
    }, // 1/1!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -128,
        mantissa: 0x80000000000000000000000000000000_u128,
    }, // 1/2!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -130,
        mantissa: 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab_u128,
    }, // 1/3!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -132,
        mantissa: 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab_u128,
    }, // 1/4!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -134,
        mantissa: 0x88888888888888888888888888888889_u128,
    }, // 1/5!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -137,
        mantissa: 0xb60b60b60b60b60b60b60b60b60b60b6_u128,
    }, // 1/6!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -140,
        mantissa: 0xd00d00d00d00d00d00d00d00d00d00d0_u128,
    }, // 1/7!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -143,
        mantissa: 0xd00d00d00d00d00d00d00d00d00d00d0_u128,
    }, // 1/8!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -146,
        mantissa: 0xb8ef1d2ab6399c7d560e4472800b8ef2_u128,
    }, // 1/9!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -149,
        mantissa: 0x93f27dbbc4fae397780b69f5333c725b_u128,
    }, // 1/10!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -153,
        mantissa: 0xd7322b3faa271c7f3a3f25c1bee38f10_u128,
    }, // 1/11!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -156,
        mantissa: 0x8f76c77fc6c4bdaa26d4c3d67f425f60_u128,
    }, // 1/12!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -160,
        mantissa: 0xb092309d43684be51c198e91d7b4269e_u128,
    }, // 1/13!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -164,
        mantissa: 0xc9cba54603e4e905d6f8a2efd1f27546_u128,
    }, // 1/14!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -168,
        mantissa: 0xd73f9f399dc0f88ec32b58774657f48f_u128,
    }, // 1/15!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -172,
        mantissa: 0xd73f9f399dc0f88ec32b58774657f48f_u128,
    }, // 1/16!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -176,
        mantissa: 0xca963b81856a53593028cbbb8d7ff53c_u128,
    }, // 1/17!
    DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -180,
        mantissa: 0xb413c31dcbecbbdd8024435161554bc3_u128,
    }, // 1/18!
];

/// Hard cases: expm1(x) to within 2^-117 relative, rounded once.
///
/// For |x| < 2^-4, the Taylor series of expm1_taylor128. Otherwise e^x - 1 from
/// `rational128_exp` (2^-121), where the subtraction loses at most e^x/|e^x - 1| < 16,
/// so 4 bits. The hardest case of expm1 (x = 0x1.274bbf1efb1a2p-10) lies 2^-59.86 ulp
/// from a rounding boundary, and expm1(x) is exact only at 0.
#[cold]
#[inline(never)]
fn expm1_accurate(x: f64) -> f64 {
    if x.abs() < 0.0625 {
        return expm1_taylor128(DyadicFloat128::new_from_f64(x)).fast_as_f64();
    }
    (rational128_exp(x) - DyadicFloat128::new_from_f64(1.0)).fast_as_f64()
}

/// expm1(u) = u * sum(u^k/(k+1)!, k = 0..17) for |u| < 0.09: the remainder is below
/// 2^-119 relative (2^-128 for |u| < 2^-4), each step adds about 2^-127.
pub(crate) fn expm1_taylor128(u: DyadicFloat128) -> DyadicFloat128 {
    u * DyadicFloat128::horner(u, &EXPM1_TAYLOR)
}

/// x > 0x1.62e42fefa39efp9 (708.396), +infinity and NaN.
#[cold]
#[inline(never)]
fn expm1_special(x: f64) -> f64 {
    if x.is_nan() {
        return x + x;
    }
    // e^x >= 2^1022: subtracting 1 cannot move e^x across a rounding boundary,
    // its hard cases being 2^-113 (relative) away at the closest.
    crate::f_exp(x)
}

/// e^(j/128), j = -32..32, as double-doubles (lo, hi) (mpmath at 400 bits:
/// hi = RN(e^(j/128)), lo = RN(e^(j/128) - hi)).
static EXPM1_E128: crate::common::Al16<[(u64, u64); 65]> = crate::common::Al16([
    (0xbc6797d4686c5393, 0x3fe8ebef9eac820b),
    (0xbc8ea1cb9d163339, 0x3fe91df97714512e),
    (0x3c8f483a3e8cd60f, 0x3fe95067c78379f2),
    (0x3c7dffd920f493db, 0x3fe9833b59b38154),
    (0xbc851bfdbb129094, 0x3fe9b674f8f2f3d8),
    (0x3c8cd3e5225e2206, 0x3fe9ea15722892c7),
    (0x3c5e3a6bdaece8f9, 0x3fea1e1d93d687d0),
    (0xbc8daf2ae0c2d3d4, 0x3fea528e2e1d9f0a),
    (0xbc7fd36226fadd44, 0x3fea876812c0877c),
    (0x3c7d887cd0341ab0, 0x3feabcac15271a2a),
    (0xbc8676a52a1a618b, 0x3feaf25b0a61a7b5),
    (0x3c79776b420ad283, 0x3feb2875c92c4c99),
    (0x3c73d5fd7d70a5ed, 0x3feb5efd29f24c26),
    (0x3c5a94ad2c8fa0bf, 0x3feb95f206d17228),
    (0x3c26ad4c353465b0, 0x3febcd553b9d7b62),
    (0xbc78bba170e59b65, 0x3fec0527a5e384de),
    (0xbc8e1e0a76cb0685, 0x3fec3d6a24ed8222),
    (0x3c8fe131f55e75f8, 0x3fec761d99c5ba58),
    (0xbc8b5beee8bcee31, 0x3fecaf42e73a4c7e),
    (0xbc77fe9b02c25e9b, 0x3fece8daf1e0ba95),
    (0xbc832ae7bdaf1116, 0x3fed22e6a0197c03),
    (0x3c7a6cfe58cbd73b, 0x3fed5d66da13970f),
    (0x3c68798de3138a56, 0x3fed985c89d041a3),
    (0xbc3589321a7ef10b, 0x3fedd3c89b26894e),
    (0xbc78d0e700fcfb65, 0x3fee0fabfbc702a4),
    (0x3c8473ef07d5dd3b, 0x3fee4c079b3f8000),
    (0xbc838e62149c16e2, 0x3fee88dc6afecfc0),
    (0xbc508bb6309bd394, 0x3feec62b5e5881fb),
    (0xbc8bad3fd501a227, 0x3fef03f56a88b5d8),
    (0x3c63d27ac39ed253, 0x3fef423b86b7ee79),
    (0xbc8b60bbd08aac55, 0x3fef80feabfeefa5),
    (0xbc4a00d03b3359de, 0x3fefc03fd56aa225),
    (0x0000000000000000, 0x3ff0000000000000),
    (0xbc93cf3671f50e32, 0x3ff0202015600446),
    (0x3c77ab864b3e9045, 0x3ff04080ab55de39),
    (0x3c74e5659d75e95b, 0x3ff06122436410dd),
    (0xbc99c7d0bdf15160, 0x3ff08205601127ed),
    (0xbc9fae8cf8c1a994, 0x3ff0a32a84e9c1f6),
    (0xbc8eb6980ce14da7, 0x3ff0c49236829e8c),
    (0x3c77324137d6c342, 0x3ff0e63cfa7ab09d),
    (0x3c9f56c680678897, 0x3ff1082b577d34ed),
    (0xbc81280f19dace1c, 0x3ff12a5dd543ccc5),
    (0x3c91557a8671b89e, 0x3ff14cd4fc989cd6),
    (0x3c87923b72aa582d, 0x3ff16f9157587069),
    (0x3c9a24f46336ea04, 0x3ff192937074e0cd),
    (0x3c881f5c92a5200f, 0x3ff1b5dbd3f68122),
    (0x3c8e8ac7a4d3206c, 0x3ff1d96b0eff0e79),
    (0x3c9bb49242d10731, 0x3ff1fd41afcba45e),
    (0xbc58c4a5df1ec7e5, 0x3ff2216045b6f5cd),
    (0xbc6bd4b1c37ea8a2, 0x3ff245c7613b8a9b),
    (0x3c85aeb9860044d0, 0x3ff26a7793f60164),
    (0x3c9d67b33fa73805, 0x3ff28f7170a755fd),
    (0x3c9404dd9f031676, 0x3ff2b4b58b372c79),
    (0x3c8f5aa8ec61fc2d, 0x3ff2da4478b620c7),
    (0x3c27ab912c69ffeb, 0x3ff3001ecf601af7),
    (0xbc5b3564bc0ec9cd, 0x3ff32645269ea829),
    (0x3c86a7062465be33, 0x3ff34cb8170b5835),
    (0x3c93d47396807206, 0x3ff373783a722012),
    (0x3c97dd1a79cbd0fc, 0x3ff39a862bd3c106),
    (0x3c9fe918047a62b0, 0x3ff3c1e2876834aa),
    (0xbc95722108fefcff, 0x3ff3e98deaa11dcc),
    (0x3c6e17611afc42c5, 0x3ff41188f42c3e32),
    (0xbc71c5b2e8735a43, 0x3ff439d443f5f159),
    (0xbc825fe139c4cffd, 0x3ff462707b2bac21),
    (0x3c99d9ef0eda6eab, 0x3ff48b5e3c3e8186),
]);

/// For |r| <= 2^-8 and |rl| <= 2^-52|r| (rl is used only when LO is true):
/// expm1(r + rl) = f.hi + fl, where f.hi + f.lo = r + r^2/2 exactly and
/// fl = f.lo + rl*(1 + r) + r^3*P(r) is within 0.88*2^-68|r| (see SMALL_ERR).
#[inline(always)]
pub(crate) fn expm1_small_f<B: ExpfBackend, const LO: bool>(
    r: f64,
    rl: f64,
    bk: &B,
) -> (DoubleDouble, f64) {
    let p = bk.exact_mult(r, r);
    static OPQ_K: crate::common::Opq<[f64; 5]> = crate::common::Opq([
        f64::from_bits(0x3fb5555555555451),
        f64::from_bits(0x3fd5555555555555),
        f64::from_bits(0x3f66c16c98d3ea26),
        f64::from_bits(0x3f91111111266666),
        f64::from_bits(0x3f39fd5c26c6674c),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    // 2*P(r) = 2*(expm1(r) - r - r^2/2)/r^3 within 2^-73.1 (relative to r) for
    // |r| <= 2^-8 (Sollya), evaluated as K0 + K1*r + p.hi*(K2 + K3*r + K4*p.hi) with
    // r^2 = p.hi + p.lo: K = 2*(c3, c4, c5, c6, c7).
    let a0 = bk.fma(r, opq_k[0], opq_k[1]);
    let a1 = bk.fma(r, opq_k[2], opq_k[3]);
    let a1 = bk.fma(p.hi, opq_k[4], a1);
    let pp = bk.fma(p.hi, a1, a0);
    // r + r^2/2 = f.hi + f.lo: |r| > r^2/2, so this is the fast two-sum of r and
    // hp = p.hi/2, with f.hi rounded by one fma.
    let hp = 0.5 * p.hi;
    let fh = bk.fma(p.hi, 0.5, r);
    let f = DoubleDouble::new(hp - (fh - r), fh);
    let plo = if LO {
        bk.fma(r, rl, bk.fma(p.lo, 0.5, rl))
    } else {
        0.5 * p.lo
    };
    let u = bk.fma(hp * r, pp, plo);
    let fl = f.lo + u;
    (f, fl)
}

/// Error bound of the path for |x| < 0.25 below, relative to |x|, in units of 2^-68,
/// with |r| <= min(|x|, 2^-8), |V| <= 1.14|x|, |T| < 0.285, E < 1.29: f, from its
/// polynomial (2^-73.1), the products p.hi*r and pp*(p.hi*r) and the roundings of pp,
/// u and fl (|u|, |fl| < 2^-18.6|r|): 0.88, times E: 1.13; the roundings of w, of lo
/// and of lo -+ e (|w| < 1.3*2^-18.6|r|): 0.66; the table, E.lo*f.hi and the sums
/// before w: 2^-102|V|, and for j != 0 |x| >= 2^-8 while for j = 0 they vanish
/// (E = 1). Without FMA the products in pp, u and w add 0.6. Total 2.4, so 4*2^-68.
/// For |x| < 2^-12, where f is the result, only the error of f (0.88, and 0.4 more
/// without FMA) and the rounding of fl -+ e (2^-104|x|) remain.
const SMALL_ERR: f64 = f64::from_bits(0x3bd0000000000000);

/// Absolute error bound of the path for |x| >= 0.25 below, in units of 2^-68, z.hi < 2,
/// |dx|, |q| < 2^-15.5 and |z.lo| < 2^-51.08: polynomial below 2^-84; dx (rounding
/// 2^-69, log(2) split 2^-73.3) times z.hi: 1.03; rounding of q times z.hi: 1.0;
/// rounding of lo: 2^-53*(2^-14.5 + |s.lo| + 2^-51) = 1.41 + 2^-106|s.hi|; without FMA,
/// the products z.hi*q (1.0) and t*L2LO (0.13). Total 4.57 + 2^-106|s.hi|, to which the
/// rounding of zl adds 2^-104 + 2^-106|s.hi|: so FAR_ERR = 5*2^-68, plus 2^-105|s.hi|.
const FAR_ERR: f64 = f64::from_bits(0x3bd4000000000000);

#[allow(clippy::neg_cmp_op_on_partial_ord)]
#[inline(always)]
fn expm1_gen<B: ExpfBackend>(x: f64, bk: B) -> f64 {
    let aix = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    if aix < 0x3fd0000000000000 {
        // |x| < 0.25
        if aix < 0x3f30000000000000 {
            // |x| < 2^-12: j = 0 below, so expm1(x) = f, without the table.
            // expm1(x) = x + x^2/2 + ... rounds to x for |x| < 2^-53 (this also keeps -0)
            if aix < 0x3ca0000000000000 {
                crate::common::cold_path();
                return x;
            }
            let (f, fl) = expm1_small_f::<B, false>(x, 0.0, &bk);
            // See SMALL_ERR; the sign of e does not matter.
            let e = x * SMALL_ERR;
            let ub = f.hi + (fl + e);
            let lb = f.hi + (fl - e);
            if ub != lb {
                return expm1_accurate(x);
            }
            return lb;
        }
        // x = j/128 + r with j = round(128x) and |r| <= 2^-8, both exact. Then
        // expm1(x) = T + E*f with E = e^(j/128) from the table, T = E - 1 and
        // f = expm1(r) = r + r^2/2 + r^3*P(r). Every term above 2^-15|x| (T, r, r^2/2,
        // E*r, E*r^2/2) is kept exact: f = f.hi + fl with f.hi + f.lo = r + r^2/2
        // exactly, and E.hi*f.hi is an exact product.
        const SHIFT: f64 = f64::from_bits(0x4338000000000000);
        let kd = bk.fma(x, 128.0, SHIFT);
        let fx = kd - SHIFT;
        let r = bk.fma(fx, -1.0 / 128.0, x);
        let j = kd.to_bits().wrapping_sub(SHIFT.to_bits()) as i64;
        let ee = DoubleDouble::from_bit_pair(EXPM1_E128.0[(j + 32) as usize]);
        // T = (E.hi - 1) + E.lo, where E.hi - 1 is exact (Sterbenz)
        let th = ee.hi - 1.0;
        let (f, fl) = expm1_small_f::<B, false>(r, 0., &bk);
        // V = (E.hi - 1) + E.hi*f.hi + (E.lo + E.hi*fl + E.lo*f.hi). For j != 0,
        // |E.hi - 1| >= 2^-7.01 > |E.hi*f.hi|; for j = 0, E.hi - 1 = 0.
        let m = bk.exact_mult(ee.hi, f.hi);
        let v = DoubleDouble::from_exact_add(th, m.hi);
        let w = bk.fma(ee.hi, fl, bk.fma(ee.lo, f.hi, ee.lo));
        let lo = (m.lo + v.lo) + w;
        // See SMALL_ERR; the sign of e does not matter.
        let e = x * SMALL_ERR;
        let ub = v.hi + (lo + e);
        let lb = v.hi + (lo - e);
        if ub != lb {
            return expm1_accurate(x);
        }
        return lb;
    }
    static OPQ_K: crate::common::Opq<[f64; 5]> = crate::common::Opq([
        f64::from_bits(0x4086232bdd7abcd2),
        f64::from_bits(0x3f062e42fe000000),
        f64::from_bits(0x3d3f473de6af278f),
        f64::from_bits(0x3fa555555555accd),
        f64::from_bits(0x3fc5555555565bba),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    // !(x > -38) also catches NaN, in one compare
    if !(x > -38.) || x > opq_k[0] {
        crate::common::cold_path();
        if x <= -38. {
            // e^x < 2^-54.8: e^x - 1 rounds to -1
            return -1.0 + f64::from_bits(0x3c30000000000000);
        }
        return expm1_special(x);
    }
    // e^x = 2^ie * z * e^dx (see exp_table), so e^x - 1 = 2^ie * V with
    // V = z*e^dx - c, c = 2^-ie. Here |V| >= 0.28 and -55 <= ie <= 1022.
    // With s = z.hi - c exactly, V = s.hi + (z.hi*q + (z.lo*(1 + q) + s.lo)).
    let (t, ie, z) = exp_table(x, &bk);
    // log(2)/2^14 = L2HI + L2LO + O(2^-98.3): L2HI has 28 bits and |t| < 2^25, so
    // x - t*L2HI is exact.
    let dx = bk.fma(t, -opq_k[1], x);
    let dx = bk.fma(t, -opq_k[2], dx);
    // (e^dx - 1 - dx - dx^2/2)/dx^3 = C3 + C4*dx within 2^-70 for |dx| <= log(2)/2^15
    // (Sollya): an error below 2^-85.
    let b = bk.fma(dx, bk.fma(dx, opq_k[3], opq_k[4]), 0.5);
    let q = bk.fma(dx * dx, b, dx);
    // c = 2^-ie and scale = 2^ie from their bit patterns. Which of z.hi and c is larger
    // depends on the sign of ie: Knuth's two-sum, which needs no ordering, avoids an
    // unpredictable branch.
    let c = f64::from_bits(((1023 - ie) as u64) << 52);
    let scale = f64::from_bits(((1023 + ie) as u64) << 52);
    let s = DoubleDouble::from_full_exact_add(z.hi, -c);
    let zl = bk.fma(z.lo, q, z.lo) + s.lo;
    let e = bk.fma(s.hi.abs(), f64::from_bits(0x3960000000000000), FAR_ERR);
    let ub = s.hi + bk.fma(z.hi, q, zl + e);
    let lb = s.hi + bk.fma(z.hi, q, zl - e);
    if ub != lb {
        return expm1_accurate(x);
    }
    lb * scale
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn expm1_fma_impl(x: f64) -> f64 {
    use crate::exponents::expf::FmaBackend;
    expm1_gen(x, FmaBackend {})
}

/// Computes e^x - 1
///
/// Correctly rounded (to nearest).
pub fn f_expm1(x: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        expm1_gen(x, GenericExpfBackend {})
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                expm1_fma_impl
            } else {
                fn def_expm1(x: f64) -> f64 {
                    expm1_gen(x, GenericExpfBackend {})
                }
                def_expm1
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_expm1() {
        // hard cases from the CORE-MATH worst-case list (checked against MPFR)
        for (x, expected) in [
            (0x3fd1707e20050893, 0x3fd40bfcc397ed59),
            (0xbfd1570e1f7cffb3, 0xbfce610b3cac1306),
            (0xbfd82b5dfaf59b4c, 0xbfd4213802eb28ff),
        ] {
            assert_eq!(f_expm1(f64::from_bits(x)).to_bits(), expected, "x = {x:#x}");
        }
        assert_eq!(f_expm1(0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000028321017343872864),
                   0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000028321017343872864 );
        assert_eq!(f_expm1(36.52188110363568), 7265264535836525.);
        assert_eq!(f_expm1(2.), 6.38905609893065);
        // x < -30.5, where the fast path's bound needed the e rounding term
        assert_eq!(
            f_expm1(f64::from_bits(0xc0417363f7180f69)).to_bits(),
            0xbfeffffffffffffa
        );
        assert_eq!(
            f_expm1(f64::from_bits(0xc04082ab727fc7d5)).to_bits(),
            0xbfefffffffffffd7
        );
        assert_eq!(f_expm1(0.4321321), 0.5405386068701713);
        assert_eq!(f_expm1(-0.0000004321321), -4.321320066309375e-7);
    }
}
