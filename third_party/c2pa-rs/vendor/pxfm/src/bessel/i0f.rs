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
use crate::bessel::f32_rounding::round_f32_or;
use crate::bessel::i0::f_i0;
use crate::bessel::j0f::j1f_rsqrt;
use crate::exponents::{ExpfBackend, GenericExpfBackend, core_expf_gen};
use crate::polyeval::{
    f_estrin_polyeval5, f_estrin_polyeval7, f_estrin_polyeval8, f_estrin_polyeval9,
};

/// Arithmetic used by [i0f_gen]: [GenI0fBackend] follows the crate's compile-time
/// target features, [FmaI0fBackend] always fuses and runs under
/// `#[target_feature(enable = "avx", enable = "fma")]`. Both evaluate in the same
/// order, so the FMA backend matches a build with `-C target-feature=+fma` bit for bit.
trait I0fBackend: ExpfBackend {
    #[allow(clippy::too_many_arguments)]
    fn estrin5(&self, x: f64, a0: f64, a1: f64, a2: f64, a3: f64, a4: f64) -> f64;
    #[allow(clippy::too_many_arguments)]
    fn estrin7(&self, x: f64, a0: f64, a1: f64, a2: f64, a3: f64, a4: f64, a5: f64, a6: f64)
    -> f64;
    #[allow(clippy::too_many_arguments)]
    fn estrin8(
        &self,
        x: f64,
        a0: f64,
        a1: f64,
        a2: f64,
        a3: f64,
        a4: f64,
        a5: f64,
        a6: f64,
        a7: f64,
    ) -> f64;
    #[allow(clippy::too_many_arguments)]
    fn estrin9(
        &self,
        x: f64,
        a0: f64,
        a1: f64,
        a2: f64,
        a3: f64,
        a4: f64,
        a5: f64,
        a6: f64,
        a7: f64,
        a8: f64,
    ) -> f64;
}

impl I0fBackend for GenericExpfBackend {
    #[inline(always)]
    fn estrin5(&self, x: f64, a0: f64, a1: f64, a2: f64, a3: f64, a4: f64) -> f64 {
        f_estrin_polyeval5(x, a0, a1, a2, a3, a4)
    }
    #[inline(always)]
    fn estrin7(
        &self,
        x: f64,
        a0: f64,
        a1: f64,
        a2: f64,
        a3: f64,
        a4: f64,
        a5: f64,
        a6: f64,
    ) -> f64 {
        f_estrin_polyeval7(x, a0, a1, a2, a3, a4, a5, a6)
    }
    #[inline(always)]
    fn estrin8(
        &self,
        x: f64,
        a0: f64,
        a1: f64,
        a2: f64,
        a3: f64,
        a4: f64,
        a5: f64,
        a6: f64,
        a7: f64,
    ) -> f64 {
        f_estrin_polyeval8(x, a0, a1, a2, a3, a4, a5, a6, a7)
    }
    #[inline(always)]
    fn estrin9(
        &self,
        x: f64,
        a0: f64,
        a1: f64,
        a2: f64,
        a3: f64,
        a4: f64,
        a5: f64,
        a6: f64,
        a7: f64,
        a8: f64,
    ) -> f64 {
        f_estrin_polyeval9(x, a0, a1, a2, a3, a4, a5, a6, a7, a8)
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
impl I0fBackend for crate::exponents::FmaBackend {
    #[inline(always)]
    fn estrin5(&self, x: f64, a0: f64, a1: f64, a2: f64, a3: f64, a4: f64) -> f64 {
        crate::polyeval::d_estrin_polyeval5(x, a0, a1, a2, a3, a4)
    }
    #[inline(always)]
    fn estrin7(
        &self,
        x: f64,
        a0: f64,
        a1: f64,
        a2: f64,
        a3: f64,
        a4: f64,
        a5: f64,
        a6: f64,
    ) -> f64 {
        crate::polyeval::d_estrin_polyeval7(x, a0, a1, a2, a3, a4, a5, a6)
    }
    #[inline(always)]
    fn estrin8(
        &self,
        x: f64,
        a0: f64,
        a1: f64,
        a2: f64,
        a3: f64,
        a4: f64,
        a5: f64,
        a6: f64,
        a7: f64,
    ) -> f64 {
        crate::polyeval::d_estrin_polyeval8(x, a0, a1, a2, a3, a4, a5, a6, a7)
    }
    #[inline(always)]
    fn estrin9(
        &self,
        x: f64,
        a0: f64,
        a1: f64,
        a2: f64,
        a3: f64,
        a4: f64,
        a5: f64,
        a6: f64,
        a7: f64,
        a8: f64,
    ) -> f64 {
        crate::polyeval::d_estrin_polyeval9(x, a0, a1, a2, a3, a4, a5, a6, a7, a8)
    }
}

#[inline(always)]
fn i0f_gen<B: I0fBackend>(x: f32, backend: &B) -> f32 {
    let ux = x.to_bits().wrapping_shl(1);
    if ux >= 0xffu32 << 24 || ux == 0 {
        // |x| == 0, |x| == inf, |x| == NaN
        if ux == 0 {
            // |x| == 0
            return 1.;
        }
        if x.is_infinite() {
            return f32::INFINITY;
        }
        return x + f32::NAN; // x == NaN
    }

    let xb = x.to_bits() & 0x7fff_ffff;

    if xb >= 0x42b7cd32u32 {
        // |x| >= 91.90077
        return f32::INFINITY;
    }

    if xb < 0x40f00000u32 {
        // |x| < 7.5
        if xb < 0x3f800000u32 {
            // |x| < 1
            if xb <= 0x34000000u32 {
                // |x| < f32::EPSILON
                // taylor series for I0(x) ~ 1 + x^2/4 + O(x^4)
                #[cfg(any(
                    all(
                        any(target_arch = "x86", target_arch = "x86_64"),
                        target_feature = "fma"
                    ),
                    target_arch = "aarch64"
                ))]
                {
                    return backend.fmaf(x, x * 0.25, 1.);
                }
                #[cfg(not(any(
                    all(
                        any(target_arch = "x86", target_arch = "x86_64"),
                        target_feature = "fma"
                    ),
                    target_arch = "aarch64"
                )))]
                {
                    let dx = x as f64;
                    return backend.fma(dx, dx * 0.25, 1.) as f32;
                }
            }
            let ax = f32::from_bits(xb);
            return round_f32_or(i0f_small_gen(ax, backend), ax, i0f_exact);
        } else if xb <= 0x40600000u32 {
            // |x| < 3.5
            return i0f_1_to_3p5(f32::from_bits(xb), backend);
        } else if xb <= 0x40c00000u32 {
            // |x| < 6
            return i0f_3p5_to_6(f32::from_bits(xb), backend);
        }
        return i0f_6_to_7p5(f32::from_bits(xb), backend);
    }

    i0f_asympt(f32::from_bits(xb), backend)
}

/**
How polynomial is obtained described at [i0f_1_to_7p5].

Computes I0(x) as follows:
I0(x) = 1 + (x/2)^2 * P(x)

This method valid only [0;1]

Generated by Wolfram Mathematica:
```text
<<FunctionApproximations`
ClearAll["Global`*"]
f[x_]:=(BesselI[0,x]-1)/(x/2)^2
g[z_]:=f[2 Sqrt[z]]
{err, approx}=MiniMaxApproximation[g[z],{z,{0.0000001,1},6,0},WorkingPrecision->60]
poly=Numerator[approx][[1]];
coeffs=CoefficientList[poly,z];
TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50}, ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
```
**/
#[inline]
pub(crate) fn i0f_small(x: f32) -> f64 {
    i0f_small_gen(x, &GenericExpfBackend {})
}

#[inline(always)]
fn i0f_small_gen<B: I0fBackend>(x: f32, backend: &B) -> f64 {
    let dx = x as f64;
    const C: f64 = 1. / 4.;
    let eval_x = dx * dx * C;
    static OPQ_K: crate::common::Opq<[f64; 6]> = crate::common::Opq([
        f64::from_bits(0x3fcffffffffc20b6),
        f64::from_bits(0x3f9c71c71e6cd6a2),
        f64::from_bits(0x3f5c71c65b0af15f),
        f64::from_bits(0x3f1234796fceb081),
        f64::from_bits(0x3ec0280faf31678c),
        f64::from_bits(0x3e664fd494223545),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    let p = backend.estrin7(
        eval_x,
        f64::from_bits(0x3ff000000000013a),
        opq_k[0],
        opq_k[1],
        opq_k[2],
        opq_k[3],
        opq_k[4],
        opq_k[5],
    );
    backend.fma(p, eval_x, 1.)
}

/**
Computes I0.

/// Valid only on interval [1;3.5]

as rational approximation I0 = 1 + (x/2)^2 * Pn((x/2)^2)/Qm((x/2)^2))

Generated by Wolram Mathematica:
```python
<<FunctionApproximations`
ClearAll["Global`*"]
f[x_]:=(BesselI[0,x]-1)/(x/2)^2
g[z_]:=f[2 Sqrt[z]]
{err, approx}=MiniMaxApproximation[g[z],{z,{1,3.5},5,4},WorkingPrecision->60]
poly=Numerator[approx][[1]];
coeffs=CoefficientList[poly,z];
TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50}, ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
poly=Denominator[approx][[1]];
coeffs=CoefficientList[poly,z];
TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50}, ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
```
**/
#[inline]
fn i0f_1_to_3p5<B: I0fBackend>(x: f32, backend: &B) -> f32 {
    let dx = x as f64;
    const C: f64 = 1. / 4.;
    let eval_x = dx * dx * C;
    static OPQ_K: crate::common::Opq<[f64; 9]> = crate::common::Opq([
        f64::from_bits(0x3fc9ed7bd9dc97a7),
        f64::from_bits(0x3f915c14693c842e),
        f64::from_bits(0x3f45c6dc6a719e42),
        f64::from_bits(0x3eeacb79eba725f7),
        f64::from_bits(0x3e7b51e2acfc4355),
        f64::from_bits(0xbfa84a10988f28eb),
        f64::from_bits(0x3f50f5599197a4be),
        f64::from_bits(0xbeea420cf9b13b1b),
        f64::from_bits(0x3e735d0c1eb6ed7d),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    let p_num = backend.polyeval6(
        eval_x,
        f64::from_bits(0x3feffffffffffb69),
        opq_k[0],
        opq_k[1],
        opq_k[2],
        opq_k[3],
        opq_k[4],
    );
    let p_den = backend.estrin5(
        eval_x,
        f64::from_bits(0x3ff0000000000000),
        opq_k[5],
        opq_k[6],
        opq_k[7],
        opq_k[8],
    );

    round_f32_or(backend.fma(p_num / p_den, eval_x, 1.), x, i0f_exact)
}

// Valid only on interval [6;7]
// Generated by Wolfram Mathematica:
// <<FunctionApproximations`
// ClearAll["Global`*"]
// f[x_]:=(BesselI[0,x]-1)/(x/2)^2
// g[z_]:=f[2 Sqrt[z]]
// {err, approx}=MiniMaxApproximation[g[z],{z,{6,7},7,6},WorkingPrecision->60]
// poly=Numerator[approx][[1]];
// coeffs=CoefficientList[poly,z];
// TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50}, ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
// poly=Denominator[approx][[1]];
// coeffs=CoefficientList[poly,z];
// TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50}, ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
// Inlined into the x86 FMA path so that the FMA backend keeps its target features.
#[cfg_attr(
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ),
    inline(always)
)]
#[cfg_attr(
    not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )),
    inline
)]
fn i0f_6_to_7p5<B: I0fBackend>(x: f32, backend: &B) -> f32 {
    let dx = x as f64;
    const C: f64 = 1. / 4.;
    let eval_x = dx * dx * C;
    static OPQ_K: crate::common::Opq<[f64; 13]> = crate::common::Opq([
        f64::from_bits(0x3fcb373b00569ccf),
        f64::from_bits(0x3f939069c3363b81),
        f64::from_bits(0x3f4c2095c90c66b3),
        f64::from_bits(0x3ef6713f648413db),
        f64::from_bits(0x3e947efa2f9936b4),
        f64::from_bits(0x3e2486a182f49420),
        f64::from_bits(0x3da213034a33de33),
        f64::from_bits(0xbfa32313fea59d9e),
        f64::from_bits(0x3f460594c2ec6706),
        f64::from_bits(0xbedf725fb714690f),
        f64::from_bits(0x3e6d9cb39b19555c),
        f64::from_bits(0xbdf1900e3abcb7a6),
        f64::from_bits(0x3d64a21a2ea78ef6),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    let p_num = backend.estrin8(
        eval_x,
        f64::from_bits(0x3fefffffffffff7d),
        opq_k[0],
        opq_k[1],
        opq_k[2],
        opq_k[3],
        opq_k[4],
        opq_k[5],
        opq_k[6],
    );
    let p_den = backend.estrin7(
        eval_x,
        f64::from_bits(0x3ff0000000000000),
        opq_k[7],
        opq_k[8],
        opq_k[9],
        opq_k[10],
        opq_k[11],
        opq_k[12],
    );

    round_f32_or(backend.fma(p_num / p_den, eval_x, 1.), x, i0f_exact)
}

// Valid only on interval [3.5;6]
// Generated in Wolfram Mathematica:
// <<FunctionApproximations`
// ClearAll["Global`*"]
// f[x_]:=(BesselI[0,x]-1)/(x/2)^2
// g[z_]:=f[2 Sqrt[z]]
// {err, approx}=MiniMaxApproximation[g[z],{z,{3.5,6},5,5},WorkingPrecision->60]
// poly=Numerator[approx][[1]];
// coeffs=CoefficientList[poly,z];
// TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50}, ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
// poly=Denominator[approx][[1]];
// coeffs=CoefficientList[poly,z];
// TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50}, ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
// Inlined into the x86 FMA path so that the FMA backend keeps its target features.
#[cfg_attr(
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ),
    inline(always)
)]
#[cfg_attr(
    not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )),
    inline
)]
fn i0f_3p5_to_6<B: I0fBackend>(x: f32, backend: &B) -> f32 {
    let dx = x as f64;
    const C: f64 = 1. / 4.;
    let eval_x = dx * dx * C;
    static OPQ_K: crate::common::Opq<[f64; 11]> = crate::common::Opq([
        f64::from_bits(0x3feffffffffd9550),
        f64::from_bits(0x3fc97e18ee033fb4),
        f64::from_bits(0x3f90b3199079bce1),
        f64::from_bits(0x3f442c300a425372),
        f64::from_bits(0x3ee7831030ae18ca),
        f64::from_bits(0x3e76387d67354932),
        f64::from_bits(0xbfaa079c484e406a),
        f64::from_bits(0x3f5452098f1556fb),
        f64::from_bits(0xbef33efb4a8128ac),
        f64::from_bits(0x3e865996e19448ca),
        f64::from_bits(0xbe09acbb64533c3e),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    let p_num = backend.polyeval6(
        eval_x, opq_k[0], opq_k[1], opq_k[2], opq_k[3], opq_k[4], opq_k[5],
    );
    let p_den = backend.polyeval6(
        eval_x,
        f64::from_bits(0x3ff0000000000000),
        opq_k[6],
        opq_k[7],
        opq_k[8],
        opq_k[9],
        opq_k[10],
    );

    round_f32_or(backend.fma(p_num / p_den, eval_x, 1.), x, i0f_exact)
}

/**
Asymptotic expansion for I0.

Computes:
sqrt(x) * exp(-x) * I0(x) = Pn(1/x)/Qn(1/x)
hence:
I0(x) = Pn(1/x)/Qm(1/x)*exp(x)/sqrt(x)

Generated by Mathematica:
```text
<<FunctionApproximations`
ClearAll["Global`*"]
f[x_]:=Sqrt[x] Exp[-x] BesselI[0,x]
g[z_]:=f[1/z]
{err, approx}=MiniMaxApproximation[g[z],{z,{1/92.3,1/7.5},8,8},WorkingPrecision->70]
num=Numerator[approx][[1]];
den=Denominator[approx][[1]];
poly=num;
coeffs=CoefficientList[poly,z];
TableForm[Table[Row[{"'",NumberForm[coeffs[[i+1]],{50,50}, ExponentFunction->(Null&)],"',"}],{i,0,Length[coeffs]-1}]]
```
**/
#[inline]
fn i0f_asympt<B: I0fBackend>(x: f32, backend: &B) -> f32 {
    let dx = x as f64;
    let recip = 1. / dx;
    static OPQ_K: crate::common::Opq<[f64; 17]> = crate::common::Opq([
        f64::from_bits(0x3fd9884533d44829),
        f64::from_bits(0xc02c940f40595581),
        f64::from_bits(0x406d41c495c2f762),
        f64::from_bits(0xc0a10ab76dda4520),
        f64::from_bits(0x40c825b1c2a48d07),
        f64::from_bits(0xc0e481d606d0b748),
        f64::from_bits(0x40f34759deefbd40),
        f64::from_bits(0xc0ef4b7fb49fa116),
        f64::from_bits(0x40c409a6f882ba00),
        f64::from_bits(0xc041f8a9131ad229),
        f64::from_bits(0x408278e56af035bb),
        f64::from_bits(0xc0b5a34a108f3e35),
        f64::from_bits(0x40dee6f278ee24f5),
        f64::from_bits(0xc0fa95093b0c4f9f),
        f64::from_bits(0x4109982b87f75651),
        f64::from_bits(0xc10618cc3c91e2db),
        f64::from_bits(0x40e30895aec6fc4f),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    let p_num = backend.estrin9(
        recip, opq_k[0], opq_k[1], opq_k[2], opq_k[3], opq_k[4], opq_k[5], opq_k[6], opq_k[7],
        opq_k[8],
    );
    let p_den = backend.estrin9(
        recip,
        f64::from_bits(0x3ff0000000000000),
        opq_k[9],
        opq_k[10],
        opq_k[11],
        opq_k[12],
        opq_k[13],
        opq_k[14],
        opq_k[15],
        opq_k[16],
    );
    let z = p_num / p_den;

    let e = core_expf_gen(x, backend);
    let r_sqrt = j1f_rsqrt(dx);
    round_f32_or(z * r_sqrt * e, x, i0f_exact)
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn i0f_fma_impl(x: f32) -> f32 {
    i0f_gen(x, &crate::exponents::FmaBackend {})
}

/// Modified Bessel of the first kind of order 0
///
/// Max ULP 0.5
pub fn f_i0f(x: f32) -> f32 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        i0f_gen(x, &GenericExpfBackend {})
    }
    // FMA known at compile time: no runtime dispatch
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "fma"
    ))]
    {
        i0f_gen(x, &GenericExpfBackend {})
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f32) -> f32> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                i0f_fma_impl
            } else {
                fn def_i0f(x: f32) -> f32 {
                    i0f_gen(x, &GenericExpfBackend {})
                }
                def_i0f
            }
        });
        unsafe { q(x) }
    }
}

#[cold]
#[inline(never)]
fn i0f_exact(x: f32) -> f32 {
    f_i0(x as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_i0f() {
        assert!(f_i0f(f32::NAN).is_nan());
        assert_eq!(f_i0f(f32::NEG_INFINITY), f32::INFINITY);
        assert_eq!(f_i0f(f32::INFINITY), f32::INFINITY);
        assert_eq!(f_i0f(1.), 1.2660658);
        assert_eq!(f_i0f(5.), 27.239872);
        assert_eq!(f_i0f(16.), 893446.25);
        assert_eq!(f_i0f(32.), 5590908000000.0);
        assert_eq!(f_i0f(92.0), f32::INFINITY);
        assert_eq!(f_i0f(0.), 1.0);
        assert_eq!(f_i0f(28.), 109534600000.0);
        assert_eq!(f_i0f(-28.), 109534600000.0);
        assert_eq!(f_i0f(-16.), 893446.25);
        assert_eq!(f_i0f(-32.), 5590908000000.0);
    }
}
