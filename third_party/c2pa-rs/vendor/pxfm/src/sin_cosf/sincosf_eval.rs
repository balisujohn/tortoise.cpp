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
use crate::polyeval::{f_polyeval3, f_polyeval4};
use crate::sin_cosf::argument_reduction::ArgumentReducer;
use crate::sin_cosf::argument_reduction_pi::ArgumentReducerPi;

/**
Pairs `[sin(k*pi/32), cos(k*pi/32)]` for k = 0..63, kept next to each other,
so one table lookup (and one cache line) serves both values.

Generated in SageMath:

```text
print("[")
for k in range(64):
    k = RealField(150)(k) * RealField(150).pi() / RealField(150)(32)
    print("[" + double_to_hex(k.sin()) + ", " + double_to_hex(k.cos()) + "],")
print("];")
```
**/
static SIN_COS_K_PI_OVER32: crate::common::Al16<[[u64; 2]; 64]> = crate::common::Al16([
    [0x0000000000000000, 0x3ff0000000000000],
    [0x3fb917a6bc29b42c, 0x3fefd88da3d12526],
    [0x3fc8f8b83c69a60b, 0x3fef6297cff75cb0],
    [0x3fd294062ed59f06, 0x3fee9f4156c62dda],
    [0x3fd87de2a6aea963, 0x3fed906bcf328d46],
    [0x3fde2b5d3806f63b, 0x3fec38b2f180bdb1],
    [0x3fe1c73b39ae68c8, 0x3fea9b66290ea1a3],
    [0x3fe44cf325091dd6, 0x3fe8bc806b151741],
    [0x3fe6a09e667f3bcd, 0x3fe6a09e667f3bcd],
    [0x3fe8bc806b151741, 0x3fe44cf325091dd6],
    [0x3fea9b66290ea1a3, 0x3fe1c73b39ae68c8],
    [0x3fec38b2f180bdb1, 0x3fde2b5d3806f63b],
    [0x3fed906bcf328d46, 0x3fd87de2a6aea963],
    [0x3fee9f4156c62dda, 0x3fd294062ed59f06],
    [0x3fef6297cff75cb0, 0x3fc8f8b83c69a60b],
    [0x3fefd88da3d12526, 0x3fb917a6bc29b42c],
    [0x3ff0000000000000, 0x0000000000000000],
    [0x3fefd88da3d12526, 0xbfb917a6bc29b42c],
    [0x3fef6297cff75cb0, 0xbfc8f8b83c69a60b],
    [0x3fee9f4156c62dda, 0xbfd294062ed59f06],
    [0x3fed906bcf328d46, 0xbfd87de2a6aea963],
    [0x3fec38b2f180bdb1, 0xbfde2b5d3806f63b],
    [0x3fea9b66290ea1a3, 0xbfe1c73b39ae68c8],
    [0x3fe8bc806b151741, 0xbfe44cf325091dd6],
    [0x3fe6a09e667f3bcd, 0xbfe6a09e667f3bcd],
    [0x3fe44cf325091dd6, 0xbfe8bc806b151741],
    [0x3fe1c73b39ae68c8, 0xbfea9b66290ea1a3],
    [0x3fde2b5d3806f63b, 0xbfec38b2f180bdb1],
    [0x3fd87de2a6aea963, 0xbfed906bcf328d46],
    [0x3fd294062ed59f06, 0xbfee9f4156c62dda],
    [0x3fc8f8b83c69a60b, 0xbfef6297cff75cb0],
    [0x3fb917a6bc29b42c, 0xbfefd88da3d12526],
    [0x0000000000000000, 0xbff0000000000000],
    [0xbfb917a6bc29b42c, 0xbfefd88da3d12526],
    [0xbfc8f8b83c69a60b, 0xbfef6297cff75cb0],
    [0xbfd294062ed59f06, 0xbfee9f4156c62dda],
    [0xbfd87de2a6aea963, 0xbfed906bcf328d46],
    [0xbfde2b5d3806f63b, 0xbfec38b2f180bdb1],
    [0xbfe1c73b39ae68c8, 0xbfea9b66290ea1a3],
    [0xbfe44cf325091dd6, 0xbfe8bc806b151741],
    [0xbfe6a09e667f3bcd, 0xbfe6a09e667f3bcd],
    [0xbfe8bc806b151741, 0xbfe44cf325091dd6],
    [0xbfea9b66290ea1a3, 0xbfe1c73b39ae68c8],
    [0xbfec38b2f180bdb1, 0xbfde2b5d3806f63b],
    [0xbfed906bcf328d46, 0xbfd87de2a6aea963],
    [0xbfee9f4156c62dda, 0xbfd294062ed59f06],
    [0xbfef6297cff75cb0, 0xbfc8f8b83c69a60b],
    [0xbfefd88da3d12526, 0xbfb917a6bc29b42c],
    [0xbff0000000000000, 0x0000000000000000],
    [0xbfefd88da3d12526, 0x3fb917a6bc29b42c],
    [0xbfef6297cff75cb0, 0x3fc8f8b83c69a60b],
    [0xbfee9f4156c62dda, 0x3fd294062ed59f06],
    [0xbfed906bcf328d46, 0x3fd87de2a6aea963],
    [0xbfec38b2f180bdb1, 0x3fde2b5d3806f63b],
    [0xbfea9b66290ea1a3, 0x3fe1c73b39ae68c8],
    [0xbfe8bc806b151741, 0x3fe44cf325091dd6],
    [0xbfe6a09e667f3bcd, 0x3fe6a09e667f3bcd],
    [0xbfe44cf325091dd6, 0x3fe8bc806b151741],
    [0xbfe1c73b39ae68c8, 0x3fea9b66290ea1a3],
    [0xbfde2b5d3806f63b, 0x3fec38b2f180bdb1],
    [0xbfd87de2a6aea963, 0x3fed906bcf328d46],
    [0xbfd294062ed59f06, 0x3fee9f4156c62dda],
    [0xbfc8f8b83c69a60b, 0x3fef6297cff75cb0],
    [0xbfb917a6bc29b42c, 0x3fefd88da3d12526],
]);

pub(crate) struct SinCosf {
    /// Reduced argument, |y| <= 0.5
    pub(crate) y: f64,
    /// sin(y*pi/32)/y, so that `sin_y = y * sin_p`
    pub(crate) sin_p: f64,
    pub(crate) sin_k: f64,
    pub(crate) cos_k: f64,
    pub(crate) sin_y: f64,
    pub(crate) cosm1_y: f64,
}

#[inline]
pub(crate) fn sincosf_eval(x: f64, x_abs: u32) -> SinCosf {
    let argument_reduction = ArgumentReducer { x, x_abs };

    let (y, k) = argument_reduction.reduce();

    let y_sqr = y * y;

    // After range reduction, k = round(x * 32 / pi) and y = (x * 32 / pi) - k.
    // So k is an integer and -0.5 <= y <= 0.5.
    // Then sin(x) = sin((k + y)*pi/32)
    //             = sin(y*pi/32) * cos(k*pi/32) + cos(y*pi/32) * sin(k*pi/32)

    let sin_cos_k = &SIN_COS_K_PI_OVER32.0[((k as u64) & 63) as usize];
    let sin_k = f64::from_bits(sin_cos_k[0]);
    let cos_k = f64::from_bits(sin_cos_k[1]);
    static OPQ_K: crate::common::Opq<[f64; 7]> = crate::common::Opq([
        f64::from_bits(0x3fb921fb54442d18),
        f64::from_bits(0xbf24abbce625abb1),
        f64::from_bits(0x3e7466bc624f2776),
        f64::from_bits(0xbdb32c3a619d4a7e),
        f64::from_bits(0xbf73bd3cc9be430b),
        f64::from_bits(0x3ed03c1f070c2e27),
        f64::from_bits(0xbe155cc84bd94200),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    // Degree-6 minimax even polynomial for sin(y*pi/32)/y generated by Sollya
    // with:
    // > Q = fpminimax(sin(y*pi/32)/y, [|0, 2, 4, 6|], [|D...|], [0, 0.5]);
    //
    // See ./notes/sincosf.sollya
    let sin_p = f_polyeval4(y_sqr, opq_k[0], opq_k[1], opq_k[2], opq_k[3]);
    let sin_y = y * sin_p;
    // Degree-6 minimax even polynomial for cos(y*pi/32) generated by Sollya with:
    // > P = fpminimax(cos(x*pi/32), [|0, 2, 4, 6|], [|1, D...|], [0, 0.5]);
    // Note that cosm1_y = cos(y*pi/32) - 1.
    //
    // See ./notes/sincosf.sollya
    let cosm1_y = y_sqr * f_polyeval3(y_sqr, opq_k[4], opq_k[5], opq_k[6]);

    SinCosf {
        y,
        sin_p,
        sin_k,
        cos_k,
        sin_y,
        cosm1_y,
    }
}

#[inline(always)]
#[allow(unused)]
pub(crate) fn sincosf_eval_fma(x: f64, x_abs: u32) -> SinCosf {
    let argument_reduction = ArgumentReducer { x, x_abs };

    let (y, k) = argument_reduction.reduce_fma();

    let y_sqr = y * y;

    // After range reduction, k = round(x * 32 / pi) and y = (x * 32 / pi) - k.
    // So k is an integer and -0.5 <= y <= 0.5.
    // Then sin(x) = sin((k + y)*pi/32)
    //             = sin(y*pi/32) * cos(k*pi/32) + cos(y*pi/32) * sin(k*pi/32)

    let sin_cos_k = &SIN_COS_K_PI_OVER32.0[((k as u64) & 63) as usize];
    let sin_k = f64::from_bits(sin_cos_k[0]);
    let cos_k = f64::from_bits(sin_cos_k[1]);

    // Degree-6 minimax even polynomial for sin(y*pi/32)/y generated by Sollya
    // with:
    // > Q = fpminimax(sin(y*pi/32)/y, [|0, 2, 4, 6|], [|D...|], [0, 0.5]);
    //
    // See ./notes/sincosf.sollya
    use crate::polyeval::d_polyeval4;
    static OPQ_K: crate::common::Opq<[f64; 7]> = crate::common::Opq([
        f64::from_bits(0x3fb921fb54442d18),
        f64::from_bits(0xbf24abbce625abb1),
        f64::from_bits(0x3e7466bc624f2776),
        f64::from_bits(0xbdb32c3a619d4a7e),
        f64::from_bits(0xbf73bd3cc9be430b),
        f64::from_bits(0x3ed03c1f070c2e27),
        f64::from_bits(0xbe155cc84bd94200),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    let sin_p = d_polyeval4(y_sqr, opq_k[0], opq_k[1], opq_k[2], opq_k[3]);
    let sin_y = y * sin_p;
    // Degree-6 minimax even polynomial for cos(y*pi/32) generated by Sollya with:
    // > P = fpminimax(cos(x*pi/32), [|0, 2, 4, 6|], [|1, D...|], [0, 0.5]);
    // Note that cosm1_y = cos(y*pi/32) - 1.
    //
    // See ./notes/sincosf.sollya
    use crate::polyeval::d_polyeval3;
    let cosm1_y = y_sqr * d_polyeval3(y_sqr, opq_k[4], opq_k[5], opq_k[6]);

    SinCosf {
        y,
        sin_p,
        sin_k,
        cos_k,
        sin_y,
        cosm1_y,
    }
}

#[inline(always)]
pub(crate) fn sincospif_eval(x: f64) -> SinCosf {
    let argument_reduction = ArgumentReducerPi { x };

    let (y, k) = argument_reduction.reduce();

    let y_sqr = y * y;

    // After range reduction, k = round(x * 32 / pi) and y = (x * 32 / pi) - k.
    // So k is an integer and -0.5 <= y <= 0.5.
    // Then sin(x) = sin((k + y)*pi/32)
    //             = sin(y*pi/32) * cos(k*pi/32) + cos(y*pi/32) * sin(k*pi/32)

    let sin_cos_k = &SIN_COS_K_PI_OVER32.0[((k as u64) & 63) as usize];
    let sin_k = f64::from_bits(sin_cos_k[0]);
    let cos_k = f64::from_bits(sin_cos_k[1]);
    static OPQ_K: crate::common::Opq<[f64; 7]> = crate::common::Opq([
        f64::from_bits(0x3fb921fb54442d18),
        f64::from_bits(0xbf24abbce625abb1),
        f64::from_bits(0x3e7466bc624f2776),
        f64::from_bits(0xbdb32c3a619d4a7e),
        f64::from_bits(0xbf73bd3cc9be430b),
        f64::from_bits(0x3ed03c1f070c2e27),
        f64::from_bits(0xbe155cc84bd94200),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    // Degree-6 minimax even polynomial for sin(y*pi/32)/y generated by Sollya
    // with:
    // > Q = fpminimax(sin(y*pi/32)/y, [|0, 2, 4, 6|], [|D...|], [0, 0.5]);
    //
    // See ./notes/sincosf.sollya
    let sin_p = f_polyeval4(y_sqr, opq_k[0], opq_k[1], opq_k[2], opq_k[3]);
    let sin_y = y * sin_p;
    // Degree-6 minimax even polynomial for cos(y*pi/32) generated by Sollya with:
    // > P = fpminimax(cos(x*pi/32), [|0, 2, 4, 6|], [|1, D...|], [0, 0.5]);
    // Note that cosm1_y = cos(y*pi/32) - 1.
    //
    // See ./notes/sincosf.sollya
    let cosm1_y = y_sqr * f_polyeval3(y_sqr, opq_k[4], opq_k[5], opq_k[6]);

    SinCosf {
        y,
        sin_p,
        sin_k,
        cos_k,
        sin_y,
        cosm1_y,
    }
}

#[inline(always)]
#[allow(unused)]
pub(crate) fn sincospif_eval_fma(x: f64) -> SinCosf {
    let argument_reduction = ArgumentReducerPi { x };

    let (y, k) = argument_reduction.reduce_fma();

    let y_sqr = y * y;

    // After range reduction, k = round(x * 32 / pi) and y = (x * 32 / pi) - k.
    // So k is an integer and -0.5 <= y <= 0.5.
    // Then sin(x) = sin((k + y)*pi/32)
    //             = sin(y*pi/32) * cos(k*pi/32) + cos(y*pi/32) * sin(k*pi/32)

    let sin_cos_k = &SIN_COS_K_PI_OVER32.0[((k as u64) & 63) as usize];
    let sin_k = f64::from_bits(sin_cos_k[0]);
    let cos_k = f64::from_bits(sin_cos_k[1]);

    use crate::polyeval::{d_polyeval3, d_polyeval4};
    static OPQ_K: crate::common::Opq<[f64; 7]> = crate::common::Opq([
        f64::from_bits(0x3fb921fb54442d18),
        f64::from_bits(0xbf24abbce625abb1),
        f64::from_bits(0x3e7466bc624f2776),
        f64::from_bits(0xbdb32c3a619d4a7e),
        f64::from_bits(0xbf73bd3cc9be430b),
        f64::from_bits(0x3ed03c1f070c2e27),
        f64::from_bits(0xbe155cc84bd94200),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    // Degree-6 minimax even polynomial for sin(y*pi/32)/y generated by Sollya
    // with:
    // > Q = fpminimax(sin(y*pi/32)/y, [|0, 2, 4, 6|], [|D...|], [0, 0.5]);
    //
    // See ./notes/sincosf.sollya
    let sin_p = d_polyeval4(y_sqr, opq_k[0], opq_k[1], opq_k[2], opq_k[3]);
    let sin_y = y * sin_p;
    // Degree-6 minimax even polynomial for cos(y*pi/32) generated by Sollya with:
    // > P = fpminimax(cos(x*pi/32), [|0, 2, 4, 6|], [|1, D...|], [0, 0.5]);
    // Note that cosm1_y = cos(y*pi/32) - 1.
    //
    // See ./notes/sincosf.sollya
    let cosm1_y = y_sqr * d_polyeval3(y_sqr, opq_k[4], opq_k[5], opq_k[6]);

    SinCosf {
        y,
        sin_p,
        sin_k,
        cos_k,
        sin_y,
        cosm1_y,
    }
}
