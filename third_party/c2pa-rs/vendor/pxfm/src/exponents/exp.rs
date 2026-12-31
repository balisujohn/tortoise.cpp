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
use crate::common::{fmla, pow2i, rintk};
use crate::double_double::DoubleDouble;
use crate::exponents::auxiliary::fast_ldexp;
use crate::exponents::exp_f128::rational128_exp;
use crate::exponents::expf::{ExpfBackend, GenericExpfBackend};

/// Exp for given value for const context.
/// This is simplified version just to make a good approximation on const context.
#[inline]
pub const fn exp(d: f64) -> f64 {
    const EXP_POLY_1_D: f64 = 2f64;
    const EXP_POLY_2_D: f64 = 0.16666666666666674f64;
    const EXP_POLY_3_D: f64 = -0.0027777777777777614f64;
    const EXP_POLY_4_D: f64 = 6.613756613755705e-5f64;
    const EXP_POLY_5_D: f64 = -1.6534391534392554e-6f64;
    const EXP_POLY_6_D: f64 = 4.17535139757361979584e-8f64;

    const L2_U: f64 = 0.693_147_180_559_662_956_511_601_805_686_950_683_593_75;
    const L2_L: f64 = 0.282_352_905_630_315_771_225_884_481_750_134_360_255_254_120_68_e-12;
    const R_LN2: f64 =
        1.442_695_040_888_963_407_359_924_681_001_892_137_426_645_954_152_985_934_135_449_406_931;

    let qf = rintk(d * R_LN2);
    let q = qf as i32;

    let mut r = fmla(qf, -L2_U, d);
    r = fmla(qf, -L2_L, r);

    let f = r * r;
    // Poly for u = r*(exp(r)+1)/(exp(r)-1)
    let mut u = EXP_POLY_6_D;
    u = fmla(u, f, EXP_POLY_5_D);
    u = fmla(u, f, EXP_POLY_4_D);
    u = fmla(u, f, EXP_POLY_3_D);
    u = fmla(u, f, EXP_POLY_2_D);
    u = fmla(u, f, EXP_POLY_1_D);
    let u = 1f64 + 2f64 * r / (u - r);
    let i2 = pow2i(q);
    u * i2
    // if d < -964f64 {
    //     r = 0f64;
    // }
    // if d > 709f64 {
    //     r = f64::INFINITY;
    // }
}

pub(crate) static EXP_REDUCE_T0: crate::common::Al16<[(u64, u64); 64]> = crate::common::Al16([
    (0x0000000000000000, 0x3ff0000000000000),
    (0xbc719083535b085e, 0x3ff02c9a3e778061),
    (0x3c8d73e2a475b466, 0x3ff059b0d3158574),
    (0x3c6186be4bb28500, 0x3ff0874518759bc8),
    (0x3c98a62e4adc610a, 0x3ff0b5586cf9890f),
    (0x3c403a1727c57b52, 0x3ff0e3ec32d3d1a2),
    (0xbc96c51039449b3a, 0x3ff11301d0125b51),
    (0xbc932fbf9af1369e, 0x3ff1429aaea92de0),
    (0xbc819041b9d78a76, 0x3ff172b83c7d517b),
    (0x3c8e5b4c7b4968e4, 0x3ff1a35beb6fcb75),
    (0x3c9e016e00a2643c, 0x3ff1d4873168b9aa),
    (0x3c8dc775814a8494, 0x3ff2063b88628cd6),
    (0x3c99b07eb6c70572, 0x3ff2387a6e756238),
    (0x3c82bd339940e9da, 0x3ff26b4565e27cdd),
    (0x3c8612e8afad1256, 0x3ff29e9df51fdee1),
    (0x3c90024754db41d4, 0x3ff2d285a6e4030b),
    (0x3c86f46ad23182e4, 0x3ff306fe0a31b715),
    (0x3c932721843659a6, 0x3ff33c08b26416ff),
    (0xbc963aeabf42eae2, 0x3ff371a7373aa9cb),
    (0xbc75e436d661f5e2, 0x3ff3a7db34e59ff7),
    (0x3c8ada0911f09ebc, 0x3ff3dea64c123422),
    (0xbc5ef3691c309278, 0x3ff4160a21f72e2a),
    (0x3c489b7a04ef80d0, 0x3ff44e086061892d),
    (0x3c73c1a3b69062f0, 0x3ff486a2b5c13cd0),
    (0x3c7d4397afec42e2, 0x3ff4bfdad5362a27),
    (0xbc94b309d25957e4, 0x3ff4f9b2769d2ca7),
    (0xbc807abe1db13cac, 0x3ff5342b569d4f82),
    (0x3c99bb2c011d93ac, 0x3ff56f4736b527da),
    (0x3c96324c054647ac, 0x3ff5ab07dd485429),
    (0x3c9ba6f93080e65e, 0x3ff5e76f15ad2148),
    (0xbc9383c17e40b496, 0x3ff6247eb03a5585),
    (0xbc9bb60987591c34, 0x3ff6623882552225),
    (0xbc9bdd3413b26456, 0x3ff6a09e667f3bcd),
    (0xbc6bbe3a683c88aa, 0x3ff6dfb23c651a2f),
    (0xbc816e4786887a9a, 0x3ff71f75e8ec5f74),
    (0xbc90245957316dd4, 0x3ff75feb564267c9),
    (0xbc841577ee049930, 0x3ff7a11473eb0187),
    (0x3c705d02ba15797e, 0x3ff7e2f336cf4e62),
    (0xbc9d4c1dd41532d8, 0x3ff82589994cce13),
    (0xbc9fc6f89bd4f6ba, 0x3ff868d99b4492ed),
    (0x3c96e9f156864b26, 0x3ff8ace5422aa0db),
    (0x3c85cc13a2e3976c, 0x3ff8f1ae99157736),
    (0xbc675fc781b57ebc, 0x3ff93737b0cdc5e5),
    (0xbc9d185b7c1b85d0, 0x3ff97d829fde4e50),
    (0x3c7c7c46b071f2be, 0x3ff9c49182a3f090),
    (0xbc9359495d1cd532, 0x3ffa0c667b5de565),
    (0xbc9d2f6edb8d41e2, 0x3ffa5503b23e255d),
    (0x3c90fac90ef7fd32, 0x3ffa9e6b5579fdbf),
    (0x3c97a1cd345dcc82, 0x3ffae89f995ad3ad),
    (0xbc62805e3084d708, 0x3ffb33a2b84f15fb),
    (0xbc75584f7e54ac3a, 0x3ffb7f76f2fb5e47),
    (0x3c823dd07a2d9e84, 0x3ffbcc1e904bc1d2),
    (0x3c811065895048de, 0x3ffc199bdd85529c),
    (0x3c92884dff483cac, 0x3ffc67f12e57d14b),
    (0x3c7503cbd1e949dc, 0x3ffcb720dcef9069),
    (0xbc9cbc3743797a9c, 0x3ffd072d4a07897c),
    (0x3c82ed02d75b3706, 0x3ffd5818dcfba487),
    (0x3c9c2300696db532, 0x3ffda9e603db3285),
    (0xbc91a5cd4f184b5c, 0x3ffdfc97337b9b5f),
    (0x3c839e8980a9cc90, 0x3ffe502ee78b3ff6),
    (0xbc9e9c23179c2894, 0x3ffea4afa2a490da),
    (0x3c9dc7f486a4b6b0, 0x3ffefa1bee615a27),
    (0x3c99d3e12dd8a18a, 0x3fff50765b6e4540),
    (0x3c874853f3a5931e, 0x3fffa7c1819e90d8),
]);

pub(crate) static EXP_REDUCE_T1: crate::common::Al16<[(u64, u64); 64]> = crate::common::Al16([
    (0x0000000000000000, 0x3ff0000000000000),
    (0x3c9ae8e38c59c72a, 0x3ff000b175effdc7),
    (0xbc57b5d0d58ea8f4, 0x3ff00162f3904052),
    (0x3c94115cb6b16a8e, 0x3ff0021478e11ce6),
    (0xbc8d7c96f201bb2e, 0x3ff002c605e2e8cf),
    (0x3c984711d4c35ea0, 0x3ff003779a95f959),
    (0xbc80484245243778, 0x3ff0042936faa3d8),
    (0xbc94b237da2025fa, 0x3ff004dadb113da0),
    (0xbc75e00e62d6b30e, 0x3ff0058c86da1c0a),
    (0x3c9a1d6cedbb9480, 0x3ff0063e3a559473),
    (0xbc94acf197a00142, 0x3ff006eff583fc3d),
    (0xbc6eaf2ea42391a6, 0x3ff007a1b865a8ca),
    (0x3c7da93f90835f76, 0x3ff0085382faef83),
    (0xbc86a79084ab093c, 0x3ff00905554425d4),
    (0x3c986364f8fbe8f8, 0x3ff009b72f41a12b),
    (0xbc882e8e14e3110e, 0x3ff00a6910f3b6fd),
    (0xbc84f6b2a7609f72, 0x3ff00b1afa5abcbf),
    (0xbc7e1a258ea8f71a, 0x3ff00bcceb7707ec),
    (0x3c74362ca5bc26f2, 0x3ff00c7ee448ee02),
    (0x3c9095a56c919d02, 0x3ff00d30e4d0c483),
    (0xbc6406ac4e81a646, 0x3ff00de2ed0ee0f5),
    (0x3c9b5a6902767e08, 0x3ff00e94fd0398e0),
    (0xbc991b2060859320, 0x3ff00f4714af41d3),
    (0x3c8427068ab22306, 0x3ff00ff93412315c),
    (0x3c9c1d0660524e08, 0x3ff010ab5b2cbd11),
    (0xbc9e7bdfb3204be8, 0x3ff0115d89ff3a8b),
    (0x3c8843aa8b9cbbc6, 0x3ff0120fc089ff63),
    (0xbc734104ee7edae8, 0x3ff012c1fecd613b),
    (0xbc72b6aeb6176892, 0x3ff0137444c9b5b5),
    (0x3c7a8cd33b8a1bb2, 0x3ff01426927f5278),
    (0x3c72edc08e5da99a, 0x3ff014d8e7ee8d2f),
    (0x3c857ba2dc7e0c72, 0x3ff0158b4517bb88),
    (0x3c9b61299ab8cdb8, 0x3ff0163da9fb3335),
    (0xbc990565902c5f44, 0x3ff016f0169949ed),
    (0x3c870fc41c5c2d54, 0x3ff017a28af25567),
    (0x3c94b9a6e145d76c, 0x3ff018550706ab62),
    (0xbc7008eff5142bfa, 0x3ff019078ad6a19f),
    (0xbc977669f033c7de, 0x3ff019ba16628de2),
    (0xbc909bb78eeead0a, 0x3ff01a6ca9aac5f3),
    (0x3c9371231477ece6, 0x3ff01b1f44af9f9e),
    (0x3c75e7626621eb5a, 0x3ff01bd1e77170b4),
    (0xbc9bc72b100828a4, 0x3ff01c8491f08f08),
    (0xbc6ce39cbbab8bbe, 0x3ff01d37442d5070),
    (0x3c816996709da2e2, 0x3ff01de9fe280ac8),
    (0xbc8c11f5239bf536, 0x3ff01e9cbfe113ef),
    (0x3c8e1d4eb5edc6b4, 0x3ff01f4f8958c1c6),
    (0xbc9afb99946ee3f0, 0x3ff020025a8f6a35),
    (0xbc98f06d8a148a32, 0x3ff020b533856324),
    (0xbc82bf310fc54eb6, 0x3ff02168143b0281),
    (0xbc9c95a035eb4176, 0x3ff0221afcb09e3e),
    (0xbc9491793e46834c, 0x3ff022cdece68c4f),
    (0xbc73e8d0d9c49090, 0x3ff02380e4dd22ad),
    (0xbc9314aa16278aa4, 0x3ff02433e494b755),
    (0x3c848daf888e9650, 0x3ff024e6ec0da046),
    (0x3c856dc8046821f4, 0x3ff02599fb483385),
    (0x3c945b42356b9d46, 0x3ff0264d1244c719),
    (0xbc7082ef51b61d7e, 0x3ff027003103b10e),
    (0x3c72106ed0920a34, 0x3ff027b357854772),
    (0xbc9fd4cf26ea5d0e, 0x3ff0286685c9e059),
    (0xbc909f8775e78084, 0x3ff02919bbd1d1d8),
    (0x3c564cbba902ca28, 0x3ff029ccf99d720a),
    (0x3c94383ef231d206, 0x3ff02a803f2d170d),
    (0x3c94a47a505b3a46, 0x3ff02b338c811703),
    (0x3c9e471202234680, 0x3ff02be6e199c811),
]);

// sets the exponent of a binary64 number to 0 (subnormal range)
#[inline]
pub(crate) fn to_denormal(x: f64) -> f64 {
    let mut ix = x.to_bits();
    ix &= 0x000fffffffffffff;
    f64::from_bits(ix)
}

// 2^(i/128), i = 0..127, as (lo, hi) double-doubles (generated with mpmath at 400 bits:
// hi = RN(2^(i/128)), lo = RN(2^(i/128) - hi)).
pub(crate) static EXP2_DIV128: crate::common::Al16<[(u64, u64); 128]> = crate::common::Al16([
    (0x0000000000000000, 0x3ff0000000000000),
    (0x3c9b61299ab8cdb7, 0x3ff0163da9fb3335),
    (0xbc719083535b085d, 0x3ff02c9a3e778061),
    (0xbc90a31c1977c96e, 0x3ff04315e86e7f85),
    (0x3c8d73e2a475b465, 0x3ff059b0d3158574),
    (0xbc8c91dfe2b13c27, 0x3ff0706b29ddf6de),
    (0x3c6186be4bb284ff, 0x3ff0874518759bc8),
    (0x3c91487818316136, 0x3ff09e3ecac6f383),
    (0x3c98a62e4adc610b, 0x3ff0b5586cf9890f),
    (0x3c901edc16e24f71, 0x3ff0cc922b7247f7),
    (0x3c403a1727c57b53, 0x3ff0e3ec32d3d1a2),
    (0xbc6b9bedc44ebd7b, 0x3ff0fb66affed31b),
    (0xbc96c51039449b3a, 0x3ff11301d0125b51),
    (0xbc51b514b36ca5c7, 0x3ff12abdc06c31cc),
    (0xbc932fbf9af1369e, 0x3ff1429aaea92de0),
    (0x3c82406ab9eeab0a, 0x3ff15a98c8a58e51),
    (0xbc819041b9d78a76, 0x3ff172b83c7d517b),
    (0xbc911023d1970f6c, 0x3ff18af9388c8dea),
    (0x3c8e5b4c7b4968e4, 0x3ff1a35beb6fcb75),
    (0xbc995386352ef607, 0x3ff1bbe084045cd4),
    (0x3c9e016e00a2643c, 0x3ff1d4873168b9aa),
    (0xbc91df98027bb78c, 0x3ff1ed5022fcd91d),
    (0x3c8dc775814a8495, 0x3ff2063b88628cd6),
    (0x3c82a97e9494a5ee, 0x3ff21f49917ddc96),
    (0x3c99b07eb6c70573, 0x3ff2387a6e756238),
    (0x3c8ac155bef4f4a4, 0x3ff251ce4fb2a63f),
    (0x3c82bd339940e9d9, 0x3ff26b4565e27cdd),
    (0xbc9a4c3a8c3f0d7e, 0x3ff284dfe1f56381),
    (0x3c8612e8afad1255, 0x3ff29e9df51fdee1),
    (0xbc410adcd6381aa4, 0x3ff2b87fd0dad990),
    (0x3c90024754db41d5, 0x3ff2d285a6e4030b),
    (0x3c71ca0f45d52383, 0x3ff2ecafa93e2f56),
    (0x3c86f46ad23182e4, 0x3ff306fe0a31b715),
    (0x3c8a9ce78e18047c, 0x3ff32170fc4cd831),
    (0x3c932721843659a6, 0x3ff33c08b26416ff),
    (0xbc8b5cee5c4e4628, 0x3ff356c55f929ff1),
    (0xbc963aeabf42eae2, 0x3ff371a7373aa9cb),
    (0xbc9e958d3c9904bd, 0x3ff38cae6d05d866),
    (0xbc75e436d661f5e3, 0x3ff3a7db34e59ff7),
    (0xbc9efff8375d29c3, 0x3ff3c32dc313a8e5),
    (0x3c8ada0911f09ebc, 0x3ff3dea64c123422),
    (0xbc97d023f956f9f3, 0x3ff3fa4504ac801c),
    (0xbc5ef3691c309278, 0x3ff4160a21f72e2a),
    (0xbc81c7dde35f7999, 0x3ff431f5d950a897),
    (0x3c489b7a04ef80d0, 0x3ff44e086061892d),
    (0x3c9c944bd1648a76, 0x3ff46a41ed1d0057),
    (0x3c73c1a3b69062f0, 0x3ff486a2b5c13cd0),
    (0x3c99cb62f3d1be56, 0x3ff4a32af0d7d3de),
    (0x3c7d4397afec42e2, 0x3ff4bfdad5362a27),
    (0x3c98ecdbbc6a7833, 0x3ff4dcb299fddd0d),
    (0xbc94b309d25957e3, 0x3ff4f9b2769d2ca7),
    (0xbc8f768569bd93ef, 0x3ff516daa2cf6642),
    (0xbc807abe1db13cad, 0x3ff5342b569d4f82),
    (0xbc8d689cefede59b, 0x3ff551a4ca5d920f),
    (0x3c99bb2c011d93ad, 0x3ff56f4736b527da),
    (0x3c8295e15b9a1de8, 0x3ff58d12d497c7fd),
    (0x3c96324c054647ad, 0x3ff5ab07dd485429),
    (0x3c3c4b1b816986a2, 0x3ff5c9268a5946b7),
    (0x3c9ba6f93080e65e, 0x3ff5e76f15ad2148),
    (0xbc93e2429b56de47, 0x3ff605e1b976dc09),
    (0xbc9383c17e40b497, 0x3ff6247eb03a5585),
    (0xbc8c483c759d8933, 0x3ff6434634ccc320),
    (0xbc9bb60987591c34, 0x3ff6623882552225),
    (0x3c6038ae44f73e65, 0x3ff68155d44ca973),
    (0xbc9bdd3413b26456, 0x3ff6a09e667f3bcd),
    (0xbc72895667ff0b0d, 0x3ff6c012750bdabf),
    (0xbc6bbe3a683c88ab, 0x3ff6dfb23c651a2f),
    (0xbc883c0f25860ef6, 0x3ff6ff7df9519484),
    (0xbc816e4786887a99, 0x3ff71f75e8ec5f74),
    (0xbc90a8d96c65d53c, 0x3ff73f9a48a58174),
    (0xbc90245957316dd3, 0x3ff75feb564267c9),
    (0x3c9866b80a02162d, 0x3ff780694fde5d3f),
    (0xbc841577ee04992f, 0x3ff7a11473eb0187),
    (0x3c9f124cd1164dd6, 0x3ff7c1ed0130c132),
    (0x3c705d02ba15797e, 0x3ff7e2f336cf4e62),
    (0xbc927c86626d972b, 0x3ff80427543e1a12),
    (0xbc9d4c1dd41532d8, 0x3ff82589994cce13),
    (0xbc88d684a341cdfb, 0x3ff8471a4623c7ad),
    (0xbc9fc6f89bd4f6ba, 0x3ff868d99b4492ed),
    (0x3c9994c2f37cb53a, 0x3ff88ac7d98a6699),
    (0x3c96e9f156864b27, 0x3ff8ace5422aa0db),
    (0xbc70d55e32e9e3aa, 0x3ff8cf3216b5448c),
    (0x3c85cc13a2e3976c, 0x3ff8f1ae99157736),
    (0xbc9dd6792e582524, 0x3ff9145b0b91ffc6),
    (0xbc675fc781b57ebc, 0x3ff93737b0cdc5e5),
    (0xbc764b7c96a5f039, 0x3ff95a44cbc8520f),
    (0xbc9d185b7c1b85d1, 0x3ff97d829fde4e50),
    (0xbc9173bd91cee632, 0x3ff9a0f170ca07ba),
    (0x3c7c7c46b071f2be, 0x3ff9c49182a3f090),
    (0x3c7824ca78e64c6e, 0x3ff9e86319e32323),
    (0xbc9359495d1cd533, 0x3ffa0c667b5de565),
    (0x3c96305c7ddc36ab, 0x3ffa309bec4a2d33),
    (0xbc9d2f6edb8d41e1, 0x3ffa5503b23e255d),
    (0x3c9bcb7ecac563c7, 0x3ffa799e1330b358),
    (0x3c90fac90ef7fd31, 0x3ffa9e6b5579fdbf),
    (0xbc8f9234cae76cd0, 0x3ffac36bbfd3f37a),
    (0x3c97a1cd345dcc81, 0x3ffae89f995ad3ad),
    (0xbc9bdef54c80e425, 0x3ffb0e07298db666),
    (0xbc62805e3084d708, 0x3ffb33a2b84f15fb),
    (0xbc9c71dfbbba6de3, 0x3ffb59728de5593a),
    (0xbc75584f7e54ac3b, 0x3ffb7f76f2fb5e47),
    (0xbc9efcd30e54292e, 0x3ffba5b030a1064a),
    (0x3c823dd07a2d9e84, 0x3ffbcc1e904bc1d2),
    (0xbc9efdca3f6b9c73, 0x3ffbf2c25bd71e09),
    (0x3c811065895048dd, 0x3ffc199bdd85529c),
    (0x3c9b4537e083c60a, 0x3ffc40ab5fffd07a),
    (0x3c92884dff483cad, 0x3ffc67f12e57d14b),
    (0x3c71acbc48805c44, 0x3ffc8f6d9406e7b5),
    (0x3c7503cbd1e949db, 0x3ffcb720dcef9069),
    (0xbc8dd83b53829d72, 0x3ffcdf0b555dc3fa),
    (0xbc9cbc3743797a9c, 0x3ffd072d4a07897c),
    (0xbc9d487b719d8578, 0x3ffd2f87080d89f2),
    (0x3c82ed02d75b3707, 0x3ffd5818dcfba487),
    (0xbc911ec18beddfe8, 0x3ffd80e316c98398),
    (0x3c9c2300696db532, 0x3ffda9e603db3285),
    (0x3c92da5778f018c3, 0x3ffdd321f301b460),
    (0xbc91a5cd4f184b5c, 0x3ffdfc97337b9b5f),
    (0xbc97b627817a1496, 0x3ffe264614f5a129),
    (0x3c839e8980a9cc8f, 0x3ffe502ee78b3ff6),
    (0x3c92d522ca0c8de2, 0x3ffe7a51fbc74c83),
    (0xbc9e9c23179c2893, 0x3ffea4afa2a490da),
    (0xbc9c93f3b411ad8c, 0x3ffecf482d8e67f1),
    (0x3c9dc7f486a4b6b0, 0x3ffefa1bee615a27),
    (0x3c93a1a5bf0d8e43, 0x3fff252b376bba97),
    (0x3c99d3e12dd8a18b, 0x3fff50765b6e4540),
    (0xbc9dbb12d006350a, 0x3fff7bfdad9cbe14),
    (0x3c874853f3a5931e, 0x3fffa7c1819e90d8),
    (0x3c62eb74966579e7, 0x3fffd3c22b8f71f1),
]);
// 2^(j/16384), j = 0..127, in the same form.
pub(crate) static EXP2_DIV16384: crate::common::Al16<[(u64, u64); 128]> = crate::common::Al16([
    (0x0000000000000000, 0x3ff0000000000000),
    (0x3c9247426170d232, 0x3ff0002c5cc37da9),
    (0xbc9a4a4d4cad39fe, 0x3ff00058ba01fba0),
    (0xbc69bcb5db05e940, 0x3ff0008517bb7b38),
    (0x3c9ae8e38c59c72a, 0x3ff000b175effdc7),
    (0x3c71b41ae4029256, 0x3ff000ddd49f84a3),
    (0xbc568ddbffb2ac39, 0x3ff0010a33ca1120),
    (0x3c8f2be4da91d517, 0x3ff00136936fa493),
    (0xbc57b5d0d58ea8f4, 0x3ff00162f3904052),
    (0x3c936ad1777e4820, 0x3ff0018f542be5b1),
    (0x3c973c902846716e, 0x3ff001bbb5429606),
    (0x3c93da68462bd1e4, 0x3ff001e816d452a6),
    (0x3c94115cb6b16a8e, 0x3ff0021478e11ce6),
    (0xbc9c65136ca57a55, 0x3ff00240db68f61c),
    (0x3c8e3a2b72b6b281, 0x3ff0026d3e6bdf9b),
    (0xbc9bd5a8a6af3c4e, 0x3ff00299a1e9dabb),
    (0xbc8d7c96f201bb2f, 0x3ff002c605e2e8cf),
    (0x3c773adb24610a97, 0x3ff002f26a570b2d),
    (0xbc8bad1eadef26ec, 0x3ff0031ecf46432b),
    (0x3c7e5a010b2a21bb, 0x3ff0034b34b0921d),
    (0x3c984711d4c35e9f, 0x3ff003779a95f959),
    (0xbc814e3b60b81cf0, 0x3ff003a400f67a35),
    (0xbc7ca6f866b43641, 0x3ff003d067d21605),
    (0xbc8c93d2c4455e69, 0x3ff003fccf28ce1f),
    (0xbc80484245243777, 0x3ff0042936faa3d8),
    (0xbc9de84c01b3ce7e, 0x3ff004559f479886),
    (0x3c804c99b7c49394, 0x3ff00482080fad7d),
    (0x3c6588031e4e2c91, 0x3ff004ae7152e414),
    (0xbc94b237da2025f9, 0x3ff004dadb113da0),
    (0x3c9c7f42e46089ae, 0x3ff00507454abb75),
    (0xbc8c9691b7ee1fa4, 0x3ff00533afff5eeb),
    (0x3c7d2856f102a531, 0x3ff005601b2f2955),
    (0xbc75e00e62d6b30d, 0x3ff0058c86da1c0a),
    (0xbc965c47ad84d3ad, 0x3ff005b8f300385f),
    (0xbc88816ea30c67b1, 0x3ff005e55fa17fa9),
    (0xbc7c5a7b01f01ee2, 0x3ff00611ccbdf33e),
    (0x3c9a1d6cedbb9481, 0x3ff0063e3a559473),
    (0xbc7af1beaa154482, 0x3ff0066aa868649f),
    (0xbc7b3d4ea145624a, 0x3ff0069716f66516),
    (0xbc62ccfaae2c6195, 0x3ff006c385ff972e),
    (0xbc94acf197a00142, 0x3ff006eff583fc3d),
    (0xbc982e255ccf5c5e, 0x3ff0071c65839598),
    (0x3c99aab0f204c611, 0x3ff00748d5fe6494),
    (0xbc97adb9fd057a62, 0x3ff0077546f46a89),
    (0xbc6eaf2ea42391a5, 0x3ff007a1b865a8ca),
    (0xbc57f840735fdac2, 0x3ff007ce2a5220ae),
    (0x3c99908ac09487d4, 0x3ff007fa9cb9d38a),
    (0xbc7df71b39ba5c57, 0x3ff008270f9cc2b5),
    (0x3c7da93f90835f75, 0x3ff0085382faef83),
    (0xbc896b202a136636, 0x3ff0087ff6d45b4b),
    (0xbc95eeea9c36fee1, 0x3ff008ac6b290762),
    (0x3c9a999a080b864c, 0x3ff008d8dff8f51d),
    (0xbc86a79084ab093c, 0x3ff00905554425d4),
    (0xbc9701f4d82da1f4, 0x3ff00931cb0a9adb),
    (0xbc96cee9c84386d4, 0x3ff0095e414c5588),
    (0xbc982bbd427d0f94, 0x3ff0098ab8095731),
    (0x3c986364f8fbe8f8, 0x3ff009b72f41a12b),
    (0xbc90b8c1d564308a, 0x3ff009e3a6f534ce),
    (0xbc9e2a80dba144b9, 0x3ff00a101f24136e),
    (0xbc99af35254710ce, 0x3ff00a3c97ce3e61),
    (0xbc882e8e14e3110e, 0x3ff00a6910f3b6fd),
    (0x3c65cec3098f2c3d, 0x3ff00a958a947e98),
    (0x3c879b63bed45265, 0x3ff00ac204b09688),
    (0x3c82359530ff0f5b, 0x3ff00aee7f480023),
    (0xbc84f6b2a7609f71, 0x3ff00b1afa5abcbf),
    (0x3c89b79786d1ddf6, 0x3ff00b4775e8cdb1),
    (0x3c87bb874058f9e2, 0x3ff00b73f1f23450),
    (0xbc8f95c2a0102204, 0x3ff00ba06e76f1f2),
    (0xbc7e1a258ea8f71b, 0x3ff00bcceb7707ec),
    (0xbc9bd08f23caf94b, 0x3ff00bf968f27795),
    (0xbc886e7d75afaf0f, 0x3ff00c25e6e94242),
    (0xbc975bd36355293c, 0x3ff00c52655b694a),
    (0x3c74362ca5bc26f1, 0x3ff00c7ee448ee02),
    (0x3c887b9689624d11, 0x3ff00cab63b1d1c1),
    (0x3c62d79f5c9a0fef, 0x3ff00cd7e39615dd),
    (0xbc9387d8af807e18, 0x3ff00d0463f5bbac),
    (0x3c9095a56c919d02, 0x3ff00d30e4d0c483),
    (0xbc84be62ddf10c90, 0x3ff00d5d662731ba),
    (0xbc9c8bda0747143f, 0x3ff00d89e7f904a6),
    (0xbc9d28aba6696f5f, 0x3ff00db66a463e9d),
    (0xbc6406ac4e81a645, 0x3ff00de2ed0ee0f5),
    (0xbc5f25c50c021ac3, 0x3ff00e0f7052ed05),
    (0xbc8fdc2ed57bb302, 0x3ff00e3bf4126423),
    (0xbc9ff7ae85f28d07, 0x3ff00e68784d47a5),
    (0x3c9b5a6902767e09, 0x3ff00e94fd0398e0),
    (0xbc8f4222900cf698, 0x3ff00ec18235592d),
    (0xbc91a6266595021d, 0x3ff00eee07e289e0),
    (0xbc9a83a54e508ee1, 0x3ff00f1a8e0b2c50),
    (0xbc991b2060859321, 0x3ff00f4714af41d3),
    (0x3c727c54c4527259, 0x3ff00f739bcecbbf),
    (0x3c91a3e9f128fe7e, 0x3ff00fa02369cb6b),
    (0xbc9e266f4666c6c2, 0x3ff00fccab80422e),
    (0x3c8427068ab22306, 0x3ff00ff93412315c),
    (0xbc9fed7b3daf0069, 0x3ff01025bd1f9a4e),
    (0xbc75ed6e72e06bd5, 0x3ff0105246a87e58),
    (0xbc8df5801c583ae0, 0x3ff0107ed0acded2),
    (0x3c9c1d0660524e08, 0x3ff010ab5b2cbd11),
    (0x3c9541fa5be6c8ea, 0x3ff010d7e6281a6d),
    (0xbc82511642fd11f1, 0x3ff01104719ef83c),
    (0x3c9c2e27c0ec55d0, 0x3ff01130fd9157d3),
    (0xbc9e7bdfb3204be8, 0x3ff0115d89ff3a8b),
    (0xbc9bfb3630e23575, 0x3ff0118a16e8a1b8),
    (0x3c5c8f0299574c2c, 0x3ff011b6a44d8eb1),
    (0x3c99d6c2658c0b32, 0x3ff011e3322e02cd),
    (0x3c8843aa8b9cbbc6, 0x3ff0120fc089ff63),
    (0xbc79d3689c5cbf57, 0x3ff0123c4f6185c9),
    (0x3c6f08e05b34aaa5, 0x3ff01268deb49755),
    (0x3c8bbf1a74301ce3, 0x3ff012956e83355e),
    (0xbc734104ee7edae9, 0x3ff012c1fecd613b),
    (0xbc8f2f2ec2ecbf0b, 0x3ff012ee8f931c42),
    (0x3c930db7e4217d20, 0x3ff0131b20d467c9),
    (0x3c8322a2d4b67324, 0x3ff01347b2914528),
    (0xbc72b6aeb6176892, 0x3ff0137444c9b5b5),
    (0x3c909d5c9c42ada1, 0x3ff013a0d77dbac6),
    (0xbc8aa6f48f1ac0a2, 0x3ff013cd6aad55b3),
    (0x3c874eda36812e75, 0x3ff013f9fe5887d1),
    (0x3c7a8cd33b8a1bb3, 0x3ff01426927f5278),
    (0x3c8f450c0c36cb92, 0x3ff014532721b6fe),
    (0x3c939593aecffe01, 0x3ff0147fbc3fb6ba),
    (0x3c36874128b773ac, 0x3ff014ac51d95303),
    (0x3c72edc08e5da99a, 0x3ff014d8e7ee8d2f),
    (0x3c90726c9abc1510, 0x3ff015057e7f6695),
    (0x3c942585fedbb282, 0x3ff01532158be08c),
    (0x3c568c67d35f48f4, 0x3ff0155ead13fc6b),
    (0x3c857ba2dc7e0c73, 0x3ff0158b4517bb88),
    (0xbc9c6c1a1799b5c1, 0x3ff015b7dd971f3b),
    (0x3c31f854b90f0dd3, 0x3ff015e4769228d9),
    (0x3c962441f88f744e, 0x3ff016111008d9ba),
]);

/// Range reduction shared by the fast paths of exp and expm1.
///
/// With t = round(x * 2^14/log(2)) = 2^14*ie + 2^7*i0 + i1 and dx = x - t*log(2)/2^14,
/// exp(x) = 2^ie * 2^(i0/128) * 2^(i1/16384) * e^dx. Returns t, ie and
/// z = 2^(i0/128 + i1/16384) as a double-double (z.hi in [1, 2), |z.lo| < 2^-51.08).
#[inline(always)]
pub(crate) fn exp_table<B: ExpfBackend>(x: f64, bk: &B) -> (f64, i64, DoubleDouble) {
    const S: f64 = f64::from_bits(0x40d71547652b82fe); // 2^14/log(2)
    // Adding 1.5*2^52 rounds x*S to an integer kept in the low bits (|x*S| < 2^25).
    // Without FMA, x*S is rounded first (by at most 2^-29), so |dx| <= (1/2 + 2^-29) *
    // log(2)/2^14, still inside the interval of the polynomials.
    let kd = bk.fma(x, S, EXP_SHIFT);
    let (ie, z) = exp2_table(kd, bk);
    (kd - EXP_SHIFT, ie, z)
}

/// 1.5*2^52: for |y| < 2^51, y + EXP_SHIFT holds round(y) in its low bits.
pub(crate) const EXP_SHIFT: f64 = f64::from_bits(0x4338000000000000);

/// For kd = k + EXP_SHIFT with an integer |k| < 2^51: 2^(k/2^14) = 2^ie * z, with
/// z = 2^(i0/128 + i1/16384) as a double-double (z.hi in [1, 2), |z.lo| < 2^-51.08,
/// relative error 2^-103), k = 2^14*ie + 128*i0 + i1.
#[inline(always)]
pub(crate) fn exp2_table<B: ExpfBackend>(kd: f64, bk: &B) -> (i64, DoubleDouble) {
    let ki = kd.to_bits();
    let i1 = (ki & 127) as usize;
    let i0 = ((ki >> 7) & 127) as usize;
    let ie = (ki.wrapping_sub(EXP_SHIFT.to_bits()) as i64) >> 14;
    let z = bk.quick_mult(
        DoubleDouble::from_bit_pair(EXP2_DIV128.0[i0]),
        DoubleDouble::from_bit_pair(EXP2_DIV16384.0[i1]),
    );
    (ie, z)
}

/// q ~ e^dx - 1 for dx = x - t*log(2)/2^14, |q| < 2^-15.5, within 2^-66.7 + 2^-68 + 2^-69.
#[inline(always)]
pub(crate) fn exp_poly<B: ExpfBackend>(x: f64, t: f64, bk: &B) -> f64 {
    static OPQ_K: crate::common::Opq<[f64; 3]> = crate::common::Opq([
        f64::from_bits(0x3f062e42fe000000),
        f64::from_bits(0x3d3f473de6af278f),
        f64::from_bits(0x3fc555555555557d),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    // log(2)/2^14 = L2HI + L2LO + O(2^-98.3). L2HI has 28 bits and |t| < 2^25, so
    // t*L2HI and x - t*L2HI are exact, with or without FMA.
    let dx = bk.fma(t, -opq_k[0], x);
    let dx = bk.fma(t, -opq_k[1], dx);
    // e^dx - 1 = dx + dx^2/2 + C3*dx^3 + O(2^-66.7) for |dx| <= log(2)/2^15 (Sollya).
    let r = bk.fma(dx, opq_k[2], 0.5);
    bk.fma(dx * dx, r, dx)
}

/// exp(x) ~ 2^ie * (z.hi + z.hi*q + z.lo).
#[inline(always)]
fn exp_reduce<B: ExpfBackend>(x: f64, bk: &B) -> (DoubleDouble, f64, i64) {
    let (t, ie, z) = exp_table(x, bk);
    (z, exp_poly(x, t, bk), ie)
}

/// The rounding test computes lo = z.hi*q + (z.lo -+ EXP_ERR) with one fma, so
/// EXP_ERR must bound |z.hi + z.hi*q + z.lo - exp(x)/2^ie| plus the rounding of lo:
/// then the two sums z.hi + lo bracket the exact value. In units of 2^-68 (z.hi < 2,
/// |dx| < 2^-15.5, |q| < 2^-15.5, |z.lo| < 2^-51.08 over the tables, |lo| < 2^-14):
/// polynomial 2*2^-66.7 = 4.92; dx (rounding 2^-69, log(2) split 2^25*2^-98.3) times
/// z.hi: 1.03; rounding of q times z.hi: 1.0; z.lo*q, which is left out: 2.64;
/// rounding of lo: 1.0; without FMA, the rounded products z.hi*q (1.0) and t*L2LO
/// (0.13). Tables and their product: 2^-103. Total 11.72, so EXP_ERR = 12*2^-68.
pub(crate) const EXP_ERR: f64 = f64::from_bits(0x3be8000000000000);

#[cold]
#[inline(never)]
fn exp_accurate(x: f64) -> f64 {
    rational128_exp(x).fast_as_f64()
}

/// |x| <= 2^-54, |x| > 708.396 (subnormal results, results near overflow,
/// over/underflow), infinities and NaN.
#[inline(always)]
fn exp_special<B: ExpfBackend>(x: f64, bk: B) -> f64 {
    let ix = x.to_bits();
    let aix = ix & 0x7fff_ffff_ffff_ffff;
    // exp(x) rounds to 1 to nearest for |x| <= 2^-54
    if aix <= 0x3c90000000000000 {
        return 1.0 + x;
    }
    if aix >= 0x7ff0000000000000 {
        if aix > 0x7ff0000000000000 {
            return x + x; // NaN
        }
        return if (ix >> 63) != 0 { 0.0 } else { x };
    }
    if (ix >> 63) == 0 {
        if aix >= 0x40862e42fefa39f0 {
            // x > log(DBL_MAX)
            let z = std::hint::black_box(f64::from_bits(0x7fe0000000000000));
            return z * z;
        }
        // 708.396 < x <= log(DBL_MAX): ie can reach 1024, so scale through the
        // exponent bits; the result stays normal.
        let (z, q, ie) = exp_reduce(x, &bk);
        let ub = z.hi + bk.fma(z.hi, q, z.lo + EXP_ERR);
        let lb = z.hi + bk.fma(z.hi, q, z.lo - EXP_ERR);
        if ub != lb {
            return exp_accurate(x);
        }
        return fast_ldexp(lb, ie as i32);
    }
    if aix >= 0x40874910d52d3052 {
        // x < log(2^-1075): rounds to 0
        return f64::from_bits(0x18000000000000) * f64::from_bits(0x3c80000000000000);
    }
    // log(2^-1075) < x < log(2^-1022): subnormal result. With c = 2^(-1022-ie), which
    // scales to 2^-1022, c + exp(x)/2^ie rounds at the subnormal ulp, and clearing the
    // exponent of the sum leaves the subnormal result. Here ie <= -1022 and
    // exp(x)/2^ie < 2 <= 2c.
    let (z, q, ie) = exp_reduce(x, &bk);
    let c = f64::from_bits(((1 - ie) as u64) << 52);
    let s = DoubleDouble::from_exact_add(c, z.hi);
    // s.lo + lo is rounded within 2^-53*(c*2^-53 + 2^-14): add that to the bound.
    let e = EXP_ERR + f64::from_bits(0x3bc0000000000000) + c * f64::from_bits(0x3950000000000000);
    let ub = s.hi + (s.lo + bk.fma(z.hi, q, z.lo + e));
    let lb = s.hi + (s.lo + bk.fma(z.hi, q, z.lo - e));
    if ub != lb {
        return exp_accurate(x);
    }
    to_denormal(lb)
}

#[inline(always)]
fn exp_gen<B: ExpfBackend>(x: f64, bk: B, special: fn(f64) -> f64) -> f64 {
    let aix = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    // 2^-54 < |x| <= 708.3964185322641, the largest double below log(2^1022): the result
    // is normal and -1022 <= ie <= 1022, so 2^ie is a normal double.
    if aix.wrapping_sub(0x3c90000000000001) >= 0x4086232bdd7abcd2 - 0x3c90000000000000 {
        return special(x);
    }
    let (z, q, ie) = exp_reduce(x, &bk);
    let ub = z.hi + bk.fma(z.hi, q, z.lo + EXP_ERR);
    let lb = z.hi + bk.fma(z.hi, q, z.lo - EXP_ERR);
    if ub != lb {
        return exp_accurate(x);
    }
    lb * f64::from_bits(((ie + 1023) as u64) << 52)
}

#[cold]
#[inline(never)]
fn exp_special_gen(x: f64) -> f64 {
    exp_special(x, GenericExpfBackend {})
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn exp_special_fma(x: f64) -> f64 {
    use crate::exponents::expf::FmaBackend;
    exp_special(x, FmaBackend {})
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn exp_fma_impl(x: f64) -> f64 {
    use crate::exponents::expf::FmaBackend;
    exp_gen(x, FmaBackend {}, |x| unsafe { exp_special_fma(x) })
}

/// Computes exponent
///
/// Correctly rounded (to nearest).
pub fn f_exp(x: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        exp_gen(x, GenericExpfBackend {}, exp_special_gen)
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                exp_fma_impl
            } else {
                fn def_exp(x: f64) -> f64 {
                    exp_gen(x, GenericExpfBackend {}, exp_special_gen)
                }
                def_exp
            }
        });
        unsafe { q(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_test() {
        assert!(
            (exp(0f64) - 1f64).abs() < 1e-8,
            "Invalid result {}",
            exp(0f64)
        );
        assert!(
            (exp(5f64) - 148.4131591025766034211155800405522796f64).abs() < 1e-8,
            "Invalid result {}",
            exp(5f64)
        );
    }

    #[test]
    fn f_exp_test() {
        assert_eq!(f_exp(0.000000014901161193847656), 1.0000000149011614);
        assert_eq!(f_exp(0.), 1.);
        assert_eq!(f_exp(5f64), 148.4131591025766034211155800405522796f64);
        assert_eq!(f_exp(f64::INFINITY), f64::INFINITY);
        assert_eq!(f_exp(f64::NEG_INFINITY), 0.);
        assert!(f_exp(f64::NAN).is_nan());
        for (x_bits, expected) in [
            (0xc086_263f_be0d_7fb7, 0x000a_e3f2_3bc1_40a5),
            (0xc086_27d1_c419_7bd4, 0x0008_f309_8119_3cab),
            (0xc086_28b6_9269_3005, 0x0008_00db_dd17_c3e9),
            (0xc086_2965_e1a6_faa6, 0x0007_58c5_c4f7_4071),
            (0xc086_2a89_e63d_7531, 0x0006_5ed7_41f1_1bae),
            // misrounded by the former CORE-MATH based implementation
            (0x3fe005ae04256bab, 0x3ffa65d89abf3d1f),
            (0xc0002393d5976769, 0x3fc1064b2c103ddb),
            (0x401273c188aa7b14, 0x40593295a96ec6eb),
            (0xbf854511e930898c, 0x3fefab5c6e464e0d),
            (0xc0559f038076039c, 0x3822c0fa76a0e15f),
            (0x3f95a75293a5dcda, 0x3ff05789640bc8ad),
            (0xbf1664716b68a409, 0x3fefff4cde6a0bfb),
            (0x3f76a4d1af9cc989, 0x3ff016b4df3299d7),
            // hardest cases known: 2^-59.25 and 2^-58.6 ulp from a rounding boundary
            (0xc0412d31a20fb38b, 0x3cd5b0bf3244820a),
            (0x3e09e9cbbfd6080b, 0x3ff000000033d398),
            (0xbe04bd46601ae1ef, 0x3fefffffffad0ae7),
            // range limits
            (0x40862e42fefa39ef, 0x7fefffffffffff2a),
            (0x4086232bdd7abcd2, 0x7fcfffffffffff09),
            (0xc086232bdd7abcd2, 0x001000000000007c),
            (0xc0874910d52d3051, 0x0000000000000001),
            (0xc0874910d52d3052, 0x0000000000000000),
        ] {
            let x = f64::from_bits(x_bits);
            assert_eq!(f_exp(x).to_bits(), expected, "x = {x:e}");
            assert_eq!(
                exp_gen(x, GenericExpfBackend {}, exp_special_gen).to_bits(),
                expected,
                "x = {x:e}"
            );
            assert_eq!(
                rational128_exp(x).fast_as_f64().to_bits(),
                expected,
                "x = {x:e}"
            );
        }
        assert_eq!(f_exp(f64::from_bits(0x40862e42fefa39f0)), f64::INFINITY);
    }
}
