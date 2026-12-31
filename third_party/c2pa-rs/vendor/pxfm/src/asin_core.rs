/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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

use crate::common::{Al64, Opq, opaque_consts};
use crate::double_double::DoubleDouble;
use crate::exponents::{ExpfBackend, GenericExpfBackend};

const INV_PI: DoubleDouble = DoubleDouble::new(
    f64::from_bits(0xbc76b01ec5417056),
    core::f64::consts::FRAC_1_PI,
);
const HALF_PI: DoubleDouble = DoubleDouble::new(
    f64::from_bits(0x3c91a62633145c07),
    core::f64::consts::FRAC_PI_2,
);

const PI: DoubleDouble =
    DoubleDouble::new(f64::from_bits(0x3ca1a62633145c07), core::f64::consts::PI);

// p approximates asin(|x|) in the direct reduction or acos(|x|)
// in the half-angle reduction. Keep both parts until final rounding.
// In particular, for x near 1 the small acos result is already in p.
#[inline(always)]
fn restore(x: f64, mut p: DoubleDouble, inverse: bool, cosine: bool) -> DoubleDouble {
    let offset = if cosine {
        if inverse {
            if x.is_sign_positive() {
                return p;
            }
            PI
        } else {
            p.hi = p.hi.copysign(x);
            p.lo *= 1.0f64.copysign(x);
            HALF_PI
        }
    } else if inverse {
        HALF_PI
    } else {
        return p;
    };
    subtract(offset, p)
}

#[inline(always)]
const fn subtract(offset: DoubleDouble, p: DoubleDouble) -> DoubleDouble {
    // The offset is at least as large as |p.hi|, so the subtraction
    // and its residual are exact.
    let s = DoubleDouble::from_exact_sub(offset.hi, p.hi);
    DoubleDouble::new((s.lo + offset.lo) - p.lo, s.hi)
}

// Subdivide each binade of 1 - |x| from 2^-4 to 1 into eight equal
// parts. The final interval is clipped at |x| = 1/32. Use the midpoint
// c and half-width h in x, and interpolate asin(c+t) at 13 Chebyshev
// nodes. To regenerate with mpmath at 300 bits for row j, 0 <= j < 32,
//     h = ldexp(mpf(1), j//8 - 8)
//     c = 1 - (17 + 2*(j%8))*h
//     if j == 31: c, h = mpf(3)/64, mpf(1)/64
//     p = chebyfit(lambda t: asin(c+t), [-h,h], 13)[::-1]
// Store the nearest binary64 and its rounded residual for p[0] and p[1],
// then p[2] through p[12] and c, all as binary64 bits.
#[rustfmt::skip]
static ANGLES: Al64<[[u64; 16]; 32]> = Al64([
    [
        0x3ff344df237486d7, 0xbc8105049112deab, 0x40065359b04f16e0, 0x3c862eb05deb6b80,
        0x40244a6a27d4470c, 0x405358ca17892118, 0x4086cd65922310b0, 0x40be12aeecb610bf,
        0x40f53d2745607ce2, 0x412f6c26ab5ae5eb, 0x416808d12760538e, 0x41a2da6a7e6c5e73,
        0x41de2b3ffefeae2f, 0x4218bd82d0f46271, 0x425461309733d982, 0x3fede00000000000,
    ],
    [
        0x3ff2edf6fac7f5b7, 0x3c9fe586497e8072, 0x400529228e58921b, 0xbc691ee9a45bd1db,
        0x402121fcfc72749a, 0x404d490a0e13bde5, 0x407ee321a6d8396d, 0x40b239d0dd309b2c,
        0x40e7090819eb6be6, 0x411e7e7486536e2e, 0x4154de9f4cd9101c, 0x418d4bb0f34497bd,
        0x41c4f8f7b06d07c8, 0x41feb91f115208f7, 0x4236a4b5f71aa9c5, 0x3feda00000000000,
    ],
    [
        0x3ff29b5b338b7c8d, 0xbc829ee8244e2e71, 0x40042b34f4154d52, 0x3cac80677f0fb74e,
        0x401d6b3dd25d1787, 0x4046ca83ddc31718, 0x4075c055d911c223, 0x40a73a44d9585681,
        0x40da900426b87ab4, 0x410fd0cfdedf7cdf, 0x4143b37255e8c412, 0x417905a097b0f0ac,
        0x41b0351009fbbdba, 0x41e574438505ec44, 0x421c9c9daa7bfcae, 0x3fed600000000000,
    ],
    [
        0x3ff24c6f8f6affb2, 0xbc94d24b56040246, 0x40034fb1a188b093, 0xbca1d9af5d051028,
        0x40199aab48069adb, 0x4042255f6e182993, 0x406fa0c5cfd41386, 0x409ed74ed137cbd9,
        0x40d01a1f8e80a727, 0x41019c2a73e4ce48, 0x4133e9c1c5bfd7ee, 0x416717bbbe939933,
        0x419b507aa72895db, 0x41d07dacad33b54c, 0x42041480321b7017, 0x3fed200000000000,
    ],
    [
        0x3ff200b93cc5a540, 0x3c8dd6dc1bfe865a, 0x40028f8d294ef2f8, 0xbca349f08e2b1686,
        0x401689c4d5134458, 0x403d7308311eb347, 0x40679d21d800b7be, 0x40952fb98fef2bfa,
        0x40c45aa75befa869, 0x40f47af1ac241aa9, 0x41254e7be75861e9, 0x4156bb8358a22f6c,
        0x4188bcd29d0481e2, 0x41bb75ff2cd22efd, 0x41eec331edee871f, 0x3fece00000000000,
    ],
    [
        0x3ff1b7d59dd40ba3, 0xbc99c1b38bc78058, 0x4001e59996ec98dd, 0xbc9eb54c5c7cbd15,
        0x401407c0d5f50950, 0x403848b4b2044df2, 0x406207ed7642430a, 0x408df629573e3edc,
        0x40baa762cd150d79, 0x40e8d556e41af0ab, 0x4117ec1695edf6b7, 0x4147a20f883e724e,
        0x4177d01d661bd3aa, 0x41a8766a7b2e50f3, 0x41d95fa96f7321fc, 0x3feca00000000000,
    ],
    [
        0x3ff1717418520341, 0xbc947b19b599d108, 0x40014def5bbefc93, 0x3cac75f01dd3512b,
        0x4011f2b5a005acba, 0x40344d6bcc36f056, 0x405c124c4d8a40c0, 0x4085b77c68a25bcb,
        0x40b1fce66ea1a113, 0x40df354773c31576, 0x410bfd91c4299d5d, 0x4139bee209a4107f,
        0x4168272465f7c116, 0x4197171a95975c87, 0x41c64c6b8b7093bb, 0x3fec600000000000,
    ],
    [
        0x3ff12d51caa6b58b, 0x3c979d2e90e736b6, 0x4000c58cd1ce256e, 0xbc91df7bc362ecad,
        0x40103268fcbf5247, 0x40312d7427abb684, 0x4056381c00d2fa3c, 0x408015044652c8b0,
        0x40a8ec8eb8a72ba7, 0x40d43a136fce2fdc, 0x4100f8b16c3d6d9a, 0x412d34fe2dcfe923,
        0x4159a1fc939261d2, 0x4186ea6c4d4eb667, 0x41b4b3c7b295a541, 0x3fec200000000000,
    ],
    [
        0x3ff0cadc3d4378b1, 0xbc926855440b2ee0, 0x40001099b22e0f41, 0x3ca3ba379aea5b46,
        0x400c16b96f7dd5ff, 0x402b415a8c78857e, 0x4050126ee7b0167d, 0x4075376a07dd77fe,
        0x409dfb82fc7a842d, 0x40c62fae71476b50, 0x40f0f93ebb0cc0f4, 0x411aa2259d47a333,
        0x41454fe6e242ce76, 0x41717a9bbf43753d, 0x419ccc7576bcd8fc, 0x3febc00000000000,
    ],
    [
        0x3ff04da77ac5c9e5, 0xbc849da952bf9d3e, 0x3ffe850528461832, 0x3c89a24aa995ef6b,
        0x4007a3ec927d5bcc, 0x4024a006910fe840, 0x4045c318019fe33f, 0x4069b5ca45bf1170,
        0x409041807b644796, 0x40b586eb1e95b69a, 0x40dd790bd3fc6a5b, 0x4104b0a3201bb0ec,
        0x412da0b48ba46128, 0x4155b420ff4df0c3, 0x417ffea39d1a1807, 0x3feb400000000000,
    ],
    [
        0x3fefacc258c4aaf9, 0xbc745f9d16a09b89, 0x3ffd2738bd27d00a, 0x3c9c874f28626464,
        0x40043a213ed1496e, 0x40200ce35d3437df, 0x403ea35e1b7e992d, 0x406060fb06f055f2,
        0x4082bdc0bcf5fada, 0x40a674cf2e39b533, 0x40cbd1835b29f0cf, 0x40f1ab6394810236,
        0x4116e4b362364067, 0x413e4efb8657ea58, 0x4164364ca80fba13, 0x3feac00000000000,
    ],
    [
        0x3feec85a7ee191da, 0xbc7d5dc8adfe3b51, 0x3ffbf9e57f7a9be8, 0xbc9d26cd755ed1b7,
        0x40018a628277c572, 0x40198f1e6c68b9cd, 0x4036440b3bd0f0d6, 0x4055bdfa57d50848,
        0x4076b78bd9fcd7eb, 0x4098dae19ab738a5, 0x40bc1d2afbf32af4, 0x40e04e19472752ac,
        0x41034a041cfe1e99, 0x41274b694f30308a, 0x414c5e1befded2e2, 0x3fea400000000000,
    ],
    [
        0x3fedecbd6cf77786, 0x3c7059cf25fd72eb, 0x3ffaf31fa1f3b605, 0xbc8c22606dd3a499,
        0x3ffec327c97cad8c, 0x4014be2f29e44535, 0x40309ddadb3332c8, 0x404ddd57317823db,
        0x406cb5c480dc1181, 0x408ce6b890df70bd, 0x40ae13b47c66f845, 0x40d00c78d0757697,
        0x40f177ada9f0fcdd, 0x411364aff76fe8c1, 0x4135ba3c677691f2, 0x3fe9c00000000000,
    ],
    [
        0x3fed18d55010f295, 0xbc830f9cfbf203d8, 0x3ffa0b9c92b50a72, 0x3c99cde41ba4411a,
        0x3ffb3aa2c72ad2bd, 0x40111be37bdab663, 0x40295d4ebcd713ff, 0x40451cb9f6652886,
        0x4062cb4f2df65e4b, 0x408184eb975ec482, 0x40a0e1da626155a6, 0x40c0aeb403043f7c,
        0x40e0d00f9f1f7299, 0x4101462bdab0fb7d, 0x4121eb75e3b0d625, 0x3fe9400000000000,
    ],
    [
        0x3fec4bbf09e19830, 0x3c71f959f51dad92, 0x3ff93ddddb66efec, 0xbc9153eef333f447,
        0x3ff84b696296cbc6, 0x400c9e4384519b9b, 0x4023bc1269245a86, 0x403e992c80cf3575,
        0x40595cb38046f9d2, 0x40760346dfe9d8c9, 0x4093c01f7cb94320, 0x40b22be3cd10e148,
        0x40d10d0652821409, 0x40f04dae48fdd307, 0x410f7e3dbf980a91, 0x3fe8c00000000000,
    ],
    [
        0x3feb84be172438ef, 0xbc72ff083c66fba7, 0x3ff885a909cf48f6, 0x3c64a074d14203bd,
        0x3ff5d357b9bf47f3, 0x400839c44199b375, 0x401f39727bb4a879, 0x4036a78d34643921,
        0x4051913ba56852e8, 0x406c87909a036708, 0x4087f27b4e15fba2, 0x40a49ca90cc447b5,
        0x40c217f6b2eb8aee, 0x40e02db946b4f477, 0x40fd3c6e1d0731f2, 0x3fe8400000000000,
    ],
    [
        0x3fea645078c6a78c, 0xbc80efc452fa22ae, 0x3ff792ad1b0b22ae, 0xbc793dcfd3cc9537,
        0x3ff2c9d4fe5b169f, 0x40033d2f46bc4d66, 0x401690f300097253, 0x402de0e5bb4a8acb,
        0x4045204af5383879, 0x405f491e5eff1265, 0x4077f1f70d0498fe, 0x4092cacfe5f9b00f,
        0x40ae152433e84f0b, 0x40c8ad45406b23ba, 0x40e4550f2a794168, 0x3fe7800000000000,
    ],
    [
        0x3fe8f3fb14e496b4, 0x3c873d01b84833b2, 0x3ff6805cff4083ea, 0x3c71f1d734f232c6,
        0x3fef4a8c7327a780, 0x3ffd2ca959d5c72e, 0x400e839ddaa6e03d, 0x402218f95873ed18,
        0x4036e60e165766fb, 0x404e58a9c42911f8, 0x4064c884337b664a, 0x407d30acda5753a9,
        0x4094e7d5d35f9ba6, 0x40aea2a07cf0cf5c, 0x40c695acb5f23235, 0x3fe6800000000000,
    ],
    [
        0x3fe7935a501afa78, 0xbc8a585b7d2a71f2, 0x3ff59a2b34dabb07, 0xbc90803ca1441d92,
        0x3fea750aa6216bf4, 0x3ff6c3c1776cae22, 0x400571cf8c3c2a4d, 0x40170da5ae44d696,
        0x402a634ddd199d85, 0x403fa5827d3e4651, 0x40539c72d7db28c2, 0x4068ec3408a81c08,
        0x408026779c110575, 0x409562f064b60a4f, 0x40ac87a800754f57, 0x3fe5800000000000,
    ],
    [
        0x3fe63ffed6d198f6, 0x3c8b5625ef0627b6, 0x3ff4d6591e6bb7b9, 0xbc768155100e87bb,
        0x3fe6a3fee23168c0, 0x3ff230b2ed6ab9aa, 0x3fff1b066a9d26ec, 0x400e9994be1767b4,
        0x401ff86a18f15832, 0x40318220c7a88ac2, 0x4043d05b032c60d4, 0x4056fe1e84c938c1,
        0x406b359b35d545d3, 0x40806f1f04f41bfc, 0x4094046bd2abc7ef, 0x3fe4800000000000,
    ],
    [
        0x3fe4f7fd2bc2fb34, 0xbc8d7c3a91e5f88b, 0x3ff42df6920a61c1, 0xbc9bd22910277e5f,
        0x3fe38f7932320777, 0x3feda8fa12634462, 0x3ff727908f37ce17, 0x400504c5518ecd21,
        0x401430f2ee8a879e, 0x40245a63f101422a, 0x403530fa3bb9f1e9, 0x4046a034748f43ed,
        0x4058a26e8443ff16, 0x406b5bb6bc304d36, 0x407ea878a0907e24, 0x3fe3800000000000,
    ],
    [
        0x3fe3b9c90c43296d, 0xbc776eebb78fe641, 0x3ff39bed2afedefb, 0x3c8d7d2041801099,
        0x3fe107121981c9fb, 0x3fe89a8d6839d086, 0x3ff19d96d6778158, 0x3ffdbae77fee1a07,
        0x400a6afa461f6f9a, 0x4018ab6042257ea5, 0x4027c8492193bb93, 0x40378387e79da04b,
        0x4047b4bc6b0869a8, 0x40585d304a2d1a22, 0x406947e6dfbe2bc0, 0x3fe2800000000000,
    ],
    [
        0x3fe2841ce0862975, 0xbc87ed81c0e02251, 0x3ff31c6a5882c14e, 0x3c93cd1f074e23c8,
        0x3fddd247f6741d80, 0x3fe4b8d4fe274bc4, 0x3feb4cec5e7d3365, 0x3ff58fe056f6fe15,
        0x4001cf7bb1d7d658, 0x400efdf36bdc19d0, 0x401bd06710fdb9fb, 0x40299b5c2a92cca9,
        0x4038095cde96c941, 0x4046fd97b9ad89f0, 0x40563608e9fc8033, 0x3fe1800000000000,
    ],
    [
        0x3fe155e8b2a00052, 0x3c6bb9429fa5e8f6, 0x3ff2ac7fad4f092e, 0x3c9096b22d147d06,
        0x3fda3b45f3e05674, 0x3fe1b0ddee8b78d4, 0x3fe57caa6de89afe, 0x3feff8e4d6dc2a5b,
        0x3ff8a5a1fdfd6af3, 0x40041518516dbe49, 0x4010db26bf7174a4, 0x401d0a429f9b6d6a,
        0x40298038901d25c1, 0x4036cf705899d3c8, 0x40449d9a076bd9ce, 0x3fe0800000000000,
    ],
    [
        0x3fdf3958aecddef4, 0xbc5fc135930a7786, 0x3ff21cfe78a9e62a, 0x3c8bdd2ad3b9d177,
        0x3fd5c35b665d4687, 0x3fdc8cda1320fcd3, 0x3fdebc9642da32b9, 0x3fe52886c9a38c69,
        0x3fed9225c6a05b57, 0x3ff6074596ef80bc, 0x4000d7d2871881c5, 0x400a7851d8a6fb91,
        0x4015310006e3d922, 0x402164343bb21f62, 0x402caab65fdfd68c, 0x3fde000000000000,
    ],
    [
        0x3fdac62fec0b2a92, 0x3c7cb9f9a052f11f, 0x3ff182915c92f066, 0xbc796512e77926e4,
        0x3fd109fbef7deb6e, 0x3fd64562d09aa29b, 0x3fd458e6f03ee040, 0x3fd9dce487771122,
        0x3fdfdf49fcf05729, 0x3fe56733c19a0ea9, 0x3fed311d2c6e01ea, 0x3ff48eeb83ba493a,
        0x3ffd6f6460fb8bc5, 0x400595a9b4a65d2f, 0x400fd492490c0a1f, 0x3fda000000000000,
    ],
    [
        0x3fd675441329986e, 0x3c7d027ed2bb2eda, 0x3ff109cd94386664, 0xbc98263b06fd9a94,
        0x3fca9120cbe5685e, 0x3fd20f18b0be2ac2, 0x3fcba42a20e8ba38, 0x3fd0c2059c616bd9,
        0x3fd2284782bdaa65, 0x3fd66f1d81331e7d, 0x3fdb72880992171e, 0x3fe192963af7f5b4,
        0x3fe6b62d7d127270, 0x3fee2348f99058de, 0x3ff417f9669fc33c, 0x3fd6000000000000,
    ],
    [
        0x3fd23f0523c5dc2b, 0x3c44fc2674a3d6b2, 0x3ff0ac4aa5195bf3, 0xbc9138e064aad100,
        0x3fc45e49457b8d60, 0x3fce5c6183ac4588, 0x3fc2f693e7e09903, 0x3fc6f1adb5c87d22,
        0x3fc57e4eb11027c1, 0x3fc92541fd9666ed, 0x3fcb7bc4024b191b, 0x3fd0493945b17bbf,
        0x3fd311184fe43edc, 0x3fd730e55b9df073, 0x3fdc287353bf7022, 0x3fd2000000000000,
    ],
    [
        0x3fcc3a6f13aae84b, 0xbc67739d10fe8bc1, 0x3ff065a9d98132e6, 0xbc95498110e72178,
        0x3fbe231717821274, 0x3fca6c69045eb07f, 0x3fb9ba2404c9cc05, 0x3fc0a0269f021884,
        0x3fb9de9c0e523291, 0x3fbe206b6fb6b30e, 0x3fbcb6a80f24bc50, 0x3fc0438979de2397,
        0x3fc113067155cfab, 0x3fc36e75247029a3, 0x3fc5746ffd181e89, 0x3fcc000000000000,
    ],
    [
        0x3fc41510cb011423, 0xbc515d675180eda8, 0x3ff032ef3f5dc32c, 0x3c6b9f124bcf8ca3,
        0x3fb4c163be9c863e, 0x3fc7cd1cbdad651a, 0x3fb09f2314e3cd57, 0x3fb9af235aa45916,
        0x3fae839f4c62b05d, 0x3fb382bb009ce2b6, 0x3fae43495773f52a, 0x3fb1a63e3b512748,
        0x3fafab67b8319d5c, 0x3fb1c3358ff63d83, 0x3fb151d52c9f8317, 0x3fc4000000000000,
    ],
    [
        0x3fb809092913e52e, 0x3c3cf6b1f9befb16, 0x3ff0121e99650547, 0xbc9ef575eb094408,
        0x3fa851e62bfa7b80, 0x3fc631588e23b648, 0x3fa2ac723cfd763c, 0x3fb5630c74c10c48,
        0x3fa01db090c54f6d, 0x3fac14e6ba602cb4, 0x3f9d89487d28ad6a, 0x3fa59bc64e303695,
        0x3f9c23748ca8dc9a, 0x3fa267813a3bfcaa, 0x3f9bab4259e0ccce, 0x3fb8000000000000,
    ],
    [
        0x3fa8024091fdb0a9, 0x3c380650020adbca, 0x3ff00481e6e44059, 0x3c903acae7462de9,
        0x3f98144e465df560, 0x3fc58b94d7a886de, 0x3f922a6a630e08e8, 0x3fb3bb6b206050e3,
        0x3f8e8b0bf3a8df89, 0x3fa81b24666a90b0, 0x3f8b0a02677e125c, 0x3fa0f88bcaad39b4,
        0x3f88b10799909e3d, 0x3f9a113073d99aee, 0x3f870c2964fef29c, 0x3fa8000000000000,
    ],
]);

// Fold pi/2 ± the constant term into the table at compile time.
// This saves a compensated subtraction per call to acos or acospi.
static ACOS_CENTERS: Al64<[[DoubleDouble; 2]; 32]> = {
    let mut centers = [[DoubleDouble::new(0.0, 0.0); 2]; 32];
    let mut i = 0;
    while i < centers.len() {
        let hi = f64::from_bits(ANGLES.0[i][0]);
        let lo = f64::from_bits(ANGLES.0[i][1]);
        centers[i] = [
            subtract(HALF_PI, DoubleDouble::new(lo, hi)),
            subtract(HALF_PI, DoubleDouble::new(-lo, -hi)),
        ];
        i += 1;
    }
    Al64(centers)
};

// Let G(z) = asin(sqrt(z))/sqrt(z), with G(0) = 1. Interpolate G at
// 12 Chebyshev nodes on [0, 1/32]. Store the coefficients of degree
// 1 through 11 in ascending order. The constant rounds to one.
static TAIL: Opq<[u64; 11]> = Opq([
    0x3fc5555555555555,
    0x3fb3333333333333,
    0x3fa6db6db6db6db8,
    0x3f9f1c71c71c6f7b,
    0x3f96e8ba2e8d4402,
    0x3f91c4ec4e09714d,
    0x3f8c999a086888cb,
    0x3f87a862aace2d8d,
    0x3f8400b828954ce9,
    0x3f80f3ead6fd8b18,
    0x3f81b39cb548600b,
]);

// Interpolate the same G at 23 nodes on [0, 1/4] for the second pass.
// Each pair holds the residual and high part, in that order.
static ACCURATE: [(u64, u64); 23] = [
    (0x39f94ceac70f8f9a, 0x3ff0000000000000),
    (0x3c65555552110623, 0x3fc5555555555555),
    (0x3c4999bd7eb24bd4, 0x3fb3333333333333),
    (0xbc329780d77c0ed8, 0x3fa6db6db6db6db7),
    (0xbc27184f205c9884, 0x3f9f1c71c71c71c8),
    (0x3c37e54636ee1513, 0x3f96e8ba2e8ba2a8),
    (0x3c3144cd5daf6265, 0x3f91c4ec4ec4fb96),
    (0x3c22a54521ebd771, 0x3f8c999999947577),
    (0xbc1f5a371754a2a1, 0x3f87a878791bbcbe),
    (0x3c2462d12d26ddeb, 0x3f83fde4fe1bd7f0),
    (0x3c20d0db9ceb3541, 0x3f812ef4edea0f63),
    (0xbc19dc4ee5085056, 0x3f7df39c5fc24342),
    (0x3bfdf93e69a0571d, 0x3f7a69e23c208e2a),
    (0xbc1ebf8fbe0f6cbf, 0x3f7774f8fe6c13ac),
    (0xbc008765cc5b01e0, 0x3f75831ce87ee21c),
    (0xbc028912e51dad9e, 0x3f70ae352d9a1a9e),
    (0xbc188c5309bf48ae, 0x3f7cc5c90bb85ddb),
    (0x3c19ff389a770806, 0xbf7a928e311c56be),
    (0x3c336e89d52bdfb9, 0x3fa117fc4c357996),
    (0xbc3613920a504127, 0xbfaf33a5d638eab6),
    (0xbc30692abfd3514b, 0x3fba01db483d950b),
    (0x3c5b61d172e04760, 0xbfb84c06fd61fbc0),
    (0x3c3f30b8590c44cd, 0x3faacc4bcd1ac800),
];

// From G(z) = integral_0^1 (1-zu^2)^(-1/2) du, the Chebyshev error on
// [0,b] with n nodes is at most
//   2 (b/4)^n binom(2n,n) / (4^n (2n+1) (1-b)^(n+1/2)).
// This gives < 2^-88 in both tables. In the second pass all coefficients
// are < 2 in magnitude, z <= 1/4, and the full two-sum handles cancellation
// in the high-degree terms. Even allowing 256 units of 2^-106 per step,
// the evaluation, square root correction and reconstruction fit comfortably
// inside the relative 2^-82 interval. The half-angle subtraction loses
// at most a factor of two in the error of its subtrahend.
#[cold]
#[inline(never)]
fn refine(x: f64, scaled: bool, cosine: bool) -> f64 {
    let a = x.abs();
    let inverse = a > 0.5;
    let (z, h) = if inverse {
        let t = (1.0 - a) * 0.5;
        let s = t.sqrt();
        let v = DoubleDouble::from_exact_mult(s, s);
        let e = (t - v.hi) - v.lo;
        (DoubleDouble::new(0.0, t), DoubleDouble::new(e / s, 2.0 * s))
    } else {
        (
            DoubleDouble::from_exact_mult(a, a),
            DoubleDouble::new(0.0, a),
        )
    };
    let mut v = DoubleDouble::from_bit_pair(ACCURATE[22]);
    for &coeff in ACCURATE[..22].iter().rev() {
        let r = DoubleDouble::quick_mult(v, z);
        let t = DoubleDouble::from_full_exact_add(r.hi, f64::from_bits(coeff.1));
        v = DoubleDouble::new((r.lo + t.lo) + f64::from_bits(coeff.0), t.hi);
    }
    let mut p = restore(x, DoubleDouble::quick_mult(h, v), inverse, cosine);
    if scaled {
        p = DoubleDouble::quick_mult(p, INV_PI);
    }
    let e = p.hi * f64::from_bits(0x3ad0_0000_0000_0000); // 2^-82
    let l = p.hi + (p.lo - e);
    let u = p.hi + (p.lo + e);
    if l == u {
        return if cosine { l } else { l.copysign(x) };
    }
    // Compare the input with the sine or cosine of the exact midpoint.
    if cosine {
        crate::tangent::acos_round(x, l, scaled)
    } else {
        crate::tangent::asin_round(a, l, scaled).copysign(x)
    }
}

// The degree-ten tail is common to both reductions.
#[inline(always)]
fn tail<B: ExpfBackend>(t: f64, k: &[u64], b: &B) -> f64 {
    let c = |i: usize| f64::from_bits(k[i]);
    let t2 = t * t;
    let t4 = t2 * t2;
    let p0 = b.fma(t, c(1), c(0));
    let p1 = b.fma(t, c(3), c(2));
    let p2 = b.fma(t, c(5), c(4));
    let p3 = b.fma(t, c(7), c(6));
    let p4 = b.fma(t, c(9), c(8));
    let f0 = b.fma(t2, p1, p0);
    let f1 = b.fma(t2, p3, p2);
    let f2 = b.fma(t2, c(10), p4);
    b.fma(t4, b.fma(t4, f2, f1), f0)
}

// With u = 2^-53, enclose the error of the nonlinear correction by
// 16u times its magnitude. In ANGLES the terms past the quadratic
// have absolute sum < 0.115 times that term over each interval. The
// quadratic sees at most 7 roundings, the rest at most 22 each, even
// with separate multiplies and adds. In TAIL the corresponding ratio
// after the cubic is < 0.015. This leaves room for the final low-part
// addition and for rounding the endpoint correction. The constant
// part of each bound covers interpolation and second-order errors.
//
// With FMA, the middle intervals need just 8u. For P(t) = sum a_i t^i
// evaluated by tail, count roundings along each coefficient's path,
// including formation of t^2 and t^4. With R = h + 2^-54 and weights
// w = [3,3,4,4,7,7,8,8,10,10,10], every row satisfies
//   sum (w_i |a_i| + |a_i - exact_i|/u) R^i < 4.33 (2 a_0 - P(R)).
// The right-hand factor in parentheses bounds P(t) from below.
// Allow another 3u for t^2, the low-part FMA and the interval endpoints.
const ROUNDING: f64 = f64::from_bits(0x3ce0_0000_0000_0000); // 2^-49

#[inline(always)]
fn middle<B: ExpfBackend>(x: f64, b: &B, cosine: bool) -> (DoubleDouble, f64) {
    let a = x.abs();
    // The exponent and three leading fraction bits number the bins.
    // At 1/16 the exponent field is 1019, so add eight modulo 32.
    let index = (((1.0 - a).to_bits() >> 49) as usize + 8) & 31;
    let k = &ANGLES.0[index];
    let c = |i: usize| f64::from_bits(k[i]);
    let t = a - c(15);
    let t2 = t * t;
    let f = tail(t, &k[4..15], b);

    // For acos(x) = pi/2 - sign(x) asin(a), keep the same tail
    // polynomial in t. Apply -sign(x) to both t and t^2 outside it.
    let (p, linear, quadratic) = if cosine {
        let p = ACOS_CENTERS.0[index][x.is_sign_negative() as usize];
        (p, c(15).copysign(x) - x, t2.copysign(-x))
    } else {
        (DoubleDouble::new(c(1), c(0)), t, t2)
    };
    // The center and a are within a factor of two, as are the constant
    // term and g, so both subtractions in the reduction are exact.
    let g = if B::HAS_FMA {
        let g = b.fma(linear, c(2), p.hi);
        let low = b.fma(linear, c(2), p.hi - g);
        DoubleDouble::new(low + b.fma(linear, c(3), p.lo), g)
    } else {
        let h = b.exact_mult(linear, c(2));
        let g = DoubleDouble::from_exact_add(p.hi, h.hi);
        DoubleDouble::new((g.lo + h.lo) + b.fma(linear, c(3), p.lo), g.hi)
    };
    let l = b.fma(quadratic, f, g.lo);
    // The series for asin' is bounded coefficientwise by 1/(1-x).
    // Thus |asin^(13)|/13! <= (1-c-h)^-13/13. Since h/(1-c-h)
    // <= 1/16, the interpolation error is <= (2/13) * 2^-65.
    // Allow 2^-66, including any small overhang from rounding 1-a.
    let e = b.fma(
        t2 * f,
        if B::HAS_FMA { ROUNDING * 0.5 } else { ROUNDING },
        f64::from_bits(0x3bd0_0000_0000_0000),
    );
    (DoubleDouble::new(l, g.hi), e)
}

// 2 sqrt(t) G(t) for acos near +-1. Near +1 it is the result: no larger
// constant follows, so the bound of [ends] would often straddle a midpoint.
// Add the leading coefficient last and fuse h + h*w, w = G(t) - 1, to keep
// its low part. Returns the quantity ROUNDING applies to, and the value.
//
// With t <= 1/32 the terms past c(0) are < 0.015 of the sum, so w has
// < 2.7u: the last addition, the product by t, u/2 in c(0) and < 0.2u from
// the other terms. Everything else is second order. Enclose this with 3u.
#[inline(always)]
fn near_one<B: ExpfBackend>(t: f64, k: &[u64; 11], b: &B) -> (f64, DoubleDouble) {
    let c = |i: usize| f64::from_bits(k[i]);
    let s = t.sqrt();
    let h = 2.0 * s;
    let t2 = t * t;
    let t4 = t2 * t2;
    let p0 = b.fma(t, c(2), c(1));
    let p1 = b.fma(t, c(4), c(3));
    let p2 = b.fma(t, c(6), c(5));
    let p3 = b.fma(t, c(8), c(7));
    let p4 = b.fma(t, c(10), c(9));
    let f0 = b.fma(t2, p1, p0);
    let f1 = b.fma(t2, p3, p2);
    let f = b.fma(t4, b.fma(t4, p4, f1), f0);
    let w = t * b.fma(t, f, c(0));
    let hi = b.fma(h, w, h);
    let r = b.fma(-s, s, t) / s;
    let lo = b.fma(h, w, h - hi) + b.fma(r, w, r);
    (h * w * 0.1875, DoubleDouble::new(lo, hi))
}

#[inline(always)]
fn ends<B: ExpfBackend>(x: f64, b: &B, cosine: bool) -> (DoubleDouble, f64) {
    let a = x.abs();
    // asin(a) = a G(a^2) or pi/2 - 2 sqrt(t) G(t) with t=(1-a)/2.
    // Near one, 1-a is exact and the square root needs its low part.
    let inverse = a > 0.5;
    let t = if inverse { (1.0 - a) * 0.5 } else { a * a };
    let k = opaque_consts(&TAIL);
    let (q, r) = if B::HAS_FMA && cosine && inverse {
        near_one(t, k, b)
    } else if inverse {
        let f = tail(t, k, b);
        let s = t.sqrt();
        let e = if B::HAS_FMA {
            b.fma(-s, s, t)
        } else {
            let v = b.exact_mult(s, s);
            (t - v.hi) - v.lo
        };
        // 2 sqrt(t) = 2s + (t-s^2)/s up to second-order terms.
        let h = 2.0 * s;
        let q = h * t * f;
        (q, DoubleDouble::new(q + e / s, h))
    } else {
        let q = a * t * tail(t, k, b);
        (q, DoubleDouble::new(q, a))
    };
    let r = restore(x, r, inverse, cosine);
    let e = b.fma(q, ROUNDING, r.hi * f64::from_bits(0x3ae0_0000_0000_0000));
    (r, e)
}

#[inline(always)]
fn evaluate<B: ExpfBackend>(x: f64, scaled: bool, cosine: bool, b: &B) -> f64 {
    const FIRST: u64 = 0x3fa0_0000_0000_0000; // 1/32
    const LAST: u64 = 0x3fee_0000_0000_0000; // 15/16
    let a = x.abs();
    let (p, err) = if a.to_bits().wrapping_sub(FIRST) < LAST - FIRST {
        middle(x, b, cosine)
    } else {
        ends(x, b, cosine)
    };
    // Scale the two parts together. Half the unscaled error covers the
    // original bound divided by pi and roundoff in the cross products.
    let (p, e) = if scaled {
        (b.quick_mult(p, INV_PI), err * 0.5)
    } else {
        (p, err)
    };
    let lo = p.hi + (p.lo - e);
    let hi = p.hi + (p.lo + e);
    if lo == hi {
        return if cosine { lo } else { lo.copysign(x) };
    }
    refine(x, scaled, cosine)
}

// For 2^-54 <= |x| < 2^-26 use x/pi + x^3/(6 pi). The cubic term is below
// 2^-54 |x|/pi and the next one below 2^-107 |x|/pi. The low part then sees
// only errors below 2^-104 |x|/pi, enclosed here with 2^-100. When both ends
// agree hi + lo equals them, so the result need not wait for the test.
#[inline(always)]
fn asinpi_small(x: f64) -> Option<f64> {
    const CUBIC: f64 = f64::from_bits(0x3fab_2995_e7b7_b604); // 1/(6 pi)
    let b = &GenericExpfBackend {};
    let v = b.exact_mult(x, INV_PI.hi);
    let lo = b.fma(x, b.fma(x * x, CUBIC, INV_PI.lo), v.lo);
    let e = v.hi * f64::from_bits(0x39b0_0000_0000_0000); // 2^-100
    (v.hi + (lo - e) == v.hi + (lo + e)).then_some(v.hi + lo)
}

#[inline(always)]
pub(crate) fn asin_impl<const SCALED: bool>(x: f64) -> f64 {
    let u = x.abs().to_bits();
    // Below 2^-26, asin(x) differs from x by less than half a step.
    // Below 2^-54 the scaled result rounds exactly as x/pi, even for
    // subnormal inputs. Use integer arithmetic to avoid double rounding.
    let small = if SCALED {
        0x3c90_0000_0000_0000
    } else {
        0x3e50_0000_0000_0000
    };
    const ONE: u64 = 1.0f64.to_bits();
    if u.wrapping_sub(small) >= ONE - small {
        if u >= ONE {
            if u == ONE {
                return (if SCALED { 0.5 } else { HALF_PI.hi }).copysign(x);
            }
            return if x.is_nan() { x + x } else { f64::NAN };
        }
        return if SCALED {
            crate::tangent::inv_pi_tiny(u).copysign(x)
        } else {
            x
        };
    }
    if SCALED && GenericExpfBackend::HAS_FMA && u < 0x3e50_0000_0000_0000 {
        if let Some(y) = asinpi_small(x) {
            return y;
        }
    }
    dispatch::<false>(x, SCALED)
}

#[inline(always)]
pub(crate) fn acos_impl<const SCALED: bool>(x: f64) -> f64 {
    const SMALL: u64 = 0x3c80_0000_0000_0000; // 2^-55
    const ONE: u64 = 1.0f64.to_bits();
    let u = x.abs().to_bits();
    if u.wrapping_sub(SMALL) >= ONE - SMALL {
        // At |x| < 2^-55 the change in angle plus |HALF_PI.lo| is
        // below 2^-53. In units of pi the change is below 2^-55,
        // half the smaller spacing at 0.5.
        if u < SMALL {
            return if SCALED { 0.5 } else { HALF_PI.hi };
        }
        return if x == 1.0 {
            0.0
        } else if x == -1.0 {
            if SCALED { 1.0 } else { PI.hi }
        } else {
            f64::NAN
        };
    }
    dispatch::<true>(x, SCALED)
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn fused<const COSINE: bool>(x: f64, scaled: bool) -> f64 {
    evaluate(x, scaled, COSINE, &crate::exponents::FmaBackend {})
}

#[inline(always)]
fn dispatch<const COSINE: bool>(x: f64, scaled: bool) -> f64 {
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    )))]
    {
        evaluate(x, scaled, COSINE, &GenericExpfBackend {})
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        static ASIN: OnceLock<unsafe fn(f64, bool) -> f64> = OnceLock::new();
        static ACOS: OnceLock<unsafe fn(f64, bool) -> f64> = OnceLock::new();
        let executor = if COSINE { &ACOS } else { &ASIN };
        let q = executor.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                fused::<COSINE>
            } else {
                |x, scaled| evaluate(x, scaled, COSINE, &GenericExpfBackend {})
            }
        });
        // SAFETY: The FMA implementation is selected only after checking both features.
        unsafe { q(x, scaled) }
    }
}

#[cfg(test)]
mod tests {
    use super::refine;
    use crate::tangent::{acos_round, asin_round};
    use crate::{f_acos, f_acospi, f_asin, f_asinpi};

    #[test]
    fn special_values() {
        for x in [0.0f64, -0.0] {
            assert_eq!(f_asin(x).to_bits(), x.to_bits());
            assert_eq!(f_asinpi(x).to_bits(), x.to_bits());
            assert_eq!(f_acos(x), core::f64::consts::FRAC_PI_2);
            assert_eq!(f_acospi(x), 0.5);
        }
        assert_eq!(f_acos(1.0).to_bits(), 0);
        assert_eq!(f_acospi(1.0).to_bits(), 0);
        assert_eq!(f_acos(-1.0), core::f64::consts::PI);
        assert_eq!(f_acospi(-1.0), 1.0);
        for x in [1.0, -1.0] {
            assert_eq!(f_asin(x), x * core::f64::consts::FRAC_PI_2);
            assert_eq!(f_asinpi(x), x * 0.5);
        }
        for x in [
            f64::from_bits(1.0f64.to_bits() + 1),
            f64::INFINITY,
            f64::NAN,
            f64::from_bits(0x7ff0_0000_0000_0001),
        ] {
            for a in [x, -x] {
                assert!(f_asin(a).is_nan());
                assert!(f_asinpi(a).is_nan());
                assert!(f_acos(a).is_nan());
                assert!(f_acospi(a).is_nan());
            }
        }
    }

    #[test]
    fn rounding_boundaries() {
        // MPFR at 53 bits with binary64 subnormal rounding. Each row
        // holds |x|, asin(|x|), asin(|x|)/pi. Include the tiny inputs
        // that previously rounded incorrectly and close midpoints.
        for (u, rad, scaled) in [
            (0x0000000000000001, 0x0000000000000001, 0x0000000000000000),
            (0x0000000000000002, 0x0000000000000002, 0x0000000000000001),
            (0x00059af9a1194efe, 0x00059af9a1194efe, 0x0001c8c44abbe082),
            (0x00259af9a1194efe, 0x00259af9a1194efe, 0x000dc120cc5ca545),
            (0x3c8fffffffffffff, 0x3c8fffffffffffff, 0x3c745f306dc9c882),
            (0x3c90000000000000, 0x3c90000000000000, 0x3c745f306dc9c883),
            (0x3cc6bf137c2d4708, 0x3cc6bf137c2d4708, 0x3cacf62bb838ec59),
            (0x3d4d57c381f54243, 0x3d4d57c381f54243, 0x3d32ae2325f45589),
            (0x3e1a9aee69418f0c, 0x3e1a9aee69418f0c, 0x3e00eff9393e91df),
            (0x3e27718543a5606a, 0x3e27718543a5606a, 0x3e0dd95f913d2d23),
            (0x3e57137449123ef6, 0x3e57137449123ef7, 0x3e3d619ab67d1407),
            (0x3f9fffffffffffff, 0x3fa000aabde0b9c8, 0x3f846009d2eee444),
            (0x3fa0000000000000, 0x3fa000aabde0b9c8, 0x3f846009d2eee445),
            (0x3fcdcfeff7aa3321, 0x3fce16adcaf89f73, 0x3fb327ad7c0da12d),
            (0x3fd040591eb0512a, 0x3fd06e6822a6710f, 0x3fb4ebc371958fd7),
            (0x3fe461fdd291031f, 0x3fe618fde4f7dec0, 0x3fcc22b4a44ff59c),
            (0x3fe9fef702e951c4, 0x3fee57bed9a9ec3e, 0x3fd35119b258e1f8),
            (0x3fedffffffffffff, 0x3ff3722d2feb24c6, 0x3fd8c269442913c4),
            (0x3fee000000000000, 0x3ff3722d2feb24c8, 0x3fd8c269442913c6),
            (0x3fefffffffffffff, 0x3ff921fb50442d18, 0x3fdffffffae833e5),
        ] {
            let a = f64::from_bits(u);
            for sign in [0, 1 << 63] {
                let x = f64::from_bits(u | sign);
                assert_eq!(f_asin(x).to_bits(), rad | sign, "asin({x:e})");
                assert_eq!(f_asinpi(x).to_bits(), scaled | sign, "asinpi({x:e})");
            }
            if u >= 0x3c90_0000_0000_0000 {
                for (pi, expected) in [(false, rad), (true, scaled)] {
                    assert_eq!(refine(a, pi, false).to_bits(), expected);
                    for lower in [expected - 1, expected] {
                        assert_eq!(asin_round(a, f64::from_bits(lower), pi).to_bits(), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn cosine_rounding_boundaries() {
        // MPFR at 53 bits. Include the first transitions on either side
        // of zero, close midpoints in each reduction and neighbors of ±1.
        for (u, rad, scaled) in [
            (0x3ca8d313198a2e03, 0x3ff921fb54442d18, 0x3fdfffffffffffff),
            (0x3ca8d313198a2e04, 0x3ff921fb54442d17, 0x3fdfffffffffffff),
            (0xbc8cb3b399d747f2, 0x3ff921fb54442d18, 0x3fe0000000000000),
            (0xbc8cb3b399d747f3, 0x3ff921fb54442d19, 0x3fe0000000000000),
            (0x3c9921fb54442d18, 0x3ff921fb54442d18, 0x3fe0000000000000),
            (0x3c9921fb54442d19, 0x3ff921fb54442d18, 0x3fdfffffffffffff),
            (0xbca921fb54442d18, 0x3ff921fb54442d19, 0x3fe0000000000000),
            (0xbca921fb54442d19, 0x3ff921fb54442d19, 0x3fe0000000000001),
            (0x3ce6c6cbc45dc8de, 0x3ff921fb54442d0d, 0x3fdffffffffffff1),
            (0xbcf6c6cbc45dc8de, 0x3ff921fb54442d2f, 0x3fe000000000000f),
            (0x3f9fa0afc95bbb7d, 0x3ff8a3736e532aca, 0x3fdf5ee55ab18ac3),
            (0x3fea12c237680f2d, 0x3fe3ca2cffdb16b7, 0x3fc932749152e731),
            (0x3feee7341ffe2396, 0x3fd0ce22c401d22a, 0x3fb565a641269a8f),
            (0x3f88db4b51fa727d, 0x3ff8f0446da1ee82, 0x3fdfc0b39b41f98e),
            (0x3fca1d8cab8a3e12, 0x3ff5d860f8eb102f, 0x3fdbd07015f44752),
            (0x3feebf2f59a521c6, 0x3fd1f86499bb09c8, 0x3fb6e166f9f72eef),
            (0xbf9f83e15136db29, 0x3ff9a00ff24cea61, 0x3fe05043eeca1e8e),
            (0xbfe95c7cef0a79df, 0x4003e2d5cd192f84, 0x3fe951da46c6c394),
            (0xbfeff0fefc254249, 0x4008a602cfb40d94, 0x3fef6227cf7c8ab5),
            (0xbf8d5bc911bb072b, 0x3ff95cb36a3683f1, 0x3fe02561b91633f3),
            (0xbfeb21e0c6341d0c, 0x4004a988d7c34d7d, 0x3fea4ed8349748b7),
            (0xbfeeeb505fa8cad9, 0x40070c30174373d7, 0x3fed585a3d5468a7),
            (0x3fefffffffffffff, 0x3e50000000000000, 0x3e345f306dc9c883),
            (0xbfefffffffffffff, 0x400921fb52442d18, 0x3feffffffd7419f2),
        ] {
            let x = f64::from_bits(u);
            assert_eq!(f_acos(x).to_bits(), rad, "acos({x:e})");
            assert_eq!(f_acospi(x).to_bits(), scaled, "acospi({x:e})");
            for (pi, expected) in [(false, rad), (true, scaled)] {
                assert_eq!(refine(x, pi, true).to_bits(), expected);
                for lower in [expected - 1, expected] {
                    assert_eq!(acos_round(x, f64::from_bits(lower), pi).to_bits(), expected);
                }
            }
        }
    }

    #[test]
    fn interval_switches() {
        // Compare both sides of each table switch against the independent
        // double-double half-angle evaluation.
        for j in 0..=32 {
            let start = if j == 32 {
                1.0 / 32.0
            } else {
                1.0 - f64::from_bits(((1019 * 8 + j) as u64) << 49)
            };
            for u in start.to_bits() - 8..=start.to_bits() + 8 {
                let x = f64::from_bits(u);
                assert_eq!(f_asin(x), refine(x, false, false), "asin({x:e})");
                assert_eq!(f_asinpi(x), refine(x, true, false), "asinpi({x:e})");
                for x in [x, -x] {
                    assert_eq!(f_acos(x), refine(x, false, true), "acos({x:e})");
                    assert_eq!(f_acospi(x), refine(x, true, true), "acospi({x:e})");
                }
            }
        }
    }
}
