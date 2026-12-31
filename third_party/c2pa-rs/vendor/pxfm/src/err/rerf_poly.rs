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

// Each row interpolates at the 24 Chebyshev nodes of the indicated interval.
// Recipe using mpmath at mp.prec = 246, with h the half-width of the row
//
//   if center == 0:
//       f = lambda t: mp.sqrt(t) / mp.erf(mp.sqrt(t))
//       domain = [0, mp.mpf(1)/4]
//   else:
//       f = lambda t: 1 / mp.erf(center + t)
//       domain = [-h, h]
//   p = mp.chebyfit(f, domain, 24)[::-1]
//   hi = [float(a) for a in p]
//   lo = [float(p[i] - hi[i]) for i in range(12)]
//
// Store the binary64 bit patterns in ascending degree order.
pub(super) struct RerfPoly {
    pub(super) center: u64,
    pub(super) hi: [u64; 24],
    pub(super) lo: [u64; 12],
}

#[rustfmt::skip]
pub(super) static RERF: [RerfPoly; 33] = [
    RerfPoly {
        center: 0x0000000000000000,
        hi: [
            0x3fec5bf891b4ef6b, 0x3fd2e7fb0bcdf4f2, 0x3f842aa561ecc102, 0xbf75207c7ef80727,
            0x3f2db4a8d7c3246e, 0x3f20faa7a99a56e5, 0xbef3adb846a8b19e, 0xbec3666115d57341,
            0x3eaab4cc4e27a390, 0x3e03d7b0e244e008, 0xbe5ae04998e650b0, 0x3e233a2497a91310,
            0x3e0414ce85b919b7, 0xbde0e6400cd742ef, 0xbda003732debb17b, 0x3d93df2eeb5f6a7c,
            0xbd491545e5fb1bd3, 0xbd41b7384636808c, 0x3d13118cacb08343, 0x3ce5df783f6e1a40,
            0xbccb0670b0a89d2e, 0xbc669bb6b82b25a4, 0x3c7dbcc5a99e24b2, 0xbc4cde747036e564,
        ],
        lo: [
            0xbc8618f13eb7ca89, 0xbc6d7696fe4a6361, 0xbc0cb8b995f40736, 0x3c1cdb0c08cc1a45,
            0x3b9d29c00057483c, 0x3bc2bc542be51090, 0x3b881171aee3ddd3, 0xbb6d7194ece8c524,
            0x3b430638ed493972, 0xba92fd5136da523e, 0xbaf50c735e514439, 0xbac83cc5b9163aaa,
        ],
    },
    RerfPoly {
        center: 0x3fe1000000000000,
        hi: [
            0x3ffd38e3ce6ef261, 0xc006b5066e093a7f, 0x4017ad187eedd90c, 0xc026429e38e70366,
            0x4034ee806e7f5bb6, 0xc043b682ecffde77, 0x40528d765aa7cc5c, 0xc06175ecf0d92f0e,
            0x40706f052252f516, 0xc07eef18e3ae3b68, 0x408d1d43912c794f, 0xc09b66d664fdf831,
            0x40a9ca3336f991fa, 0xc0b845d5d58223f3, 0x40c6d850c9810002, 0xc0d5804c090c8d90,
            0x40e43c83cb191dd8, 0xc0f30bc755be9ded, 0x4101ecf9065c9f37, 0xc110df087e751bc1,
            0x411fc06126d92285, 0xc12de23d51bd5206, 0x413cb8e1618f0f35, 0xc14b085ba71d3b7e,
        ],
        lo: [
            0xbc98b227e4904992, 0x3cab453e2a160a3e, 0x3c21e8f93ef91599, 0x3cc2167d79c2ea7f,
            0xbcbc0ec24ade4260, 0x3cd391498b04417f, 0x3cf5d1c204bacc89, 0x3d0aff7ab2a5442b,
            0x3d199bb40393a130, 0xbd13f8a00708abfb, 0x3d0e6dcf1a30f526, 0xbd21a96110ef34ff,
        ],
    },
    RerfPoly {
        center: 0x3fe3000000000000,
        hi: [
            0x3ffab701b4f0790c, 0xc001b0680d2ea4a1, 0x4010f6d3ca9aa422, 0xc01c8ce628167472,
            0x4027fe6ddef30370, 0xc0343a7d9feb0243, 0x404108c10199287b, 0xc04cafc1ed2068ce,
            0x4058285270ff0ecb, 0xc06457dc8e315ce9, 0x4071218efc386639, 0xc07cda34c5c7ef3b,
            0x40884bf6b6cf4139, 0xc09475dd2b1ee79c, 0x40a13ad532ad6274, 0xc0ad04c56467f90f,
            0x40b86fcea468f85d, 0xc0c4940c548c0bce, 0x40d15440dc74e4f3, 0xc0dd2f95a92e334e,
            0x40e893166a99945f, 0xc0f4b1c208ed5306, 0x4101b8abedaf14f7, 0xc10dd8b5c634557e,
        ],
        lo: [
            0xbc74629bcdc385f8, 0x3c8bf351c72ff2ef, 0x3c96429b495fa11d, 0x3ca6ef2dd287ef22,
            0x3cc1b2fe9477b765, 0x3cc2d91d5336767a, 0x3cea143561bd16a7, 0x3ce3fa8f38e095e3,
            0x3cebed1da10197d5, 0xbd0141545ee05a90, 0xbd1650126130c30e, 0x3d142ff2ec817bd9,
        ],
    },
    RerfPoly {
        center: 0x3fe5000000000000,
        hi: [
            0x3ff8be5a6f0bd30c, 0xbffc11a0681b7743, 0x4009216f5a1f8bfc, 0xc013274c4881d62d,
            0x401d12825636cb77, 0xc0263117e9113e87, 0x4030e8e071c8e3ba, 0xc039c2ff0a2a1de1,
            0x4043a0e9fba984e4, 0xc04de918de5362a9, 0x4056c9f11308b0d1, 0xc0615ce8e59da36f,
            0x406a753320162f6c, 0xc07428883e1a1bf5, 0x407eb7ab023ca220, 0xc087675dc123fd47,
            0x4091d4d9b652fd1e, 0xc09b2bf66a963007, 0x40a4b3c8517018ad, 0xc0af8bdbe9c8281f,
            0x40b80887c32a8635, 0xc0c24fa463f14c2f, 0x40cc49995202245b, 0xc0d58d68a0016827,
        ],
        lo: [
            0xbc7d43d357e77fb9, 0x3c8668fbc02b7d77, 0xbc9972071951071e, 0xbcb6226db02f2886,
            0xbcb5ecdc2a04cc23, 0x3cc8d6e91c807b86, 0xbcdd9c08744f7ca5, 0x3cd7e40395e3603b,
            0x3ce21a1bfd5bbc65, 0xbcd123e98b8f2d3c, 0x3cf103d8e0cec3a5, 0x3d0d08faba9da918,
        ],
    },
    RerfPoly {
        center: 0x3fe7000000000000,
        hi: [
            0x3ff72b239cb22556, 0xbff6952602cb573f, 0x40031f13609090b8, 0xc00aac569765da07,
            0x40126d955fb9f763, 0xc019b5f555d35415, 0x4021e4b1287d6116, 0xc028e25f48f8610d,
            0x40314fbc060ff74b, 0xc03816220fa52915, 0x4040c16a6f5fe8c8, 0xc0474fe073cad1bb,
            0x4050379375a62da9, 0xc056901a6aadda37, 0x405f6450eb5c5883, 0xc065d67b384c472e,
            0x406e620f99e38198, 0xc07522d32f32d3d3, 0x407d681b02cc28d0, 0xc08474f166511381,
            0x408c75c449fe589f, 0xc093cc5c06facd0f, 0x409bdc8761772a16, 0xc0a361c25a0e1426,
        ],
        lo: [
            0xbc78736902c27ca0, 0xbc9068c8d2700d6c, 0xbca82956f555d71d, 0xbc7fe148714ae139,
            0xbca49af2d514ebe8, 0xbcbcc74f8188933a, 0xbcc00c9a6fb42fd8, 0xbcce19b2f9a26a36,
            0x3ca46c6ea9ac7b3b, 0x3cd58a961743d9e3, 0xbce2f9da618020d1, 0xbce0b6eda8f19f32,
        ],
    },
    RerfPoly {
        center: 0x3fe9000000000000,
        hi: [
            0x3ff5e4fda4fefa41, 0xbff25ccf194cac54, 0x3ffdbefe8bbace29, 0xc0032a3ae6cc0435,
            0x400842007f343a1f, 0xc00f2b11a9c199ea, 0x4013f87201ab9faf, 0xc0198aaaeeb8f790,
            0x402058c50791022c, 0xc024ed18fd9062ae, 0x402ac8de704777fd, 0xc031245b336da740,
            0x4035f122f8a3bacf, 0xc03c15ee7d1dcb75, 0x4041f98d3e2dc26c, 0xc04701fcf6ff1d29,
            0x404d732f70180090, 0xc052d9140992344c, 0x40582019d0be680c, 0xc05ee168bd885170,
            0x4063c34180883493, 0xc0694bd8f647885f, 0x407058b736ae54ac, 0xc074ec6fa21dbcc7,
        ],
        lo: [
            0x3c95167f43c7b10c, 0x3c90dbc320560357, 0x3c91e98e8339eb80, 0x3cadeb873305231a,
            0xbcafeda5b04c6b7c, 0xbca6d74f3c473007, 0x3ca2cdfb6b39e3f6, 0x3ca1d68fdb4c776f,
            0x3ca49b81a0426e35, 0x3cc218e59e6dadf4, 0xbcc4bbb85dae0296, 0xbccb9616146a6dd3,
        ],
    },
    RerfPoly {
        center: 0x3feb000000000000,
        hi: [
            0x3ff4dab753300d48, 0xbfee19cfe466adf3, 0x3ff78f7fbf16896b, 0xbffc4b581c2725ce,
            0x40007b859c44c4b5, 0xc003a0163fb50492, 0x40075183f4ea7089, 0xc00b9986744fb3f7,
            0x40105a56bd957a4c, 0xc01362e4e6bfa1df, 0x4016f9b064da9546, 0xc01b3aa142795b13,
            0x402022d12de2a9c7, 0xc0231fcb5ae9c7a6, 0x4026aa669e0309d7, 0xc02adcec6f7c354f,
            0x402fd66eae8e9c95, 0xc032dde27748c7ce, 0x40365c4ed0e8ea6c, 0xc03a805d81788f0f,
            0x403f687d25e0fb51, 0xc0429cbbee19e8be, 0x40463df4c49e32c6, 0xc04a5c6477778461,
        ],
        lo: [
            0x3c98db85fe1a421f, 0xbc8f52056e724105, 0x3c84017953470f24, 0x3c9eb87b8766be73,
            0xbc90f2c71510c2a3, 0xbca9a10cb61e82ee, 0xbc6d180e0e4e7a82, 0x3c821bb264d177d2,
            0xbcb0d9006e53089c, 0x3c9938336bb8a300, 0x3cbfc7249eee0f35, 0xbca14fb69ccbbf5c,
        ],
    },
    RerfPoly {
        center: 0x3fed000000000000,
        hi: [
            0x3ff3ffd24cbf59d0, 0xbfe8d0a0cf8faf16, 0x3ff2f11b03a43579, 0xbff562894b8a2f43,
            0x3ff7058ebd335138, 0xbff9867a6378af19, 0x3ffc4dcf003de29c, 0xbfff2baa34940017,
            0x40012ff3712e5498, 0xc002f9bc85587f70, 0x4004f02d7e6e0827, 0xc0071a021cf35dcd,
            0x40097e02fe1e4e41, 0xc00c213bbeb2dfea, 0x400f0a19e9f1949d, 0xc011200d92fef4e9,
            0x4012e59685103b39, 0xc014da067eabad3d, 0x4017023b931eb1f2, 0xc01963918b2b4e67,
            0x401c03c6ee04e6ca, 0xc01ee9af42b166d4, 0x40212d8b6691cbab, 0xc022f47685f0d168,
        ],
        lo: [
            0x3c6de7f51bf27615, 0xbc833139efda527c, 0x3c9ddb32027efffe, 0x3c82ba713bc91737,
            0xbc96f7baeb4ffca2, 0xbc4af99565a37e29, 0x3c9247e90daafaea, 0xbc988dfb7551bdeb,
            0x3ca8cf69f1c8f7a5, 0x3c977c3dcc37005b, 0x3ca2f86d68823ab9, 0x3c94ffb63172a380,
        ],
    },
    RerfPoly {
        center: 0x3fef000000000000,
        hi: [
            0x3ff34afdc0541b1f, 0xbfe48a1219f7c712, 0x3feed4a3564050ea, 0xbff080db1f122d16,
            0x3ff078427151bfa7, 0xbff10ff6df10ae39, 0x3ff1c3ba7bd8c710, 0xbff24adf8765b7ce,
            0x3ff2da4c05129ae8, 0xbff37ab113766f9b, 0x3ff41c57d18eb8ee, 0xbff4c0f36969f35f,
            0x3ff56c7ea95f4743, 0xbff61dc3d7d05263, 0x3ff6d4459210c35f, 0xbff790bcadfe7c9e,
            0x3ff85364388b00f0, 0xbff91c47333e123d, 0x3ff9eba0c8063e0e, 0xbffac1aef06b9111,
            0x3ffb9e85c68e28e3, 0xbffc829a38656ab0, 0x3ffd9d6005b9f91b, 0xbffe91efa2f028ea,
        ],
        lo: [
            0xbc9138de0b66b154, 0x3c40651a4a755217, 0xbc832045066cf169, 0x3c874bb50c2a20e2,
            0xbc79dbf53a21a251, 0xbc899e0a5e57fe64, 0x3c980d7c1e2b4022, 0xbc9f49db1c825126,
            0x3c0c0929e48d705d, 0xbc90d44055958f3e, 0xbc94523f68ffb883, 0x3c6fbef38230048e,
        ],
    },
    RerfPoly {
        center: 0x3ff1000000000000,
        hi: [
            0x3ff27404f0eaef5d, 0xbfdf1071ebd94ac7, 0x3fe70a22dafebd11, 0xbfe72757732ad7cc,
            0x3fe4beeda4503d08, 0xbfe3781d59e123fc, 0x3fe2a3a351de7217, 0xbfe182d444ffa752,
            0x3fe066e723e7e252, 0xbfdeebab3648fa3a, 0x3fdd22723c784e65, 0xbfdb66b407cd475e,
            0x3fd9c8d0c2373f1c, 0xbfd84628c40c6be3, 0x3fd6d89f69fbf0b0, 0xbfd58024edee9049,
            0x3fd43c76aebf48fa, 0xbfd30bd4b5322410, 0x3fd1ecf9c46e52e0, 0xbfd0df04b6440025,
            0x3fcfc0625780340d, 0xbfcde23f1e9d876c, 0x3fccb8e0af81c828, 0xbfcb085b5030993a,
        ],
        lo: [
            0x3c86f54f0929256f, 0x3c7b7247b0c537a2, 0x3c8a1e3a4840a488, 0xbc7ad3c42b18a07a,
            0xbc890319b6e1c239, 0xbc75405b8f304cc7, 0xbc77c4619a677c1a, 0x3c8f3bd59365f2c7,
            0xbc898cd774afc78a, 0x3c62f652f407f03c, 0x3c6a0b2fd3804ba4, 0xbc76be7cb0509a4f,
        ],
    },
    RerfPoly {
        center: 0x3ff3000000000000,
        hi: [
            0x3ff1a460667461af, 0xbfd56eb6c21af807, 0x3fdff5dabf0299a8, 0xbfde70ef58750b20,
            0x3fd7f5a61e0f6ebb, 0xbfd3a6884636acff, 0x3fd1183f0fe45ab6, 0xbfccfd9a59ff6ff0,
            0x3fc81696d8fb1f1f, 0xbfc445141bc49a83, 0x3fc1293faab03a13, 0xbfbce28405e32ea5,
            0x3fb8467b3648b54e, 0xbfb47457eefccb6d, 0x3fb13c9357f464a7, 0xbfad051af9aca240,
            0x3fa86eca70c2ec78, 0xbfa4941a9b4d4ce4, 0x3fa15486f21d10c3, 0xbf9d2f79478a65ee,
            0x3f9892f3b34ed873, 0xbf94b1cef875abd7, 0x3f91b8b3a172bd67, 0xbf8dd8ac6a47c6d6,
        ],
        lo: [
            0xbc5ae2f85d7dcb7b, 0xbc6a4706857d19b6, 0x3c669de2d910bb56, 0xbc7d3ce62b883ead,
            0x3c38dfa4df22ed5e, 0xbc72ca5c94b343af, 0xbc703774ecce9094, 0xbc64c10d9e032413,
            0xbc5cbda78ac5d984, 0xbc692d995ea19155, 0x3c50739aefa7771d, 0x3c5ebef6795afddb,
        ],
    },
    RerfPoly {
        center: 0x3ff5000000000000,
        hi: [
            0x3ff1156967cbabba, 0xbfcd681b25266a43, 0x3fd6763812fe9fa4, 0xbfd4f8584a55ebe5,
            0x3fcdbb9c9c521a3a, 0xbfc50ccab9477c6d, 0x3fc0bf65a8bcfa07, 0xbfba6a34cffe2a29,
            0x3fb3af4346525f8c, 0xbfad89c6a94ecb33, 0x3fa6c908508ad14d, 0xbfa178098e722750,
            0x3f9a71962f628932, 0xbf94197cb43de6a0, 0x3f8ebc092a094520, 0xbf876f7f41d6f083,
            0x3f81d2fc4ebb6dab, 0xbf7b27adc4eebeed, 0x3f74b52a52f759af, 0xbf6f8e0d785823b9,
            0x3f6807950a1ae5d8, 0xbf624f196735eded, 0x3f5c4a363c7c834a, 0xbf558daa2557ccfa,
        ],
        lo: [
            0x3c997eb3e1e752ee, 0xbc09201999d79e2b, 0xbc7bb25da7ab972d, 0xbc774df37681a901,
            0x3c59ccc3869a2009, 0x3c5bfe3a5dc9e570, 0x3c5b1466d5863eaf, 0xbc28cc3a062e4b8f,
            0xbc2efc17e92ab8bc, 0xbc4eb64f5f75c148, 0x3c300eb387ccad66, 0xbc3922f18d00dcbc,
        ],
    },
    RerfPoly {
        center: 0x3ff7000000000000,
        hi: [
            0x3ff0b3d6d62d66dc, 0xbfc3eeb01307a870, 0x3fcfa04adc4a9fd9, 0xbfcdce860478de4b,
            0x3fc3be268c8c2c95, 0xbfb7df6eb7b882f0, 0x3fb10d4e68c2f34f, 0xbfa9e0de62f47f7a,
            0x3fa1ce5eb1836609, 0xbf978743617b06a0, 0x3f9079d161ebe0e2, 0xbf87a24c45f72e24,
            0x3f805fd76518f5df, 0xbf7660abc65a519c, 0x3f6f376172e5125f, 0xbf65f1b38ab7adcf,
            0x3f5e7b0b45e00db4, 0xbf55133b54968f49, 0x3f4d5a39b6e9f9cb, 0xbf447ddd0b2bf349,
            0x3f3c7d79e8a5f0b9, 0xbf33c74292be7449, 0x3f2bd8467a25a352, 0xbf2364a76329cd09,
        ],
        lo: [
            0xbc01aa268ac5968e, 0xbc2f2281665318b8, 0xbc66d07e3f814156, 0x3c5f946e1f7f0037,
            0xbc61f7d61ef20317, 0xbc431293997ca474, 0xbc4962f2e23bffb3, 0xbc489c7bf25bce43,
            0x3c3292d0c72c972f, 0x3c06a99e711daccb, 0x3c2f5d87de1e554c, 0x3bf3920268377365,
        ],
    },
    RerfPoly {
        center: 0x3ff9000000000000,
        hi: [
            0x3ff07234118f0b59, 0xbfba905c7c476ae5, 0x3fc61808543c55ed, 0xbfc58410281fd271,
            0x3fbbcf3d1feec7da, 0xbfad04dc9cc2d16f, 0x3fa1ac06adaa4fcb, 0xbf9a4d9295c8aa0f,
            0x3f91b9f8ae7434c5, 0xbf84b489e36ee502, 0x3f792ed87815e310, 0xbf712a1e042fedc0,
            0x3f66db009deaab3a, 0xbf5c2c993f566970, 0x3f5176bc25c59c34, 0xbf46e4fb0fe04890,
            0x3f3e0311767d262f, 0xbf32f260ec4b9e73, 0x3f27d23af4d42e83, 0xbf1ebb26993df6ce,
            0x3f13ecb34485448a, 0xbf09669be27a9f7a, 0x3f004330be875ed5, 0xbef4dac435004b4d,
        ],
        lo: [
            0x3c94f44d6f88fbbe, 0x3c3c7356b77a5cef, 0xbc69c95b2678bc77, 0xbc6c65335c11c2a8,
            0x3c5b6ea5f2b218ef, 0xbc478acdb41dfb2e, 0xbc47513ecd88517d, 0xbc2385755cf71000,
            0xbc285444049dcaa0, 0x3c2dce746edec3e8, 0x3c1f776c25c1d1d1, 0xbbecb75c408730bf,
        ],
    },
    RerfPoly {
        center: 0x3ffb000000000000,
        hi: [
            0x3ff046e13afde16d, 0xbfb1554491cc12b1, 0x3fbe6736eea5d09b, 0xbfbf192a0231e68a,
            0x3fb46ded969ed2f5, 0xbfa33fcf5e95fa75, 0x3f92a82012c4c1cd, 0xbf8a6c07a3084093,
            0x3f82d211ea657409, 0xbf74c7e238e1cb5b, 0x3f6491d4c5752819, 0xbf59038241395533,
            0x3f5132c5d491dc26, 0xbf44a47d5f49c755, 0x3f35dfb312448471, 0xbf28f6d6608ae7da,
            0x3f201c9fe480684a, 0xbf13f930576e6461, 0x3f066fad1f4865e1, 0xbef94a62de9fd368,
            0x3eef01553ac60f8e, 0xbee33b8cb6a473ca, 0x3ed6a0592d0560d2, 0xbec9c69a61adaf60,
        ],
        lo: [
            0xbc78a3463c8c3969, 0x3c54daf3506bb7bc, 0xbc4f6b2712315afd, 0x3c1e788c03a4270e,
            0x3c38b496d91c7046, 0xbc464aaa62441401, 0xbc14594d1b3abc0d, 0x3c1ce2d10fbc163a,
            0x3c201359cbcf3caf, 0xbc028f6953ed3b99, 0xbc02a9c9ca335503, 0xbbff1d95d0650b9b,
        ],
    },
    RerfPoly {
        center: 0x3ffd000000000000,
        hi: [
            0x3ff02aeb015b12e5, 0xbfa615305e33aa26, 0x3fb47bd9ba21e759, 0xbfb63ad63e3875a2,
            0x3faea2583cb29e1e, 0xbf9bf4397eb30a55, 0x3f84f323c3324985, 0xbf78e574c630446e,
            0x3f73e9303b00e850, 0xbf67a959f6723322, 0x3f53d15c0f19ebcb, 0xbf417524f0d46811,
            0x3f38848c83bb9912, 0xbf30f9a9003dfd3c, 0x3f212f80cfebe18c, 0xbf0d3230f9644014,
            0x3f00180d52532d60, 0xbef68146c891da03, 0x3eeab5b8d6e48f77, 0xbed90bc8ea569088,
            0x3ec7d937c5f02fab, 0xbebda46f191d3f95, 0x3eb33017d80858de, 0xbea46e79f9832a59,
        ],
        lo: [
            0x3c8d48d95a4cfa75, 0xbc4eab132137eba1, 0x3c5ace81b0d6357d, 0x3bf9d6ebdfdeeafb,
            0xbc43d4d3ec56ae49, 0x3c23eecb82fa4125, 0xbbf986a59a04efc0, 0x3b61a5c3b2a1a9ee,
            0xbc11d9cd24ccc255, 0xbbfed3d7a0fde501, 0xbbdcf08e9f031ea0, 0x3beceb51bec66077,
        ],
    },
    RerfPoly {
        center: 0x3fff000000000000,
        hi: [
            0x3ff019516c08affc, 0xbf9b674e2b16629a, 0x3faae95e9f981ac8, 0xbfaf2509e3e7a46d,
            0x3fa6f35c507c779b, 0xbf95ad8f87a1fe1d, 0x3f7b1cf78e48190b, 0xbf653f75c218d8aa,
            0x3f630fb5c6a13729, 0xbf5c0b042ddc0698, 0x3f4870b058aefc0f, 0xbf2b716a4a7b4fa8,
            0x3f1a58e6dbc7dd51, 0xbf196f6f2019454f, 0x3f10a4c718db8b2d, 0xbef95f4dc3aaf48e,
            0x3edc5f3dd9720cc2, 0xbed2012898470680, 0x3ed07e33a9a4b849, 0xbec2f47df0ba00a5,
            0x3ea9e5bfddc43055, 0xbe8fa0cdc2202178, 0x3e88f17888318646, 0xbe84c525e6fb5145,
        ],
        lo: [
            0xbc9e3929c7375b41, 0x3c2c9272713acac2, 0xbc4703512b11ef0d, 0xbc3ed0181ac4b802,
            0xbc4eec868d4136f6, 0x3c08ba8910e106b1, 0xbbf1a85b11d839d4, 0xbc0ea6ed6e3320ae,
            0x3c0f4193b38c74e7, 0x3bd649d7957feb1b, 0x3bcffe75c7b6cca7, 0xbb3fe21d643ce3ff,
        ],
    },
    RerfPoly {
        center: 0x4001000000000000,
        hi: [
            0x3ff00ae65b701e11, 0xbf8968a011ead756, 0x3f9b2768492297d9, 0xbfa1571f11383887,
            0x3f9cb387e07afa00, 0xbf8ebb532ae714db, 0x3f7361d882fbaa4f, 0xbf48a79356738f9c,
            0x3f3c34fadb93225a, 0xbf44c022a208d13a, 0x3f3c0b0179893c94, 0xbf215c62b797cf4d,
            0x3ed91c0820a4e58d, 0xbebda1d55d5bf2f5, 0x3eeebb03da3c71fe, 0xbee893331f6f742a,
            0x3eced28114061d97, 0x3e7682fb2b6b5f09, 0xbe898e59ce82bc21, 0xbe94df0d50b4d793,
            0x3e957045c71acb61, 0xbe7d363e23649118, 0xbe3818123726a262, 0x3e47e3df4e11b7ac,
        ],
        lo: [
            0xbc688195568bf8ac, 0xbc22e32b62f583c0, 0xbc2439c9b99900d8, 0x3c4aa5d2893ced7d,
            0x3c29090d2f90a3ad, 0xbc297d0b3f86869f, 0x3c1953b5cd489857, 0x3b9a3655a54bf382,
            0x3bd250aa7b5ff77a, 0xbbd6e8c9861a40e1, 0x3bdbd754ffe9ea04, 0x3bcf1c1ae0905451,
        ],
    },
    RerfPoly {
        center: 0x4003000000000000,
        hi: [
            0x3ff003359d0e29e8, 0xbf706faec2f209f3, 0x3f838d0f0addae31, 0xbf8c5224795ef783,
            0x3f8b5a05e9ad6f8a, 0xbf81e61860187a3d, 0x3f6dbd2b326c7560, 0xbf463ec87942b360,
            0xbf1e76ef95347616, 0x3eecc1e7a7346c34, 0x3f1cf66fec229268, 0xbf16c64a4ac0f092,
            0x3efad29a22c05658, 0x3ec9c5e49433efb4, 0xbed267dc2fe699e1, 0xbe529346e00e9438,
            0x3eb88c6279687ccd, 0xbeaadad41a800164, 0x3e779a9ac6db5e67, 0x3e7d40228a84299e,
            0xbe6b8cab97178102, 0xbe43c4a10913c96d, 0x3e536cda51227ed8, 0xbe3c05f296b635b0,
        ],
        lo: [
            0xbc7fe66b39dcf62f, 0x3c10e0c0e25cfe67, 0xbc289c18a51beba7, 0xbc232171c96f75bc,
            0x3c2130eae0350059, 0xbc14fe0fd143648e, 0x3c0b888da7be8e87, 0xbbd5394e7f84ffd5,
            0x3b95de2bc179b369, 0x3b85b6b97433b02e, 0x3b970b6acf7ec266, 0x3bbcdd197b1fede1,
        ],
    },
    RerfPoly {
        center: 0x4005000000000000,
        hi: [
            0x3ff000d765743fd7, 0xbf52d083f28a84ff, 0x3f68b47101e66ea4, 0xbf741159a7b5dca5,
            0x3f7644f31c823c37, 0xbf71749a39a797ca, 0x3f62f52de0b57e06, 0xbf4911ef9d06fd47,
            0x3f0b1c71ebf6021b, 0x3f14f4a03e79e3aa, 0xbef99455f034ae95, 0xbef0e84e37687356,
            0x3ef17e88ab1979b7, 0xbed86de9c975e4dc, 0xbe87d18dbce7355b, 0x3eb183b66c7d4157,
            0xbe98ce043b5baa47, 0xbe70e7c08f446922, 0x3e7e818d8c9099ed, 0xbe6883fddbc95a77,
            0x3e07b27e660435f9, 0x3e41d348d52e187a, 0xbe308885fee8b66b, 0x3dd38a151c96340e,
        ],
        lo: [
            0x3c8a285e9aa7467d, 0x3bf42a87e1d8a058, 0x3c0bb8ffec9f5539, 0x3c1ae3fea17edd45,
            0x3c1b304ef8e00454, 0x3c1025062412800c, 0x3c095e52dca2d603, 0xbbec4f780e6c5dcd,
            0x3bab4e984da37000, 0xbbb2a53411eaba39, 0xbb9a77dc0bc0783a, 0xbb84db2517140a09,
        ],
    },
    RerfPoly {
        center: 0x4007000000000000,
        hi: [
            0x3ff000322e8ced71, 0xbf3305b04bc3d519, 0x3f4b58e256d7e6a9, 0xbf58a0ba54001cc5,
            0x3f5edc026752cb0a, 0xbf5c21bd50a8409a, 0x3f52c91b3952e6c4, 0xbf419f7170ed7d6b,
            0x3f2335062268d2ce, 0x3ed61ebbf63c07b4, 0xbef97e4a43ba65e7, 0x3ee1d03b9d6045e4,
            0x3eb9dd3fdab2de3b, 0xbec704515b5203bf, 0x3eb3dbb41ff75ad4, 0xbe815376a4be25e0,
            0xbe8126c9f5eca730, 0x3e7540101c285a38, 0xbe50d4a233ee9f3a, 0xbe3a9aa4bdb394b5,
            0x3e3a13263253f067, 0xbe224ebf1312216a, 0x3dc3e964ff183691, 0x3df84d13f70087ad,
        ],
        lo: [
            0xbc9c2f5a12266c8f, 0xbbc97b62b5207a45, 0xbb9b6b55f473f435, 0xbbf043804e030fce,
            0xbbefe0cc140f8bd5, 0x3bd6770e493a389a, 0xbbd1ae70a5d57c33, 0x3bd5817ace6ba3c4,
            0xbbccaae621232790, 0xbb308a6fc95ce8c3, 0x3b9eb5c8e71f623b, 0xbb7b51f805ca5219,
        ],
    },
    RerfPoly {
        center: 0x4009000000000000,
        hi: [
            0x3ff0000a60a927d9, 0xbf10f9f7ba5c04f8, 0x3f2a86b71979ceaa, 0xbf3a37ca78688c96,
            0x3f424623dbba487b, 0xbf42e9f6ba15d43b, 0x3f3dac7714285cd0, 0xbf318349308f59dc,
            0x3f1d6d6388952bd2, 0xbefbded52adf5fd2, 0xbec7449f582140f4, 0x3ed6d7d123e655e3,
            0xbec1626b91e60b9b, 0x3e555dffd4376ded, 0x3e98b0ad589d93a7, 0xbe8a2ac7eabc693f,
            0x3e66814edbfdc930, 0x3e3fc76f02f14139, 0xbe43fbc1c59cb75a, 0x3e2dd2e15e730a01,
            0xbdfca61e7074dce0, 0xbdf44bb44c256aba, 0x3def3d89f5e529a8, 0xbdd5ca252b830def,
        ],
        lo: [
            0x3c9e7b941092ede3, 0x3bae4e3f067d0f8e, 0x3bc75997e02e6004, 0x3bd69087e2fe099c,
            0xbbea9079549c026c, 0x3bc5645b971bf0b8, 0xbbc46f4008ddc870, 0x3bdfd2f011cb1527,
            0xbbaeab0fc114cf1f, 0xbb937f552ff6152a, 0xbb61c441e4588ae4, 0xbb51443b7361c68a,
        ],
    },
    RerfPoly {
        center: 0x400b000000000000,
        hi: [
            0x3ff00001e7496a91, 0xbeeabe1045fab1e4, 0x3f069063515bb0af, 0xbf18453ba028bf81,
            0x3f22992172964a62, 0xbf2577c01df23500, 0x3f233185b42eb14d, 0xbf1acc9595c91ab5,
            0x3f0cca2ec6be612c, 0xbef662d62e700df2, 0x3ed3b26ca1c99ba6, 0x3ea2fbfc91ef66fe,
            0xbeb0a07fe1c79c0e, 0x3e9b44e93865edab, 0xbe694ffc2d3e0cac, 0xbe64df10d16376be,
            0x3e5c3051ed5636a3, 0xbe404ca4b8c9fbd9, 0x3df7f037effc79d1, 0x3e08b75082fc6b14,
            0xbdf9bf0e0f02a4fe, 0x3ddba606bb92d9ab, 0xbda0e556ca452bcd, 0xbda24840030fdf5c,
        ],
        lo: [
            0xbc93bdc7f6f313de, 0x3b8f028a56a7ed79, 0xbb94c9c3b09687db, 0xbbb2b83ecd154bd4,
            0xbbc694a77f855da3, 0x3b718b0e08289a72, 0x3ba5c0a48e0d2f0b, 0xbbba26613802cfb4,
            0xbba5e336ac38666e, 0xbb71e15ad5cdd2e1, 0x3b7efa69e3703a37, 0xbb44e03847725c69,
        ],
    },
    RerfPoly {
        center: 0x400d000000000000,
        hi: [
            0x3ff000004f39e2b5, 0xbec296a7c75773fd, 0x3ee0d888b96b5e50, 0xbef394b52e981591,
            0x3f0057665e7671fc, 0xbf04c20e241c2eb4, 0x3f04b9a607b80c88, 0xbf0086057afc7556,
            0x3ef511822e102de4, 0xbee518c60c35d407, 0x3ecf3d9d0f6e1131, 0xbeab3af5ddaa6ca1,
            0xbe73103d33831cd3, 0x3e845722a8dae90e, 0xbe720c6ca2995752, 0x3e4ad2776d231fee,
            0x3e28f5204b6022a9, 0xbe298f2dabe7a114, 0x3e11e9504759593f, 0xbde45656b77be8cf,
            0xbdc4f6d8a26a2e10, 0x3dc03631fc7dc635, 0xbda4c3be4b0d2cce, 0x3d80b99dd228671e,
        ],
        lo: [
            0x3c9433559144d8e5, 0xbb40f71aeb8a1507, 0xbb79deb700ad449f, 0x3b9908ca76e49458,
            0xbb9869fe5bb65f20, 0xbb69f69129263eba, 0xbb8622881bd4ffe5, 0x3b76074d9a416567,
            0x3b92295c292cfe9c, 0xbb3ee9f75e7b69c3, 0x3b6eec8e7c7d6a9b, 0x3b3cfa26a5cd08ba,
        ],
    },
    RerfPoly {
        center: 0x400f000000000000,
        hi: [
            0x3ff000000b69893f, 0xbe96ce1ac485b8e5, 0x3eb617aa0ee2b394, 0xbecb95fadf023e7a,
            0x3ed8e1fd7c1da7ce, 0xbee13718f8a42309, 0x3ee2eb2d8c971973, 0xbee0d8cca1ead81b,
            0x3ed888775233a4f1, 0xbecd262883dc701f, 0x3ebbbcc604085914, 0xbea40298965e36df,
            0x3e8217d40b7d9dfd, 0x3e2eccd4ef2fbf15, 0xbe55148872d876ff, 0x3e449e2f2cb5e735,
            0xbe23b11e54104823, 0xbdce55175f61923d, 0x3df3a44e163d5af3, 0xbde0b63c41712a65,
            0x3dba954f4e469134, 0x3d6cecbb43f28d83, 0xbd833fb2979e6d6b, 0x3d6982aa94137e85,
        ],
        lo: [
            0xbc80e7e5c835839c, 0x3b3ec4d0222e518d, 0x3b328b0a876ee2ff, 0xbb66e5d7352cc76d,
            0xbb5fd998b6a20036, 0xbb757c74f8c3452b, 0x3b71cd3deff9c1ad, 0xbb8a8bc07a420d8a,
            0x3b63d2b765fdc837, 0x3b4e51848f415fe5, 0x3b51669cb485bb99, 0x3b4d985221a9fcc0,
        ],
    },
    RerfPoly {
        center: 0x4010800000000000,
        hi: [
            0x3ff000000174b17a, 0xbe68b0cfd283bb5f, 0x3e89765655db1b65, 0xbea0fdac6285b496,
            0x3eb07600e4aa5c00, 0xbeb89ca7c853d695, 0x3ebd73ab2a967185, 0xbebcd9e2c0005a1f,
            0x3eb7710efea48022, 0xbeafc1acf5252ef3, 0x3ea1dd4eb6506135, 0xbe90676e3f2c5665,
            0x3e777574146fa158, 0xbe568abeee52ef51, 0x3e0d52c1dba06e23, 0x3e22401089bbc3c8,
            0xbe1475fa3466551b, 0x3df76a9f18c73a7b, 0xbdc060225d4b5cd6, 0xbdb831cba79344e9,
            0x3dab5e1aa3cd4394, 0xbd8baaa7f3e907f4, 0x3d4aed821832a7b1, 0x3d46c293cf7910b6,
        ],
        lo: [
            0xbc6856274376067a, 0x3aa5a5a17853e247, 0x3b2359bfdf9af773, 0x3b4f637cb2ac5ae8,
            0xbb49bc10abf7293a, 0xbb418dd8c659f178, 0xbb3bf7aafd7172d0, 0x3b5153ed164ee3dd,
            0xbb41025617ee1aa8, 0xbb35c3cca5cd3d2f, 0xbb451b2251f21c4b, 0x3b3d0df1f685c79b,
        ],
    },
    RerfPoly {
        center: 0x4011800000000000,
        hi: [
            0x3ff00000002a16ec, 0xbe37974e74ba082f, 0x3e59cd7dd0369b55, 0xbe7252af70d9833c,
            0x3e82f73551cc59fa, 0xbe8e7103040ccd5a, 0x3e93ab0b1f240170, 0xbe94f610aa7f1cc2,
            0x3e92b63248ce6ce1, 0xbe8c3b7848f42be3, 0x3e820cdbc9763d80, 0xbe737a058438218d,
            0x3e6176c8f6beed0d, 0xbe490b954c66d310, 0x3e29c48c1e7ecb53, 0xbdf5093f322e9b11,
            0xbde9117d26bbc8ab, 0x3de18654b4cdd96d, 0xbdc78954da33a571, 0x3d9eadea0af29761,
            0x3d7259348890240d, 0xbd731fe72a4fe0e2, 0x3d58c2ba425fa4c5, 0xbd2b0e00d2ba8f36,
        ],
        lo: [
            0xbc9d48d54f272cfa, 0xbac1a0a49613ab20, 0x3aea763bd2f95a6e, 0x3b1bbf7e6015907b,
            0x3b2c983a40c09055, 0xbaf3f8c21acb500a, 0xbb21e8c79b957e7f, 0xbb3a65a559fa1bc3,
            0xbb2b763c9332e164, 0xbb2874fbd98f8a14, 0xbaf86c5128a9f7ab, 0xbaf3a8981f372c47,
        ],
    },
    RerfPoly {
        center: 0x4012800000000000,
        hi: [
            0x3ff00000000434ed, 0xbe03e44e453a9152, 0x3e26fffa80181581, 0xbe41508f76b46853,
            0x3e530fd0c6c07e6b, 0xbe60556328d99ecf, 0x3e66a3a9d675179b, 0xbe6a06fca3332bb4,
            0x3e693e26984dbaa4, 0xbe64e21306497dbf, 0x3e5da89599078c95, 0xbe521b0cb4bc489c,
            0x3e42eceb9e217ec7, 0xbe30b80e535b0a7f, 0x3e18387955d09e36, 0xbdfaa001deb382fa,
            0x3dd05c25843e4869, 0x3da6bf51a86716ea, 0xbda95e675f4cf7bf, 0x3d942ac46df533b5,
            0xbd720d4c4a5fcdd1, 0x3d24443e1e8f56c3, 0x3d351c5b649256ac, 0xbd22b60ac3d35e90,
        ],
        lo: [
            0xbc85fb379aa77e6e, 0xbaa10c40b1e77647, 0xbaa2db13d2a8da00, 0x3adb9ba86646ef71,
            0xbae256313dfee2f0, 0xbb053e759b2e1431, 0x3b0ea3c36018cf1c, 0xbb0800204b10ff85,
            0x3adc891727eaf983, 0x3b02813d4a93ab75, 0xbaffe0333931e4f4, 0xbadd937a11c9eb48,
        ],
    },
    RerfPoly {
        center: 0x4013800000000000,
        hi: [
            0x3ff0000000005f3c, 0xbdcd9a880f31cc40, 0x3df20a2ae943338f, 0xbe0cb2a2e5699ceb,
            0x3e20bc6ecf6ce97f, 0xbe2e7ba576860fa0, 0x3e36893476db122f, 0xbe3bc2ac3c385983,
            0x3e3d00ffd0682c26, 0xbe3a05e56c5fc6ac, 0x3e34375953e1032a, 0xbe2b5239b10e6f33,
            0x3e2012854ac885f7, 0xbe10670d15a53fe1, 0x3dfcbcc3d999874d, 0xbde51cbcebf7a04b,
            0x3dc8a3bfd96f2670, 0xbda345007004130d, 0x3d30c71b6befd12d, 0x3d6d9281d6f3bdf4,
            0xbd5d3a31232ff7ad, 0x3d406e8d9fde075c, 0xbd117a994eb21135, 0xbcebe09267eb0214,
        ],
        lo: [
            0xbc87a2ca2199d78a, 0xba68f2e8e9501341, 0x3a90eac2ad8a9df6, 0x3a8dd69d9daf1886,
            0xbac58889bd16f176, 0x3ab6c7627e6ffc3e, 0x3ad7d3907ff4b5f0, 0xbadae3c0a6613c2f,
            0xba81a24c821fec5b, 0xbade5a1518a44b64, 0x3ab37a88d243820a, 0x3ab40755945436e3,
        ],
    },
    RerfPoly {
        center: 0x4014800000000000,
        hi: [
            0x3ff0000000000773, 0xbd9370ab8327c178, 0x3db8e85bc00b0780, 0xbdd4decacbf8c010,
            0x3de9b3c558015183, 0xbdf8c78e4482b310, 0x3e0373cd6e41f3b6, 0xbe0988ab1c5adcb4,
            0x3e0c8c01802adb10, 0xbe0b8bfce1dd616a, 0x3e072916235c4fa3, 0xbe0112de72ee15da,
            0x3df626354fba88e3, 0xbde94bdd28191a56, 0x3dd95ba2d0ab143b, 0xbdc620cee86812cd,
            0x3db0849b1a23199f, 0xbd94500b446681f6, 0x3d72a13cb97e2d20, 0xbd3f907c7d73c47d,
            0xbd281f9d2ce9f698, 0x3d217c71e6636e1e, 0xbd083fd8d2b36189, 0x3ce3db00541d0035,
        ],
        lo: [
            0x3c73eafccf3ed5d3, 0x3a0a39c9654e48dc, 0x3a57fcb503f43663, 0x3a7a9f64c9010147,
            0x3a86d135518dd37e, 0x3a9d47e11e26c612, 0xbaaefa3811335c0a, 0xba811fdb54c902a6,
            0x3aa5cb09a9628625, 0xbaa5cdace979e6fb, 0x3a80dcc0736c125f, 0x3a9bcb72bc15eb86,
        ],
    },
    RerfPoly {
        center: 0x4015800000000000,
        hi: [
            0x3ff0000000000084, 0xbd568823e5297232, 0x3d7e46f03befb36e, 0xbd9aa76120eb373f,
            0x3db146faeb890f73, 0xbdc192d3b25dc222, 0x3dcd2eaae691941d, 0xbdd450d4b124d2da,
            0x3dd82c3010c38b83, 0xbdd8ec2c7fce3e90, 0x3dd67e908943b43f, 0xbdd1e7a8e0f4f833,
            0x3dc9435ee5a0dc76, 0xbdbfae61c885a604, 0x3db1a9ef3e56d22b, 0xbda179278b0338af,
            0x3d8e79216376a870, 0xbd771f3c1071f890, 0x3d5dbdf53a93d5b5, 0xbd3e8833406e587d,
            0x3d148feb1860ddc6, 0x3cc0c5bfda72239f, 0xbce0796088327423, 0x3ccd2b80e3ff2b52,
        ],
        lo: [
            0xbc714be6225fc2e5, 0x39f609a4ba1024ad, 0x3a1a076d8efe2a80, 0xba3df80c202bceed,
            0xba52fed2104e4695, 0xba580ffe0a724132, 0xba6d37537d838a2c, 0xba7761e9c0e3f141,
            0x3a44069fac97fe84, 0xba67605c5fca1b2a, 0xba54ded8ae06491c, 0xba7eb338e6001cc3,
        ],
    },
    RerfPoly {
        center: 0x4016800000000000,
        hi: [
            0x3ff0000000000008, 0xbd170beaf9c7ffcd, 0x3d40346137a09fed, 0xbd5de74c0dc3ac1b,
            0x3d7459c8175c395b, 0xbd85c5ee402a046c, 0x3d930e3dc0ff1d6e, 0xbd9c0877a5644249,
            0x3da1ab48f02f2eef, 0xbda35c64dfb4d741, 0x3da2a3cdc2bf9d9c, 0xbd9fca6a42cf8457,
            0x3d9827c3541ba7e3, 0xbd906b9bb0996488, 0x3d8404ea919b72d1, 0xbd75e596682b5f60,
            0x3d65733ad844543c, 0xbd52bac03bc1b990, 0x3d3ce0e82a6dcd81, 0xbd234d63a31e3577,
            0x3d058b3000baf76e, 0xbce238ed4a213ea0, 0x3cad1068a802975f, 0x3c93c687b5ccf07f,
        ],
        lo: [
            0x3c720ef3618f3166, 0xb9a9352c75e52c67, 0xb9cf67022190da88, 0xb9fc98526cd05339,
            0xb9f106b286a71790, 0x39fc545fc2c75e1a, 0xba19eff872133ae1, 0x3a3fa892e04243cf,
            0xba4936eec5e9f61d, 0xba4b719c433a6d2f, 0xba2b639a3a1fb4ec, 0xba0fffcff392f256,
        ],
    },
    RerfPoly {
        center: 0x4017800000000000,
        hi: [
            0x3ff0000000000000, 0xbcd4cd9c04158cd8, 0x3cfe8dfd25ffa6e0, 0xbd1d7c149fc9e07a,
            0x3d350429df3842ba, 0xbd4796a3a04a893a, 0x3d55b22817aba201, 0xbd60ce14dc9c5ff0,
            0x3d665b980f3349a6, 0xbd69ebf43e481cae, 0x3d6a7bb7dd3bfa4c, 0xbd680c169d78f031,
            0x3d63889b416616c5, 0xbd5c8739a8fc47ae, 0x3d52caa6be5681c2, 0xbd466044f90a1710,
            0x3d38186cd2d204d4, 0xbd276fc34c302354, 0x3d1484c47ca918e6, 0xbd000ef92a763a17,
            0x3ce62fbcf478c75f, 0xbcca68c1359c9b1f, 0x3ca9b1123ee59804, 0xbc814d47c2b73a52,
        ],
        lo: [
            0x3c9bef1b1a12823e, 0xb97dd74811f78e9e, 0xb997fa6d2d5cf23a, 0x39adc75257f31b70,
            0xb9da28f8bbe0d93b, 0xb9e209e8df240e81, 0x39c2b955276cd4ee, 0x3a0f609c6661989c,
            0xba02b819d1a57231, 0x39f340af953af3b5, 0x39fb936188997113, 0xba0a51b67854ac0c,
        ],
    },
];
