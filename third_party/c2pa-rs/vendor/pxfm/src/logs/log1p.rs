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
use crate::bits::{EXP_MASK, get_exponent_f64};
use crate::common::dyad_fmla;
use crate::double_double::DoubleDouble;
use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use crate::exponents::{ExpfBackend, GenericExpfBackend};
use crate::logs::log::log_scaled;
use crate::logs::log_dyadic;

// R1[i] = 2^-8 * nearestint( 2^8 / (1 + i * 2^-7) )
pub(crate) static R1: [u64; 129] = [
    0x3ff0000000000000,
    0x3fefc00000000000,
    0x3fef800000000000,
    0x3fef400000000000,
    0x3fef000000000000,
    0x3feec00000000000,
    0x3feea00000000000,
    0x3fee600000000000,
    0x3fee200000000000,
    0x3fede00000000000,
    0x3feda00000000000,
    0x3fed800000000000,
    0x3fed400000000000,
    0x3fed000000000000,
    0x3fece00000000000,
    0x3feca00000000000,
    0x3fec800000000000,
    0x3fec400000000000,
    0x3fec000000000000,
    0x3febe00000000000,
    0x3feba00000000000,
    0x3feb800000000000,
    0x3feb400000000000,
    0x3feb200000000000,
    0x3feb000000000000,
    0x3feac00000000000,
    0x3feaa00000000000,
    0x3fea600000000000,
    0x3fea400000000000,
    0x3fea200000000000,
    0x3fe9e00000000000,
    0x3fe9c00000000000,
    0x3fe9a00000000000,
    0x3fe9800000000000,
    0x3fe9400000000000,
    0x3fe9200000000000,
    0x3fe9000000000000,
    0x3fe8e00000000000,
    0x3fe8a00000000000,
    0x3fe8800000000000,
    0x3fe8600000000000,
    0x3fe8400000000000,
    0x3fe8200000000000,
    0x3fe8000000000000,
    0x3fe7e00000000000,
    0x3fe7a00000000000,
    0x3fe7800000000000,
    0x3fe7600000000000,
    0x3fe7400000000000,
    0x3fe7200000000000,
    0x3fe7000000000000,
    0x3fe6e00000000000,
    0x3fe6c00000000000,
    0x3fe6a00000000000,
    0x3fe6800000000000,
    0x3fe6600000000000,
    0x3fe6400000000000,
    0x3fe6200000000000,
    0x3fe6000000000000,
    0x3fe5e00000000000,
    0x3fe5c00000000000,
    0x3fe5a00000000000,
    0x3fe5800000000000,
    0x3fe5800000000000,
    0x3fe5600000000000,
    0x3fe5400000000000,
    0x3fe5200000000000,
    0x3fe5000000000000,
    0x3fe4e00000000000,
    0x3fe4c00000000000,
    0x3fe4a00000000000,
    0x3fe4a00000000000,
    0x3fe4800000000000,
    0x3fe4600000000000,
    0x3fe4400000000000,
    0x3fe4200000000000,
    0x3fe4200000000000,
    0x3fe4000000000000,
    0x3fe3e00000000000,
    0x3fe3c00000000000,
    0x3fe3c00000000000,
    0x3fe3a00000000000,
    0x3fe3800000000000,
    0x3fe3600000000000,
    0x3fe3600000000000,
    0x3fe3400000000000,
    0x3fe3200000000000,
    0x3fe3000000000000,
    0x3fe3000000000000,
    0x3fe2e00000000000,
    0x3fe2c00000000000,
    0x3fe2c00000000000,
    0x3fe2a00000000000,
    0x3fe2800000000000,
    0x3fe2800000000000,
    0x3fe2600000000000,
    0x3fe2400000000000,
    0x3fe2400000000000,
    0x3fe2200000000000,
    0x3fe2000000000000,
    0x3fe2000000000000,
    0x3fe1e00000000000,
    0x3fe1c00000000000,
    0x3fe1c00000000000,
    0x3fe1a00000000000,
    0x3fe1a00000000000,
    0x3fe1800000000000,
    0x3fe1600000000000,
    0x3fe1600000000000,
    0x3fe1400000000000,
    0x3fe1400000000000,
    0x3fe1200000000000,
    0x3fe1200000000000,
    0x3fe1000000000000,
    0x3fe0e00000000000,
    0x3fe0e00000000000,
    0x3fe0c00000000000,
    0x3fe0c00000000000,
    0x3fe0a00000000000,
    0x3fe0a00000000000,
    0x3fe0800000000000,
    0x3fe0800000000000,
    0x3fe0600000000000,
    0x3fe0600000000000,
    0x3fe0400000000000,
    0x3fe0400000000000,
    0x3fe0200000000000,
    0x3fe0200000000000,
    0x3fe0000000000000,
];

// Extra constants for exact range reduction when FMA instructions are not
// available:
// r * c - 1 for r = 2^-8 * nearestint( 2^8 / (1 + i * 2^-7))
//           and c = 1 + i * 2^-7
//           with i = 0..128.
pub(crate) static RCM1: [u64; 129] = [
    0x0000000000000000,
    0xbf10000000000000,
    0xbf30000000000000,
    0xbf42000000000000,
    0xbf50000000000000,
    0xbf59000000000000,
    0x3f5f000000000000,
    0x3f52800000000000,
    0x3f30000000000000,
    0xbf49000000000000,
    0xbf5f000000000000,
    0x3f52000000000000,
    0xbf30000000000000,
    0xbf5c000000000000,
    0x3f51000000000000,
    0xbf45000000000000,
    0x3f60000000000000,
    0x3f10000000000000,
    0xbf60000000000000,
    0x3f3a000000000000,
    0xbf5e000000000000,
    0x3f38000000000000,
    0xbf61000000000000,
    0xbf00000000000000,
    0x3f60000000000000,
    0xbf4a000000000000,
    0x3f51000000000000,
    0xbf5f800000000000,
    0xbf30000000000000,
    0x3f56800000000000,
    0xbf5f000000000000,
    0xbf3c000000000000,
    0x3f50000000000000,
    0x3f63000000000000,
    0xbf56000000000000,
    0xbf24000000000000,
    0x3f50000000000000,
    0x3f60c00000000000,
    0xbf60800000000000,
    0xbf52000000000000,
    0xbf30000000000000,
    0x3f42000000000000,
    0x3f55000000000000,
    0x3f60000000000000,
    0x3f65000000000000,
    0xbf61c00000000000,
    0xbf5c000000000000,
    0xbf55800000000000,
    0xbf50000000000000,
    0xbf47000000000000,
    0xbf40000000000000,
    0xbf36000000000000,
    0xbf30000000000000,
    0xbf2c000000000000,
    0xbf30000000000000,
    0xbf36000000000000,
    0xbf40000000000000,
    0xbf47000000000000,
    0xbf50000000000000,
    0xbf55800000000000,
    0xbf5c000000000000,
    0xbf61c00000000000,
    0xbf66000000000000,
    0x3f65000000000000,
    0x3f60000000000000,
    0x3f55000000000000,
    0x3f42000000000000,
    0xbf30000000000000,
    0xbf52000000000000,
    0xbf60800000000000,
    0xbf68800000000000,
    0x3f60c00000000000,
    0x3f50000000000000,
    0xbf24000000000000,
    0xbf56000000000000,
    0xbf65400000000000,
    0x3f63000000000000,
    0x3f50000000000000,
    0xbf3c000000000000,
    0xbf5f000000000000,
    0x3f68000000000000,
    0x3f56800000000000,
    0xbf30000000000000,
    0xbf5f800000000000,
    0x3f67000000000000,
    0x3f51000000000000,
    0xbf4a000000000000,
    0xbf66000000000000,
    0x3f60000000000000,
    0xbf00000000000000,
    0xbf61000000000000,
    0x3f64800000000000,
    0x3f38000000000000,
    0xbf5e000000000000,
    0x3f66000000000000,
    0x3f3a000000000000,
    0xbf60000000000000,
    0x3f64800000000000,
    0x3f10000000000000,
    0xbf64000000000000,
    0x3f60000000000000,
    0xbf45000000000000,
    0xbf6b000000000000,
    0x3f51000000000000,
    0xbf5c000000000000,
    0x3f65400000000000,
    0xbf30000000000000,
    0xbf69c00000000000,
    0x3f52000000000000,
    0xbf5f000000000000,
    0x3f63000000000000,
    0xbf49000000000000,
    0x3f6c000000000000,
    0x3f30000000000000,
    0xbf68800000000000,
    0x3f52800000000000,
    0xbf62000000000000,
    0x3f5f000000000000,
    0xbf59000000000000,
    0x3f64c00000000000,
    0xbf50000000000000,
    0x3f69000000000000,
    0xbf42000000000000,
    0x3f6c400000000000,
    0xbf30000000000000,
    0x3f6e800000000000,
    0xbf10000000000000,
    0x3f6fc00000000000,
    0x0000000000000000,
];

pub(crate) static LOG_R1_DD: crate::common::Al16<[(u64, u64); 129]> = crate::common::Al16([
    (0x0000000000000000, 0x0000000000000000),
    (0xbd10c76b999d2be8, 0x3f80101575890000),
    (0xbd23dc5b06e2f7d2, 0x3f90205658938000),
    (0xbd2aa0ba325a0c34, 0x3f98492528c90000),
    (0x3d0111c05cf1d753, 0x3fa0415d89e74000),
    (0xbd2c167375bdfd28, 0x3fa466aed42e0000),
    (0xbd029efbec19afa2, 0x3fa67c94f2d4c000),
    (0x3d20fc1a353bb42e, 0x3faaaef2d0fb0000),
    (0xbd0e113e4fc93b7b, 0x3faeea31c006c000),
    (0xbd25325d560d9e9b, 0x3fb1973bd1466000),
    (0x3d2cc85ea5db4ed7, 0x3fb3bdf5a7d1e000),
    (0xbcf53a2582f4e1ef, 0x3fb4d3115d208000),
    (0x3cec1e8da99ded32, 0x3fb700d30aeac000),
    (0x3d23115c3abd47da, 0x3fb9335e5d594000),
    (0xbd0e42b6b94407c8, 0x3fba4e7640b1c000),
    (0x3d2646d1c65aacd3, 0x3fbc885801bc4000),
    (0x3d1a89401fa71733, 0x3fbda72763844000),
    (0xbd2534d64fa10afd, 0x3fbfe89139dbe000),
    (0x3d21ef78ce2d07f2, 0x3fc1178e8227e000),
    (0x3d2ca78e44389934, 0x3fc1aa2b7e23f000),
    (0x3d039d6ccb81b4a1, 0x3fc2d1610c868000),
    (0x3cc62fa8234b7289, 0x3fc365fcb0159000),
    (0x3d25837954fdb678, 0x3fc4913d8333b000),
    (0x3d2633e8e5697dc7, 0x3fc527e5e4a1b000),
    (0xbd127023eb68981c, 0x3fc5bf406b544000),
    (0xbd25118de59c21e1, 0x3fc6f0128b757000),
    (0xbd1c661070914305, 0x3fc7898d85445000),
    (0xbd073d54aae92cd1, 0x3fc8beafeb390000),
    (0x3d07f22858a0ff6f, 0x3fc95a5adcf70000),
    (0x3d29904d6865817a, 0x3fc9f6c407089000),
    (0xbd0c358d4eace1aa, 0x3fcb31d8575bd000),
    (0xbd2d4bc4595412b6, 0x3fcbd087383be000),
    (0xbcf1ec72c5962bd2, 0x3fcc6ffbc6f01000),
    (0xbd084a7e75b6f6e4, 0x3fcd1037f2656000),
    (0x3cc212276041f430, 0x3fce530effe71000),
    (0xbcca211565bb8e11, 0x3fcef5ade4dd0000),
    (0x3d1bcbecca0cdf30, 0x3fcf991c6cb3b000),
    (0xbd16f08c1485e94a, 0x3fd01eae5626c800),
    (0x3d27188b163ceae9, 0x3fd0c42d67616000),
    (0xbd2c210e63a5f01c, 0x3fd1178e8227e800),
    (0x3d2b9acdf7a51681, 0x3fd16b5ccbacf800),
    (0x3d2ca6ed5147bdb7, 0x3fd1bf99635a6800),
    (0x3d0a87deba46baea, 0x3fd214456d0eb800),
    (0x3d2c93c1df5bb3b6, 0x3fd269621134d800),
    (0x3d2a9cfa4a5004f4, 0x3fd2bef07cdc9000),
    (0x3d116ecdb0f177c8, 0x3fd36b6776be1000),
    (0x3d183b54b606bd5c, 0x3fd3c25277333000),
    (0x3d08e436ec90e09d, 0x3fd419b423d5e800),
    (0xbd2f27ce0967d675, 0x3fd4718dc271c800),
    (0xbd2e20891b0ad8a4, 0x3fd4c9e09e173000),
    (0x3d2ebe708164c759, 0x3fd522ae0738a000),
    (0x3d1fadedee5d40ef, 0x3fd57bf753c8d000),
    (0xbd0a0b2a08a465dc, 0x3fd5d5bddf596000),
    (0xbd2db623e731ae00, 0x3fd630030b3ab000),
    (0x3d20a0d32756eba0, 0x3fd68ac83e9c6800),
    (0x3d1721657c222d87, 0x3fd6e60ee6af1800),
    (0x3d2d8b0949dc60b3, 0x3fd741d876c67800),
    (0x3d29ec7d2efd1778, 0x3fd79e26687cf800),
    (0xbd272090c812566a, 0x3fd7fafa3bd81800),
    (0x3d2fd56f3333778a, 0x3fd85855776dc800),
    (0xbd205ae1e5e70470, 0x3fd8b639a88b3000),
    (0xbd1766b52ee6307d, 0x3fd914a8635bf800),
    (0xbd152313a502d9f0, 0x3fd973a343135800),
    (0xbd152313a502d9f0, 0x3fd973a343135800),
    (0xbd26279e10d0c0b0, 0x3fd9d32bea15f000),
    (0x3d23c6457f9d79f5, 0x3fda33440224f800),
    (0x3d1e36f2bea77a5d, 0x3fda93ed3c8ad800),
    (0xbd217cc552774458, 0x3fdaf5295248d000),
    (0x3d1095252d841995, 0x3fdb56fa04462800),
    (0x3d27d85bf40a666d, 0x3fdbb9611b80e000),
    (0x3d2cec807fe8e180, 0x3fdc1c60693fa000),
    (0x3d2cec807fe8e180, 0x3fdc1c60693fa000),
    (0xbd29b6ddc15249ae, 0x3fdc7ff9c7455800),
    (0xbd0797c33ec7a6b0, 0x3fdce42f18064800),
    (0x3d235bafe9a767a8, 0x3fdd490246def800),
    (0xbd1ea42d60dc616a, 0x3fddae75484c9800),
    (0xbd1ea42d60dc616a, 0x3fddae75484c9800),
    (0xbd1326b207322938, 0x3fde148a1a272800),
    (0xbd2465505372bd08, 0x3fde7b42c3ddb000),
    (0x3d2f27f45a470251, 0x3fdee2a156b41000),
    (0x3d2f27f45a470251, 0x3fdee2a156b41000),
    (0x3d12cde56f014a8b, 0x3fdf4aa7ee031800),
    (0x3d0085fa3c164935, 0x3fdfb358af7a4800),
    (0xbd053ba3b1727b1c, 0x3fe00e5ae5b20800),
    (0xbd053ba3b1727b1c, 0x3fe00e5ae5b20800),
    (0xbd04c45fe79539e0, 0x3fe04360be760400),
    (0x3d26812241edf5fd, 0x3fe078bf0533c400),
    (0x3d1f486b887e7e27, 0x3fe0ae76e2d05400),
    (0x3d1f486b887e7e27, 0x3fe0ae76e2d05400),
    (0x3d1c299807801742, 0x3fe0e4898611cc00),
    (0xbd258647bb9ddcb2, 0x3fe11af823c75c00),
    (0xbd258647bb9ddcb2, 0x3fe11af823c75c00),
    (0xbd2edd97a293ae49, 0x3fe151c3f6f29800),
    (0x3d14cc4ef8ab4650, 0x3fe188ee40f23c00),
    (0x3d14cc4ef8ab4650, 0x3fe188ee40f23c00),
    (0x3cccacdeed70e667, 0x3fe1c07849ae6000),
    (0xbd2a7242c9fe81d3, 0x3fe1f8635fc61800),
    (0xbd2a7242c9fe81d3, 0x3fe1f8635fc61800),
    (0x3d12fc066e48667b, 0x3fe230b0d8bebc00),
    (0xbd0b61f105226250, 0x3fe269621134dc00),
    (0xbd0b61f105226250, 0x3fe269621134dc00),
    (0x3d206d2be797882d, 0x3fe2a2786d0ec000),
    (0xbd17a6e507b9dc11, 0x3fe2dbf557b0e000),
    (0xbd17a6e507b9dc11, 0x3fe2dbf557b0e000),
    (0xbd274e93c5a0ed9c, 0x3fe315da44340800),
    (0xbd274e93c5a0ed9c, 0x3fe315da44340800),
    (0x3d10b83f9527e6ac, 0x3fe35028ad9d8c00),
    (0xbd218b7abb5569a4, 0x3fe38ae217197800),
    (0xbd218b7abb5569a4, 0x3fe38ae217197800),
    (0xbd02b7367cfe13c2, 0x3fe3c6080c36c000),
    (0xbd02b7367cfe13c2, 0x3fe3c6080c36c000),
    (0xbd26ce7930f0c74c, 0x3fe4019c2125cc00),
    (0xbd26ce7930f0c74c, 0x3fe4019c2125cc00),
    (0xbcfd984f481051f7, 0x3fe43d9ff2f92400),
    (0xbd22cb6af94d60aa, 0x3fe47a1527e8a400),
    (0xbd22cb6af94d60aa, 0x3fe47a1527e8a400),
    (0x3cef7115ed4c541c, 0x3fe4b6fd6f970c00),
    (0x3cef7115ed4c541c, 0x3fe4b6fd6f970c00),
    (0xbd2e6c516d93b8fb, 0x3fe4f45a835a5000),
    (0xbd2e6c516d93b8fb, 0x3fe4f45a835a5000),
    (0x3d05ccc45d257531, 0x3fe5322e26867800),
    (0x3d05ccc45d257531, 0x3fe5322e26867800),
    (0x3d09980bff3303dd, 0x3fe5707a26bb8c00),
    (0x3d09980bff3303dd, 0x3fe5707a26bb8c00),
    (0x3d2dfa63ac10c9fb, 0x3fe5af405c364800),
    (0x3d2dfa63ac10c9fb, 0x3fe5af405c364800),
    (0x3d2202380cda46be, 0x3fe5ee82aa241800),
    (0x3d2202380cda46be, 0x3fe5ee82aa241800),
    (0x0000000000000000, 0x0000000000000000),
]);

/// log1p(x) for finite x > -1 with |x| >= 2^-12 (LLVM-libc's fast path), as
/// (h, l, err) with |h + l - log1p(x)| < err; `BIG` is x >= 2^53.
#[inline(always)]
fn log1p_table<B: ExpfBackend, const BIG: bool>(x: f64, bk: &B) -> (f64, f64, f64) {
    const EXP_BIAS: u16 = (1u16 << (11 - 1u16)) - 1u16;

    // 1 + x exactly. The fast two-sum (1, x) is exact for -1 < x < 2^53 (for x >= 1,
    // s - 1 is exact since 1 + x <= 2^53, and the error by Sterbenz's lemma, as noted in
    // CORE-MATH's log1p). For x >= 2^53, ulp(x) >= 2 and x + 1 is the pair (x, 1) as it
    // stands; above 2^127 the low part is dropped below (m_lo). Callers keep x >= 2^53 in
    // a separate function: a select here lengthens the latency of every call.
    let x_dd = if BIG {
        DoubleDouble::new(1.0, x)
    } else {
        DoubleDouble::from_exact_add(1.0, x)
    };

    // At this point, x_dd is the exact sum of 1 + x:
    //   x_dd.hi + x_dd.lo = x + 1.0 exactly.
    //   |x_dd.hi| >= 2^-54
    //   |x_dd.lo| < ulp(x_dd.hi)

    let xhi_bits = x_dd.hi.to_bits();
    let xhi_frac = xhi_bits & ((1u64 << 52) - 1);
    let x_u = xhi_bits;
    // Range reduction:
    // Find k such that |x_hi - k * 2^-7| <= 2^-8.
    let idx: i32 = ((xhi_frac.wrapping_add(1u64 << (52 - 8))) >> (52 - 7)) as i32;
    let x_e = (get_exponent_f64(f64::from_bits(xhi_bits)) as i32).wrapping_add(idx >> 7);
    let e_x = x_e as f64;

    // hi is exact
    // ulp(hi) = ulp(LOG_2_HI) = ulp(LOG_R1_DD[idx].hi) = 2^-43

    let r_dd = LOG_R1_DD.0[idx as usize];
    static OPQ_K: crate::common::Opq<[f64; 7]> = crate::common::Opq([
        f64::from_bits(0x3fe62e42fefa3800),
        f64::from_bits(0x3d2ef35793c76730),
        f64::from_bits(0x3fd5555555555166),
        f64::from_bits(0x3fc99999a8718a60),
        f64::from_bits(0xbfcfffffffdb7746),
        f64::from_bits(0x3fc24335555ddbe5),
        f64::from_bits(0xbfc555874ce8ce22),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);

    let hi = bk.fma(e_x, opq_k[0], f64::from_bits(r_dd.1));
    // lo errors < |e_x| * ulp(LOG_2_LO) + ulp(LOG_R1[idx].lo)
    //           <= 2^11 * 2^(-43-53) = 2^-85
    let lo = bk.fma(e_x, opq_k[1], f64::from_bits(r_dd.0));

    // Scale x_dd by 2^(-xh_bits.get_exponent()).
    let s_u: i64 = (x_u & EXP_MASK) as i64 - (EXP_BIAS as i64).wrapping_shl(52);
    // Normalize arguments:
    //   1 <= m_dd.hi < 2
    //   |m_dd.lo| < 2^-52.
    // This is exact.
    let m_hi = 1f64.to_bits() | xhi_frac;

    let m_lo = if x_dd.lo.abs() > x_dd.hi * f64::from_bits(0x3800000000000000) {
        (x_dd.lo.to_bits() as i64).wrapping_sub(s_u)
    } else {
        0
    };

    let m_dd = DoubleDouble::new(f64::from_bits(m_lo as u64), f64::from_bits(m_hi));

    // Perform range reduction:
    //   r * m - 1 = r * (m_dd.hi + m_dd.lo) - 1
    //             = (r * m_dd.hi - 1) + r * m_dd.lo
    //             = v_hi + (v_lo.hi + v_lo.lo)
    // where:
    //   v_hi = r * m_dd.hi - 1          (exact)
    //   v_lo.hi + v_lo.lo = r * m_dd.lo (exact)
    // Bounds on the values:
    //   -0x1.69000000000edp-8 < r * m - 1 < 0x1.7f00000000081p-8
    //   |v_lo.hi| <= |r| * |m_dd.lo| < 2^-52
    //   |v_lo.lo| < ulp(v_lo.hi) <= 2^(-52 - 53) = 2^(-105)
    let r = R1[idx as usize];
    let v_lo = bk.exact_mult(m_dd.lo, f64::from_bits(r));
    let v_hi = if B::HAS_FMA {
        bk.fma(f64::from_bits(r), m_dd.hi, -1.0) // Exact.
    } else {
        let c = f64::from_bits(
            (idx as u64)
                .wrapping_shl(52 - 7)
                .wrapping_add(0x3FF0_0000_0000_0000u64),
        );
        bk.fma(
            f64::from_bits(r),
            m_dd.hi - c,
            f64::from_bits(RCM1[idx as usize]),
        ) // Exact
    };

    // Range reduction output:
    //   -0x1.69000000000edp-8 < v_hi + v_lo < 0x1.7f00000000081p-8
    //   |v_dd.lo| < ulp(v_dd.hi) <= 2^(-7 - 53) = 2^-60
    let mut v_dd = DoubleDouble::from_exact_add(v_hi, v_lo.hi);
    v_dd.lo += v_lo.lo;

    // Exact sum:
    //   r1.hi + r1.lo = e_x * log(2)_hi - log(r)_hi + u
    let r1 = DoubleDouble::from_exact_add(hi, v_dd.hi);

    // Degree-7 minimax polynomial log(1 + v) ~ v - v^2 / 2 + ...
    // generated by Sollya with:
    // > P = fpminimax(log(1 + x)/x, 6, [|1, 1, D...|],
    //                 [-0x1.69000000000edp-8, 0x1.7f00000000081p-8]);

    //   C * ulp(v_sq) + err_hi
    let v_sq = v_dd.hi * v_dd.hi;
    let p0 = bk.fma(v_dd.hi, opq_k[2], -0.5);
    let p1 = bk.fma(v_dd.hi, opq_k[3], opq_k[4]);
    let p2 = bk.fma(v_dd.hi, opq_k[5], opq_k[6]);
    let q = bk.fma(v_sq, p2, p1);
    let q = bk.fma(v_sq, q, p0);
    let p = bk.fma(v_sq, q, (v_dd.lo + r1.lo) + lo);

    const ERR_HI: [f64; 2] = [f64::from_bits(0x3aa0000000000000), 0.0];
    let err_hi = ERR_HI[if hi == 0.0 { 1 } else { 0 }];

    let err = bk.fma(v_sq, f64::from_bits(0x3ce0000000000000), err_hi);

    (r1.hi, p, err)
}

/// f_log1p for x >= 2^53.
#[inline(always)]
fn log1p_big_impl<B: ExpfBackend>(x: f64, bk: &B) -> f64 {
    let (h, p, err) = log1p_table::<B, true>(x, bk);
    let left = h + (p - err);
    let right = h + (p + err);
    if left == right {
        return left;
    }
    log1p_mid(x)
}

#[inline(never)]
fn log1p_big(x: f64) -> f64 {
    log1p_big_impl(x, &GenericExpfBackend {})
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[inline(never)]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn log1p_big_fma(x: f64) -> f64 {
    log1p_big_impl(x, &crate::exponents::FmaBackend {})
}

/// The |x| >= 2^-5 part of `log1pb_table` for x >= 2^53.
#[inline(never)]
fn log1pb_table_big(x: f64, c: DoubleDouble, ck: f64) -> (f64, f64, f64) {
    let (h, p, err) = log1p_table::<GenericExpfBackend, true>(x, &GenericExpfBackend {});
    log_scaled(h, p, err, c, ck, &GenericExpfBackend {})
}

#[inline(always)]
fn log1p_gen<B: ExpfBackend>(
    x: f64,
    bk: B,
    small: fn(f64, u64) -> f64,
    big: fn(f64) -> f64,
) -> f64 {
    let x_u = x.to_bits();
    let e = (((x_u >> 52) & 0x7ff) as i32).wrapping_sub(0x3ff);

    if e == 0x400 || x == 0. || x <= -1.0 {
        /* case NaN/Inf, +/-0 or x <= -1 */
        if e == 0x400 && x.to_bits() != 0xfffu64 << 52 {
            /* NaN or + Inf*/
            return x + x;
        }
        if x <= -1.0
        /* we use the fact that NaN < -1 is false */
        {
            /* log2p(x<-1) is NaN, log2p(-1) is -Inf and raises DivByZero */
            return if x < -1.0 {
                f64::NAN
            } else {
                // x=-1
                f64::NEG_INFINITY
            };
        }
        return x + x; /* +/-0 */
    }

    let ax = x_u.wrapping_shl(1);

    if ax < 0x7e60000000000000u64 {
        // |x| < 2^-12
        // check case x tiny first to avoid spurious underflow in x*x
        if ax < 0x7940000000000000u64 {
            // |x| < 0x1p-53
            if ax == 0 {
                return x;
            }
            /* we have underflow when |x| < 2^-1022, or when |x| = 2^-1022 and
            the result is smaller than 2^-1022 in absolute value */
            let res = dyad_fmla(x.abs(), f64::from_bits(0xbc90000000000000), x);
            return res;
        }
        return small(x, ax);
    }

    if (x_u as i64) >= 0x4340_0000_0000_0000i64 {
        return big(x);
    }
    let (h, p, err) = log1p_table::<B, false>(x, &bk);
    let left = h + (p - err);
    let right = h + (p + err);
    // Ziv's test to see if fast pass is accurate enough.
    if left == right {
        return left;
    }
    log1p_mid(x)
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn log1p_fma_impl(x: f64) -> f64 {
    log1p_gen(
        x,
        crate::exponents::FmaBackend {},
        |x, ax| unsafe { log1p_small_fma(x, ax) },
        |x| unsafe { log1p_big_fma(x) },
    )
}

/// Computes log(x+1)
///
/// Correctly rounded (to nearest).
pub fn f_log1p(x: f64) -> f64 {
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        log1p_gen(x, GenericExpfBackend {}, log1p_small, log1p_big)
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "fma"
    ))]
    {
        log1p_gen(x, crate::exponents::FmaBackend {}, log1p_small, log1p_big)
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ))]
    {
        use std::sync::OnceLock;
        static EXECUTOR: OnceLock<unsafe fn(f64) -> f64> = OnceLock::new();
        let q = EXECUTOR.get_or_init(|| {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("fma")
            {
                log1p_fma_impl
            } else {
                fn def_log1p(x: f64) -> f64 {
                    log1p_gen(x, GenericExpfBackend {}, log1p_small, log1p_big)
                }
                def_log1p
            }
        });
        unsafe { q(x) }
    }
}

/// Second stage for |x| >= 2^-12: the polynomial of `log1p_small` below 1/16, whose
/// error is a factor |x| smaller than the first stage's.
#[cold]
#[inline(never)]
fn log1p_mid(x: f64) -> f64 {
    let ax = x.to_bits().wrapping_shl(1);
    if ax < 0x7f60000000000000u64 {
        return log1p_small(x, ax);
    }
    log1p_accurate(x)
}

/// The 2^-12 <= |x| < 1/16 branch of `log1p_small_parts`: ln1 + ln0 within
/// |eps| = 0x1.b6p-52|x|^3, with x2 = x*x. For smaller |x| down to 2^-900, the bound
/// also needs the two roundings of ln0 near ln1 (below 2^-106|x| each, and absolute
/// 2^-1074 under underflow): |x|*(0x1.b6p-52 x^2 + 2^-104) in all.
#[inline(always)]
fn log1p_poly12<B: ExpfBackend>(x: f64, x2: f64, bk: &B) -> (f64, f64, f64) {
    static C: [f64; 12] = [
        f64::from_bits(0x3fd5555555555555),
        f64::from_bits(0xbfd0000000000000),
        f64::from_bits(0x3fc9999999999b41),
        f64::from_bits(0xbfc555555555583b),
        f64::from_bits(0x3fc24924923f39e0),
        f64::from_bits(0xbfbfffffffe42e43),
        f64::from_bits(0x3fbc71c75511d70b),
        f64::from_bits(0xbfb99999de10510f),
        f64::from_bits(0x3fb7457e81b175f6),
        f64::from_bits(0xbfb554fb43e54e0f),
        f64::from_bits(0x3fb3ed68744f3d18),
        f64::from_bits(0xbfb28558ad5a7ac4),
    ];
    let cs = crate::common::opaque_ref(&C);
    let c = |i: usize| cs[i];
    let x3 = x2 * x;
    let x4 = x2 * x2;
    let hx = -0.5 * x;
    // ln1 + ln0 = x - x^2/2, rounding only ln0 (ln1 = RN(x + p.hi), and
    // x + p.hi - ln1 is exact)
    let p = bk.exact_mult(hx, x);
    let DoubleDouble { hi: ln1, lo: e } = DoubleDouble::from_exact_add(x, p.hi);
    let q0 = bk.fma(x2, bk.fma(x, c(3), c(2)), bk.fma(x, c(1), c(0)));
    let q1 = bk.fma(x2, bk.fma(x, c(7), c(6)), bk.fma(x, c(5), c(4)));
    let q2 = bk.fma(x2, bk.fma(x, c(11), c(10)), bk.fma(x, c(9), c(8)));
    let f = bk.fma(x4, bk.fma(x4, q2, q1), q0);
    let ln0 = bk.fma(x3, f, e + p.lo);
    let eps = x3 * f64::from_bits(0x3cbb600000000000);
    (ln1, ln0, eps)
}

/// log1p(x) for 2^-53 <= |x| < 1/16 (`ax` = bits of x shifted left by one), the
/// first stage of CORE-MATH's `cr_log1p` (Paul Zimmermann and Tom Hubrecht):
/// ln1 + ln0 within eps, |eps| = 0x1.ap-64|x| below 2^-12 (ln1 = x), and
/// 0x1.b6p-52|x|^3 above, where x - x^2/2 is split exactly into ln1 + ln0 up to the
/// rounding of ln0.
#[inline(always)]
fn log1p_small_parts<B: ExpfBackend>(x: f64, ax: u64, bk: &B) -> (f64, f64, f64) {
    let x2 = x * x;
    let (ln1, ln0, eps);
    static OPQ_K: crate::common::Opq<[f64; 3]> = crate::common::Opq([
        f64::from_bits(0x3fc99999b442f73f),
        f64::from_bits(0xbfd000000d5555e1),
        f64::from_bits(0x3fd5555555555551),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    if ax < 0x7e60000000000000u64 {
        // |x| < 2^-12
        ln1 = x;
        eps = f64::from_bits(0x3bfa000000000000) * x;
        // CORE-MATH's degree-3 fit for 0x1.19bp-21 <= |x| < 2^-12 also serves below
        // 0x1.19bp-21 (no branch): there its error, about 3*2^-54 x^2 from C[0] plus
        // 2^-53 x^2 of rounding, is below 2^-72|x|, far under eps.
        ln0 = x2
            * bk.fma(
                x2,
                bk.fma(x, opq_k[0], opq_k[1]),
                bk.fma(x, opq_k[2], f64::from_bits(0xbfdffffffffffffd)),
            );
    } else {
        let (h, l, e) = log1p_poly12(x, x2, bk);
        ln1 = h;
        ln0 = l;
        eps = e;
    }
    (ln1, ln0, eps.abs())
}

/// Correctly rounded log1p(x) for 2^-53 <= |x| < 1/16, from `log1p_small_parts`.
#[inline(always)]
fn log1p_small_impl<B: ExpfBackend>(x: f64, ax: u64, bk: &B) -> f64 {
    let (ln1, ln0, eps) = log1p_small_parts(x, ax, bk);
    let lb = ln1 + (ln0 - eps);
    let ub = ln1 + (ln0 + eps);
    if lb != ub {
        return log1p_accurate(x);
    }
    lb
}

#[inline(never)]
fn log1p_small(x: f64, ax: u64) -> f64 {
    log1p_small_impl(x, ax, &GenericExpfBackend {})
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[inline(never)]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn log1p_small_fma(x: f64, ax: u64) -> f64 {
    log1p_small_impl(x, ax, &crate::exponents::FmaBackend {})
}

/// First stage of log1p(x)*(c.hi + c.lo) for 2^-900 <= |x| < 2^-5, as (rh, rl, err)
/// with |rh + rl - log1p(x)*c| < err (up to the sign of err).
///
/// One polynomial, `log1p_poly12`, where `log1p_table` has no table term
/// and an error relative to |x| only: there |ln0| < 2^-52|x| and |rh| > 0.984|x|c, so
/// the bound of `log_scaled` on the error |x|*(0x1.b6p-52 x^2 + 2^-104) of
/// `log1p_poly12` is below |rh|*(0x1.bdp-52 x^2 + 2^-101.1).
#[inline(always)]
pub(crate) fn log1pb_small<B: ExpfBackend>(x: f64, c: DoubleDouble, bk: &B) -> (f64, f64, f64) {
    let x2 = x * x;
    let (h, l, _) = log1p_poly12(x, x2, bk);
    let r = bk.exact_mult(h, c.hi);
    let rl = bk.fma(l, c.hi, bk.fma(h, c.lo, r.lo));
    let e = r.hi
        * bk.fma(
            x2,
            f64::from_bits(0x3cbc000000000000), // 0x1.cp-52
            f64::from_bits(0x39a0000000000000), // 2^-101
        );
    (r.hi, rl, e)
}

/// The |x| >= 2^-5 part of the first stage of log1p(x)*(c.hi + c.lo), from
/// `log1p_table` and `log_scaled`.
#[inline(always)]
pub(crate) fn log1pb_table<B: ExpfBackend>(
    x: f64,
    c: DoubleDouble,
    ck: f64,
    bk: &B,
) -> (f64, f64, f64) {
    if (x.to_bits() as i64) >= 0x4340_0000_0000_0000i64 {
        return log1pb_table_big(x, c, ck);
    }
    let (h, p, err) = log1p_table::<B, false>(x, bk);
    log_scaled(h, p, err, c, ck, bk)
}

/// log1p(x)*(c.hi + c.lo) for finite x > -1, 2^-900 <= |x|, after the first stage
/// failed: the polynomial of `log1p_small_parts` for 2^-5 <= |x| < 1/16 (a factor |x|
/// more accurate than `log1p_table`), then `hard`. `c` and `ck` as in `log_scaled`.
#[inline(always)]
pub(crate) fn log1pb_mid(x: f64, c: DoubleDouble, ck: f64, hard: fn(f64) -> f64) -> f64 {
    let ax = x.to_bits().wrapping_shl(1);
    if ax >= 0x7f40000000000000u64 && ax < 0x7f60000000000000u64 {
        let (h, l, err) = log1p_small_parts(x, ax, &GenericExpfBackend {});
        let (rh, rl, e) = log_scaled(h, l, err, c, ck, &GenericExpfBackend {});
        let ub = rh + (rl + e);
        let lb = rh + (rl - e);
        if ub == lb {
            return lb;
        }
    }
    hard(x)
}

/// log1p(x) for finite x > -1, x != 0, within about 2^-118 relative.
///
/// 1 + x = zh + zl exactly and log1p(x) = log(zh) + log1p(r), r = zl/zh, |r| <= 2^-53:
/// log1p(r) = r - r^2/2 + r^3/3 to within 2^-212. `log_dyadic` is accurate to about
/// 2^-119 relative. The reciprocal of zh takes a second Newton step, so r is accurate
/// to about 2^-127 relative: for |x| >= 2^-53 that is below 2^-180 against
/// |log1p(x)| > 2^-54, and below, where zh is 1 or 1 - 2^-53, r carries all of x.
pub(crate) fn log1p_dyadic(x: f64) -> DyadicFloat128 {
    const ONE: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -127,
        mantissa: 0x8000_0000_0000_0000_0000_0000_0000_0000_u128,
    };
    const THIRD: DyadicFloat128 = DyadicFloat128 {
        sign: DyadicSign::Pos,
        exponent: -129,
        mantissa: 0xaaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaab_u128,
    };
    let z = DoubleDouble::from_full_exact_add(1.0, x);
    let mut l = log_dyadic(z.hi);
    if z.lo != 0.0 {
        let mut rc = DyadicFloat128::accurate_reciprocal(z.hi);
        let q = ONE + DyadicFloat128::new_from_f64(-z.hi) * rc;
        rc = rc + rc * q;
        let r = DyadicFloat128::new_from_f64(z.lo) * rc;
        let r2 = r * r;
        let r3 = r2 * r * THIRD;
        let mut h2 = r2;
        h2.exponent -= 1;
        l = l + ((r - h2) + r3);
    }
    l
}

/// Correctly rounded log1p(x) for finite x > -1, 2^-53 <= |x|: the first stage
/// failed its rounding test.
///
/// For |x| < 2^-10, the triple-double evaluation of CORE-MATH (`as_log1p_refine`,
/// Paul Zimmermann and Tom Hubrecht), log1p(x) = x + t: t = -x^2/2 + x^3*S(x) in
/// double-double is accurate to about 2^-100|t|, far below ulp(x), and the final
/// sum breaks a tie on a power-of-two middle part by the sign of the low part.
///
/// Otherwise `log1p_dyadic`, accurate to about 2^-118 relative, while the hardest case
/// for |x| >= 2^-12 lies 2^-62 ulp from a rounding boundary.
#[cold]
#[inline(never)]
fn log1p_accurate(x: f64) -> f64 {
    let ax = x.to_bits().wrapping_shl(1);
    if ax < 0x7ea0000000000000u64 {
        return log1p_tiny_refine(x);
    }
    log1p_dyadic(x).fast_as_f64()
}

/// The |x| < 2^-10 branch of CORE-MATH's `as_log1p_refine`, for 2^-53 <= |x|.
fn log1p_tiny_refine(x: f64) -> f64 {
    // CZ[0..4] in double-double (lo, hi); CZ[4] is in OPQ_K below.
    static CZ: crate::common::Opq<[(f64, f64); 4]> = crate::common::Opq([
        (
            f64::from_bits(0x3c75555555555556),
            f64::from_bits(0x3fd5555555555555),
        ),
        (
            f64::from_bits(0x3a925558eff3c1ef),
            f64::from_bits(0xbfd0000000000000),
        ),
        (
            f64::from_bits(0xbc6999999a91d6ca),
            f64::from_bits(0x3fc999999999999a),
        ),
        (
            f64::from_bits(0xbc6588aab185593a),
            f64::from_bits(0xbfc5555555555555),
        ),
    ]);
    let x2 = DoubleDouble::from_exact_mult(x, x);
    let x3 = DoubleDouble::quick_mult_f64(x2, x);
    static OPQ_K: crate::common::Opq<[f64; 5]> = crate::common::Opq([
        f64::from_bits(0x3fbc71c71c7185aa),
        f64::from_bits(0xbfb9999d44449a31),
        f64::from_bits(0x3fb745d51f1817c7),
        f64::from_bits(0x3c628c490abc528f),
        f64::from_bits(0x3fc2492492492492),
    ]);
    #[allow(unused_variables)]
    let opq_k = crate::common::opaque_consts(&OPQ_K);
    let sl = x
        * ((f64::from_bits(0xbfbfffffffffc555) + x * opq_k[0]) + x2.hi * (opq_k[1] + x * opq_k[2]));
    // S(x) = sum CZ[i] x^i in double-double, with the tail sl added to the last term
    let mut c = DoubleDouble::add_f64(DoubleDouble::new(opq_k[3], opq_k[4]), sl);
    for &(lo, hi) in crate::common::opaque_consts(&CZ).iter().rev() {
        let h = DoubleDouble::quick_mult_f64(c, x);
        c = DoubleDouble::fast_dd_add(DoubleDouble::new(lo, hi), h);
    }
    // x^3*S(x)
    let s = DoubleDouble::quick_mult(c, x3);
    let ln2 = DoubleDouble::fast_dd_add(DoubleDouble::new(-0.5 * x2.lo, -0.5 * x2.hi), s);
    let DoubleDouble { hi: ln22, lo: ln21 } = DoubleDouble::from_exact_add(x, ln2.hi);
    let DoubleDouble {
        hi: mut ln21,
        lo: ln20,
    } = DoubleDouble::from_exact_add(ln21, ln2.lo);
    let t = ln21.to_bits();
    if t & (u64::MAX >> 12) == 0 {
        // ln21 is a power of two (or zero): move it toward ln20
        let w = ln20.to_bits();
        ln21 = f64::from_bits(if (w ^ t) >> 63 != 0 {
            t.wrapping_sub(1)
        } else {
            t.wrapping_add(1)
        });
    }
    ln22 + ln21
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log1p() {
        assert_eq!(
            f_log1p(-0.0000000000000003834186599935256),
            -0.00000000000000038341865999352564
        );
        assert_eq!(f_log1p(0.000032417476177515677), 0.000032416950742490306);
        assert_eq!(f_log1p(-0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001866527236137164),
                   -0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001866527236137164);
        assert_eq!(f_log1p(-0.0016481876264151651), -0.0016495473819346394);
        assert_eq!(f_log1p(-0.55), -0.7985076962177717);
        assert_eq!(f_log1p(-0.65), -1.0498221244986778);
        assert_eq!(f_log1p(1.65), 0.9745596399981308);
        assert!(f_log1p(-2.).is_nan());
    }

    /// Correctly rounded results from MPFR: CORE-MATH worst cases, subnormal and
    /// path-boundary inputs.
    #[test]
    fn f_log1p_correctly_rounded() {
        const CASES: [(u64, u64); 8] = [
            (0x3cd8000000000003, 0x3cd7ffffffffffff),
            (0xbcd8000000000003, 0xbcd8000000000008),
            (0x3d00bbb307acafe7, 0x3d00bbb307acafd5),
            (0x3fd8228dec7c88b0, 0x3fd47aa83a7e086f),
            (0xbdaa79e25027b492, 0xbdaa79e2502863d1),
            (0x4340000000000001, 0x40425e4f7b2737fa),
            (0x7fefffffffffffff, 0x40862e42fefa39ef),
            (0xbf9eb851eb851eb8, 0xbf9f30b2d0091d82),
        ];
        for (x, r) in CASES {
            let v = f_log1p(f64::from_bits(x));
            assert_eq!(v.to_bits(), r, "x = {x:#018x}: got {v:e}");
        }
    }
}
