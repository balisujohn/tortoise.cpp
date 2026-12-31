/*
 * // Copyright (c) Radzivon Bartoshyk 6/2025. All rights reserved.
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

pub(crate) static LOG2P1_EXACT: [u64; 53] = [
    0x3ff0000000000000,
    0x4008000000000000,
    0x401c000000000000,
    0x402e000000000000,
    0x403f000000000000,
    0x404f800000000000,
    0x405fc00000000000,
    0x406fe00000000000,
    0x407ff00000000000,
    0x408ff80000000000,
    0x409ffc0000000000,
    0x40affe0000000000,
    0x40bfff0000000000,
    0x40cfff8000000000,
    0x40dfffc000000000,
    0x40efffe000000000,
    0x40fffff000000000,
    0x410ffff800000000,
    0x411ffffc00000000,
    0x412ffffe00000000,
    0x413fffff00000000,
    0x414fffff80000000,
    0x415fffffc0000000,
    0x416fffffe0000000,
    0x417ffffff0000000,
    0x418ffffff8000000,
    0x419ffffffc000000,
    0x41affffffe000000,
    0x41bfffffff000000,
    0x41cfffffff800000,
    0x41dfffffffc00000,
    0x41efffffffe00000,
    0x41fffffffff00000,
    0x420ffffffff80000,
    0x421ffffffffc0000,
    0x422ffffffffe0000,
    0x423fffffffff0000,
    0x424fffffffff8000,
    0x425fffffffffc000,
    0x426fffffffffe000,
    0x427ffffffffff000,
    0x428ffffffffff800,
    0x429ffffffffffc00,
    0x42affffffffffe00,
    0x42bfffffffffff00,
    0x42cfffffffffff80,
    0x42dfffffffffffc0,
    0x42efffffffffffe0,
    0x42fffffffffffff0,
    0x430ffffffffffff8,
    0x431ffffffffffffc,
    0x432ffffffffffffe,
    0x433fffffffffffff,
];

/* For 362 <= i <= 724, r[i] = LOG2P1_INVERSE[i-362] is a 10-bit approximation of
1/x[i], where i*2^-9 <= x[i] < (i+1)*2^-9.
More precisely r[i] is a 10-bit value such that r[i]*y-1 is representable
exactly on 53 bits for any y, i*2^-9 <= y < (i+1)*2^-9.
Moreover |r[i]*y-1| <= 0.00212097167968735. */
