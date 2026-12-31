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
//! Fixed-width unsigned integers for the midpoint checks in pow, powm1, tanh, and
//! the compound functions, and for the high-precision jincpi series.

use crate::dyadic_float::{DyadicFloat128, DyadicSign};
use std::cmp::Ordering;

/// Default number of 64-bit limbs: 2304 bits, enough for 1 + x as an integer
/// (below 2^2100) and for x^y below 2^1400 next to 1 down to 2^-1460.
pub(crate) const LIMBS: usize = 36;

/// Little-endian unsigned integer below 2^(64 * L). Operations wrap or
/// truncate above that; callers bound their sizes.
#[derive(Clone, Copy)]
pub(crate) struct Big<const L: usize = LIMBS> {
    d: [u64; L],
}

impl<const L: usize> Big<L> {
    pub(crate) const ZERO: Self = Big { d: [0; L] };

    pub(crate) fn from_u64(v: u64) -> Self {
        let mut b = Self::ZERO;
        b.d[0] = v;
        b
    }

    /// 2^k for k < 64 * L.
    pub(crate) fn pow2(k: usize) -> Self {
        let mut b = Self::ZERO;
        b.d[k / 64] = 1u64 << (k % 64);
        b
    }

    fn len(&self) -> usize {
        let mut n = L;
        while n > 0 && self.d[n - 1] == 0 {
            n -= 1;
        }
        n
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.len() == 0
    }

    /// Number of significant bits, 0 for zero.
    pub(crate) fn bits(&self) -> usize {
        let n = self.len();
        if n == 0 {
            0
        } else {
            64 * (n - 1) + (64 - self.d[n - 1].leading_zeros() as usize)
        }
    }

    pub(crate) fn trailing_zeros(&self) -> usize {
        for (i, &limb) in self.d.iter().enumerate() {
            if limb != 0 {
                return 64 * i + limb.trailing_zeros() as usize;
            }
        }
        64 * L
    }

    /// The low 64 bits.
    pub(crate) fn low(&self) -> u64 {
        self.d[0]
    }

    pub(crate) fn shl(&self, s: usize) -> Self {
        let (w, b) = (s / 64, s % 64);
        let mut r = Self::ZERO;
        for i in (w..L).rev() {
            let mut v = self.d[i - w] << b;
            if b != 0 && i > w {
                v |= self.d[i - w - 1] >> (64 - b);
            }
            r.d[i] = v;
        }
        r
    }

    pub(crate) fn shr(&self, s: usize) -> Self {
        let (w, b) = (s / 64, s % 64);
        let mut r = Self::ZERO;
        for i in 0..L.saturating_sub(w) {
            let mut v = self.d[i + w] >> b;
            if b != 0 && i + w + 1 < L {
                v |= self.d[i + w + 1] << (64 - b);
            }
            r.d[i] = v;
        }
        r
    }

    pub(crate) fn add(&self, o: &Self) -> Self {
        let mut r = Self::ZERO;
        let mut carry = 0u64;
        for i in 0..L {
            let (s1, c1) = self.d[i].overflowing_add(o.d[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            r.d[i] = s2;
            carry = (c1 | c2) as u64;
        }
        r
    }

    /// self - o, wrapping when o > self.
    pub(crate) fn sub(&self, o: &Self) -> Self {
        let mut r = Self::ZERO;
        let mut borrow = 0u64;
        for i in 0..L {
            let (d1, b1) = self.d[i].overflowing_sub(o.d[i]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            r.d[i] = d2;
            borrow = (b1 | b2) as u64;
        }
        r
    }

    pub(crate) fn cmp(&self, o: &Self) -> Ordering {
        for i in (0..L).rev() {
            if self.d[i] != o.d[i] {
                return self.d[i].cmp(&o.d[i]);
            }
        }
        Ordering::Equal
    }

    /// Long division by a nonzero word, discarding the remainder.
    pub(crate) fn div_word(mut self, divisor: u64) -> Self {
        let mut rem = 0u128;
        for v in self.d.iter_mut().rev() {
            let n = (rem << 64) | *v as u128;
            *v = (n / divisor as u128) as u64;
            rem = n % divisor as u128;
        }
        self
    }

    /// The product, truncated to L limbs.
    pub(crate) fn mul(&self, o: &Self) -> Self {
        let (la, lb) = (self.len(), o.len());
        let mut r = Self::ZERO;
        for i in 0..la {
            let mut carry = 0u128;
            for j in 0..lb {
                if i + j >= L {
                    break;
                }
                let t = self.d[i] as u128 * o.d[j] as u128 + r.d[i + j] as u128 + carry;
                r.d[i + j] = t as u64;
                carry = t >> 64;
            }
            if i + lb < L {
                r.d[i + lb] = carry as u64;
            }
        }
        r
    }

    /// self^n, or None when the result would have more than `max_bits` bits.
    ///
    /// Every product is a power self^j with j <= n. After the first check,
    /// self^n has at most (bits - 1) n + 1 <= max_bits bits plus n log2 of
    /// the ratio self / 2^(bits - 1) < 2: for max_bits = 1400 that is below
    /// 2^2218 (3^1399), so no product truncates (see
    /// notes/powm1_bounds.py).
    pub(crate) fn pow(&self, n: u64, max_bits: usize) -> Option<Self> {
        let bits = self.bits() as u64;
        if bits == 0 {
            return Some(Self::ZERO);
        }
        // self^n has at least (bits - 1) * n + 1 bits.
        if (bits - 1).saturating_mul(n) + 1 > max_bits as u64 {
            return None;
        }
        let mut acc = Self::from_u64(1);
        let mut base = *self;
        let mut k = n;
        loop {
            if k & 1 != 0 {
                acc = acc.mul(&base);
                if acc.bits() > max_bits {
                    return None;
                }
            }
            k >>= 1;
            if k == 0 {
                return Some(acc);
            }
            base = base.mul(&base);
            if base.bits() > max_bits {
                return None;
            }
        }
    }

    /// The square root when self is a perfect square, None otherwise.
    pub(crate) fn sqrt_exact(&self) -> Option<Self> {
        // Digit-by-digit square root, two bits at a time.
        let mut rem = *self;
        let mut res = Self::ZERO;
        let bits = self.bits();
        if bits == 0 {
            return Some(Self::ZERO);
        }
        let mut bit = Self::pow2((bits - 1) & !1);
        while !bit.is_zero() {
            let t = res.add(&bit);
            if rem.cmp(&t) != Ordering::Less {
                rem = rem.sub(&t);
                res = res.shr(1).add(&bit);
            } else {
                res = res.shr(1);
            }
            bit = bit.shr(2);
        }
        if rem.is_zero() { Some(res) } else { None }
    }

    /// +-self * 2^sh as a dyadic number: the leading 128 bits, with the
    /// rest folded into a sticky bit far below any binary64 or binary32
    /// rounding position.
    pub(crate) fn to_dyadic(self, sh: i64, negative: bool) -> DyadicFloat128 {
        let sign = if negative {
            DyadicSign::Neg
        } else {
            DyadicSign::Pos
        };
        let bits = self.bits();
        if bits == 0 {
            return DyadicFloat128 {
                sign,
                exponent: 0,
                mantissa: 0,
            };
        }
        let (mantissa, exponent) = if bits <= 128 {
            let v = (self.d[1] as u128) << 64 | self.d[0] as u128;
            (v << (128 - bits), sh + bits as i64 - 128)
        } else {
            let shift = bits - 128;
            let top = self.shr(shift);
            let v = (top.d[1] as u128) << 64 | top.d[0] as u128;
            let sticky = self.trailing_zeros() < shift;
            (v | sticky as u128, sh + shift as i64)
        };
        let exponent = exponent.clamp(-30000, 30000);
        DyadicFloat128 {
            sign,
            exponent: exponent as i16,
            mantissa,
        }
    }
}

/// Which value of p = a * 2^e to form exactly.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Offset {
    /// p
    None,
    /// p - 1
    MinusOne,
    /// -(p + 1)
    NegPlusOne,
}

/// The exact value as a dyadic number, rounded only by the sticky bit. Values
/// beyond 2^1100 or within 2^-60 of -1 are replaced by 2^1100 and -1, which
/// round the same in binary64 and binary32.
fn huge(offset: Offset) -> DyadicFloat128 {
    DyadicFloat128 {
        sign: if offset == Offset::NegPlusOne {
            DyadicSign::Neg
        } else {
            DyadicSign::Pos
        },
        exponent: 1100 - 127,
        mantissa: 1u128 << 127,
    }
}

const MINUS_ONE: DyadicFloat128 = DyadicFloat128 {
    sign: DyadicSign::Neg,
    exponent: -127,
    mantissa: 1u128 << 127,
};

/// a * 2^e with `offset`, for a > 0 with bits(a) <= 1400 (see [huge]).
pub(crate) fn pow_offset(a: &Big, e: i64, offset: Offset) -> DyadicFloat128 {
    let a_bits = a.bits() as i64;
    // a * 2^e lies in [2^(a_bits + e - 1), 2^(a_bits + e)).
    if a_bits + e - 1 > 1100 {
        return huge(offset);
    }
    if offset == Offset::None {
        return a.to_dyadic(e, false);
    }
    if a_bits + e < -60 {
        return MINUS_ONE;
    }
    // (a * 2^(e - sh) -+ 2^(-sh)) * 2^sh with sh = min(e, 0). The 1 sits
    // at bit -sh <= 1460, and a * 2^(e - sh) has at most max(1400, 1101)
    // bits.
    let sh = e.min(0);
    let big = a.shl((e - sh) as usize);
    let one = Big::pow2((-sh) as usize);
    let (out, negative) = if offset == Offset::NegPlusOne {
        (big.add(&one), true)
    } else if big.cmp(&one) != Ordering::Less {
        (big.sub(&one), false)
    } else {
        (one.sub(&big), true)
    };
    out.to_dyadic(sh, negative)
}

/// root^n when it is below 2^128.
pub(crate) fn checked_pow_u128(root: u64, n: u64) -> Option<u128> {
    let mut acc = 1u128;
    let mut base = root as u128;
    let mut k = n;
    loop {
        if k & 1 != 0 {
            acc = acc.checked_mul(base)?;
        }
        k >>= 1;
        if k == 0 {
            return Some(acc);
        }
        base = base.checked_mul(base)?;
    }
}

/// [pow_offset] for a < 2^128 when the value fits in 128 bits (and its
/// exponent in the dyadic range), None otherwise.
pub(crate) fn pow_offset_u128(a: u128, e: i64, offset: Offset) -> Option<DyadicFloat128> {
    if offset == Offset::None {
        if !(-20000..=20000).contains(&e) {
            return None;
        }
        return Some(DyadicFloat128::new(DyadicSign::Pos, e as i16, a));
    }
    let a_bits = 128 - a.leading_zeros() as i64;
    let sh = e.min(0);
    if a_bits + e - sh > 127 || -sh > 127 {
        return None;
    }
    let big = a << (e - sh);
    let one = 1u128 << (-sh);
    let (out, negative) = if offset == Offset::NegPlusOne {
        (big + one, true)
    } else if big >= one {
        (big - one, false)
    } else {
        (one - big, true)
    };
    let sign = if negative {
        DyadicSign::Neg
    } else {
        DyadicSign::Pos
    };
    if out == 0 {
        return Some(DyadicFloat128 {
            sign,
            exponent: 0,
            mantissa: 0,
        });
    }
    Some(DyadicFloat128::new(sign, sh as i16, out))
}

/// Rounds a dyadic number to binary32, to nearest with ties to even,
/// including subnormal and overflowing results. The mantissa must be
/// normalized (or zero).
pub(crate) fn dyadic_to_f32(d: DyadicFloat128) -> f32 {
    let negative = d.sign == DyadicSign::Neg;
    if d.mantissa == 0 {
        return if negative { -0.0 } else { 0.0 };
    }
    // d lies in [2^e, 2^(e+1)).
    let e = d.exponent as i32 + 127;
    let r = if e > 127 {
        f32::INFINITY
    } else if e < -150 {
        // Below 2^-150, half the least subnormal.
        0.0
    } else {
        // Keep 24 bits for normal results, fewer below 2^-126.
        let shift = if e >= -126 { 104 } else { 104 + (-126 - e) } as u32;
        let m = d.mantissa;
        let (q, rem, half) = if shift == 128 {
            (0u128, m, 1u128 << 127)
        } else {
            (m >> shift, m & ((1u128 << shift) - 1), 1u128 << (shift - 1))
        };
        let q = q + (rem > half || (rem == half && q & 1 == 1)) as u128;
        // q * 2^(e - 23) or q * 2^-149, exact in binary64; the conversion
        // to binary32 is exact too, or overflows for q = 2^24 at e = 127.
        let scale = if e >= -126 { e - 23 } else { -149 };
        let v = q as f64 * f64::from_bits(((1023 + scale) as u64) << 52);
        v as f32
    };
    if negative { -r } else { r }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sqrt_exact() {
        let a: Big = Big::from_u64(0xffff_ffff_ffff_fff1);
        let sq = a.mul(&a);
        assert_eq!(sq.sqrt_exact().unwrap().cmp(&a), Ordering::Equal);
        assert!(sq.add(&Big::from_u64(1)).sqrt_exact().is_none());
        let big = a.pow(10, 1100).unwrap();
        let root = big.mul(&big).sqrt_exact().unwrap();
        assert_eq!(root.cmp(&big), Ordering::Equal);
    }

    #[test]
    fn test_pow_offset() {
        // 55^10 - 1 = 253295162119140624 is halfway between two binary64
        // numbers (spacing 32): ties to even.
        let a = checked_pow_u128(55, 10).unwrap();
        let f = |a, e, o| pow_offset_u128(a, e, o).unwrap().fast_as_f64();
        assert_eq!(f(a, 0, Offset::MinusOne), 2.532951621191406e17);
        assert_eq!(f(3, -2, Offset::MinusOne), -0.25);
        assert_eq!(f(3, -2, Offset::NegPlusOne), -1.75);
        assert_eq!(f(3, -2, Offset::None), 0.75);
    }

    #[test]
    fn test_dyadic_to_f32() {
        let d = |v: f64| DyadicFloat128::new_from_f64(v);
        // 1 + 2^-24 is halfway: ties to even.
        assert_eq!(dyadic_to_f32(d(1.0 + 2f64.powi(-24))), 1.0);
        assert_eq!(
            dyadic_to_f32(d(1.0 + 3.0 * 2f64.powi(-24))),
            1.0 + 2f32.powi(-22)
        );
        assert_eq!(dyadic_to_f32(d(2f64.powi(-150))), 0.0);
        assert_eq!(dyadic_to_f32(d(3.0 * 2f64.powi(-151))), f32::from_bits(1));
        assert_eq!(dyadic_to_f32(d(-1.5 * 2f64.powi(-149))), -f32::from_bits(2));
        assert_eq!(
            dyadic_to_f32(d(2f64.powi(128) * (1.0 - 2f64.powi(-25)))),
            f32::INFINITY
        );
        assert_eq!(
            dyadic_to_f32(d(2f64.powi(128) * (1.0 - 2f64.powi(-24)))),
            f32::MAX
        );
        assert_eq!(dyadic_to_f32(d(1.0 - 2f64.powi(-25))), 1.0);
        assert_eq!(dyadic_to_f32(d(2f64.powi(-127))), 2f32.powi(-127));
    }
}
