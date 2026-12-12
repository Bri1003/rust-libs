use std::{array::from_fn, mem::transmute};

use super::{Half, Ops};

/// 16 bytes without any instruction of the CPU's own: what the others are held
/// to, and what runs where there are none.
#[derive(Clone, Copy)]
pub(super) struct Plain([u64; 2]);

impl Plain {
    #[inline(always)]
    fn of_bytes(v: [u8; 16]) -> Self {
        // SAFETY: both are 16 bytes, of which any are a value.
        Plain(unsafe { transmute::<[u8; 16], [u64; 2]>(v) }.map(u64::from_le))
    }

    #[inline(always)]
    fn to_bytes(self) -> [u8; 16] {
        // SAFETY: as above.
        unsafe { transmute::<[u64; 2], [u8; 16]>(self.0.map(u64::to_le)) }
    }

    #[inline(always)]
    fn bytes(self, b: Self, f: impl Fn(u8, u8) -> u8) -> Self {
        let (a, b) = (self.to_bytes(), b.to_bytes());
        Self::of_bytes(from_fn(|k| f(a[k], b[k])))
    }

    #[inline(always)]
    fn to_halves(self) -> [u16; 8] {
        // SAFETY: as above.
        unsafe { transmute::<[u64; 2], [u16; 8]>(self.0.map(u64::to_le)) }.map(u16::from_le)
    }

    #[inline(always)]
    fn of_halves(v: [u16; 8]) -> Self {
        // SAFETY: as above.
        Plain(unsafe { transmute::<[u16; 8], [u64; 2]>(v.map(u16::to_le)) }.map(u64::from_le))
    }

    #[inline(always)]
    fn halves(self, b: Self, f: impl Fn(u16, u16) -> u16) -> Self {
        let (a, b) = (self.to_halves(), b.to_halves());
        Self::of_halves(from_fn(|k| f(a[k], b[k])))
    }

    #[inline(always)]
    fn words_with(self, b: Self, f: impl Fn(u64, u64) -> u64) -> Self {
        Plain([f(self.0[0], b.0[0]), f(self.0[1], b.0[1])])
    }
}

fn mask(condition: bool) -> u16 {
    if condition { !0 } else { 0 }
}

impl Ops for Plain {
    #[inline(always)]
    unsafe fn splat(v: u8) -> Self {
        Self::of_bytes([v; 16])
    }
    #[inline(always)]
    unsafe fn splat_halves(v: u16) -> Self {
        Self::of_halves([v; 8])
    }
    #[inline(always)]
    unsafe fn splat_word(v: [u8; 8]) -> Self {
        Plain([u64::from_le_bytes(v); 2])
    }
    #[inline(always)]
    unsafe fn splat_16(v: &[u8; 16]) -> Self {
        Self::of_bytes(*v)
    }
    #[inline(always)]
    unsafe fn and(self, b: Self) -> Self {
        self.words_with(b, |a, b| a & b)
    }
    #[inline(always)]
    unsafe fn or(self, b: Self) -> Self {
        self.words_with(b, |a, b| a | b)
    }
    #[inline(always)]
    unsafe fn xor(self, b: Self) -> Self {
        self.words_with(b, |a, b| a ^ b)
    }
    #[inline(always)]
    unsafe fn except(self, b: Self) -> Self {
        self.words_with(b, |a, b| a & !b)
    }
    #[inline(always)]
    unsafe fn pick(self, a: Self, b: Self) -> Self {
        Plain(from_fn(|k| a.0[k] & !self.0[k] | b.0[k] & self.0[k]))
    }
    #[inline(always)]
    unsafe fn add_bytes(self, b: Self) -> Self {
        self.bytes(b, u8::wrapping_add)
    }
    #[inline(always)]
    unsafe fn sub_bytes(self, b: Self) -> Self {
        self.bytes(b, u8::wrapping_sub)
    }
    #[inline(always)]
    unsafe fn add_halves(self, b: Self) -> Self {
        self.halves(b, u16::wrapping_add)
    }
    #[inline(always)]
    unsafe fn sub_halves(self, b: Self) -> Self {
        self.halves(b, u16::wrapping_sub)
    }
    #[inline(always)]
    unsafe fn add_words(self, b: Self) -> Self {
        self.words_with(b, u64::wrapping_add)
    }
    #[inline(always)]
    unsafe fn mul_low(self, b: Self) -> Self {
        self.halves(b, u16::wrapping_mul)
    }
    #[inline(always)]
    unsafe fn mul_high(self, b: Self) -> Self {
        self.halves(b, |a, b| ((u32::from(a) * u32::from(b)) >> 16) as u16)
    }
    #[inline(always)]
    unsafe fn mul_words(self, b: Self) -> Self {
        self.words_with(b, |a, b| (a & 0xFFFF_FFFF) * (b & 0xFFFF_FFFF))
    }
    #[inline(always)]
    unsafe fn join_bytes(self, by: Self) -> Self {
        self.halves(by, |a, by| {
            let ([a0, a1], [by0, by1]) = (a.to_le_bytes(), by.to_le_bytes());
            u16::from(a0) * u16::from(by0) + u16::from(a1) * u16::from(by1)
        })
    }
    #[inline(always)]
    unsafe fn join_halves(self, by: Self) -> Self {
        let (a, by) = (self.to_halves(), by.to_halves());
        let sums: [u32; 4] = from_fn(|k| {
            let of = |i: usize| u32::from(a[i]) * u32::from(by[i]);
            of(2 * k) + of(2 * k + 1)
        });
        Plain([0, 2].map(|k| u64::from(sums[k]) | u64::from(sums[k + 1]) << 32))
    }
    #[inline(always)]
    unsafe fn min(self, b: Self) -> Self {
        self.halves(b, u16::min)
    }
    #[inline(always)]
    unsafe fn equal_bytes(self, b: Self) -> Self {
        self.bytes(b, |a, b| if a == b { 0xFF } else { 0 })
    }
    #[inline(always)]
    unsafe fn equal(self, b: Self) -> Self {
        self.halves(b, |a, b| mask(a == b))
    }
    #[inline(always)]
    unsafe fn at_least(self, b: Self) -> Self {
        self.halves(b, |a, b| mask(a >= b))
    }
    #[inline(always)]
    unsafe fn greater(self, b: Self) -> Self {
        self.halves(b, |a, b| mask(a.cast_signed() > b.cast_signed()))
    }
    #[inline(always)]
    unsafe fn shift_left_halves<const N: i32>(self) -> Self {
        self.halves(self, |a, _| a << N)
    }
    #[inline(always)]
    unsafe fn shift_right_halves<const N: i32>(self) -> Self {
        self.halves(self, |a, _| a >> N)
    }
    #[inline(always)]
    unsafe fn shift_left_words(self, by: Self) -> Self {
        self.words_with(by, |a, by| a.unbounded_shl(by as u32))
    }
    #[inline(always)]
    unsafe fn shift_right_words(self, by: Self) -> Self {
        self.words_with(by, |a, by| a.unbounded_shr(by as u32))
    }
    #[inline(always)]
    unsafe fn shuffle(self, at: Self) -> Self {
        debug_assert!(at.to_bytes().iter().all(|k| !(16..0x80).contains(k)));
        // SAFETY: the caller's.
        unsafe { self.shuffle_wrapping(at) }
    }
    #[inline(always)]
    unsafe fn shuffle_wrapping(self, at: Self) -> Self {
        // Without a branch on the top bit.
        let bytes = self.to_bytes();
        let top = |k: u8| (k.cast_signed() >> 7).cast_unsigned();
        Self::of_bytes(at.to_bytes().map(|k| bytes[usize::from(k & 15)] & !top(k)))
    }
    #[inline(always)]
    unsafe fn second_words(self) -> Self {
        Plain([self.0[1], 0])
    }
    #[inline(always)]
    unsafe fn lookup_64(self, table: &[u8; 64]) -> Self {
        Self::of_bytes(self.to_bytes().map(|k| table[usize::from(k & 63)]))
    }
}

impl Half for Plain {
    #[inline(always)]
    unsafe fn load(a: *const u8) -> Self {
        // SAFETY: the caller's.
        Self::of_bytes(unsafe { a.cast::<[u8; 16]>().read() })
    }
    #[inline(always)]
    unsafe fn store(self, a: *mut u8) {
        // SAFETY: the caller's.
        unsafe { a.cast::<[u8; 16]>().write(self.to_bytes()) }
    }
    #[inline(always)]
    unsafe fn words(self) -> [u64; 2] {
        self.0
    }
    #[inline(always)]
    unsafe fn is_zero(self) -> bool {
        self.0 == [0; 2]
    }
    #[inline(always)]
    unsafe fn narrow(self, high: Self) -> Self {
        let (low, high) = (self.to_bytes(), high.to_bytes());
        Self::of_bytes(from_fn(
            |k| if k < 8 { low[2 * k] } else { high[2 * k - 16] },
        ))
    }
    #[inline(always)]
    unsafe fn set(self, high: Self) -> u32 {
        // SAFETY: the caller's.
        unsafe { self.narrow(high).tops() }
    }
    #[inline(always)]
    unsafe fn tops(self) -> u32 {
        let bytes = self.to_bytes();
        (0..16).fold(0, |acc, k| acc | u32::from(bytes[k] >> 7) << k)
    }
}
