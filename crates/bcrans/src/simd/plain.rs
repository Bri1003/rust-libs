use std::{array::from_fn, mem::transmute};

use super::{Half, Ops};

/// 16 bytes without any instruction of the CPU's own: what the others are held
/// to, and what runs where there are none.
#[derive(Clone, Copy)]
pub(super) struct Plain([u8; 16]);

impl Plain {
    #[inline(always)]
    fn bytes(self, b: Self, f: impl Fn(u8, u8) -> u8) -> Self {
        Plain(from_fn(|k| f(self.0[k], b.0[k])))
    }

    #[inline(always)]
    fn to_halves(self) -> [u16; 8] {
        // SAFETY: both are 16 bytes, of which any are a value.
        unsafe { transmute::<[u8; 16], [u16; 8]>(self.0) }.map(u16::from_le)
    }

    #[inline(always)]
    fn of_halves(v: [u16; 8]) -> Self {
        // SAFETY: as above.
        Plain(unsafe { transmute::<[u16; 8], [u8; 16]>(v.map(u16::to_le)) })
    }

    #[inline(always)]
    fn halves(self, b: Self, f: impl Fn(u16, u16) -> u16) -> Self {
        let (a, b) = (self.to_halves(), b.to_halves());
        Self::of_halves(from_fn(|k| f(a[k], b[k])))
    }

    #[inline(always)]
    fn to_words(self) -> [u64; 2] {
        // SAFETY: as above.
        unsafe { transmute::<[u8; 16], [u64; 2]>(self.0) }.map(u64::from_le)
    }

    #[inline(always)]
    fn each_word(self, b: Self, f: impl Fn(u64, u64) -> u64) -> Self {
        let (a, b) = (self.to_words(), b.to_words());
        let v = [f(a[0], b[0]), f(a[1], b[1])].map(u64::to_le);
        // SAFETY: as above.
        Plain(unsafe { transmute::<[u64; 2], [u8; 16]>(v) })
    }
}

fn mask(condition: bool) -> u16 {
    if condition { !0 } else { 0 }
}

impl Ops for Plain {
    #[inline(always)]
    unsafe fn splat(v: u8) -> Self {
        Plain([v; 16])
    }
    #[inline(always)]
    unsafe fn splat_halves(v: u16) -> Self {
        Self::of_halves([v; 8])
    }
    #[inline(always)]
    unsafe fn splat_word(v: [u8; 8]) -> Self {
        Plain(from_fn(|k| v[k % 8]))
    }
    #[inline(always)]
    unsafe fn splat_16(v: &[u8; 16]) -> Self {
        Plain(*v)
    }
    #[inline(always)]
    unsafe fn and(self, b: Self) -> Self {
        self.bytes(b, |a, b| a & b)
    }
    #[inline(always)]
    unsafe fn or(self, b: Self) -> Self {
        self.bytes(b, |a, b| a | b)
    }
    #[inline(always)]
    unsafe fn xor(self, b: Self) -> Self {
        self.bytes(b, |a, b| a ^ b)
    }
    #[inline(always)]
    unsafe fn except(self, b: Self) -> Self {
        self.bytes(b, |a, b| a & !b)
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
        self.each_word(b, u64::wrapping_add)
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
        self.each_word(b, |a, b| (a & 0xFFFF_FFFF) * (b & 0xFFFF_FFFF))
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
        Plain(from_fn(|k| sums[k / 4].to_le_bytes()[k % 4]))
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
        self.each_word(by, |a, by| a.unbounded_shl(by as u32))
    }
    #[inline(always)]
    unsafe fn shift_right_words(self, by: Self) -> Self {
        self.each_word(by, |a, by| a.unbounded_shr(by as u32))
    }
    #[inline(always)]
    unsafe fn shuffle(self, at: Self) -> Self {
        Plain(at.0.map(|k| match k {
            0x80.. => 0,
            k => self.0[usize::from(k)],
        }))
    }
    #[inline(always)]
    unsafe fn shuffle_wrapping(self, at: Self) -> Self {
        Plain(at.0.map(|k| match k {
            0x80.. => 0,
            k => self.0[usize::from(k & 15)],
        }))
    }
    #[inline(always)]
    unsafe fn second_words(self) -> Self {
        Plain(from_fn(|k| if k < 8 { self.0[k + 8] } else { 0 }))
    }
    #[inline(always)]
    unsafe fn lookup_64(self, table: &[u8; 64]) -> Self {
        Plain(self.0.map(|k| table[usize::from(k & 63)]))
    }
}

impl Half for Plain {
    #[inline(always)]
    unsafe fn load(a: *const u8) -> Self {
        // SAFETY: the caller's.
        unsafe { Plain(a.cast::<[u8; 16]>().read()) }
    }
    #[inline(always)]
    unsafe fn store(self, a: *mut u8) {
        // SAFETY: the caller's.
        unsafe { a.cast::<[u8; 16]>().write(self.0) }
    }
    #[inline(always)]
    unsafe fn words(self) -> [u64; 2] {
        self.to_words()
    }
    #[inline(always)]
    unsafe fn is_zero(self) -> bool {
        self.0 == [0; 16]
    }
    #[inline(always)]
    unsafe fn narrow(self, high: Self) -> Self {
        Plain(from_fn(|k| {
            if k < 8 {
                self.0[2 * k]
            } else {
                high.0[2 * k - 16]
            }
        }))
    }
    #[inline(always)]
    unsafe fn set(self, high: Self) -> u32 {
        // SAFETY: the caller's.
        unsafe { self.narrow(high).tops() }
    }
    #[inline(always)]
    unsafe fn tops(self) -> u32 {
        (0..16).fold(0, |acc, k| acc | u32::from(self.0[k] >> 7) << k)
    }
}
