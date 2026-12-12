#![expect(
    clippy::undocumented_unsafe_blocks,
    reason = "every block is sound for the same reason: what the trait asks of the caller"
)]

use super::{Half, Ops, Wide};

/// 32 bytes in two registers.
#[derive(Clone, Copy)]
pub(super) struct Pair<H>(H, H);

/// The operations of `Ops`, done on each register.
macro_rules! both {
    ($($name:ident($($b:ident),*))*) => {$(
        #[inline(always)]
        unsafe fn $name(self, $($b: Self),*) -> Self {
            unsafe { Pair(self.0.$name($($b.0),*), self.1.$name($($b.1),*)) }
        }
    )*};
}

impl<H: Half> Ops for Pair<H> {
    #[inline(always)]
    unsafe fn splat(v: u8) -> Self {
        unsafe { Pair(H::splat(v), H::splat(v)) }
    }
    #[inline(always)]
    unsafe fn splat_halves(v: u16) -> Self {
        unsafe { Pair(H::splat_halves(v), H::splat_halves(v)) }
    }
    #[inline(always)]
    unsafe fn splat_word(v: [u8; 8]) -> Self {
        unsafe { Pair(H::splat_word(v), H::splat_word(v)) }
    }
    #[inline(always)]
    unsafe fn splat_16(v: &[u8; 16]) -> Self {
        unsafe { Pair(H::splat_16(v), H::splat_16(v)) }
    }
    both! {
        and(b) or(b) xor(b) except(b) pick(a, b)
        add_bytes(b) sub_bytes(b) add_halves(b) sub_halves(b) add_words(b)
        mul_low(b) mul_high(b) mul_words(b) join_bytes(by) join_halves(by)
        min(b) equal_bytes(b) equal(b) at_least(b) greater(b)
        shift_left_words(by) shift_right_words(by) shuffle(at) shuffle_wrapping(at)
        second_words()
    }
    #[inline(always)]
    unsafe fn shift_left_halves<const N: i32>(self) -> Self {
        unsafe {
            Pair(
                self.0.shift_left_halves::<N>(),
                self.1.shift_left_halves::<N>(),
            )
        }
    }
    #[inline(always)]
    unsafe fn shift_right_halves<const N: i32>(self) -> Self {
        unsafe {
            Pair(
                self.0.shift_right_halves::<N>(),
                self.1.shift_right_halves::<N>(),
            )
        }
    }
    #[inline(always)]
    unsafe fn lookup_64(self, table: &[u8; 64]) -> Self {
        unsafe { Pair(self.0.lookup_64(table), self.1.lookup_64(table)) }
    }
}

impl<H: Half> Wide for Pair<H> {
    type Half = H;

    #[inline(always)]
    unsafe fn join(low: H, high: H) -> Self {
        Pair(low, high)
    }
    #[inline(always)]
    unsafe fn low(self) -> H {
        self.0
    }
    #[inline(always)]
    unsafe fn high(self) -> H {
        self.1
    }
    #[inline(always)]
    unsafe fn is_zero(self) -> bool {
        unsafe { self.0.or(self.1).is_zero() }
    }
    #[inline(always)]
    unsafe fn tops(self) -> u32 {
        unsafe { self.0.tops() | self.1.tops() << 16 }
    }
    #[inline(always)]
    unsafe fn load(a: *const u8) -> Self {
        unsafe { Pair(H::load(a), H::load(a.add(16))) }
    }
    #[inline(always)]
    unsafe fn store(self, a: *mut u8) {
        unsafe {
            self.0.store(a);
            self.1.store(a.add(16));
        }
    }
}
