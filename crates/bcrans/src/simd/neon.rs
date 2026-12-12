#![expect(
    clippy::undocumented_unsafe_blocks,
    reason = "every block is sound for the same reason: what the trait asks of the caller"
)]

use core::arch::aarch64::*;

use super::{Half, Ops};

/// NEON.
#[derive(Clone, Copy)]
pub(super) struct Neon(uint8x16_t);

/// The operations of one instruction, on vectors of `$to`.
macro_rules! common {
    ($($name:ident => $intrinsic:ident($to:ident, $from:ident),)*) => {$(
        #[inline(always)]
        unsafe fn $name(self, b: Self) -> Self {
            unsafe { Neon($from($intrinsic($to(self.0), $to(b.0)))) }
        }
    )*};
}

/// A register of bytes as it is.
#[inline(always)]
fn bytes(v: uint8x16_t) -> uint8x16_t {
    v
}

impl Ops for Neon {
    common! {
        and => vandq_u8(bytes, bytes),
        or => vorrq_u8(bytes, bytes),
        xor => veorq_u8(bytes, bytes),
        except => vbicq_u8(bytes, bytes),
        add_bytes => vaddq_u8(bytes, bytes),
        sub_bytes => vsubq_u8(bytes, bytes),
        add_halves => vaddq_u16(vreinterpretq_u16_u8, vreinterpretq_u8_u16),
        sub_halves => vsubq_u16(vreinterpretq_u16_u8, vreinterpretq_u8_u16),
        add_words => vaddq_u64(vreinterpretq_u64_u8, vreinterpretq_u8_u64),
        mul_low => vmulq_u16(vreinterpretq_u16_u8, vreinterpretq_u8_u16),
        min => vminq_u16(vreinterpretq_u16_u8, vreinterpretq_u8_u16),
        equal_bytes => vceqq_u8(bytes, bytes),
        equal => vceqq_u16(vreinterpretq_u16_u8, vreinterpretq_u8_u16),
        at_least => vcgeq_u16(vreinterpretq_u16_u8, vreinterpretq_u8_u16),
        greater => vcgtq_s16(vreinterpretq_s16_u8, vreinterpretq_u8_u16),
        shuffle => vqtbl1q_u8(bytes, bytes),
    }
    #[inline(always)]
    unsafe fn splat(v: u8) -> Self {
        unsafe { Neon(vdupq_n_u8(v)) }
    }
    #[inline(always)]
    unsafe fn splat_halves(v: u16) -> Self {
        unsafe { Neon(vreinterpretq_u8_u16(vdupq_n_u16(v))) }
    }
    #[inline(always)]
    unsafe fn splat_word(v: [u8; 8]) -> Self {
        unsafe { Neon(vreinterpretq_u8_u64(vdupq_n_u64(u64::from_le_bytes(v)))) }
    }
    #[inline(always)]
    unsafe fn splat_16(v: &[u8; 16]) -> Self {
        unsafe { Self::load(v.as_ptr()) }
    }
    #[inline(always)]
    unsafe fn pick(self, a: Self, b: Self) -> Self {
        unsafe { Neon(vbslq_u8(self.0, b.0, a.0)) }
    }
    #[inline(always)]
    unsafe fn mul_high(self, b: Self) -> Self {
        unsafe {
            let (a, b) = (vreinterpretq_u16_u8(self.0), vreinterpretq_u16_u8(b.0));
            let low = vreinterpretq_u16_u32(vmull_u16(vget_low_u16(a), vget_low_u16(b)));
            let high = vreinterpretq_u16_u32(vmull_high_u16(a, b));
            Neon(vreinterpretq_u8_u16(vuzp2q_u16(low, high)))
        }
    }
    #[inline(always)]
    unsafe fn mul_words(self, b: Self) -> Self {
        unsafe {
            let a = vmovn_u64(vreinterpretq_u64_u8(self.0));
            let b = vmovn_u64(vreinterpretq_u64_u8(b.0));
            Neon(vreinterpretq_u8_u64(vmull_u32(a, b)))
        }
    }
    #[inline(always)]
    unsafe fn join_bytes(self, by: Self) -> Self {
        unsafe {
            let low = vmull_u8(vget_low_u8(self.0), vget_low_u8(by.0));
            let high = vmull_high_u8(self.0, by.0);
            Neon(vreinterpretq_u8_u16(vpaddq_u16(low, high)))
        }
    }
    #[inline(always)]
    unsafe fn join_halves(self, by: Self) -> Self {
        unsafe {
            let (a, by) = (vreinterpretq_u16_u8(self.0), vreinterpretq_u16_u8(by.0));
            let low = vmull_u16(vget_low_u16(a), vget_low_u16(by));
            let high = vmull_high_u16(a, by);
            Neon(vreinterpretq_u8_u32(vpaddq_u32(low, high)))
        }
    }
    #[inline(always)]
    unsafe fn shift_left_halves<const N: i32>(self) -> Self {
        unsafe {
            Neon(vreinterpretq_u8_u16(vshlq_n_u16::<N>(
                vreinterpretq_u16_u8(self.0),
            )))
        }
    }
    #[inline(always)]
    unsafe fn shift_right_halves<const N: i32>(self) -> Self {
        unsafe {
            Neon(vreinterpretq_u8_u16(vshrq_n_u16::<N>(
                vreinterpretq_u16_u8(self.0),
            )))
        }
    }
    #[inline(always)]
    unsafe fn shift_left_words(self, by: Self) -> Self {
        unsafe {
            let by = vreinterpretq_s64_u8(by.0);
            Neon(vreinterpretq_u8_u64(vshlq_u64(
                vreinterpretq_u64_u8(self.0),
                by,
            )))
        }
    }
    #[inline(always)]
    unsafe fn shift_right_words(self, by: Self) -> Self {
        unsafe {
            let by = vnegq_s64(vreinterpretq_s64_u8(by.0));
            Neon(vreinterpretq_u8_u64(vshlq_u64(
                vreinterpretq_u64_u8(self.0),
                by,
            )))
        }
    }
    #[inline(always)]
    unsafe fn shuffle_wrapping(self, at: Self) -> Self {
        unsafe { self.shuffle(at.and(Self::splat(0x8F))) }
    }
    #[inline(always)]
    unsafe fn second_words(self) -> Self {
        unsafe { Neon(vextq_u8::<8>(self.0, vdupq_n_u8(0))) }
    }
    #[inline(always)]
    unsafe fn lookup_64(self, table: &[u8; 64]) -> Self {
        unsafe { Neon(vqtbl4q_u8(vld1q_u8_x4(table.as_ptr()), self.0)) }
    }
}

impl Half for Neon {
    #[inline(always)]
    unsafe fn load(a: *const u8) -> Self {
        unsafe { Neon(vld1q_u8(a)) }
    }
    #[inline(always)]
    unsafe fn store(self, a: *mut u8) {
        unsafe { vst1q_u8(a, self.0) }
    }
    #[inline(always)]
    unsafe fn words(self) -> [u64; 2] {
        unsafe {
            let v = vreinterpretq_u64_u8(self.0);
            [vgetq_lane_u64::<0>(v), vgetq_lane_u64::<1>(v)]
        }
    }
    #[inline(always)]
    unsafe fn is_zero(self) -> bool {
        unsafe { vmaxvq_u32(vreinterpretq_u32_u8(self.0)) == 0 }
    }
    #[inline(always)]
    unsafe fn narrow(self, high: Self) -> Self {
        unsafe { Neon(vuzp1q_u8(self.0, high.0)) }
    }
    #[inline(always)]
    unsafe fn set(self, high: Self) -> u32 {
        unsafe { self.narrow(high).tops() }
    }
    #[inline(always)]
    unsafe fn tops(self) -> u32 {
        static PLACES: [i8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7];
        unsafe {
            let bits = vshlq_u8(vshrq_n_u8::<7>(self.0), vld1q_s8(PLACES.as_ptr()));
            let low = u32::from(vaddv_u8(vget_low_u8(bits)));
            low | u32::from(vaddv_u8(vget_high_u8(bits))) << 8
        }
    }
}
