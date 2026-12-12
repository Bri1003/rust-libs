#![expect(
    clippy::undocumented_unsafe_blocks,
    reason = "every block is sound for the same reason: what the trait asks of the caller"
)]

use core::arch::x86_64::*;

use super::{Half, Ops, Wide};

/// SSE4.1, or in a function that enables AVX2, its 16-byte form.
#[derive(Clone, Copy)]
pub(super) struct Xmm(__m128i);

/// AVX2; the lookups have a better form on a CPU with AVX-512's VBMI.
#[derive(Clone, Copy)]
pub(super) struct Ymm<const VBMI: bool>(__m256i);

/// The operations that are one instruction, or the same few in both widths.
macro_rules! common {
    ($r:ident: $($name:ident => $intrinsic:ident),*;
     max($max:ident) andnot($andnot:ident) blendv($blendv:ident)
     maddubs($maddubs:ident) slli($slli:ident) srli($srli:ident)
     bsrli($bsrli:ident) set1_epi8($set1_epi8:ident) set1_epi16($set1_epi16:ident)
     set1_epi64x($set1_epi64x:ident)) => {
        $(
            #[inline(always)]
            unsafe fn $name(self, b: Self) -> Self {
                unsafe { $r($intrinsic(self.0, b.0)) }
            }
        )*
        #[inline(always)]
        unsafe fn splat(v: u8) -> Self {
            unsafe { $r($set1_epi8(v.cast_signed())) }
        }
        #[inline(always)]
        unsafe fn splat_halves(v: u16) -> Self {
            unsafe { $r($set1_epi16(v.cast_signed())) }
        }
        #[inline(always)]
        unsafe fn splat_word(v: [u8; 8]) -> Self {
            unsafe { $r($set1_epi64x(i64::from_le_bytes(v))) }
        }
        #[inline(always)]
        unsafe fn except(self, b: Self) -> Self {
            unsafe { $r($andnot(b.0, self.0)) }
        }
        #[inline(always)]
        unsafe fn pick(self, a: Self, b: Self) -> Self {
            unsafe { $r($blendv(a.0, b.0, self.0)) }
        }
        #[inline(always)]
        unsafe fn join_bytes(self, by: Self) -> Self {
            unsafe { $r($maddubs(by.0, self.0)) }
        }
        #[inline(always)]
        unsafe fn at_least(self, b: Self) -> Self {
            unsafe { $r($max(self.0, b.0)).equal(self) }
        }
        #[inline(always)]
        unsafe fn shift_left_halves<const N: i32>(self) -> Self {
            unsafe { $r($slli::<N>(self.0)) }
        }
        #[inline(always)]
        unsafe fn shift_right_halves<const N: i32>(self) -> Self {
            unsafe { $r($srli::<N>(self.0)) }
        }
        #[inline(always)]
        unsafe fn second_words(self) -> Self {
            unsafe { $r($bsrli::<8>(self.0)) }
        }
    };
}

/// A table of 64 bytes, sixteen at a time: the bits 4 and 5 of a byte, at its
/// top, choose which.
#[inline(always)]
unsafe fn lookup_64<R: Ops>(v: R, table: &[u8; 64]) -> R {
    unsafe {
        let [a, b, c, d] = table.as_chunks().0 else {
            unreachable!("64 bytes are four times 16")
        };
        let odd = v.shift_left_halves::<3>();
        let ab = odd.pick(
            R::splat_16(a).shuffle_wrapping(v),
            R::splat_16(b).shuffle_wrapping(v),
        );
        let cd = odd.pick(
            R::splat_16(c).shuffle_wrapping(v),
            R::splat_16(d).shuffle_wrapping(v),
        );
        v.shift_left_halves::<2>().pick(ab, cd)
    }
}

impl Ops for Xmm {
    common! {
        Xmm:
        and => _mm_and_si128,
        or => _mm_or_si128,
        xor => _mm_xor_si128,
        add_bytes => _mm_add_epi8,
        sub_bytes => _mm_sub_epi8,
        add_halves => _mm_add_epi16,
        sub_halves => _mm_sub_epi16,
        add_words => _mm_add_epi64,
        mul_low => _mm_mullo_epi16,
        mul_high => _mm_mulhi_epu16,
        mul_words => _mm_mul_epu32,
        join_halves => _mm_madd_epi16,
        min => _mm_min_epu16,
        equal_bytes => _mm_cmpeq_epi8,
        equal => _mm_cmpeq_epi16,
        greater => _mm_cmpgt_epi16,
        shuffle => _mm_shuffle_epi8,
        shuffle_wrapping => _mm_shuffle_epi8;
        max(_mm_max_epu16) andnot(_mm_andnot_si128) blendv(_mm_blendv_epi8)
        maddubs(_mm_maddubs_epi16) slli(_mm_slli_epi16) srli(_mm_srli_epi16)
        bsrli(_mm_bsrli_si128) set1_epi8(_mm_set1_epi8) set1_epi16(_mm_set1_epi16)
        set1_epi64x(_mm_set1_epi64x)
    }
    #[inline(always)]
    unsafe fn splat_16(v: &[u8; 16]) -> Self {
        unsafe { Self::load(v.as_ptr()) }
    }
    #[inline(always)]
    unsafe fn shift_left_words(self, by: Self) -> Self {
        unsafe {
            let first = _mm_sll_epi64(self.0, by.0);
            let second = _mm_sll_epi64(self.0, _mm_bsrli_si128::<8>(by.0));
            Xmm(_mm_blend_epi16::<0xF0>(first, second))
        }
    }
    #[inline(always)]
    unsafe fn shift_right_words(self, by: Self) -> Self {
        unsafe {
            let first = _mm_srl_epi64(self.0, by.0);
            let second = _mm_srl_epi64(self.0, _mm_bsrli_si128::<8>(by.0));
            Xmm(_mm_blend_epi16::<0xF0>(first, second))
        }
    }
    #[inline(always)]
    unsafe fn lookup_64(self, table: &[u8; 64]) -> Self {
        unsafe { lookup_64(self, table) }
    }
}

impl Half for Xmm {
    #[inline(always)]
    unsafe fn load(a: *const u8) -> Self {
        unsafe { Xmm(_mm_loadu_si128(a.cast())) }
    }
    #[inline(always)]
    unsafe fn store(self, a: *mut u8) {
        unsafe { _mm_storeu_si128(a.cast(), self.0) }
    }
    #[inline(always)]
    unsafe fn words(self) -> [u64; 2] {
        unsafe {
            [
                _mm_cvtsi128_si64(self.0) as u64,
                _mm_extract_epi64::<1>(self.0) as u64,
            ]
        }
    }
    #[inline(always)]
    unsafe fn is_zero(self) -> bool {
        unsafe { _mm_testz_si128(self.0, self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn narrow(self, high: Self) -> Self {
        unsafe { Xmm(_mm_packus_epi16(self.0, high.0)) }
    }
    #[inline(always)]
    unsafe fn set(self, high: Self) -> u32 {
        unsafe { Xmm(_mm_packs_epi16(self.0, high.0)).tops() }
    }
    #[inline(always)]
    unsafe fn tops(self) -> u32 {
        unsafe { _mm_movemask_epi8(self.0) as u32 }
    }
}

impl<const VBMI: bool> Ops for Ymm<VBMI> {
    common! {
        Ymm:
        and => _mm256_and_si256,
        or => _mm256_or_si256,
        xor => _mm256_xor_si256,
        add_bytes => _mm256_add_epi8,
        sub_bytes => _mm256_sub_epi8,
        add_halves => _mm256_add_epi16,
        sub_halves => _mm256_sub_epi16,
        add_words => _mm256_add_epi64,
        mul_low => _mm256_mullo_epi16,
        mul_high => _mm256_mulhi_epu16,
        mul_words => _mm256_mul_epu32,
        join_halves => _mm256_madd_epi16,
        min => _mm256_min_epu16,
        equal_bytes => _mm256_cmpeq_epi8,
        equal => _mm256_cmpeq_epi16,
        greater => _mm256_cmpgt_epi16,
        shuffle => _mm256_shuffle_epi8,
        shuffle_wrapping => _mm256_shuffle_epi8,
        shift_left_words => _mm256_sllv_epi64,
        shift_right_words => _mm256_srlv_epi64;
        max(_mm256_max_epu16) andnot(_mm256_andnot_si256) blendv(_mm256_blendv_epi8)
        maddubs(_mm256_maddubs_epi16) slli(_mm256_slli_epi16)
        srli(_mm256_srli_epi16) bsrli(_mm256_bsrli_epi128) set1_epi8(_mm256_set1_epi8)
        set1_epi16(_mm256_set1_epi16) set1_epi64x(_mm256_set1_epi64x)
    }
    #[inline(always)]
    unsafe fn splat_16(v: &[u8; 16]) -> Self {
        unsafe { Ymm(_mm256_broadcastsi128_si256(Xmm::load(v.as_ptr()).0)) }
    }
    #[inline(always)]
    unsafe fn lookup_64(self, table: &[u8; 64]) -> Self {
        unsafe {
            if !VBMI {
                return lookup_64(self, table);
            }
            let at = table.as_ptr();
            let (low, high) = (Self::load(at), Self::load(at.add(32)));
            Ymm(_mm256_permutex2var_epi8(low.0, self.0, high.0))
        }
    }
}

impl<const VBMI: bool> Wide for Ymm<VBMI> {
    type Half = Xmm;

    #[inline(always)]
    unsafe fn join(low: Xmm, high: Xmm) -> Self {
        unsafe { Ymm(_mm256_set_m128i(high.0, low.0)) }
    }
    #[inline(always)]
    unsafe fn low(self) -> Xmm {
        unsafe { Xmm(_mm256_castsi256_si128(self.0)) }
    }
    #[inline(always)]
    unsafe fn high(self) -> Xmm {
        unsafe { Xmm(_mm256_extracti128_si256::<1>(self.0)) }
    }
    #[inline(always)]
    unsafe fn is_zero(self) -> bool {
        unsafe { _mm256_testz_si256(self.0, self.0) != 0 }
    }
    #[inline(always)]
    unsafe fn tops(self) -> u32 {
        unsafe { _mm256_movemask_epi8(self.0) as u32 }
    }
    #[inline(always)]
    unsafe fn load(a: *const u8) -> Self {
        unsafe { Ymm(_mm256_loadu_si256(a.cast())) }
    }
    #[inline(always)]
    unsafe fn store(self, a: *mut u8) {
        unsafe { _mm256_storeu_si256(a.cast(), self.0) }
    }
    #[inline(always)]
    unsafe fn lookup_ranks(self, table: &[u8; 256]) -> Self {
        unsafe {
            if !VBMI {
                let words = [self.low().words()[0], self.high().words()[0]];
                return Self::of_words(&super::ranks(words, table));
            }
            let at = table.as_ptr();
            let v = _mm512_castsi256_si512(self.0);
            let a = _mm512_loadu_si512(at.cast());
            let b = _mm512_loadu_si512(at.add(64).cast());
            let c = _mm512_loadu_si512(at.add(128).cast());
            let d = _mm512_loadu_si512(at.add(192).cast());
            let low = _mm512_castsi512_si256(_mm512_permutex2var_epi8(a, v, b));
            let high = _mm512_castsi512_si256(_mm512_permutex2var_epi8(c, v, d));
            let any = _mm256_mask_blend_epi8(_mm256_movepi8_mask(self.0), low, high);
            Ymm(_mm256_maskz_mov_epi8(0x00F0_00F0, any))
        }
    }
}
