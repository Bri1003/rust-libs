//! AVX-512: the lanes of one chunk in a 256-bit register, or of two in a
//! 512-bit one. The conditions are mask registers.

#![expect(
    clippy::undocumented_unsafe_blocks,
    reason = "every block is sound for the same reason: what the trait asks of the caller"
)]

use core::arch::x86_64::*;
use std::hint::select_unpredictable;

use super::{
    Columns, Rows,
    registers::{Registers, Taken, Under, release},
};

#[derive(Clone, Copy)]
pub(super) struct Avx512;

/// `v` plus or minus one in the lanes of `m`, as one instruction: the compiler
/// would make a vector of the mask, and then add it.
macro_rules! step {
    ($name:ident, $m:ty, $v:ty, $r:ident, $op:literal, $ones:ident) => {
        #[inline]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
        fn $name(mut v: $v, m: $m) -> $v {
            // SAFETY: only these registers are read and written.
            unsafe {
                core::arch::asm!(
                    concat!($op, " {v}{{{m}}}, {v}, {ones}"),
                    v = inout($r) v,
                    m = in(kreg) m,
                    ones = in($r) $ones(-1),
                    options(pure, nomem, nostack, preserves_flags)
                );
            }
            v
        }
    };
}
step!(
    more_16,
    __mmask16,
    __m256i,
    ymm_reg,
    "vpsubw",
    _mm256_set1_epi16
);
step!(
    less_16,
    __mmask16,
    __m256i,
    ymm_reg,
    "vpaddw",
    _mm256_set1_epi16
);
step!(
    more_32,
    __mmask32,
    __m512i,
    zmm_reg,
    "vpsubw",
    _mm512_set1_epi16
);
step!(
    less_32,
    __mmask32,
    __m512i,
    zmm_reg,
    "vpaddw",
    _mm512_set1_epi16
);

/// [`Registers::serve`] for the lanes of one chunk: the bytes and the lanes that
/// got one.
#[inline]
#[target_feature(enable = "bmi2,popcnt,avx512f,avx512bw,avx512vl,avx512vbmi2")]
unsafe fn serve(stream: &mut *const u8, asks: u32) -> (__m256i, u32) {
    // SAFETY: the stream has the bytes, by the caller.
    unsafe {
        // A lane after the first eight gets one of the zeros above them.
        let next = _mm256_zextsi128_si256(_mm_loadl_epi64(stream.cast()));
        let bytes = _mm256_maskz_expand_epi8(_pdep_u32(asks, 0xAAAA_AAAA), next);
        let served = _pdep_u32(0xFF, asks);
        *stream = stream.add(served.count_ones() as usize);
        (bytes, served)
    }
}

/// The rows of the segments, selected with a tree: the conditions `past` are
/// whether the slot is in segment `k + 1` or above.
macro_rules! segment_tree {
    ($pick:ident, $past:ident, $load:expr, $rows:expr) => {{
        let (past, t) = (&$past, &$rows);
        let a = $pick(past[0], $load(&t[0]), $load(&t[1]));
        let b = $pick(past[2], $load(&t[2]), $load(&t[3]));
        let c = $pick(past[4], $load(&t[4]), $load(&t[5]));
        let d = $pick(past[6], $load(&t[6]), $load(&t[7]));
        let d = $pick(past[7], d, $load(&t[8]));
        let a = $pick(past[1], a, b);
        let c = $pick(past[5], c, d);
        $pick(past[3], a, c)
    }};
}

/// The operations that are the same in both widths.
macro_rules! common {
    ($v:ty, $m:ty, $set:ident, $add:ident, $sub:ident, $or:ident, $mullo:ident, $mulhi:ident,
     $min:ident, $ge:ident, $lt:ident, $mask_ge:ident, $mask_lt:ident, $eq:ident, $blend:ident, $maskz_mov:ident,
     $mask_shldi:ident, $more:ident, $less:ident) => {
        #[inline(always)]
        unsafe fn splat(v: u16) -> $v {
            unsafe { $set(v as i16) }
        }
        #[inline(always)]
        unsafe fn sub(a: $v, b: $v) -> $v {
            unsafe { $sub(a, b) }
        }
        #[inline(always)]
        unsafe fn or(a: $v, b: $v) -> $v {
            unsafe { $or(a, b) }
        }
        #[inline(always)]
        unsafe fn mul_low(a: $v, b: $v) -> $v {
            unsafe { $mullo(a, b) }
        }
        #[inline(always)]
        unsafe fn mul_high(a: $v, b: $v) -> $v {
            unsafe { $mulhi(a, b) }
        }
        #[inline(always)]
        unsafe fn min(a: $v, b: $v) -> $v {
            unsafe { $min(a, b) }
        }
        #[inline(always)]
        unsafe fn at_least(a: $v, b: $v, _: u32, spread: $m) -> ($m, u32) {
            let m = unsafe { $mask_ge(spread, a, b) };
            (m, m.into())
        }
        #[inline(always)]
        unsafe fn bias(v: $v) -> $v {
            v
        }
        #[inline(always)]
        unsafe fn under(xh: $v, _: u32, spread: $m) -> Under<$m> {
            let among = unsafe { $mask_lt(spread, xh, $set(0x100)) };
            Under {
                among,
                set: among.into(),
                any: among,
            }
        }
        #[inline(always)]
        unsafe fn take(under: &Under<$m>, [xh, xl]: [$v; 2], ib: $v) -> Taken<$v> {
            unsafe {
                let low = $mask_shldi::<8>(xl, under.among, xl, ib);
                Taken {
                    high: $mask_shldi::<8>(xh, under.among, xh, xl),
                    low,
                    slot: low,
                }
            }
        }
        #[inline(always)]
        unsafe fn sum(high: $v, low: $v, rest: $v) -> [$v; 2] {
            unsafe {
                let sum = $add(low, rest);
                [$more(high, $lt(sum, low)), sum]
            }
        }
        #[inline(always)]
        unsafe fn more_if_at_least(v: $v, a: $v, b: $v) -> $v {
            unsafe { $more(v, $ge(a, b)) }
        }
        #[inline(always)]
        unsafe fn equal(a: $v, b: $v) -> $m {
            unsafe { $eq(a, b) }
        }
        #[inline(always)]
        unsafe fn both(a: $m, b: $m) -> $m {
            a & b
        }
        #[inline(always)]
        unsafe fn except(a: $m, b: $m) -> $m {
            a & !b
        }
        #[inline(always)]
        unsafe fn spread(set: u32) -> $m {
            set as $m
        }
        #[inline(always)]
        unsafe fn bits(a: $m) -> u32 {
            u32::from(a)
        }
        #[inline(always)]
        unsafe fn is_empty(a: $m) -> bool {
            a == 0
        }
        #[inline(always)]
        unsafe fn pick(m: $m, a: $v, b: $v) -> $v {
            unsafe { $blend(m, a, b) }
        }
        #[inline(always)]
        unsafe fn clear(m: $m, v: $v) -> $v {
            unsafe { $maskz_mov(!m, v) }
        }
        #[inline(always)]
        unsafe fn less(v: $v, m: $m) -> $v {
            unsafe { $less(v, m) }
        }
    };
}

impl Registers<1> for Avx512 {
    type V = __m256i;
    type M = __mmask16;
    type B = __m128i;
    const SIDE_BY_SIDE: bool = true;

    common!(
        __m256i,
        __mmask16,
        _mm256_set1_epi16,
        _mm256_add_epi16,
        _mm256_sub_epi16,
        _mm256_or_si256,
        _mm256_mullo_epi16,
        _mm256_mulhi_epu16,
        _mm256_min_epu16,
        _mm256_cmpge_epu16_mask,
        _mm256_cmplt_epu16_mask,
        _mm256_mask_cmpge_epu16_mask,
        _mm256_mask_cmplt_epu16_mask,
        _mm256_cmpeq_epu16_mask,
        _mm256_mask_blend_epi16,
        _mm256_maskz_mov_epi16,
        _mm256_mask_shldi_epi16,
        more_16,
        less_16
    );

    #[inline(always)]
    unsafe fn load(a: &Columns<1>) -> __m256i {
        unsafe { _mm256_loadu_si256(a.as_ptr().cast()) }
    }
    #[inline(always)]
    unsafe fn store(a: &mut Columns<1>, v: __m256i) {
        unsafe { _mm256_storeu_si256(a.as_mut_ptr().cast(), v) }
    }
    #[inline(always)]
    unsafe fn search(slot: __m256i, rows: &Rows<1>) -> [__m256i; 3] {
        unsafe {
            let load = <Self as Registers<1>>::load;
            let mut past = [0; 8];
            for (past, row) in past.iter_mut().zip(&rows.past) {
                *past = _mm256_cmpgt_epu16_mask(slot, load(row));
            }
            [
                segment_tree!(_mm256_mask_blend_epi16, past, load, rows.base),
                segment_tree!(_mm256_mask_blend_epi16, past, load, rows.freq),
                segment_tree!(_mm256_mask_blend_epi16, past, load, rows.magic),
            ]
        }
    }
    #[inline(always)]
    unsafe fn serve([stream]: &mut [*const u8; 1], asks: u32) -> (__m256i, u32) {
        unsafe { serve(stream, asks) }
    }
    #[inline(always)]
    unsafe fn load_bytes([record]: [*mut [u8; 16]; 1]) -> __m128i {
        unsafe { _mm_loadu_si128(record.cast()) }
    }
    #[inline(always)]
    unsafe fn store_bytes([record]: [*mut [u8; 16]; 1], b: __m128i) {
        unsafe { _mm_storeu_si128(record.cast(), b) }
    }
    #[inline(always)]
    unsafe fn fill_bytes(m: __mmask16, b: __m128i, v: __m256i) -> __m128i {
        unsafe { _mm256_mask_cvtepi16_epi8(b, m, v) }
    }
    #[inline(always)]
    unsafe fn release([record]: &mut [*mut [u8; 16]; 1], slots: u32, valid: u32) -> u32 {
        unsafe { release(record, slots, valid) }
    }
}

impl Registers<2> for Avx512 {
    type V = __m512i;
    type M = __mmask32;
    type B = __m256i;
    const SIDE_BY_SIDE: bool = true;

    common!(
        __m512i,
        __mmask32,
        _mm512_set1_epi16,
        _mm512_add_epi16,
        _mm512_sub_epi16,
        _mm512_or_si512,
        _mm512_mullo_epi16,
        _mm512_mulhi_epu16,
        _mm512_min_epu16,
        _mm512_cmpge_epu16_mask,
        _mm512_cmplt_epu16_mask,
        _mm512_mask_cmpge_epu16_mask,
        _mm512_mask_cmplt_epu16_mask,
        _mm512_cmpeq_epu16_mask,
        _mm512_mask_blend_epi16,
        _mm512_maskz_mov_epi16,
        _mm512_mask_shldi_epi16,
        more_32,
        less_32
    );

    #[inline(always)]
    unsafe fn load(a: &Columns<2>) -> __m512i {
        unsafe { _mm512_loadu_si512(a.as_ptr().cast()) }
    }
    #[inline(always)]
    unsafe fn store(a: &mut Columns<2>, v: __m512i) {
        unsafe { _mm512_storeu_si512(a.as_mut_ptr().cast(), v) }
    }
    #[inline(always)]
    unsafe fn search(slot: __m512i, rows: &Rows<2>) -> [__m512i; 3] {
        unsafe {
            let load = <Self as Registers<2>>::load;
            let mut past = [0; 8];
            for (past, row) in past.iter_mut().zip(&rows.past) {
                *past = _mm512_cmpgt_epu16_mask(slot, load(row));
            }
            [
                segment_tree!(_mm512_mask_blend_epi16, past, load, rows.base),
                segment_tree!(_mm512_mask_blend_epi16, past, load, rows.freq),
                segment_tree!(_mm512_mask_blend_epi16, past, load, rows.magic),
            ]
        }
    }
    #[inline(always)]
    unsafe fn serve([a, b]: &mut [*const u8; 2], asks: u32) -> (__m512i, u32) {
        unsafe {
            let (low, first) = serve(a, asks & 0xFFFF);
            let (high, second) = serve(b, asks >> 16);
            let bytes = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
            (bytes, first | second << 16)
        }
    }
    #[inline(always)]
    unsafe fn load_bytes([a, b]: [*mut [u8; 16]; 2]) -> __m256i {
        unsafe { _mm256_set_m128i(_mm_loadu_si128(b.cast()), _mm_loadu_si128(a.cast())) }
    }
    #[inline(always)]
    unsafe fn store_bytes([a, b]: [*mut [u8; 16]; 2], bytes: __m256i) {
        unsafe {
            _mm_storeu_si128(a.cast(), _mm256_castsi256_si128(bytes));
            _mm_storeu_si128(b.cast(), _mm256_extracti128_si256::<1>(bytes));
        }
    }
    #[inline(always)]
    unsafe fn fill_bytes(m: __mmask32, b: __m256i, v: __m512i) -> __m256i {
        unsafe { _mm512_mask_cvtepi16_epi8(b, m, v) }
    }
    #[inline(always)]
    unsafe fn release([a, b]: &mut [*mut [u8; 16]; 2], slots: u32, valid: u32) -> u32 {
        unsafe {
            let full = slots as u16 == !0;
            *a = a.add(usize::from(full));
            let slots = select_unpredictable(full, slots & !(valid & 0xFFFF), slots);
            let full = slots >= 0xFFFF_0000;
            *b = b.add(usize::from(full));
            select_unpredictable(full, slots & !(valid & 0xFFFF_0000), slots)
        }
    }
}
