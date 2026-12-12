// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack in your README.
//! The lanes of a chunk in AVX2 registers: sixteen lanes of 16 bits in each
//! vector, one clock of every lane at a time.
//!
//! A lane's 32-bit state is two halves, `xh` and `xl`. A symbol is searched
//! on `xl` with the arithmetic of [`Segments`](crate::model::Segments), and
//! the update that follows it is `f * xh + r`, a 16-by-16 product with a
//! 16-bit addend, so no table is read: whatever a lane needs of its model is a
//! row of per-lane constants.
//!
//! The registers are sixteen: the flags of the lanes are sets in general
//! registers, and a segment's row is chosen as soon as its compare is made.
//!
//! The search, and the update in the clock that makes the symbol, are adapted
//! from fast-bcpack's AVX2 decoder; see NOTICE.

use core::arch::x86_64::*;
use std::hint::black_box;

use super::{
    FEED_WINDOW,
    lanes::{Lanes, Rows, Stop, first_lanes},
};

type V = __m256i;

/// For every set of up to 8 lanes, the shuffle that deals the bytes of a
/// window to them in lane order, a `u16` a lane: lane `l` of the set takes the
/// byte whose index is the number of lanes of the set before it. The others
/// take zero.
static DEAL: [[[u8; 2]; 8]; 256] = {
    let mut table = [[[0x80; 2]; 8]; 256];
    let mut set = 0;
    while set < 256 {
        let mut rank = 0;
        let mut lane = 0;
        while lane < 8 {
            if set >> lane & 1 == 1 {
                table[set][lane][0] = rank;
                rank += 1;
            }
            lane += 1;
        }
        set += 1;
    }
    table
};

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load(a: &[u16; 16]) -> V {
    // SAFETY: a reference to sixteen `u16` is 32 readable bytes, and the load
    // does not need alignment.
    unsafe { _mm256_loadu_si256(a.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store(a: &mut [u16; 16], v: V) {
    // SAFETY: a reference to sixteen `u16` is 32 writable bytes, and the store
    // does not need alignment.
    unsafe { _mm256_storeu_si256(a.as_mut_ptr().cast(), v) }
}

/// A vector of lane masks, as the set of lanes whose mask is set.
#[inline]
#[target_feature(enable = "avx2")]
fn set_of(mask: V) -> u32 {
    let bytes = _mm256_packs_epi16(mask, _mm256_setzero_si256());
    let bits = _mm256_movemask_epi8(bytes) as u32;
    (bits & 0xFF) | (bits >> 8 & 0xFF00)
}

/// A set of lanes as a vector of lane masks.
#[inline]
#[target_feature(enable = "avx2")]
fn mask_of(set: u32) -> V {
    let bits = _mm256_setr_epi16(
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
        i16::MIN,
    );
    _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16(set as i16), bits), bits)
}

/// The bytes the feeder serves to the lanes of `served`, from the first of
/// `window`; 0 in the other lanes.
#[inline]
#[target_feature(enable = "avx2,popcnt")]
fn deal(window: &[u8; 16], served: u32) -> V {
    let (low, high) = ((served & 0xFF) as usize, (served >> 8 & 0xFF) as usize);
    let count = low.count_ones() as usize;
    // SAFETY: the bytes of the second half are `count..count + 8`, at most the
    // last eight of the window; an entry of the table is 16 bytes.
    let (first, second, deal_low, deal_high) = unsafe {
        (
            _mm256_set1_epi64x(window.as_ptr().cast::<i64>().read_unaligned()),
            _mm256_set1_epi64x(window.as_ptr().add(count).cast::<i64>().read_unaligned()),
            _mm_loadu_si128(DEAL[low].as_ptr().cast()),
            _mm_loadu_si128(DEAL[high].as_ptr().cast()),
        )
    };
    _mm256_shuffle_epi8(
        _mm256_blend_epi32::<0b1111_0000>(first, second),
        _mm256_set_m128i(deal_high, deal_low),
    )
}

/// Sixteen `u16` below 256, as sixteen bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn bytes_of(v: V) -> __m128i {
    let bytes = _mm256_packus_epi16(v, v);
    _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b11_01_10_00>(bytes))
}

/// Runs clocks of all the lanes until one leaves something to do on a lane
/// that is not the kernel's, or there is none to run: the stream may lack the
/// bytes to serve, a lane is near its last symbol, or nothing moves.
///
/// # Safety
///
/// The CPU must have AVX2 and POPCNT.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn run(l: &mut Lanes, rows: &Rows, stream: &[u8], rec: &mut [u8]) -> Stop {
    let valid = u32::from(l.valid);
    let headers = u32::from(l.headers);
    let draining = u32::from(l.draining);
    let asking = u32::from(l.in_payload) | headers;
    // Hidden from the compiler, which otherwise sees a mask in all that comes
    // of it, and narrows it to bytes and widens it again in the loop.
    let payload = black_box(mask_of(u32::from(l.in_payload)));

    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi16(1);
    let sign = _mm256_set1_epi16(i16::MIN);
    let floor_high = _mm256_set1_epi16(0x100);
    let firsts = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0,
    ));

    let mut xh = load(&l.xh);
    let mut xl = load(&l.xl);
    let mut ib = load(&l.ib);
    let mut sym = load(&l.sym);
    let mut in16 = load(&l.in16);
    let mut ibf = u32::from(l.ibf);
    let mut symf = u32::from(l.symf);
    let mut slots = u32::from(l.slots);
    let mut held = mask_of(slots);
    let mut pos = l.pos;
    let mut e = l.e;
    // The symbols of the element's record.
    let mut cur = {
        let record: &[u8; 16] = rec[e * 16..][..16].try_into().expect("16 bytes");
        // SAFETY: `record` is 16 readable bytes.
        _mm256_cvtepu8_epi16(unsafe { _mm_loadu_si128(record.as_ptr().cast()) })
    };

    let mut stop = Stop {
        ran: 0,
        events: 0,
        halted: true,
    };
    // The feeder serves at most `FEED_WINDOW` bytes a clock, and its window is
    // read in two halves: both are inside the stream while this holds.
    while pos + 2 * FEED_WINDOW <= stream.len() && e < l.e_end {
        // The feeder: who asks for a byte, who is blocked by a full slot, who
        // is served.
        let blocked = symf & slots;
        let asks = asking & !ibf;
        let served = first_lanes(asks & !blocked);
        let window: &[u8; 16] = stream[pos..][..16].try_into().expect("16 bytes");
        let next_ib = _mm256_or_si256(ib, deal(window, served));
        // A lane that asked and was not served, or is blocked, waits.
        let go = valid & !(blocked | (asks ^ served));
        let hand = go & symf;
        let steps = mask_of(go & !headers);

        // The renormalisation.
        let below = _mm256_cmpeq_epi16(_mm256_srli_epi16::<8>(xh), zero);
        let reads = _mm256_and_si256(_mm256_and_si256(steps, payload), below);
        let shifted_l = _mm256_or_si256(_mm256_slli_epi16::<8>(xl), next_ib);
        let shifted_h = _mm256_or_si256(_mm256_slli_epi16::<8>(xh), _mm256_srli_epi16::<8>(xl));
        let nxl = _mm256_blendv_epi8(xl, shifted_l, reads);
        let nxh = _mm256_blendv_epi8(xh, shifted_h, reads);
        let next_in = _mm256_add_epi16(in16, reads);
        // A lane makes a symbol when its state is above the floor: here, when
        // it is not below it, which leaves out only the floor itself.
        let reaches = _mm256_cmpeq_epi16(_mm256_max_epu16(nxh, floor_high), nxh);
        let mut makes = _mm256_and_si256(steps, reaches);

        // The search: the row of the last segment whose start the slot is past.
        let slot = _mm256_xor_si256(nxl, sign);
        let mut before = sign;
        let mut freq = load(&rows.at_freq[0]);
        let mut magic = load(&rows.at_magic[0]);
        let mut segment = zero;
        for k in 0..8 {
            let start = load(&rows.starts[k]);
            let past = _mm256_cmpgt_epi16(slot, start);
            before = _mm256_blendv_epi8(before, start, past);
            freq = _mm256_blendv_epi8(freq, load(&rows.at_freq[k + 1]), past);
            magic = _mm256_blendv_epi8(magic, load(&rows.at_magic[k + 1]), past);
            segment = _mm256_sub_epi16(segment, past);
        }
        let offset = _mm256_sub_epi16(_mm256_sub_epi16(slot, before), one);
        let quotient = _mm256_mulhi_epu16(offset, magic);
        let rest = _mm256_sub_epi16(offset, _mm256_mullo_epi16(quotient, freq));
        // The quotient is the symbol's or one less: the rest is then a
        // frequency too large, and `min` of it and the rest less the frequency
        // (which wraps when it is the right one) is the rest.
        let more = _mm256_cmpeq_epi16(_mm256_max_epu16(rest, freq), rest);
        let first = _mm256_shuffle_epi8(firsts, segment);
        let mut found = _mm256_sub_epi16(_mm256_add_epi16(first, quotient), more);
        let rest = _mm256_min_epu16(rest, _mm256_sub_epi16(rest, freq));

        // The update.
        let low = _mm256_mullo_epi16(nxh, freq);
        let high = _mm256_mulhi_epu16(nxh, freq);
        let mut sum_l = _mm256_add_epi16(low, rest);
        let no_carry = _mm256_cmpeq_epi16(_mm256_max_epu16(sum_l, rest), sum_l);
        let mut sum_h = _mm256_add_epi16(high, _mm256_add_epi16(no_carry, one));
        // The slot 0 is that of the floor, where no symbol is made; or it is
        // the symbol 0's, the one before its first: -1 is what its update adds.
        let slot_zero = _mm256_cmpeq_epi16(nxl, zero);
        if _mm256_testz_si256(slot_zero, makes) == 0 {
            let at_floor = _mm256_and_si256(slot_zero, _mm256_cmpeq_epi16(nxh, floor_high));
            makes = _mm256_andnot_si256(at_floor, makes);
            let borrow = _mm256_cmpeq_epi16(low, zero);
            found = _mm256_andnot_si256(slot_zero, found);
            sum_l = _mm256_blendv_epi8(sum_l, _mm256_sub_epi16(low, one), slot_zero);
            sum_h = _mm256_blendv_epi8(sum_h, _mm256_add_epi16(high, borrow), slot_zero);
        }

        let sets = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi16(reads, makes));
        let sets = _mm256_movemask_epi8(sets) as u32;
        // A clock in which nothing happened would be every clock after it.
        if sets | served | hand == 0 && slots != valid {
            break;
        }

        stop.ran += 1;
        pos += served.count_ones() as usize;
        ib = _mm256_andnot_si256(reads, next_ib);
        ibf = (ibf | served) & !sets;
        in16 = next_in;
        // A lane whose slot was empty hands its symbol over, or none that counts.
        cur = _mm256_blendv_epi8(sym, cur, held);
        xl = _mm256_blendv_epi8(nxl, sum_l, makes);
        xh = _mm256_blendv_epi8(nxh, sum_h, makes);
        sym = _mm256_blendv_epi8(sym, found, makes);
        let made = sets >> 16;
        symf = (symf & !go) | made;
        slots |= hand;
        if slots == valid {
            let record: &mut [u8; 16] = (&mut rec[e * 16..][..16]).try_into().expect("16 bytes");
            // SAFETY: `record` is 16 writable bytes.
            unsafe { _mm_storeu_si128(record.as_mut_ptr().cast(), bytes_of(cur)) };
            e += 1;
            slots = 0;
            held = zero;
        } else {
            held = mask_of(slots);
        }

        // The lanes whose payload is read, or whose state has run down to the
        // floor, and those that were served a byte of their header.
        let read_out = _mm256_cmpeq_epi16(next_in, zero);
        let others = go & (headers | (draining & !made));
        if _mm256_testz_si256(read_out, payload) == 0 || others != 0 {
            stop.events = (set_of(_mm256_and_si256(read_out, payload)) | others) as u16;
            stop.halted = false;
            break;
        }
    }

    for (a, v) in [
        (&mut l.xh, xh),
        (&mut l.xl, xl),
        (&mut l.ib, ib),
        (&mut l.sym, sym),
        (&mut l.in16, in16),
    ] {
        store(a, v);
    }
    l.ibf = ibf as u16;
    l.symf = symf as u16;
    l.slots = slots as u16;
    l.pos = pos;
    l.e = e;
    let record: &mut [u8; 16] = (&mut rec[e * 16..][..16]).try_into().expect("16 bytes");
    // SAFETY: `record` is 16 writable bytes.
    unsafe { _mm_storeu_si128(record.as_mut_ptr().cast(), bytes_of(cur)) };
    stop
}
