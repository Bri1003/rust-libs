//! The clocks of [`super::avx2`] on AVX-512: the sets of lanes are mask
//! registers, so a lane's flags are no vectors to convert or compare, the
//! feeder's deal of bytes is one expand, and the search adds a segment's
//! differences under the mask of the lanes that are past it.

use core::arch::x86_64::*;

use super::{
    FEED_WINDOW,
    avx2::{FIRST, first_lanes, load, store},
    lanes::{Lanes, Rows},
};

type V = __m256i;

/// Runs clocks of all the lanes for as long as the stream has the bytes to
/// serve, and stops where [`super::avx2::run`] does. Returns the clocks run and
/// the set of lanes that ended.
///
/// # Safety
///
/// The CPU must have AVX2, POPCNT, AVX-512 F, BW, VL and VBMI2.
#[target_feature(enable = "avx2,popcnt,avx512f,avx512bw,avx512vl,avx512vbmi2")]
pub(super) unsafe fn run(
    l: &mut Lanes,
    rows: &Rows,
    stream: &[u8],
    rec: &mut [u8],
) -> (usize, u32) {
    let end_of_stream = stream.len();
    let stream = stream.as_ptr();

    let valid = l.valid;
    let in_payload = l.in_payload;
    let draining = l.draining;
    let live = in_payload | draining;
    let out_clamped = l.out_clamped;
    let sign = _mm256_set1_epi16(i16::MIN);
    // `start - 1`, which the slot must exceed to be in the segment or past it.
    let past_of: [V; 8] = std::array::from_fn(|k| _mm256_xor_si256(load(&rows.starts[k]), sign));
    let d_base: [V; 8] = std::array::from_fn(|k| load(&rows.d_base[k]));
    let d_freq: [V; 8] = std::array::from_fn(|k| load(&rows.d_freq[k]));
    let d_magic: [V; 8] = std::array::from_fn(|k| load(&rows.d_magic[k]));
    let freq0 = load(&rows.freq0);
    let magic0 = load(&rows.magic0);

    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi16(1);
    let floor_high = _mm256_set1_epi16(0x100);
    // SAFETY: `FIRST` is 16 readable bytes.
    let first_of = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(FIRST.as_ptr().cast()) });

    let mut xh = load(&l.xh);
    let mut xl = load(&l.xl);
    let mut ib = load(&l.ib);
    let mut ibf = l.ibf;
    let mut sym = load(&l.sym);
    let mut symf = l.symf;
    let mut fp = load(&l.fp);
    let mut rp = load(&l.rp);
    let mut in16 = load(&l.in16);
    let mut out16 = load(&l.out16);
    let mut slots = l.slots;
    let mut pos = l.pos;
    let mut e = l.e;
    // SAFETY: `cur` is 16 readable bytes.
    let mut cur = unsafe { _mm_loadu_si128(l.cur.as_ptr().cast()) };

    let mut ran = 0;
    let mut ended = 0;
    // The feeder serves at most `FEED_WINDOW` bytes a clock: its window is
    // inside the stream while this holds.
    while pos + 2 * FEED_WINDOW <= end_of_stream {
        // The feeder: who asks for a byte, who is blocked by a full slot, who
        // is served.
        let blocked = symf & slots;
        let asks = !ibf & in_payload;
        let cand = asks & !blocked;
        let served = if cand.count_ones() as usize > FEED_WINDOW {
            first_lanes(u32::from(cand)) as u16
        } else {
            cand
        };
        // SAFETY: `pos + 2 * FEED_WINDOW` is inside the stream.
        let window = unsafe { _mm_loadu_si128(stream.add(pos).cast()) };
        let dealt = _mm256_cvtepu8_epi16(_mm_maskz_expand_epi8(served, window));
        let next_ib = _mm256_mask_mov_epi16(ib, served, dealt);
        let next_ibf = ibf | served;
        // A lane that asked and was not served, or is blocked, waits.
        let waits = blocked | (asks & !served);
        let go = live & !waits;
        let hand = go & symf;

        // Phase 0: the update the symbol of the lane's last clock waits to make.
        let low = _mm256_mullo_epi16(fp, xh);
        let high = _mm256_mulhi_epu16(fp, xh);
        let sum = _mm256_add_epi16(low, rp);
        let carry = _mm256_cmplt_epu16_mask(sum, low);
        let carried = _mm256_mask_add_epi16(high, carry, high, one);
        let x0l = _mm256_mask_mov_epi16(xl, symf, sum);
        let x0h = _mm256_mask_mov_epi16(xh, symf, carried);

        // Phase 1: the renormalisation, and the symbol the state holds.
        let below = _mm256_cmplt_epu16_mask(x0h, floor_high);
        let reads = below & go & in_payload;
        let shifted_l = _mm256_or_si256(_mm256_slli_epi16::<8>(x0l), next_ib);
        let shifted_h = _mm256_or_si256(_mm256_slli_epi16::<8>(x0h), _mm256_srli_epi16::<8>(x0l));
        let nxl = _mm256_mask_mov_epi16(x0l, reads, shifted_l);
        let nxh = _mm256_mask_mov_epi16(x0h, reads, shifted_h);

        // The state is above the floor when its high half is, or is the floor's
        // and its low half is not zero.
        let low_set = _mm256_cmpneq_epu16_mask(nxl, zero);
        let high_above = _mm256_cmpgt_epu16_mask(nxh, floor_high);
        let high_at = _mm256_cmpeq_epu16_mask(nxh, floor_high);
        let above = high_above | (high_at & low_set);
        let out_zero = _mm256_cmpeq_epu16_mask(out16, zero);
        let produces = above & go & !out_zero;
        // The slot 0 has an update with a negative addend: the scalar clock's.
        if produces & !low_set != 0 {
            break;
        }

        // The search: segment, and what the segment holds.
        let mut segment = zero;
        let mut base = zero;
        let mut freq = freq0;
        let mut magic = magic0;
        let mut past_first = 0;
        for k in 0..8 {
            let past = _mm256_cmpgt_epu16_mask(nxl, past_of[k]);
            if k == 0 {
                past_first = past;
            }
            segment = _mm256_mask_add_epi16(segment, past, segment, one);
            base = _mm256_mask_add_epi16(base, past, base, d_base[k]);
            freq = _mm256_mask_add_epi16(freq, past, freq, d_freq[k]);
            magic = _mm256_mask_add_epi16(magic, past, magic, d_magic[k]);
        }
        let offset = _mm256_sub_epi16(nxl, base);
        let quotient = _mm256_mulhi_epu16(offset, magic);
        let rest = _mm256_sub_epi16(offset, _mm256_mullo_epi16(quotient, freq));
        let more = _mm256_cmple_epu16_mask(freq, rest);
        let quotient = _mm256_mask_add_epi16(quotient, more, quotient, one);
        let rest = _mm256_mask_sub_epi16(rest, more, rest, freq);
        let found = _mm256_add_epi16(_mm256_shuffle_epi8(first_of, segment), quotient);
        // The symbol 0 is one slot narrower.
        let update_f = _mm256_mask_sub_epi16(freq, !past_first, freq, one);
        let update_r = _mm256_mask_sub_epi16(rest, !past_first, rest, one);

        // The record the lanes' symbols go to, and the slots they fill.
        let next_cur = _mm_mask_blend_epi8(hand, cur, _mm256_cvtepi16_epi8(sym));
        let next_slots = slots | hand;

        // A clock in which nothing happened would be every clock after it.
        if (reads | produces | served | hand) == 0 && slots != valid {
            break;
        }

        ran += 1;
        ib = next_ib;
        ibf = next_ibf & !reads;
        xl = _mm256_mask_mov_epi16(xl, go, nxl);
        xh = _mm256_mask_mov_epi16(xh, go, nxh);
        sym = _mm256_mask_mov_epi16(sym, produces, found);
        fp = _mm256_mask_mov_epi16(fp, produces, update_f);
        rp = _mm256_mask_mov_epi16(rp, produces, update_r);
        symf = (symf & !go) | produces;
        in16 = _mm256_mask_sub_epi16(in16, reads, in16, one);
        out16 = _mm256_mask_sub_epi16(out16, produces, out16, one);
        pos += served.count_ones() as usize;
        cur = next_cur;
        slots = next_slots;
        if slots == valid {
            let record = &mut rec[e * 16..e * 16 + 16];
            // SAFETY: `record` is 16 writable bytes.
            unsafe { _mm_storeu_si128(record.as_mut_ptr().cast(), cur) };
            e += 1;
            slots = 0;
        }

        // The lanes whose payload is read, or whose state has run down to the
        // floor, end; a lane whose counter ran out only asks to be counted again.
        let drained = draining & !above & go;
        let read_out = in_payload & go & _mm256_cmpeq_epu16_mask(in16, zero);
        let ends = drained | read_out;
        let counted_out = out_clamped & go & _mm256_cmpeq_epu16_mask(out16, zero);
        if (ends | counted_out) != 0 {
            ended = u32::from(ends);
            break;
        }
    }

    for (a, v) in [
        (&mut l.xh, xh),
        (&mut l.xl, xl),
        (&mut l.ib, ib),
        (&mut l.sym, sym),
        (&mut l.fp, fp),
        (&mut l.rp, rp),
        (&mut l.in16, in16),
        (&mut l.out16, out16),
    ] {
        store(a, v);
    }
    l.ibf = ibf;
    l.symf = symf;
    l.slots = slots;
    l.pos = pos;
    l.e = e;
    // SAFETY: `cur` is 16 writable bytes.
    unsafe { _mm_storeu_si128(l.cur.as_mut_ptr().cast(), cur) };
    (ran, ended)
}
