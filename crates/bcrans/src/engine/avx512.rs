//! The clocks of [`super::avx2`] on AVX-512: the sets of lanes are mask
//! registers, so a lane's flags are no vectors to convert or compare, the
//! feeder's deal of bytes is one expand, and the search adds a segment's
//! differences under the mask of the lanes that are past it.
//!
//! A chunk's clocks are one chain: a clock's state is the last clock's, and
//! the chain is longer than the work in it. [`run_pair`] runs two chunks in
//! one loop, the clocks of one filling what the other waits for.

use core::arch::x86_64::*;

use super::{
    FEED_WINDOW,
    avx2::{load, store},
    lanes::{Lanes, Rows},
};

type V = __m256i;

/// What a chunk's clocks read and never change.
struct Consts {
    /// `start - 1` of each segment: the slot must exceed it to be past it.
    past_of: [V; 8],
    /// Segment k's row of each table: the base, the frequency, its
    /// reciprocal and the first symbol.
    at_base: [V; 9],
    at_freq: [V; 9],
    at_magic: [V; 9],
    at_first: [V; 9],
    valid: u16,
    in_payload: u16,
    draining: u16,
    live: u16,
    out_clamped: u16,
}

/// What a chunk's clocks change.
struct State {
    xh: V,
    xl: V,
    ib: V,
    sym: V,
    fp: V,
    rp: V,
    in16: V,
    out16: V,
    cur: __m128i,
    ibf: u16,
    symf: u16,
    slots: u16,
    pos: usize,
    e: usize,
    ended: u32,
}

/// The clock that ended: the next one goes on, the next one is the scalar
/// code's (nothing was done), or the clock was run and a lane ended.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flow {
    On,
    Halt,
    Ended,
}

#[target_feature(enable = "avx2,popcnt,avx512f,avx512bw,avx512vl,avx512vbmi2")]
fn consts(l: &Lanes, rows: &Rows) -> Consts {
    let sign = _mm256_set1_epi16(i16::MIN);
    Consts {
        past_of: std::array::from_fn(|k| _mm256_xor_si256(load(&rows.starts[k]), sign)),
        at_base: std::array::from_fn(|k| load(&rows.at_base[k])),
        at_freq: std::array::from_fn(|k| load(&rows.at_freq[k])),
        at_magic: std::array::from_fn(|k| load(&rows.at_magic[k])),
        at_first: std::array::from_fn(|k| _mm256_set1_epi16([0, 1, 2, 4, 8, 16, 32, 64, 128][k])),
        valid: l.valid,
        in_payload: l.in_payload,
        draining: l.draining,
        live: l.in_payload | l.draining,
        out_clamped: l.out_clamped,
    }
}

#[target_feature(enable = "avx2,popcnt,avx512f,avx512bw,avx512vl,avx512vbmi2")]
fn state(l: &Lanes) -> State {
    State {
        xh: load(&l.xh),
        xl: load(&l.xl),
        ib: load(&l.ib),
        sym: load(&l.sym),
        fp: load(&l.fp),
        rp: load(&l.rp),
        in16: load(&l.in16),
        out16: load(&l.out16),
        // SAFETY: `cur` is 16 readable bytes.
        cur: unsafe { _mm_loadu_si128(l.cur.as_ptr().cast()) },
        ibf: l.ibf,
        symf: l.symf,
        slots: l.slots,
        pos: l.pos,
        e: l.e,
        ended: 0,
    }
}

#[target_feature(enable = "avx2,popcnt,avx512f,avx512bw,avx512vl,avx512vbmi2")]
fn give_back(l: &mut Lanes, s: &State) {
    for (a, v) in [
        (&mut l.xh, s.xh),
        (&mut l.xl, s.xl),
        (&mut l.ib, s.ib),
        (&mut l.sym, s.sym),
        (&mut l.fp, s.fp),
        (&mut l.rp, s.rp),
        (&mut l.in16, s.in16),
        (&mut l.out16, s.out16),
    ] {
        store(a, v);
    }
    l.ibf = s.ibf;
    l.symf = s.symf;
    l.slots = s.slots;
    l.pos = s.pos;
    l.e = s.e;
    // SAFETY: `cur` is 16 writable bytes.
    unsafe { _mm_storeu_si128(l.cur.as_mut_ptr().cast(), s.cur) };
}

/// A mask's AND in the mask registers: the compiler would move a mask that
/// a compare made to a general register to AND it with one that is there.
macro_rules! kand {
    ($a:expr, $b:expr) => {{
        let r: u16;
        // SAFETY: only mask registers are read and written.
        unsafe {
            core::arch::asm!(
                "kandw {0}, {1}, {2}",
                lateout(kreg) r,
                in(kreg) $a,
                in(kreg) $b,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        r
    }};
}

/// One clock of every lane of a chunk, as a [`Flow`]. A macro, because the
/// clocks of two chunks must be in one loop and a function with target
/// features is not inlined for sure.
macro_rules! clock {
    ($c:ident, $s:ident, $stream:ident, $end:ident, $rec:ident) => {
        'clock: {
            // The feeder serves at most `FEED_WINDOW` bytes a clock: its window
            // is inside the stream while this holds.
            if $s.pos + 2 * FEED_WINDOW > $end {
                break 'clock Flow::Halt;
            }
            let zero = _mm256_setzero_si256();
            let one = _mm256_set1_epi16(1);
            let floor_high = _mm256_set1_epi16(0x100);

            // The feeder: who asks for a byte, who is blocked by a full slot,
            // who is served.
            let blocked = $s.symf & $s.slots;
            let asks = !$s.ibf & $c.in_payload;
            let cand = asks & !blocked;
            let served = _pdep_u32(0xFF, u32::from(cand)) as u16;
            // SAFETY: `pos + 2 * FEED_WINDOW` is inside the stream.
            let window = unsafe { _mm_loadu_si128($stream.add($s.pos).cast()) };
            let dealt = _mm256_cvtepu8_epi16(_mm_maskz_expand_epi8(served, window));
            let next_ib = _mm256_mask_mov_epi16($s.ib, served, dealt);
            let next_ibf = $s.ibf | served;
            // A lane that asked and was not served, or is blocked, waits.
            let waits = blocked | (asks & !served);
            let go = $c.live & !waits;
            let hand = go & $s.symf;

            // Phase 0: the update the symbol of the lane's last clock waits
            // to make.
            let low = _mm256_mullo_epi16($s.fp, $s.xh);
            let high = _mm256_mulhi_epu16($s.fp, $s.xh);
            let sum = _mm256_add_epi16(low, $s.rp);
            let carry = _mm256_cmplt_epu16_mask(sum, low);
            let carried = _mm256_mask_add_epi16(high, carry, high, one);
            // A lane that waits keeps its state, and its symbol's update with it.
            let x0l = _mm256_mask_mov_epi16($s.xl, hand, sum);
            let x0h = _mm256_mask_mov_epi16($s.xh, hand, carried);

            // Phase 1: the renormalisation, and the symbol the state holds.
            let below = _mm256_cmplt_epu16_mask(x0h, floor_high);
            let go_payload = go & $c.in_payload;
            let reads = kand!(below, go_payload);
            let shifted_l = _mm256_or_si256(_mm256_slli_epi16::<8>(x0l), next_ib);
            let shifted_h =
                _mm256_or_si256(_mm256_slli_epi16::<8>(x0h), _mm256_srli_epi16::<8>(x0l));
            let nxl = _mm256_mask_mov_epi16(x0l, reads, shifted_l);
            let nxh = _mm256_mask_mov_epi16(x0h, reads, shifted_h);

            // The state is above the floor when its high half is, or is the
            // floor's and its low half is not zero.
            let low_set = _mm256_cmpneq_epu16_mask(nxl, zero);
            let high_above = _mm256_cmpgt_epu16_mask(nxh, floor_high);
            let high_at = _mm256_cmpeq_epu16_mask(nxh, floor_high);
            let above = high_above | (high_at & low_set);
            let out_zero = _mm256_cmpeq_epu16_mask($s.out16, zero);
            let produces = above & go & !out_zero;
            // The slot 0 has an update with a negative addend: the scalar
            // clock's.
            if produces & !low_set != 0 {
                break 'clock Flow::Halt;
            }

            // The search: the segment's row of each table, picked by blends on
            // the compares with the segments' starts: a lane is in segment s
            // if its slot is past the start of s and not of s + 1.
            let past: [__mmask16; 9] = [
                0,
                _mm256_cmpgt_epu16_mask(nxl, $c.past_of[0]),
                _mm256_cmpgt_epu16_mask(nxl, $c.past_of[1]),
                _mm256_cmpgt_epu16_mask(nxl, $c.past_of[2]),
                _mm256_cmpgt_epu16_mask(nxl, $c.past_of[3]),
                _mm256_cmpgt_epu16_mask(nxl, $c.past_of[4]),
                _mm256_cmpgt_epu16_mask(nxl, $c.past_of[5]),
                _mm256_cmpgt_epu16_mask(nxl, $c.past_of[6]),
                _mm256_cmpgt_epu16_mask(nxl, $c.past_of[7]),
            ];
            let pick = |t: &[V; 9]| {
                let a01 = _mm256_mask_blend_epi16(past[1], t[0], t[1]);
                let a23 = _mm256_mask_blend_epi16(past[3], t[2], t[3]);
                let a45 = _mm256_mask_blend_epi16(past[5], t[4], t[5]);
                let a67 = _mm256_mask_blend_epi16(past[7], t[6], t[7]);
                let a68 = _mm256_mask_blend_epi16(past[8], a67, t[8]);
                let b03 = _mm256_mask_blend_epi16(past[2], a01, a23);
                let b48 = _mm256_mask_blend_epi16(past[6], a45, a68);
                _mm256_mask_blend_epi16(past[4], b03, b48)
            };
            let base = pick(&$c.at_base);
            let freq = pick(&$c.at_freq);
            let magic = pick(&$c.at_magic);
            let first = pick(&$c.at_first);
            let offset = _mm256_sub_epi16(nxl, base);
            let quotient = _mm256_mulhi_epu16(offset, magic);
            let rest = _mm256_sub_epi16(offset, _mm256_mullo_epi16(quotient, freq));
            // The quotient is the symbol's or one less: the rest is then a
            // frequency too large, and `min` of it and the rest less the
            // frequency (which wraps when it is the right one) is the rest.
            let more = _mm256_cmpeq_epi16(_mm256_max_epu16(rest, freq), rest);
            let found = _mm256_sub_epi16(_mm256_add_epi16(first, quotient), more);
            let update_f = freq;
            let update_r = _mm256_min_epu16(rest, _mm256_sub_epi16(rest, freq));

            // The record the lanes' symbols go to, and the slots they fill.
            let next_cur = _mm_mask_blend_epi8(hand, $s.cur, _mm256_cvtepi16_epi8($s.sym));
            let next_slots = $s.slots | hand;

            // A clock in which nothing happened would be every clock after it.
            if (reads | produces | served | hand) == 0 && $s.slots != $c.valid {
                break 'clock Flow::Halt;
            }

            $s.ib = next_ib;
            $s.ibf = next_ibf & !reads;
            $s.xl = nxl;
            $s.xh = nxh;
            $s.sym = _mm256_mask_mov_epi16($s.sym, produces, found);
            $s.fp = _mm256_mask_mov_epi16($s.fp, produces, update_f);
            $s.rp = _mm256_mask_mov_epi16($s.rp, produces, update_r);
            $s.symf = ($s.symf & !go) | produces;
            $s.in16 = _mm256_mask_sub_epi16($s.in16, reads, $s.in16, one);
            $s.out16 = _mm256_mask_sub_epi16($s.out16, produces, $s.out16, one);
            $s.pos += served.count_ones() as usize;
            $s.cur = next_cur;
            $s.slots = next_slots;
            if $s.slots == $c.valid {
                let record = &mut $rec[$s.e * 16..$s.e * 16 + 16];
                // SAFETY: `record` is 16 writable bytes.
                unsafe { _mm_storeu_si128(record.as_mut_ptr().cast(), $s.cur) };
                $s.e += 1;
                $s.slots = 0;
            }

            // The lanes whose payload is read, or whose state has run down to
            // the floor, end; a lane whose counter ran out only asks to be
            // counted again.
            let drained = $c.draining & !above & go;
            let read_out = $c.in_payload & go & _mm256_cmpeq_epu16_mask($s.in16, zero);
            let ends = drained | read_out;
            let counted_out = $c.out_clamped & go & _mm256_cmpeq_epu16_mask($s.out16, zero);
            if (ends | counted_out) != 0 {
                $s.ended = u32::from(ends);
                break 'clock Flow::Ended;
            }
            Flow::On
        }
    };
}

/// Runs clocks of all the lanes for as long as the stream has the bytes to
/// serve, and stops where [`super::avx2::run`] does. Returns the clocks run and
/// the set of lanes that ended.
///
/// # Safety
///
/// The CPU must have AVX2, POPCNT, BMI2, AVX-512 F, BW, VL and VBMI2.
#[target_feature(enable = "avx2,popcnt,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi2")]
pub(super) unsafe fn run(
    l: &mut Lanes,
    rows: &Rows,
    stream: &[u8],
    rec: &mut [u8],
) -> (usize, u32) {
    let end = stream.len();
    let stream = stream.as_ptr();
    let c = consts(l, rows);
    let mut s = state(l);
    let mut ran = 0;
    loop {
        match clock!(c, s, stream, end, rec) {
            Flow::On => ran += 1,
            Flow::Halt => break,
            Flow::Ended => {
                ran += 1;
                break;
            }
        }
    }
    give_back(l, &s);
    (ran, s.ended)
}

/// A chunk of a pair: what [`run`] takes.
pub(super) struct Side<'a> {
    pub(super) lanes: &'a mut Lanes,
    pub(super) rows: &'a Rows,
    pub(super) stream: &'a [u8],
    pub(super) rec: &'a mut [u8],
}

/// [`run`] on two chunks at once: each runs the clocks it would alone, and
/// both stop when either does. Returns each one's clocks run and lanes ended.
///
/// # Safety
///
/// As for [`run`].
#[target_feature(enable = "avx2,popcnt,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi2")]
pub(super) unsafe fn run_pair(a: Side<'_>, b: Side<'_>) -> [(usize, u32); 2] {
    let (end_a, end_b) = (a.stream.len(), b.stream.len());
    let (stream_a, stream_b) = (a.stream.as_ptr(), b.stream.as_ptr());
    let (rec_a, rec_b) = (a.rec, b.rec);
    let (ca, cb) = (consts(a.lanes, a.rows), consts(b.lanes, b.rows));
    let (mut sa, mut sb) = (state(a.lanes), state(b.lanes));
    let (mut ran_a, mut ran_b) = (0, 0);
    loop {
        let fa = clock!(ca, sa, stream_a, end_a, rec_a);
        let fb = clock!(cb, sb, stream_b, end_b, rec_b);
        ran_a += usize::from(fa != Flow::Halt);
        ran_b += usize::from(fb != Flow::Halt);
        if fa != Flow::On || fb != Flow::On {
            break;
        }
    }
    give_back(a.lanes, &sa);
    give_back(b.lanes, &sb);
    [(ran_a, sa.ended), (ran_b, sb.ended)]
}
