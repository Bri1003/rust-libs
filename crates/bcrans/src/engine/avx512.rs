//! The clocks of [`super::avx2`] on AVX-512: the sets of lanes are mask
//! registers, so a lane's flags are no vectors to convert or compare, the
//! feeder's deal of bytes is one expand, and the search is a tree of blends,
//! whose compares and rows the 32 registers hold. The search and the update
//! are adapted from fast-bcpack, as that module's are; see NOTICE.
//!
//! A chunk's clocks are one chain: a clock's state is the last clock's, and
//! the chain is longer than the work in it. [`run_pair`] runs two chunks in
//! one loop, the clocks of one filling what the other waits for.

use core::arch::x86_64::*;

use super::{
    FEED_WINDOW,
    avx2::{load, store},
    lanes::{Lanes, Rows, Stop},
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
    headers: u16,
    e_end: usize,
}

/// What a chunk's clocks change.
struct State {
    xh: V,
    xl: V,
    /// The byte of the input buffer in the high byte of its lane, where the
    /// double shift of the renormalisation takes it from.
    ib: V,
    sym: V,
    in16: V,
    cur: __m128i,
    ibf: u16,
    symf: u16,
    slots: u16,
    pos: usize,
    e: usize,
    ran: usize,
    events: u16,
}

/// What follows a clock: the next one; what the clock left to do on a lane;
/// or, the clock not being run, the machine's.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flow {
    On,
    Event,
    Halt,
}

#[target_feature(enable = "avx2,popcnt,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi2")]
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
        headers: l.headers,
        e_end: l.e_end,
    }
}

#[target_feature(enable = "avx2,popcnt,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi2")]
fn state(l: &Lanes, rec: &[u8]) -> State {
    let record: &[u8; 16] = rec[l.e * 16..][..16].try_into().expect("16 bytes");
    State {
        xh: load(&l.xh),
        xl: load(&l.xl),
        ib: _mm256_slli_epi16::<8>(load(&l.ib)),
        sym: load(&l.sym),
        in16: load(&l.in16),
        // SAFETY: `record` is 16 readable bytes.
        cur: unsafe { _mm_loadu_si128(record.as_ptr().cast()) },
        ibf: l.ibf,
        symf: l.symf,
        slots: l.slots,
        pos: l.pos,
        e: l.e,
        ran: 0,
        events: 0,
    }
}

#[target_feature(enable = "avx2,popcnt,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi2")]
fn give_back(l: &mut Lanes, s: &State, rec: &mut [u8], flow: Flow) -> Stop {
    for (a, v) in [
        (&mut l.xh, s.xh),
        (&mut l.xl, s.xl),
        (&mut l.ib, _mm256_srli_epi16::<8>(s.ib)),
        (&mut l.sym, s.sym),
        (&mut l.in16, s.in16),
    ] {
        store(a, v);
    }
    l.ibf = s.ibf;
    l.symf = s.symf;
    l.slots = s.slots;
    l.pos = s.pos;
    l.e = s.e;
    let record: &mut [u8; 16] = (&mut rec[s.e * 16..][..16]).try_into().expect("16 bytes");
    // SAFETY: `record` is 16 writable bytes.
    unsafe { _mm_storeu_si128(record.as_mut_ptr().cast(), s.cur) };
    Stop {
        ran: s.ran,
        events: s.events,
        halted: flow == Flow::Halt,
    }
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
    ($c:ident, $s:ident, $stream:ident, $rec:ident) => {
        'clock: {
            // The feeder serves at most `FEED_WINDOW` bytes a clock: its window
            // is inside the stream while this holds.
            if $s.pos + 2 * FEED_WINDOW > $stream.len() || $s.e >= $c.e_end {
                break 'clock Flow::Halt;
            }
            let zero = _mm256_setzero_si256();
            let one = _mm256_set1_epi16(1);
            let floor_high = _mm256_set1_epi16(0x100);

            // The feeder: who asks for a byte, who is blocked by a full slot,
            // who is served.
            let blocked = $s.symf & $s.slots;
            let asks = !$s.ibf & ($c.in_payload | $c.headers);
            let cand = asks & !blocked;
            let served = _pdep_u32(0xFF, u32::from(cand)) as u16;
            // SAFETY: `pos + 2 * FEED_WINDOW` is inside the stream.
            let window = unsafe { _mm_loadu_si128($stream.as_ptr().add($s.pos).cast()) };
            let window = _mm256_castsi128_si256(window);
            let high_bytes = _pdep_u32(u32::from(served), 0xAAAA_AAAA);
            let dealt = _mm256_maskz_expand_epi8(high_bytes, window);
            let next_ib = _mm256_or_si256($s.ib, dealt);
            let next_ibf = $s.ibf | served;
            // A lane that asked and was not served, or is blocked, waits.
            let go = $c.valid & !(blocked | (asks & !served));
            let hand = go & $s.symf;

            // The renormalisation.
            let below = _mm256_cmplt_epu16_mask($s.xh, floor_high);
            let go_payload = go & $c.in_payload;
            let reads = kand!(below, go_payload);
            let nxh = _mm256_mask_shldi_epi16::<8>($s.xh, reads, $s.xh, $s.xl);
            let nxl = _mm256_mask_shldi_epi16::<8>($s.xl, reads, $s.xl, next_ib);

            // A lane makes a symbol when its state is above the floor: here,
            // when it is not below it, which leaves out only the floor itself.
            let reaches = _mm256_cmpge_epu16_mask(nxh, floor_high);
            let mut makes = reaches & go & ($c.in_payload | $c.draining);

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
            let more = _mm256_cmpge_epu16_mask(rest, freq);
            let found = _mm256_add_epi16(first, quotient);
            let mut found = _mm256_mask_add_epi16(found, more, found, one);
            let rest = _mm256_min_epu16(rest, _mm256_sub_epi16(rest, freq));

            // The update.
            let low = _mm256_mullo_epi16(nxh, freq);
            let high = _mm256_mulhi_epu16(nxh, freq);
            let mut sum_l = _mm256_add_epi16(low, rest);
            let carry = _mm256_cmplt_epu16_mask(sum_l, low);
            let mut sum_h = _mm256_mask_add_epi16(high, carry, high, one);
            // The slot 0 is that of the floor, where no symbol is made; or it
            // is the symbol 0's, the one before its first: -1 is what its
            // update adds.
            let slot_zero = _mm256_testn_epi16_mask(nxl, nxl);
            if makes & slot_zero != 0 {
                makes &= !(slot_zero & _mm256_cmpeq_epu16_mask(nxh, floor_high));
                let borrow = _mm256_cmpeq_epu16_mask(low, zero);
                found = _mm256_mask_mov_epi16(found, slot_zero, zero);
                sum_l = _mm256_mask_sub_epi16(sum_l, slot_zero, low, one);
                sum_h = _mm256_mask_mov_epi16(sum_h, slot_zero, high);
                sum_h = _mm256_mask_sub_epi16(sum_h, slot_zero & borrow, high, one);
            }

            // The record the lanes' symbols go to, and the slots they fill.
            let next_cur = _mm_mask_blend_epi8(hand, $s.cur, _mm256_cvtepi16_epi8($s.sym));
            let next_slots = $s.slots | hand;

            // A clock in which nothing happened would be every clock after it.
            if (reads | makes | served | hand) == 0 && $s.slots != $c.valid {
                break 'clock Flow::Halt;
            }

            $s.ran += 1;
            $s.ib = _mm256_mask_mov_epi16(next_ib, reads, zero);
            $s.ibf = next_ibf & !reads;
            $s.xl = _mm256_mask_mov_epi16(nxl, makes, sum_l);
            $s.xh = _mm256_mask_mov_epi16(nxh, makes, sum_h);
            $s.sym = _mm256_mask_mov_epi16($s.sym, makes, found);
            $s.symf = ($s.symf & !go) | makes;
            $s.in16 = _mm256_mask_sub_epi16($s.in16, reads, $s.in16, one);
            $s.pos += served.count_ones() as usize;
            $s.cur = next_cur;
            $s.slots = next_slots;
            if $s.slots == $c.valid {
                let record: &mut [u8; 16] =
                    (&mut $rec[$s.e * 16..][..16]).try_into().expect("16 bytes");
                // SAFETY: `record` is 16 writable bytes.
                unsafe { _mm_storeu_si128(record.as_mut_ptr().cast(), $s.cur) };
                $s.e += 1;
                $s.slots = 0;
            }

            // The lanes whose payload is read, or whose state has run down to
            // the floor, and those that were served a byte of their header.
            let run_down = $c.draining & !makes;
            let read_out = $c.in_payload & _mm256_cmpeq_epu16_mask($s.in16, zero);
            $s.events = go & (run_down | read_out | $c.headers);
            if $s.events != 0 {
                break 'clock Flow::Event;
            }
            Flow::On
        }
    };
}

/// Runs clocks of all the lanes, and stops, as [`super::avx2::run`] does.
///
/// # Safety
///
/// The CPU must have AVX2, POPCNT, BMI2, AVX-512 F, BW, VL and VBMI2.
#[target_feature(enable = "avx2,popcnt,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi2")]
pub(super) unsafe fn run(l: &mut Lanes, rows: &Rows, stream: &[u8], rec: &mut [u8]) -> Stop {
    let c = consts(l, rows);
    let mut s = state(l, rec);
    loop {
        let flow = clock!(c, s, stream, rec);
        if flow != Flow::On {
            return give_back(l, &s, rec, flow);
        }
    }
}

/// A chunk of a pair: what [`run`] takes.
pub(super) struct Side<'a> {
    pub(super) lanes: &'a mut Lanes,
    pub(super) rows: &'a Rows,
    pub(super) stream: &'a [u8],
    pub(super) rec: &'a mut [u8],
}

/// [`run`] on two chunks at once: each runs the clocks it would alone, and
/// both stop when either does.
///
/// # Safety
///
/// As for [`run`].
#[target_feature(enable = "avx2,popcnt,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi2")]
pub(super) unsafe fn run_pair(a: Side<'_>, b: Side<'_>) -> [Stop; 2] {
    let (stream_a, stream_b) = (a.stream, b.stream);
    let (rec_a, rec_b) = (a.rec, b.rec);
    let (ca, cb) = (consts(a.lanes, a.rows), consts(b.lanes, b.rows));
    let (mut sa, mut sb) = (state(a.lanes, rec_a), state(b.lanes, rec_b));
    loop {
        let fa = clock!(ca, sa, stream_a, rec_a);
        let fb = clock!(cb, sb, stream_b, rec_b);
        if fa != Flow::On || fb != Flow::On {
            return [
                give_back(a.lanes, &sa, rec_a, fa),
                give_back(b.lanes, &sb, rec_b, fb),
            ];
        }
    }
}
