//! The lanes of a chunk in AVX2 registers: sixteen lanes of 16 bits in each
//! vector, one clock of every lane at a time, exactly as `Machine::clock` does
//! it for lanes that are all in the payload of a fragment or running their
//! state down.
//!
//! A lane's 32-bit state is two halves, `xh` and `xl`. A symbol is searched
//! on `xl` with the arithmetic of [`Segments`](crate::model::Segments), and
//! the update that follows it is `f * xh + r`, a 16-by-16 product with a
//! 16-bit addend, so no table is read: whatever a lane needs of its model is a
//! row of per-lane constants, built when the kernel is entered.

use core::arch::x86_64::*;

use super::{DRAIN, FEED_WINDOW, Machine, PROC};
use crate::model::Segments;

type V = __m256i;

/// For every set of up to 8 lanes, the shuffle that deals the bytes of a
/// window to them in lane order: lane `l` of the set takes the byte whose
/// index is the number of lanes of the set before it. The others take zero.
static DEAL: [[u8; 8]; 256] = deal();

const fn deal() -> [[u8; 8]; 256] {
    let mut table = [[0x80u8; 8]; 256];
    let mut set = 0;
    while set < 256 {
        let mut rank = 0;
        let mut lane = 0;
        while lane < 8 {
            if set >> lane & 1 == 1 {
                table[set][lane] = rank;
                rank += 1;
            }
            lane += 1;
        }
        set += 1;
    }
    table
}

/// The first symbol of a segment, by the segment: 0, then 1, 2, 4, ... 128.
const FIRST: [u8; 16] = [0, 1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0];

/// The constants of every lane's model, a lane a column.
#[repr(C, align(32))]
pub(super) struct Rows {
    starts: [[u16; 16]; 8],
    d_base: [[u16; 16]; 8],
    d_freq: [[u16; 16]; 8],
    d_magic: [[u16; 16]; 8],
    freq0: [u16; 16],
    magic0: [u16; 16],
    /// The model each column holds.
    model: [u32; 16],
}

impl Rows {
    pub(super) fn new() -> Box<Rows> {
        Box::new(Rows {
            starts: [[0; 16]; 8],
            d_base: [[0; 16]; 8],
            d_freq: [[0; 16]; 8],
            d_magic: [[0; 16]; 8],
            freq0: [0; 16],
            magic0: [0; 16],
            model: [u32::MAX; 16],
        })
    }

    fn fill(&mut self, lane: usize, model: u32, s: &Segments) {
        for k in 0..8 {
            self.starts[k][lane] = s.starts[k];
            self.d_base[k][lane] = s.d_base[k];
            self.d_freq[k][lane] = s.d_freq[k];
            self.d_magic[k][lane] = s.d_magic[k];
        }
        self.freq0[lane] = s.freq0;
        self.magic0[lane] = s.magic0;
        self.model[lane] = model;
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load(a: &[u16; 16]) -> V {
    // SAFETY: a reference to sixteen `u16` is 32 readable bytes, and the load
    // does not need alignment.
    unsafe { _mm256_loadu_si256(a.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store(a: &mut [u16; 16], v: V) {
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

/// The first `FEED_WINDOW` lanes of a set.
#[inline]
fn first_lanes(mut set: u32) -> u32 {
    let mut kept = 0;
    for _ in 0..FEED_WINDOW {
        kept |= set & set.wrapping_neg();
        set &= set.wrapping_sub(1);
    }
    kept
}

/// Sixteen symbols, a `u16` each, as sixteen bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn bytes_of_symbols(v: V) -> __m128i {
    let bytes = _mm256_packus_epi16(v, v);
    _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b11_01_10_00>(bytes))
}

/// Sixteen lane masks as sixteen bytes, each 0 or all ones.
#[inline]
#[target_feature(enable = "avx2")]
fn bytes_of_masks(v: V) -> __m128i {
    let bytes = _mm256_packs_epi16(v, v);
    _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b11_01_10_00>(bytes))
}

/// The sum of eight vectors.
#[inline]
#[target_feature(enable = "avx2")]
fn sum8(v: [V; 8]) -> V {
    let a = _mm256_add_epi16(_mm256_add_epi16(v[0], v[1]), _mm256_add_epi16(v[2], v[3]));
    let b = _mm256_add_epi16(_mm256_add_epi16(v[4], v[5]), _mm256_add_epi16(v[6], v[7]));
    _mm256_add_epi16(a, b)
}

/// The bytes the feeder serves to the lanes of `lo` and `hi` (the two bytes
/// of a set of 16 lanes), as a vector of 16-bit lanes.
///
/// # Safety
///
/// `stream` must have 16 bytes from `pos`.
#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn deal_bytes(stream: *const u8, pos: usize, lo: u32, hi: u32) -> V {
    // SAFETY: the window of the first half is `pos..pos + 8`, that of the
    // second `pos + 8` at the furthest: both inside the 16 bytes.
    let (first, second) = unsafe {
        (
            _mm_loadl_epi64(stream.add(pos).cast()),
            _mm_loadl_epi64(stream.add(pos + lo.count_ones() as usize).cast()),
        )
    };
    let index = |set: u32| _mm_cvtsi64_si128(i64::from_le_bytes(DEAL[set as usize]));
    let a = _mm_shuffle_epi8(first, index(lo));
    let b = _mm_shuffle_epi8(second, index(hi));
    _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(a, b))
}

/// Runs clocks of all lanes of `m` for as long as the stream has the bytes to
/// serve, and stops after the clock in which a lane has read the last byte of
/// its fragment, or has run its state down in DRAIN: that lane's next step is
/// the caller's. It stops before a clock in which a lane would decode the
/// slot 0, whose update the scalar clock takes. Returns the clocks run and the
/// set of lanes that ended.
///
/// Where the lanes cannot be taken over (a symbol waiting to update the state
/// with a negative addend), it runs no clock.
///
/// # Safety
///
/// The CPU must have AVX2 and POPCNT. Every lane of `m` must be in PROC with
/// payload to read, or in DRAIN.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn burst(m: &mut Machine<'_>, rec: &mut [u8]) -> (usize, u32) {
    let n = m.n;
    let target = rec.len() / 16;
    let stream = m.stream.as_ptr();
    let end_of_stream = m.stream.len();

    // The lanes in the vectors' terms. Counters are 16 bits: a lane whose
    // counter is larger runs at most as many clocks as the counter can count.
    let lane = |f: &dyn Fn(usize) -> u16| -> [u16; 16] {
        std::array::from_fn(|j| if j < n { f(j) } else { 0 })
    };
    let flag = |b: bool| if b { u16::MAX } else { 0 };
    let ctrl = |j: usize| m.ctrl.0[j];
    let valid_a = lane(&|_| u16::MAX);
    let in_payload_a = lane(&|j| flag(ctrl(j) == PROC));
    let draining_a = lane(&|j| flag(ctrl(j) == DRAIN));
    let xh_a = lane(&|j| (m.x1.0[j] >> 16) as u16);
    let xl_a = lane(&|j| m.x1.0[j] as u16);
    let ib_a = lane(&|j| m.ib.0[j] as u8 as u16);
    let ibf_a = lane(&|j| flag(m.ibf.0[j] != 0));
    let sym_a = lane(&|j| m.sym.0[j] as u8 as u16);
    let symf_a = lane(&|j| flag(m.symf.0[j] != 0));
    let in_a = lane(&|j| m.in_rem.0[j].min(0xFFFF) as u16);
    let out_a = lane(&|j| m.out_rem.0[j].min(0xFFFF) as u16);
    let out_clamped_a = lane(&|j| flag(m.out_rem.0[j] >= 0xFFFF));
    let slots_a = lane(&|j| flag(m.slots >> j & 1 != 0));
    let mut pending_f = [0u16; 16];
    let mut pending_r = [0u16; 16];
    for j in 0..n {
        if m.symf.0[j] != 0 {
            let fc = m.models.fw[(m.model.0[j] as usize) << 8 | (m.sym.0[j] & 0xFF) as usize];
            let (c, xl) = (fc & 0xFFFF, m.x1.0[j] & 0xFFFF);
            if xl < c {
                return (0, 0);
            }
            pending_f[j] = (fc >> 16) as u16;
            pending_r[j] = (xl - c) as u16;
        }
    }
    for j in 0..n {
        if m.rows.model[j] != m.model.0[j] {
            let model = m.model.0[j];
            m.rows.fill(j, model, &m.models.segments[model as usize]);
        }
    }
    let rows = &*m.rows;

    let valid = load(&valid_a);
    let in_payload = load(&in_payload_a);
    let draining = load(&draining_a);
    let live = _mm256_or_si256(in_payload, draining);
    let out_clamped = load(&out_clamped_a);
    let starts: [V; 8] = std::array::from_fn(|k| load(&rows.starts[k]));
    let d_base: [V; 8] = std::array::from_fn(|k| load(&rows.d_base[k]));
    let d_freq: [V; 8] = std::array::from_fn(|k| load(&rows.d_freq[k]));
    let d_magic: [V; 8] = std::array::from_fn(|k| load(&rows.d_magic[k]));
    let freq0 = load(&rows.freq0);
    let magic0 = load(&rows.magic0);

    let zero = _mm256_setzero_si256();
    let sign = _mm256_set1_epi16(i16::MIN);
    let one = _mm256_set1_epi16(1);
    let above_floor = _mm256_set1_epi16(0x101);
    let at_floor = _mm256_set1_epi16(0x100);
    // SAFETY: `FIRST` is 16 readable bytes.
    let first_of = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(FIRST.as_ptr().cast()) });

    let mut xh = load(&xh_a);
    let mut xl = load(&xl_a);
    let mut ib = load(&ib_a);
    let mut ibf = load(&ibf_a);
    let mut sym = load(&sym_a);
    let mut symf = load(&symf_a);
    let mut fp = load(&pending_f);
    let mut rp = load(&pending_r);
    let mut in16 = load(&in_a);
    let mut out16 = load(&out_a);
    let mut slots = load(&slots_a);
    let mut pos = m.pos;
    let mut e = m.element();
    let mut cur = if e < target {
        // SAFETY: `e < target`, so the record is inside `rec`.
        unsafe { _mm_loadu_si128(rec.as_ptr().add(e * 16).cast()) }
    } else {
        _mm_setzero_si128()
    };

    let mut ran = 0;
    let mut ended = 0;
    // The feeder serves at most `FEED_WINDOW` bytes a clock, and its window is
    // read in two halves: both are inside the stream while this holds.
    while pos + 2 * FEED_WINDOW <= end_of_stream {
        // The feeder: who asks for a byte, who is blocked by a full slot, who
        // is served.
        let blocked = _mm256_and_si256(symf, slots);
        let asks = _mm256_andnot_si256(ibf, in_payload);
        let cand = _mm256_andnot_si256(blocked, asks);
        let cand_set = set_of(cand);
        let (served, served_set) = if cand_set.count_ones() as usize > FEED_WINDOW {
            let kept = first_lanes(cand_set);
            (mask_of(kept), kept)
        } else {
            (cand, cand_set)
        };
        // SAFETY: `pos + 2 * FEED_WINDOW` is inside the stream.
        let dealt = unsafe { deal_bytes(stream, pos, served_set & 0xFF, served_set >> 8) };
        let next_ib = _mm256_blendv_epi8(ib, dealt, served);
        let next_ibf = _mm256_or_si256(ibf, served);
        // A lane that asked and was not served, or is blocked, waits.
        let waits = _mm256_or_si256(blocked, _mm256_andnot_si256(served, asks));
        let go = _mm256_andnot_si256(waits, live);
        let hand = _mm256_and_si256(go, symf);

        // Phase 0: the update the symbol of the lane's last clock waits to make.
        let low = _mm256_mullo_epi16(fp, xh);
        let high = _mm256_mulhi_epu16(fp, xh);
        let sum = _mm256_add_epi16(low, rp);
        let no_carry = _mm256_cmpeq_epi16(_mm256_subs_epu16(low, sum), zero);
        let carried = _mm256_add_epi16(_mm256_add_epi16(high, one), no_carry);
        let x0l = _mm256_blendv_epi8(xl, sum, symf);
        let x0h = _mm256_blendv_epi8(xh, carried, symf);

        // Phase 1: the renormalisation, and the symbol the state holds.
        let below = _mm256_cmpeq_epi16(_mm256_srli_epi16::<8>(x0h), zero);
        let reads = _mm256_and_si256(_mm256_and_si256(below, go), in_payload);
        let shifted_l = _mm256_or_si256(_mm256_slli_epi16::<8>(x0l), next_ib);
        let shifted_h = _mm256_or_si256(_mm256_slli_epi16::<8>(x0h), _mm256_srli_epi16::<8>(x0l));
        let nxl = _mm256_blendv_epi8(x0l, shifted_l, reads);
        let nxh = _mm256_blendv_epi8(x0h, shifted_h, reads);

        // The state is above the floor when its high half is, or is the floor's
        // and its low half is not zero.
        let low_zero = _mm256_cmpeq_epi16(nxl, zero);
        let high_above = _mm256_cmpeq_epi16(_mm256_max_epu16(nxh, above_floor), nxh);
        let high_at = _mm256_cmpeq_epi16(nxh, at_floor);
        let above = _mm256_or_si256(high_above, _mm256_andnot_si256(low_zero, high_at));
        let out_zero = _mm256_cmpeq_epi16(out16, zero);
        let produces = _mm256_andnot_si256(out_zero, _mm256_and_si256(above, go));
        // The slot 0 has an update with a negative addend: the scalar clock's.
        let slot_zero = _mm256_and_si256(produces, low_zero);
        if _mm256_testz_si256(slot_zero, slot_zero) == 0 {
            break;
        }

        // The search: segment, and what the segment holds.
        let slot = _mm256_xor_si256(nxl, sign);
        let past: [V; 8] = std::array::from_fn(|k| _mm256_cmpgt_epi16(slot, starts[k]));
        let segment = _mm256_sub_epi16(zero, sum8(past));
        let base = sum8(std::array::from_fn(|k| {
            _mm256_and_si256(past[k], d_base[k])
        }));
        let freq = _mm256_add_epi16(
            freq0,
            sum8(std::array::from_fn(|k| {
                _mm256_and_si256(past[k], d_freq[k])
            })),
        );
        let magic = _mm256_add_epi16(
            magic0,
            sum8(std::array::from_fn(|k| {
                _mm256_and_si256(past[k], d_magic[k])
            })),
        );
        let offset = _mm256_sub_epi16(nxl, base);
        let quotient = _mm256_mulhi_epu16(offset, magic);
        let rest = _mm256_sub_epi16(offset, _mm256_mullo_epi16(quotient, freq));
        let more = _mm256_cmpeq_epi16(_mm256_min_epu16(rest, freq), freq);
        let quotient = _mm256_sub_epi16(quotient, more);
        let rest = _mm256_sub_epi16(rest, _mm256_and_si256(freq, more));
        let found = _mm256_add_epi16(_mm256_shuffle_epi8(first_of, segment), quotient);
        // The symbol 0 is one slot narrower.
        let first = _mm256_cmpeq_epi16(past[0], zero);
        let update_f = _mm256_add_epi16(freq, first);
        let update_r = _mm256_add_epi16(rest, first);

        // The record the lanes' symbols go to, and the slots they fill.
        let next_cur = _mm_blendv_epi8(cur, bytes_of_symbols(sym), bytes_of_masks(hand));
        let next_slots = _mm256_or_si256(slots, hand);
        let served_count = served_set.count_ones() as usize;

        // A clock in which nothing happened would be every clock after it.
        let moved = _mm256_or_si256(
            _mm256_or_si256(reads, produces),
            _mm256_or_si256(served, hand),
        );
        if _mm256_testz_si256(moved, moved) != 0 && _mm256_testc_si256(slots, valid) == 0 {
            break;
        }

        ran += 1;
        ib = next_ib;
        ibf = _mm256_andnot_si256(reads, next_ibf);
        xl = _mm256_blendv_epi8(xl, nxl, go);
        xh = _mm256_blendv_epi8(xh, nxh, go);
        sym = _mm256_blendv_epi8(sym, found, produces);
        fp = _mm256_blendv_epi8(fp, update_f, produces);
        rp = _mm256_blendv_epi8(rp, update_r, produces);
        symf = _mm256_or_si256(_mm256_andnot_si256(go, symf), produces);
        in16 = _mm256_add_epi16(in16, reads);
        out16 = _mm256_add_epi16(out16, produces);
        pos += served_count;
        cur = next_cur;
        slots = next_slots;
        if _mm256_testc_si256(slots, valid) != 0 {
            let record = &mut rec[e * 16..e * 16 + 16];
            // SAFETY: `record` is 16 writable bytes.
            unsafe { _mm_storeu_si128(record.as_mut_ptr().cast(), cur) };
            e += 1;
            slots = zero;
        }

        // The lanes whose payload is read, or whose state has run down to the
        // floor, end; a lane whose counter ran out only asks to be counted again.
        let drained = _mm256_and_si256(draining, _mm256_andnot_si256(above, go));
        let read_out = _mm256_and_si256(
            _mm256_and_si256(in_payload, go),
            _mm256_cmpeq_epi16(in16, zero),
        );
        let ends = _mm256_or_si256(drained, read_out);
        let counted_out = _mm256_and_si256(
            _mm256_and_si256(out_clamped, go),
            _mm256_cmpeq_epi16(out16, zero),
        );
        let stop = _mm256_or_si256(ends, counted_out);
        if _mm256_testz_si256(stop, stop) == 0 {
            ended = set_of(ends);
            break;
        }
    }

    let mut now = [[0u16; 16]; 9];
    for (a, v) in now
        .iter_mut()
        .zip([xh, xl, ib, ibf, sym, symf, in16, out16, slots])
    {
        store(a, v);
    }
    let [xh_n, xl_n, ib_n, ibf_n, sym_n, symf_n, in_n, out_n, slots_n] = now;
    let slot_set = set_of(slots);
    for j in 0..n {
        m.x1.0[j] = u32::from(xh_n[j]) << 16 | u32::from(xl_n[j]);
        m.ib.0[j] = u32::from(ib_n[j]);
        m.ibf.0[j] = if ibf_n[j] != 0 { u32::MAX } else { 0 };
        m.sym.0[j] = u32::from(sym_n[j]);
        m.symf.0[j] = if symf_n[j] != 0 { u32::MAX } else { 0 };
        if in_payload_a[j] != 0 {
            m.in_rem.0[j] -= u32::from(in_a[j] - in_n[j]);
        }
        m.out_rem.0[j] -= u32::from(out_a[j] - out_n[j]);
        m.written.0[j] = (e + (slot_set >> j & 1) as usize) as u32;
    }
    debug_assert!(slots_n.iter().take(n).all(|&s| s == 0 || s == u16::MAX));
    m.slots = slot_set;
    m.pos = pos;
    if e < target {
        // Only the lanes that have handed over their symbol of the element
        // write it; the others still hold the last element's.
        let handed = bytes_of_masks(slots);
        let record = &mut rec[e * 16..e * 16 + 16];
        // SAFETY: `record` is 16 bytes, readable and writable.
        unsafe {
            let kept = _mm_loadu_si128(record.as_ptr().cast());
            _mm_storeu_si128(
                record.as_mut_ptr().cast(),
                _mm_blendv_epi8(kept, cur, handed),
            );
        }
    }
    (ran, ended)
}
