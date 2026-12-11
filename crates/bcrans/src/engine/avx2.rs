//! The lanes of a chunk in AVX2 registers: sixteen lanes in two vectors of
//! eight, one clock of every lane at a time, exactly as `Machine::clock` does
//! it for lanes that are all in the payload of a fragment.

use core::arch::x86_64::*;

use super::{DRAIN, FEED_WINDOW, L, Machine, PROC, Row};

/// For every set of up to 8 lanes, the permutation that deals the bytes of a
/// window to them in lane order: lane `l` of the set takes the byte whose
/// index is the number of lanes of the set before it.
static DEAL: [[u32; 8]; 256] = deal();

const fn deal() -> [[u32; 8]; 256] {
    let mut table = [[0u32; 8]; 256];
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

#[inline]
#[target_feature(enable = "avx2")]
fn load(a: &[u32; 8]) -> __m256i {
    // SAFETY: a reference to eight `u32` is 32 readable bytes, and the load
    // does not need alignment.
    unsafe { _mm256_loadu_si256(a.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store(a: &mut [u32; 8], v: __m256i) {
    // SAFETY: a reference to eight `u32` is 32 writable bytes, and the store
    // does not need alignment.
    unsafe { _mm256_storeu_si256(a.as_mut_ptr().cast(), v) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load_row(r: &Row) -> [__m256i; 2] {
    let (lo, hi) = r.0.split_at(8);
    [
        load(lo.try_into().expect("8 lanes")),
        load(hi.try_into().expect("8 lanes")),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_row(r: &mut Row, v: [__m256i; 2]) {
    let (lo, hi) = r.0.split_at_mut(8);
    store(lo.try_into().expect("8 lanes"), v[0]);
    store(hi.try_into().expect("8 lanes"), v[1]);
}

/// Bit `l` of the 16-bit set as a mask in lane `l` of half `h`.
#[inline]
#[target_feature(enable = "avx2")]
fn lanes_of(set: u32, h: usize) -> __m256i {
    let bits = if h == 0 {
        _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128)
    } else {
        _mm256_setr_epi32(
            1 << 8,
            1 << 9,
            1 << 10,
            1 << 11,
            1 << 12,
            1 << 13,
            1 << 14,
            1 << 15,
        )
    };
    _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(set as i32), bits), bits)
}

/// The lane masks of both halves as a 16-bit set.
#[inline]
#[target_feature(enable = "avx2")]
fn set_of(v: [__m256i; 2]) -> u32 {
    let lo = _mm256_movemask_ps(_mm256_castsi256_ps(v[0])) as u32;
    let hi = _mm256_movemask_ps(_mm256_castsi256_ps(v[1])) as u32;
    lo | hi << 8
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

/// Sixteen symbols, held in two vectors of eight `u32`, as sixteen bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn bytes_of_symbols(v: [__m256i; 2]) -> __m128i {
    let words = _mm256_packus_epi32(v[0], v[1]);
    let bytes = _mm256_packus_epi16(words, words);
    let ordered = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 0, 0, 0, 0));
    _mm256_castsi256_si128(ordered)
}

/// Sixteen lane masks as sixteen bytes, each 0 or all ones.
#[inline]
#[target_feature(enable = "avx2")]
fn bytes_of_masks(v: [__m256i; 2]) -> __m128i {
    let words = _mm256_packs_epi32(v[0], v[1]);
    let bytes = _mm256_packs_epi16(words, words);
    let ordered = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 0, 0, 0, 0));
    _mm256_castsi256_si128(ordered)
}

/// Runs clocks of all lanes of `m` for as long as the stream has the bytes
/// to serve, and stops after the clock in which a lane has read the last byte
/// of its fragment, or has run its state down in DRAIN: that lane's next
/// step, and the release of the slots, are the caller's. Returns the clocks
/// run and the set of lanes that ended.
///
/// # Safety
///
/// The CPU must have AVX2 and POPCNT. Every lane of `m` must be in PROC with
/// payload to read, or in DRAIN.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn burst(m: &mut Machine<'_>, rec: &mut [u8]) -> (usize, u32) {
    let n = m.n;
    let full = (1u32 << n) - 1;
    let target = rec.len() / 16;
    let stream = m.stream.as_ptr();
    let lut = m.models.lut.as_ptr().cast::<i32>();
    let fw = m.models.fw.as_ptr().cast::<i32>();

    let lane = [
        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
        _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15),
    ];
    let count = _mm256_set1_epi32(n as i32);
    let valid = [
        _mm256_cmpgt_epi32(count, lane[0]),
        _mm256_cmpgt_epi32(count, lane[1]),
    ];
    let ctrl = load_row(&m.ctrl);
    let lanes_in = |state: u32| {
        [0, 1].map(|h| {
            _mm256_and_si256(
                _mm256_cmpeq_epi32(ctrl[h], _mm256_set1_epi32(state as i32)),
                valid[h],
            )
        })
    };
    let in_payload = lanes_in(PROC);
    let draining = lanes_in(DRAIN);
    let live = [0, 1].map(|h| _mm256_or_si256(in_payload[h], draining[h]));
    let floor = _mm256_set1_epi32(L as i32);
    let zero = _mm256_setzero_si256();
    let low16 = _mm256_set1_epi32(0xFFFF);
    let low8 = _mm256_set1_epi32(0xFF);
    let floor_less_one = _mm256_set1_epi32(L as i32 - 1);
    let floor_plus_one = _mm256_set1_epi32(L as i32 + 1);

    let model = load_row(&m.model);
    let lut_at = [
        _mm256_slli_epi32::<16>(model[0]),
        _mm256_slli_epi32::<16>(model[1]),
    ];
    let fw_at = [
        _mm256_slli_epi32::<8>(model[0]),
        _mm256_slli_epi32::<8>(model[1]),
    ];

    let mut x1 = load_row(&m.x1);
    let mut ib = load_row(&m.ib);
    let mut ibf = load_row(&m.ibf);
    let mut sym = load_row(&m.sym);
    let mut symf = load_row(&m.symf);
    let mut in_rem = load_row(&m.in_rem);
    let mut out_rem = load_row(&m.out_rem);
    let mut slots = m.slots;
    let mut pos = m.pos;
    let mut e = m.element();
    let mut cur = if e < target {
        // SAFETY: `e < target`, so the record is inside `rec`.
        unsafe { _mm_loadu_si128(rec.as_ptr().add(e * 16).cast()) }
    } else {
        _mm_setzero_si128()
    };

    let end_of_stream = m.stream.len();
    let mut ran = 0;
    let mut ended = 0;
    // The feeder serves at most `FEED_WINDOW` bytes a clock, and the window
    // is read in two halves: both are inside the stream while this holds.
    while pos + 2 * FEED_WINDOW <= end_of_stream {
        ran += 1;
        // Who asks for a byte, who is blocked by a full slot, who is served.
        let mut blocked = [zero; 2];
        let mut asks = [zero; 2];
        let mut cand = [zero; 2];
        for h in 0..2 {
            blocked[h] = _mm256_and_si256(symf[h], lanes_of(slots, h));
            asks[h] = _mm256_andnot_si256(ibf[h], in_payload[h]);
            cand[h] = _mm256_andnot_si256(blocked[h], asks[h]);
        }
        let cand_set = set_of(cand);
        let served = if cand_set.count_ones() as usize > FEED_WINDOW {
            let kept = first_lanes(cand_set);
            [lanes_of(kept, 0), lanes_of(kept, 1)]
        } else {
            cand
        };
        let served_set = set_of(served);
        let (lo, hi) = (served_set & 0xFF, served_set >> 8);
        // SAFETY: the caller leaves `2 * FEED_WINDOW` bytes after `pos`, and
        // `pos` moves by the bytes served, at most `FEED_WINDOW` a clock.
        let window = unsafe {
            let first = _mm256_cvtepu8_epi32(_mm_loadl_epi64(stream.add(pos).cast()));
            let second = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                stream.add(pos + lo.count_ones() as usize).cast(),
            ));
            [first, second]
        };
        let dealt = [
            _mm256_permutevar8x32_epi32(window[0], load(&DEAL[lo as usize])),
            _mm256_permutevar8x32_epi32(window[1], load(&DEAL[hi as usize])),
        ];
        pos += served_set.count_ones() as usize;

        let mut go = [zero; 2];
        let mut hand = [zero; 2];
        let mut x0 = [zero; 2];
        let mut reads_all = [zero; 2];
        let mut produces_all = [zero; 2];
        for h in 0..2 {
            ib[h] = _mm256_blendv_epi8(ib[h], dealt[h], served[h]);
            ibf[h] = _mm256_or_si256(ibf[h], served[h]);
            // A lane that asked and was not served, or is blocked, waits.
            let waits = _mm256_or_si256(blocked[h], _mm256_andnot_si256(served[h], asks[h]));
            go[h] = _mm256_andnot_si256(waits, live[h]);
            hand[h] = _mm256_and_si256(go[h], symf[h]);
            // SAFETY: `fw_at + sym` is a model below 128 and a symbol below
            // 256: inside the 128 * 256 entries of `fw`.
            let fc = unsafe { _mm256_i32gather_epi32::<4>(fw, _mm256_add_epi32(fw_at[h], sym[h])) };
            let f = _mm256_srli_epi32::<16>(fc);
            let c = _mm256_and_si256(fc, low16);
            let stepped = _mm256_add_epi32(
                _mm256_mullo_epi32(f, _mm256_srli_epi32::<16>(x1[h])),
                _mm256_sub_epi32(_mm256_and_si256(x1[h], low16), c),
            );
            x0[h] = _mm256_blendv_epi8(x1[h], stepped, symf[h]);
        }

        // The symbols handed over go to the record of the element.
        let hand_set = set_of(hand);
        if hand_set != 0 {
            cur = _mm_blendv_epi8(cur, bytes_of_symbols(sym), bytes_of_masks(hand));
            slots |= hand_set;
        }

        for h in 0..2 {
            let below = _mm256_cmpeq_epi32(_mm256_min_epu32(x0[h], floor_less_one), x0[h]);
            // A lane that goes holds a byte: it had one, or it was served.
            let reads = _mm256_and_si256(_mm256_and_si256(below, go[h]), in_payload[h]);
            let renormalised = _mm256_or_si256(_mm256_slli_epi32::<8>(x0[h]), ib[h]);
            let x = _mm256_blendv_epi8(x0[h], renormalised, reads);
            let above = _mm256_cmpeq_epi32(_mm256_max_epu32(x, floor_plus_one), x);
            let produces = _mm256_and_si256(
                _mm256_and_si256(above, _mm256_cmpgt_epi32(out_rem[h], zero)),
                go[h],
            );
            // SAFETY: `lut_at` is a model below 128 times 65536 and the
            // state's low half is below 65536: inside `lut`, which has 4 bytes
            // more than the table for a load of four.
            let found = unsafe {
                _mm256_i32gather_epi32::<1>(
                    lut,
                    _mm256_add_epi32(lut_at[h], _mm256_and_si256(x, low16)),
                )
            };
            reads_all[h] = reads;
            produces_all[h] = produces;
            sym[h] = _mm256_blendv_epi8(sym[h], _mm256_and_si256(found, low8), produces);
            symf[h] = _mm256_or_si256(_mm256_andnot_si256(go[h], symf[h]), produces);
            x1[h] = _mm256_blendv_epi8(x1[h], x, go[h]);
            in_rem[h] = _mm256_add_epi32(in_rem[h], reads);
            out_rem[h] = _mm256_add_epi32(out_rem[h], produces);
            ibf[h] = _mm256_andnot_si256(reads, ibf[h]);
        }

        let mut done = [zero; 2];
        let mut moved = [zero; 2];
        for h in 0..2 {
            moved[h] = _mm256_or_si256(reads_all[h], produces_all[h]);
            let down = _mm256_cmpeq_epi32(_mm256_min_epu32(x1[h], floor), x1[h]);
            let drained = _mm256_and_si256(down, draining[h]);
            let read_out = _mm256_and_si256(_mm256_cmpeq_epi32(in_rem[h], zero), in_payload[h]);
            done[h] = _mm256_and_si256(_mm256_or_si256(drained, read_out), go[h]);
        }
        ended = set_of(done);
        if ended != 0 {
            break;
        }
        // A clock in which nothing happened would be every clock after it.
        let moved = _mm256_or_si256(moved[0], moved[1]);
        if served_set == 0
            && hand_set == 0
            && slots != full
            && _mm256_testz_si256(moved, moved) != 0
        {
            break;
        }

        if slots == full {
            let record = &mut rec[e * 16..e * 16 + 16];
            // SAFETY: `record` is 16 writable bytes.
            unsafe { _mm_storeu_si128(record.as_mut_ptr().cast(), cur) };
            e += 1;
            slots = 0;
        }
    }

    store_row(&mut m.x1, x1);
    store_row(&mut m.ib, ib);
    store_row(&mut m.ibf, ibf);
    store_row(&mut m.sym, sym);
    store_row(&mut m.symf, symf);
    store_row(&mut m.in_rem, in_rem);
    store_row(&mut m.out_rem, out_rem);
    for j in 0..n {
        m.written.0[j] = (e + (slots >> j & 1) as usize) as u32;
    }
    m.slots = slots;
    m.pos = pos;
    if e < target {
        // Only the lanes that have handed over their symbol of the element
        // write it; the others still hold the last element's.
        let handed = bytes_of_masks([lanes_of(slots, 0), lanes_of(slots, 1)]);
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
