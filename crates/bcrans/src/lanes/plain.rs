//! The clock of the lanes in plain registers, for the CPUs and the targets
//! without the vector ones: a lane at a time, without a branch on what each one
//! does. That is data, which no predictor learns, and few lanes wait, so stepping
//! those for nothing costs less.

use std::hint::select_unpredictable as select;

use super::{FEED, FLOOR, Lanes};
use crate::model::Model;

/// Runs `clocks` clocks of the chunk, or fewer: it stops after one that leaves
/// something to do on a lane, and returns the set of those lanes. The chunk has
/// the room, by [`Lanes::room`].
pub(super) fn run(l: &mut Lanes<1>, stream: &[u8], records: &mut [[u8; 16]], clocks: usize) -> u32 {
    if l.valid >> 12 == 0 {
        clocks_of::<12>(l, stream, records, clocks)
    } else {
        clocks_of::<16>(l, stream, records, clocks)
    }
}

fn clocks_of<const N: usize>(
    l: &mut Lanes<1>,
    stream: &[u8],
    records: &mut [[u8; 16]],
    clocks: usize,
) -> u32 {
    let models: [Model; N] = std::array::from_fn(|j| Model {
        past: l.rows.past.map(|row| row[0][j]),
        base: l.rows.base.map(|row| row[0][j]),
        freq: l.rows.freq.map(|row| row[0][j]),
        magic: l.rows.magic.map(|row| row[0][j]),
    });
    let mut x: [u32; N] = std::array::from_fn(|j| l.state(0, j));
    let mut ib: [u32; N] = std::array::from_fn(|j| u32::from(l.ib[0][j] >> 8));
    let mut count: [u32; N] = std::array::from_fn(|j| u32::from(l.count[0][j]));
    let mut held: [u8; 16] = std::array::from_fn(|j| l.sym[0][j] as u8);
    let (mut holding, mut slots) = (l.holding, l.slots);
    let mut empty = l.valid & !l.fed;
    let (mut pos, mut element) = (l.chunks[0].pos, l.chunks[0].element);
    let mut record = u128::from_le_bytes(records[element]);

    let mut events = 0;
    for _ in 0..clocks {
        let window = u64::from_le_bytes(stream[pos..][..FEED].try_into().expect("8 bytes"));
        // Who holds a symbol whose slot is full, who asks for a byte, who is
        // served. The first wait, and those that asked and were not served.
        let blocked = holding & slots;
        let asks = empty & (l.payload | l.headers);
        let served = first_lanes(asks & !blocked);
        let go = !blocked & !(asks & !served);
        let may_read = go & l.payload;
        let may_make = go & (l.payload | l.draining);

        // An empty slot may show a symbol that is not handed over yet.
        let full = bytes_of(slots);
        record = record & full | u128::from_le_bytes(held) & !full;

        // The lanes that read, those above the floor and those that have no byte
        // left to read, 16 bits each.
        let mut sets = 0u64;
        let mut fed = 0;
        for j in 0..N {
            let is_in = |set: u32| set >> j & 1;
            let byte = ib[j] | (window >> (8 * (fed % FEED))) as u32 & (0xFF * is_in(served));
            fed += is_in(served) as usize;

            let state = x[j];
            let reads = is_in(may_read) & u32::from(state < FLOOR);
            let state = select(reads != 0, state << 8 | byte, state);
            ib[j] = select(reads != 0, 0, byte);
            count[j] -= reads;

            let above = u32::from(state > FLOOR);
            let makes = is_in(may_make) & above != 0;
            let (symbol, next) = step(&models[j], state);
            x[j] = select(makes, next, state);
            held[j] = select(makes, symbol, held[j]);

            let out = u32::from(count[j] == 0);
            sets |= (u64::from(reads | above << 16) | u64::from(out) << 32) << j;
        }
        let reads = sets as u32 & 0xFFFF;
        let makes = (sets >> 16) as u32 & may_make & 0xFFFF;
        let read_out = (sets >> 32) as u32;

        pos += fed;
        empty = empty & !served | reads;
        slots |= go & holding;
        holding = holding & !go | makes;
        if slots == !0 {
            records[element] = record.to_le_bytes();
            element += 1;
            slots = !l.valid;
        }
        events = read_out & reads | go & (l.headers | l.draining & !makes);
        if events != 0 {
            break;
        }
    }

    for j in 0..N {
        l.set_state(0, j, x[j]);
        l.ib[0][j] = (ib[j] as u16) << 8;
        l.count[0][j] = count[j] as u16;
        l.sym[0][j] = u16::from(held[j]);
    }
    l.fed = l.valid & !empty;
    (l.holding, l.slots) = (holding, slots);
    (l.chunks[0].pos, l.chunks[0].element) = (pos, element);
    records[element] = record.to_le_bytes();
    events
}

/// The symbol in the state `x` and the state after it: [`Model::step`] without a
/// branch or a division.
#[inline(always)]
fn step(model: &Model, x: u32) -> (u8, u32) {
    let (high, slot) = (x >> 16, x as u16);
    let k = model
        .past
        .iter()
        .map(|&past| u16::from(slot > past))
        .sum::<u16>() as usize;
    let (base, freq) = (model.base[k], model.freq[k]);
    // The quotient is the symbol or one less. The slot 0 is the one before the
    // base of its symbol.
    let offset = slot.wrapping_sub(base);
    let symbol = ((u32::from(offset) * u32::from(model.magic[k])) >> 16) as u16;
    let rest = offset.wrapping_sub(symbol.wrapping_mul(freq));
    let less = u16::from(rest >= freq) & u16::from(slot != 0);
    let rest = u32::from(rest) - u32::from(freq) * u32::from(less);
    let next = (u32::from(freq) * high).wrapping_add(rest);
    let next = next.wrapping_sub(u32::from(slot == 0) << 16);
    ((symbol + less) as u8, next)
}

/// The first lanes of `set`, up to as many as the feeder serves.
fn first_lanes(set: u32) -> u32 {
    let mut rest = set;
    for _ in 0..FEED {
        rest &= rest.wrapping_sub(1);
    }
    set & !rest
}

/// A set of 16 lanes as sixteen bytes, each 0 or all ones.
fn bytes_of(set: u32) -> u128 {
    let half = |set: u32| {
        // A bit of the byte of its lane, carried to the byte's top bit.
        let bits =
            u64::from(set & 0xFF).wrapping_mul(0x0101_0101_0101_0101) & 0x8040_2010_0804_0201;
        let tops = (bits + 0x7F7F_7F7F_7F7F_7F7F) & 0x8080_8080_8080_8080;
        (tops >> 7).wrapping_mul(0xFF)
    };
    u128::from(half(set)) | u128::from(half(set >> 8)) << 64
}
