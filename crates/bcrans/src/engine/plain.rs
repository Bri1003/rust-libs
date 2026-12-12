//! The lanes of a chunk in plain registers: what the vector kernels do, a
//! lane at a time, for the CPUs and the targets that have none of them.
//!
//! The lanes are stepped without a branch on what each one does: that is data,
//! which no predictor learns, and few lanes wait, so stepping those for
//! nothing costs less.

use std::hint::select_unpredictable as select;

use super::{
    FEED_WINDOW, L, Machine,
    lanes::{Lanes, Stop, first_lanes},
};

/// A set of 16 lanes as sixteen bytes, each 0 or all ones.
#[inline]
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

/// Runs clocks of all the lanes as the vector kernels do, with the same stops.
pub(super) fn run(l: &mut Lanes, m: &Machine<'_>, rec: &mut [u8]) -> Stop {
    if m.n <= 12 {
        clocks::<12>(l, m, rec)
    } else {
        clocks::<16>(l, m, rec)
    }
}

#[inline(never)]
fn clocks<const N: usize>(l: &mut Lanes, m: &Machine<'_>, rec: &mut [u8]) -> Stop {
    let stream = m.stream;
    let valid = u32::from(l.valid);
    let payload = u32::from(l.in_payload);
    let draining = u32::from(l.draining);
    let headers = u32::from(l.headers);

    // A lane's model, as the two tables it reads; the index types are as wide
    // as the tables, so that no read is checked.
    let lut: [&[u8; 1 << 16]; N] = std::array::from_fn(|i| {
        (&m.models.lut[(m.model.0[i] as usize) << 16..][..1 << 16])
            .try_into()
            .expect("a model's table is 2^16 symbols")
    });
    let fw: [&[u32; 256]; N] = std::array::from_fn(|i| {
        (&m.models.fw[(m.model.0[i] as usize) << 8..][..1 << 8])
            .try_into()
            .expect("a model's weights are 256 symbols")
    });
    let mut x: [u32; N] = std::array::from_fn(|i| l.state(i));
    let mut ib: [u32; N] = std::array::from_fn(|i| u32::from(l.ib[i]));
    // A lane that is not in a payload never runs out of it.
    let mut left: [u32; N] = std::array::from_fn(|i| match payload >> i & 1 {
        0 => 1,
        _ => u32::from(l.in16[i]),
    });
    let mut sym: [u8; 16] = std::array::from_fn(|i| l.sym[i] as u8);
    let mut ibf = u32::from(l.ibf);
    let mut symf = u32::from(l.symf);
    let mut slots = u32::from(l.slots);
    let mut pos = l.pos;
    let mut e = l.e;
    let mut cur = u128::from_le_bytes(rec[e * 16..][..16].try_into().expect("16 bytes"));

    let mut stop = Stop {
        ran: 0,
        events: 0,
        halted: true,
    };
    while pos + 2 * FEED_WINDOW <= stream.len() && e < l.e_end {
        let window: &[u8; 16] = stream[pos..][..16].try_into().expect("16 bytes");
        // The feeder: who asks for a byte, who is blocked by a full slot, who
        // is served. A lane that asked and was not, or is blocked, waits.
        let blocked = symf & slots;
        let asks = (payload | headers) & !ibf;
        let served = first_lanes(asks & !blocked);
        let go = valid & !(blocked | (asks ^ served));
        let hand = go & symf;
        let may_read = go & payload;
        let may_make = go & (payload | draining);
        let handed = bytes_of(hand);
        cur = cur & !handed | u128::from_le_bytes(sym) & handed;

        // The lanes that read, those above the floor and those whose payload
        // is read, 16 bits each.
        let mut sets = 0u64;
        let mut fed = 0;
        for i in 0..N {
            let serves = served >> i & 1;
            let byte = select(serves != 0, u32::from(window[fed & 15]), ib[i]);
            ib[i] = byte;
            fed += serves as usize;

            // The renormalisation.
            let state = x[i];
            let reads = may_read >> i & u32::from(state < L);
            let state = select(reads != 0, state << 8 | byte, state);
            left[i] -= reads;

            // The symbol the state holds, and its update.
            let above = u32::from(state > L);
            let makes = may_make >> i & above;
            let symbol = lut[i][(state & 0xFFFF) as usize];
            let weight = fw[i][usize::from(symbol)];
            let updated = (weight >> 16)
                .wrapping_mul(state >> 16)
                .wrapping_add(state & 0xFFFF)
                .wrapping_sub(weight & 0xFFFF);
            x[i] = select(makes != 0, updated, state);
            sym[i] = select(makes != 0, symbol, sym[i]);

            let out = u32::from(left[i] == 0);
            sets |= (u64::from(reads | above << 16) | u64::from(out) << 32) << i;
        }
        let reads = sets as u32 & 0xFFFF;
        let above = (sets >> 16) as u32 & 0xFFFF;
        let read_out = (sets >> 32) as u32;
        let makes = above & may_make;

        // A clock in which nothing happened would be every clock after it.
        if reads | makes | served | hand == 0 && slots != valid {
            break;
        }
        stop.ran += 1;
        pos += fed;
        ibf = (ibf | served) & !reads;
        symf = (symf & !go) | makes;
        slots |= hand;
        if slots == valid {
            rec[e * 16..][..16].copy_from_slice(&cur.to_le_bytes());
            e += 1;
            slots = 0;
        }
        // The lanes whose payload is read, or whose state has run down to the
        // floor, and those that were served a byte of their header.
        let events = go & (read_out | (draining & !above) | headers);
        if events != 0 {
            stop.events = events as u16;
            stop.halted = false;
            break;
        }
    }

    for i in 0..N {
        l.set_state(i, x[i]);
        l.ib[i] = if ibf >> i & 1 != 0 { ib[i] as u16 } else { 0 };
        l.sym[i] = u16::from(sym[i]);
        if payload >> i & 1 != 0 {
            l.in16[i] = left[i] as u16;
        }
    }
    l.ibf = ibf as u16;
    l.symf = symf as u16;
    l.slots = slots as u16;
    l.pos = pos;
    l.e = e;
    rec[e * 16..][..16].copy_from_slice(&cur.to_le_bytes());
    stop
}
