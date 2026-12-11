//! The lanes of a chunk in plain registers: what the vector kernels do, a
//! lane at a time, for the CPUs and the targets that have none of them.
//!
//! A clock is made in two passes so that the one in which a lane would decode
//! the slot 0 can be left whole to the caller: the first reads the lanes and
//! decides, the second commits.

use super::{
    FEED_WINDOW, L,
    lanes::{Lanes, first_lanes},
};
use crate::model::ModelSet;

/// Runs clocks of all the lanes as the vector kernels do, with the same
/// stops: after the clock in which a lane has read the last byte of its
/// fragment or has run its state down, before a clock in which a lane would
/// decode the slot 0, and where the stream has not the bytes to serve. Returns
/// the clocks run and the set of lanes that ended.
#[inline(never)]
pub(super) fn run(l: &mut Lanes, models: &ModelSet, stream: &[u8], rec: &mut [u8]) -> (usize, u32) {
    let valid = u32::from(l.valid);
    let in_payload = u32::from(l.in_payload);
    let draining = u32::from(l.draining);
    let live = in_payload | draining;
    let out_clamped = u32::from(l.out_clamped);

    // A lane's model, as the two tables it reads; the index types are as wide
    // as the tables, so that no read is checked.
    let lut: [&[u8; 1 << 16]; 16] = std::array::from_fn(|i| {
        let m = l.model[i] as usize;
        (&models.lut[m << 16..(m + 1) << 16])
            .try_into()
            .expect("a model's table is 2^16 symbols")
    });
    let fw: [&[u32; 256]; 16] = std::array::from_fn(|i| {
        let m = l.model[i] as usize;
        (&models.fw[m << 8..(m + 1) << 8])
            .try_into()
            .expect("a model's weights are 256 symbols")
    });

    let mut x: [u32; 16] = std::array::from_fn(|i| u32::from(l.xh[i]) << 16 | u32::from(l.xl[i]));
    let mut ib: [u8; 16] = std::array::from_fn(|i| l.ib[i] as u8);
    let mut sym: [u8; 16] = std::array::from_fn(|i| l.sym[i] as u8);
    let (mut fp, mut rp) = (l.fp, l.rp);
    let (mut in16, mut out16) = (l.in16, l.out16);
    let mut ibf = u32::from(l.ibf);
    let mut symf = u32::from(l.symf);
    let mut slots = u32::from(l.slots);
    let mut pos = l.pos;
    let mut e = l.e;
    let mut cur = l.cur;

    let mut ran = 0;
    let mut ended = 0;
    while pos + 2 * FEED_WINDOW <= stream.len() {
        // The feeder: who asks for a byte, who is blocked by a full slot, who
        // is served, and the bytes they are served.
        let blocked = symf & slots;
        let asks = in_payload & !ibf;
        let cand = asks & !blocked;
        let served = if cand.count_ones() as usize > FEED_WINDOW {
            first_lanes(cand)
        } else {
            cand
        };
        let go = live & !(blocked | (asks & !served));
        let hand = go & symf;
        let mut bytes = ib;
        let mut rest = served;
        let mut at = pos;
        while rest != 0 {
            bytes[rest.trailing_zeros() as usize] = stream[at];
            rest &= rest - 1;
            at += 1;
        }

        // The first pass: the state of every lane that goes, and what it does.
        let mut next = x;
        let (mut reads, mut produces, mut above, mut zero) = (0u32, 0u32, 0u32, 0u32);
        let mut lanes = go;
        while lanes != 0 {
            let i = lanes.trailing_zeros() as usize;
            lanes &= lanes - 1;
            let bit = 1u32 << i;
            // The update the symbol of the last clock waits to make.
            let updated = u32::from(fp[i])
                .wrapping_mul(x[i] >> 16)
                .wrapping_add(u32::from(rp[i]));
            let s = if hand & bit != 0 { updated } else { x[i] };
            // The renormalisation.
            let read = s < L && in_payload & bit != 0;
            let pick = u32::from(read).wrapping_neg();
            let s = (s & !pick) | ((s << 8 | u32::from(bytes[i])) & pick);
            let up = s > L;
            let make = up && out16[i] != 0;
            next[i] = s;
            reads |= u32::from(read) << i;
            above |= u32::from(up) << i;
            produces |= u32::from(make) << i;
            zero |= u32::from(make && s & 0xFFFF == 0) << i;
        }
        // The slot 0 has an update with a negative addend: the caller's.
        if zero != 0 {
            break;
        }
        // A clock in which nothing happened would be every clock after it.
        if (reads | produces | served | hand) == 0 && slots & valid != valid {
            break;
        }

        // The second pass: the symbol of each lane that makes one, and the
        // record the symbols that were made go to.
        ran += 1;
        x = next;
        ib = bytes;
        ibf = (ibf | served) & !reads;
        pos = at;
        let mut lanes = go;
        while lanes != 0 {
            let i = lanes.trailing_zeros() as usize;
            lanes &= lanes - 1;
            let bit = 1u32 << i;
            if hand & bit != 0 {
                cur[i] = sym[i];
            }
            let make = produces & bit != 0;
            let slot = (x[i] & 0xFFFF) as u16;
            let s = lut[i][usize::from(slot)];
            let weight = fw[i][usize::from(s)];
            sym[i] = if make { s } else { sym[i] };
            fp[i] = if make { (weight >> 16) as u16 } else { fp[i] };
            rp[i] = if make {
                slot.wrapping_sub(weight as u16)
            } else {
                rp[i]
            };
            out16[i] = out16[i].wrapping_sub(u16::from(make));
            in16[i] = in16[i].wrapping_sub(u16::from(reads & bit != 0));
        }
        symf = (symf & !go) | produces;
        slots |= hand;
        if slots == valid {
            rec[e * 16..e * 16 + 16].copy_from_slice(&cur);
            e += 1;
            slots = 0;
        }

        // The lanes whose payload is read, or whose state has run down to the
        // floor, end; a lane whose counter ran out only asks to be counted again.
        let mut counted = 0u32;
        let mut done = 0u32;
        let mut lanes = reads | produces;
        while lanes != 0 {
            let i = lanes.trailing_zeros() as usize;
            lanes &= lanes - 1;
            done |= u32::from(reads >> i & 1 != 0 && in16[i] == 0) << i;
            counted |= u32::from(produces >> i & 1 != 0 && out16[i] == 0) << i;
        }
        let ends = (draining & !above & go) | (in_payload & done);
        if ends != 0 || out_clamped & counted != 0 {
            ended = ends;
            break;
        }
    }

    for i in 0..16 {
        l.xh[i] = (x[i] >> 16) as u16;
        l.xl[i] = x[i] as u16;
        l.ib[i] = u16::from(ib[i]);
        l.sym[i] = u16::from(sym[i]);
    }
    l.fp = fp;
    l.rp = rp;
    l.in16 = in16;
    l.out16 = out16;
    l.ibf = ibf as u16;
    l.symf = symf as u16;
    l.slots = slots as u16;
    l.pos = pos;
    l.e = e;
    l.cur = cur;
    (ran, ended)
}
