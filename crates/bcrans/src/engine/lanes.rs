//! The lanes of a chunk as the vector kernels take them over and hand them
//! back: sixteen lanes of 16 bits, with the flags as sets of lanes.

use super::{DRAIN, FEED_WINDOW, Machine, PROC};
#[cfg(target_arch = "x86_64")]
use crate::model::Segments;

/// The first `FEED_WINDOW` lanes of a set.
#[inline]
pub(super) fn first_lanes(mut set: u32) -> u32 {
    let mut kept = 0;
    for _ in 0..FEED_WINDOW {
        kept |= set & set.wrapping_neg();
        set &= set.wrapping_sub(1);
    }
    kept
}

/// What a counter of a lane stands for when it is larger than the kernel's
/// 16 bits count: the kernel counts it down from here, and stops when it is
/// out, for the caller to count the rest. A small value in the tests makes
/// every run of the kernel go through that.
pub(super) const COUNT_MAX: u32 = if cfg!(test) { 0x100 } else { 0xFFFF };

/// The constants of every lane's model, a lane a column.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
pub(super) struct Rows {
    pub(super) starts: [[u16; 16]; 8],
    /// Segment k's row of the base, frequency and reciprocal tables.
    pub(super) at_base: [[u16; 16]; 9],
    pub(super) at_freq: [[u16; 16]; 9],
    pub(super) at_magic: [[u16; 16]; 9],
    /// The first symbol of each segment: the same in every column.
    pub(super) at_first: [[u16; 16]; 9],
    /// The model each column holds.
    pub(super) model: [u32; 16],
}

#[cfg(target_arch = "x86_64")]
impl Rows {
    pub(super) fn new() -> Box<Rows> {
        Box::new(Rows {
            starts: [[0; 16]; 8],
            at_base: [[0; 16]; 9],
            at_freq: [[0; 16]; 9],
            at_magic: [[0; 16]; 9],
            at_first: std::array::from_fn(|k| [[0, 1, 2, 4, 8, 16, 32, 64, 128][k]; 16]),
            model: [u32::MAX; 16],
        })
    }

    fn fill(&mut self, lane: usize, model: u32, s: &Segments) {
        for k in 0..8 {
            self.starts[k][lane] = s.starts[k];
        }
        for k in 0..9 {
            self.at_base[k][lane] = s.at_base[k];
            self.at_freq[k][lane] = s.at_freq[k];
            self.at_magic[k][lane] = s.at_magic[k];
        }
        self.model[lane] = model;
    }
}

/// What a kernel works on.
///
/// A symbol that waits to update the state is its update, `fp * xh + rp`:
/// `fp` the frequency of the update and `rp` the slot less the symbol's
/// cumulative frequency, which are the table's and are not negative. Counters
/// are 16 bits: a lane whose counter is larger runs at most as many clocks as
/// [`COUNT_MAX`] counts.
pub(super) struct Lanes {
    pub(super) xh: [u16; 16],
    pub(super) xl: [u16; 16],
    pub(super) ib: [u16; 16],
    pub(super) sym: [u16; 16],
    pub(super) fp: [u16; 16],
    pub(super) rp: [u16; 16],
    pub(super) in16: [u16; 16],
    pub(super) out16: [u16; 16],
    /// The model of each lane.
    pub(super) model: [u32; 16],
    /// Sets of lanes, a bit a lane.
    pub(super) ibf: u16,
    pub(super) symf: u16,
    pub(super) slots: u16,
    pub(super) valid: u16,
    pub(super) in_payload: u16,
    pub(super) draining: u16,
    pub(super) out_clamped: u16,
    /// The bytes of the stream served, and the element the lanes are on with
    /// the record of it so far.
    pub(super) pos: usize,
    pub(super) e: usize,
    pub(super) cur: [u8; 16],
    in_start: [u16; 16],
    out_start: [u16; 16],
}

impl Lanes {
    /// The lanes of `m`, which must all be in PROC with payload to read or in
    /// DRAIN. `None` where a kernel cannot take them over: a symbol waits whose
    /// update has a negative addend, which the scalar clock makes.
    pub(super) fn enter(m: &mut Machine<'_>, rec: &[u8]) -> Option<Lanes> {
        let n = m.n;
        let mut l = Lanes {
            xh: [0; 16],
            xl: [0; 16],
            ib: [0; 16],
            sym: [0; 16],
            fp: [0; 16],
            rp: [0; 16],
            in16: [0; 16],
            out16: [0; 16],
            model: [0; 16],
            ibf: 0,
            symf: 0,
            slots: 0,
            valid: ((1u32 << n) - 1) as u16,
            in_payload: 0,
            draining: 0,
            out_clamped: 0,
            pos: m.pos,
            e: m.element(),
            cur: [0; 16],
            in_start: [0; 16],
            out_start: [0; 16],
        };
        for j in 0..n {
            let bit = 1u16 << j;
            match m.ctrl.0[j] {
                PROC => l.in_payload |= bit,
                DRAIN => l.draining |= bit,
                _ => return None,
            }
            let x = m.x1.0[j];
            l.xh[j] = (x >> 16) as u16;
            l.xl[j] = x as u16;
            l.ib[j] = m.ib.0[j] as u8 as u16;
            l.sym[j] = m.sym.0[j] as u8 as u16;
            l.in16[j] = m.in_rem.0[j].min(COUNT_MAX) as u16;
            l.out16[j] = m.out_rem.0[j].min(COUNT_MAX) as u16;
            if m.ibf.0[j] != 0 {
                l.ibf |= bit;
            }
            if m.out_rem.0[j] >= COUNT_MAX {
                l.out_clamped |= bit;
            }
            if m.slots >> j & 1 != 0 {
                l.slots |= bit;
            }
            if m.symf.0[j] != 0 {
                l.symf |= bit;
                let fc = m.models.fw[(m.model.0[j] as usize) << 8 | usize::from(l.sym[j])];
                let c = fc & 0xFFFF;
                if (x & 0xFFFF) < c {
                    return None;
                }
                l.fp[j] = (fc >> 16) as u16;
                l.rp[j] = ((x & 0xFFFF) - c) as u16;
            }
            l.model[j] = m.model.0[j];
            #[cfg(target_arch = "x86_64")]
            if m.rows.model[j] != m.model.0[j] {
                let model = m.model.0[j];
                m.rows.fill(j, model, &m.models.segments[model as usize]);
            }
        }
        l.in_start = l.in16;
        l.out_start = l.out16;
        if l.e * 16 < rec.len() {
            l.cur.copy_from_slice(&rec[l.e * 16..l.e * 16 + 16]);
        }
        Some(l)
    }

    /// Hands the lanes back to `m`, and the lanes' symbols of the element they
    /// are on to `rec`.
    pub(super) fn leave(&self, m: &mut Machine<'_>, rec: &mut [u8]) {
        for j in 0..m.n {
            let bit = 1u16 << j;
            m.x1.0[j] = u32::from(self.xh[j]) << 16 | u32::from(self.xl[j]);
            m.ib.0[j] = u32::from(self.ib[j]);
            m.sym.0[j] = u32::from(self.sym[j]);
            m.ibf.0[j] = if self.ibf & bit != 0 { u32::MAX } else { 0 };
            m.symf.0[j] = if self.symf & bit != 0 { u32::MAX } else { 0 };
            if self.in_payload & bit != 0 {
                m.in_rem.0[j] -= u32::from(self.in_start[j] - self.in16[j]);
            }
            m.out_rem.0[j] -= u32::from(self.out_start[j] - self.out16[j]);
            m.written.0[j] = (self.e + usize::from(self.slots & bit != 0)) as u32;
            if self.slots & bit != 0 && self.e * 16 + j < rec.len() {
                rec[self.e * 16 + j] = self.cur[j];
            }
        }
        m.slots = u32::from(self.slots);
        m.pos = self.pos;
    }
}
