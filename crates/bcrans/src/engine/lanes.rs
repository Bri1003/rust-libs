//! The lanes of a chunk as the kernels step them: sixteen lanes of 16 bits,
//! with the flags as sets of lanes.

use super::{DRAIN, FEED_WINDOW, HDR0, HDR1, HDR2, MAX_LANES, Machine, PROC};
#[cfg(target_arch = "x86_64")]
use crate::model::Segments;

/// For every set of up to 8 lanes, its first `k` lanes, for `k` up to 8.
static FIRST: [[u8; 16]; 256] = {
    let mut table = [[0u8; 16]; 256];
    let mut set = 0;
    while set < 256 {
        let (mut rest, mut kept, mut k) = (set, 0, 0);
        while k < 16 {
            table[set][k] = kept as u8;
            kept |= rest & rest.wrapping_neg();
            rest &= rest.wrapping_sub(1);
            k += 1;
        }
        set += 1;
    }
    table
};

/// The first [`FEED_WINDOW`] lanes of a set of 16: the lanes of its first
/// half, which are no more, and as many of the second as there is room for.
#[inline(always)]
pub(super) fn first_lanes(set: u32) -> u32 {
    let room = FEED_WINDOW - (set & 0xFF).count_ones() as usize;
    set & 0xFF | u32::from(FIRST[(set >> 8 & 0xFF) as usize][room]) << 8
}

/// What a fragment's counter stands for when it is larger than the kernels'
/// 16 bits count: they count it down from here, and the rest is dealt to them
/// when it is out. A small value in the tests makes every run go through that.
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
    /// The model each column holds.
    model: [u32; 16],
}

#[cfg(target_arch = "x86_64")]
impl Rows {
    pub(super) fn new() -> Box<Rows> {
        Box::new(Rows {
            starts: [[0; 16]; 8],
            at_base: [[0; 16]; 9],
            at_freq: [[0; 16]; 9],
            at_magic: [[0; 16]; 9],
            model: [u32::MAX; 16],
        })
    }

    /// Makes column `lane` the constants `s` of `model`.
    pub(super) fn set(&mut self, lane: usize, model: u32, s: &Segments) {
        if self.model[lane] == model {
            return;
        }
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

/// What the kernels work on.
///
/// The clocks of the [`Machine`] update a lane's state when its symbol is
/// handed over; the kernels update it when the symbol is decoded, in the same
/// clock. No lane looks at its state in between, so the symbols are the same.
pub(super) struct Lanes {
    /// The halves of the state, the update of the last symbol made.
    pub(super) xh: [u16; 16],
    pub(super) xl: [u16; 16],
    /// The byte of the input buffer, 0 where it is empty.
    pub(super) ib: [u16; 16],
    pub(super) sym: [u16; 16],
    /// The bytes the payload has left, and those `in16` does not count.
    pub(super) in16: [u16; 16],
    in_more: [u32; 16],
    /// Sets of lanes, a bit a lane.
    pub(super) ibf: u16,
    pub(super) symf: u16,
    pub(super) slots: u16,
    pub(super) valid: u16,
    pub(super) in_payload: u16,
    pub(super) draining: u16,
    pub(super) headers: u16,
    /// The bytes of the stream served, the element the lanes are on, and the
    /// one before which no lane makes its last symbol. The symbols handed
    /// over of element `e` are in its record; the rest of that record, and
    /// the next, are the kernels' to write on.
    pub(super) pos: usize,
    pub(super) e: usize,
    pub(super) e_end: usize,
    /// The symbols of each lane, made and to be made.
    total: [usize; 16],
}

impl Lanes {
    /// The lanes of `m`; `None` where a kernel has no clock to run: near the
    /// end of the stream, or of a lane's symbols.
    pub(super) fn enter(m: &mut Machine<'_>) -> Option<Lanes> {
        let n = m.n;
        let has = |row: &[u32; MAX_LANES], j: usize| row[j] != 0;
        let total = std::array::from_fn(|j| {
            (m.written.0[j] + m.out_rem.0[j]) as usize + usize::from(has(&m.symf.0, j))
        });
        let e = m.element();
        let e_end = total[..n].iter().min()?.saturating_sub(2);
        if e >= e_end || m.pos + 2 * FEED_WINDOW > m.stream.len() {
            return None;
        }
        let mut l = Lanes {
            xh: [0; 16],
            xl: [0; 16],
            ib: [0; 16],
            sym: [0; 16],
            in16: [0; 16],
            in_more: [0; 16],
            ibf: 0,
            symf: 0,
            slots: m.slots as u16,
            valid: ((1u32 << n) - 1) as u16,
            in_payload: 0,
            draining: 0,
            headers: 0,
            pos: m.pos,
            e,
            e_end,
            total,
        };
        for j in 0..n {
            let bit = 1u16 << j;
            match m.ctrl.0[j] {
                PROC if m.in_rem.0[j] > 0 => l.begin_payload(j, m.in_rem.0[j]),
                DRAIN => l.draining |= bit,
                HDR0 | HDR1 | HDR2 => l.headers |= bit,
                _ => return None,
            }
            l.set_state(j, m.x1.0[j]);
            l.sym[j] = m.sym.0[j] as u8 as u16;
            if has(&m.ibf.0, j) {
                l.ibf |= bit;
                l.ib[j] = m.ib.0[j] as u8 as u16;
            }
            if has(&m.symf.0, j) {
                l.symf |= bit;
                l.set_state(j, m.advance(j, m.x1.0[j], m.sym.0[j]));
            }
            #[cfg(target_arch = "x86_64")]
            m.set_row(j);
        }
        Some(l)
    }

    /// Hands the lanes back to `m`.
    pub(super) fn leave(&self, m: &mut Machine<'_>) {
        for j in 0..m.n {
            let bit = 1u16 << j;
            let full = |set: u16| if set & bit != 0 { u32::MAX } else { 0 };
            m.ib.0[j] = u32::from(self.ib[j]);
            m.ibf.0[j] = full(self.ibf);
            m.sym.0[j] = u32::from(self.sym[j]);
            m.symf.0[j] = full(self.symf);
            m.x1.0[j] = if self.symf & bit != 0 {
                m.models
                    .before(m.model.0[j] as usize, self.state(j), self.sym[j] as u8)
            } else {
                self.state(j)
            };
            if self.in_payload & bit != 0 {
                m.in_rem.0[j] = u32::from(self.in16[j]) + self.in_more[j];
            }
            let written = self.e + usize::from(self.slots & bit != 0);
            m.written.0[j] = written as u32;
            m.out_rem.0[j] = (self.total[j] - written - usize::from(self.symf & bit != 0)) as u32;
        }
        m.slots = u32::from(self.slots);
        m.pos = self.pos;
    }

    pub(super) fn state(&self, j: usize) -> u32 {
        u32::from(self.xh[j]) << 16 | u32::from(self.xl[j])
    }

    pub(super) fn set_state(&mut self, j: usize, x: u32) {
        self.xh[j] = (x >> 16) as u16;
        self.xl[j] = x as u16;
    }

    /// Lane `j` has `bytes` of payload to read, at least one.
    pub(super) fn begin_payload(&mut self, j: usize, bytes: u32) {
        self.in_payload |= 1 << j;
        self.in16[j] = bytes.min(COUNT_MAX) as u16;
        self.in_more[j] = bytes - bytes.min(COUNT_MAX);
    }

    /// The counter of lane `j` is out: deals it what it did not count. Tells
    /// whether there was any.
    pub(super) fn more_payload(&mut self, j: usize) -> bool {
        let more = self.in_more[j];
        if more > 0 {
            self.begin_payload(j, more);
        }
        more > 0
    }
}

/// What stopped a kernel.
pub(super) struct Stop {
    /// The clocks run.
    pub(super) ran: usize,
    /// The lanes the last clock left something to do on: a byte of the
    /// header to read, the end of the payload, or of the state.
    pub(super) events: u16,
    /// Whether there is no clock for the kernel to run: the next one is the
    /// machine's.
    pub(super) halted: bool,
}
