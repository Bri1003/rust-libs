//! The entropy layer as the crate runs it: the lanes of a chunk, each the
//! `decoder` module of Microsoft's silicon-rans reference design, sharing one
//! byte stream, and the symbols they decode written one record of 16 bytes
//! per element (byte `l` of the record of element `e` is lane `l`'s `e`-th
//! symbol).
//!
//! The lanes step clock by clock as the hardware does, two phases a clock.
//! Beyond the single lane the design has a feeder and a symbol vector, which the
//! format's specification gives as two rules:
//!
//! * in phase 0 the lanes that ask for a byte are served from the stream in
//!   lane order, at most [`FEED_WINDOW`] a clock, and a lane that asks and is
//!   not served stalls for the clock;
//! * a lane hands a symbol to its slot of the vector only while the slot is
//!   empty, and the slots are released together once every lane that is still
//!   active holds a symbol.
//!
//! The state of the lanes is kept as one array per field, so that the same
//! state can be stepped a lane at a time here or all lanes at once.

use crate::{error::Error, model::ModelSet};

/// The lower bound of the state: it renormalises up to it a byte at a time.
pub(crate) const L: u32 = 1 << 24;

/// Bytes the feeder serves in one clock.
pub(crate) const FEED_WINDOW: usize = 8;

/// Most lanes of a chunk.
pub(crate) const MAX_LANES: usize = 16;

/// Clocks without any change after which the lanes are known to be stuck.
const PATIENCE: u32 = 4;

// The states of a lane's control machine.
const IDLE: u32 = 0;
const HDR0: u32 = 1;
const HDR1: u32 = 2;
const HDR2: u32 = 3;
const PROC: u32 = 4;
const DRAIN: u32 = 5;

/// Whether a lane may end in state `x`: the encoder drops up to two trailing
/// zero bytes of the final state.
pub(crate) fn legal_end_state(x: u32) -> bool {
    x == L || x == L >> 8 || x == L >> 16
}

/// One 32-bit field per lane.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
struct Row([u32; MAX_LANES]);

/// All the lanes of a chunk, and the stream they share.
struct Machine<'a> {
    n: usize,
    alphabet_bits: &'a [u8],
    models: &'a ModelSet,
    stream: &'a [u8],
    /// Control state of each lane.
    ctrl: Row,
    /// The state before and after the symbol decode, as the two phases hold it.
    x0: Row,
    x1: Row,
    /// The one-byte input buffer: the byte, and whether it is full (0 or all ones).
    ib: Row,
    ibf: Row,
    /// The one-symbol output buffer: the symbol, and whether it is full (0 or all ones).
    sym: Row,
    symf: Row,
    /// Payload bytes the fragment has left to read, symbols the lane has left to produce.
    in_rem: Row,
    out_rem: Row,
    /// The model of the fragment, as an index into the model set.
    model: Row,
    /// Symbols handed over so far.
    written: Row,
    hdr3: [bool; MAX_LANES],
    flush: [bool; MAX_LANES],
    q: [u8; MAX_LANES],
    eab: [u8; MAX_LANES],
    done: [bool; MAX_LANES],
    final_state: [u32; MAX_LANES],
    /// The lanes whose slot of the symbol vector is full.
    slots: u32,
    /// Bytes of the stream served so far.
    pos: usize,
}

impl Machine<'_> {
    fn needs_byte(&self, j: usize) -> bool {
        self.ibf.0[j] == 0
            && match self.ctrl.0[j] {
                HDR0 | HDR1 | HDR2 => true,
                PROC => self.in_rem.0[j] > 0,
                _ => false,
            }
    }

    #[inline]
    fn advance(&self, j: usize, x: u32, sym: u32) -> u32 {
        self.models.advance(self.model.0[j] as usize, x, sym as u8)
    }

    /// One clock of every lane. Tells whether anything happened.
    fn clock(&mut self, rec: &mut [u8]) -> Result<bool, Error> {
        let mut served = 0;
        let mut changed = false;
        let mut stalled = 0u32;
        for j in 0..self.n {
            let bit = 1u32 << j;
            let blocked = self.symf.0[j] != 0 && self.slots & bit != 0;
            let needs = self.needs_byte(j);
            let byte = if needs && !blocked && served < FEED_WINDOW {
                self.stream.get(self.pos).copied()
            } else {
                None
            };
            if (needs && byte.is_none()) || blocked {
                stalled |= bit;
                continue;
            }
            if matches!(self.ctrl.0[j], PROC | DRAIN) {
                self.x0.0[j] = if self.symf.0[j] != 0 {
                    self.advance(j, self.x1.0[j], self.sym.0[j])
                } else {
                    self.x1.0[j]
                };
            }
            if let Some(b) = byte {
                self.ib.0[j] = u32::from(b);
                self.ibf.0[j] = u32::MAX;
                self.pos += 1;
                served += 1;
                changed = true;
            }
            if self.symf.0[j] != 0 {
                self.slots |= bit;
                let w = self.written.0[j] as usize;
                rec[w * 16 + j] = self.sym.0[j] as u8;
                self.written.0[j] += 1;
                self.symf.0[j] = 0;
                changed = true;
            }
        }
        let mut active = 0u32;
        for j in 0..self.n {
            if stalled >> j & 1 == 0 {
                changed |= self.phase1(j)?;
            }
            if !(self.done[j] && self.symf.0[j] == 0 && self.slots >> j & 1 == 0) {
                active |= 1 << j;
            }
        }
        if self.slots != 0 && self.slots & active == active {
            self.slots = 0;
            changed = true;
        }
        Ok(changed)
    }

    fn finished(&self) -> bool {
        (0..self.n).all(|j| self.done[j] && self.symf.0[j] == 0)
    }

    /// Phase 1 of a lane: the header machine, the renormalisation, the symbol.
    /// Tells whether anything happened.
    fn phase1(&mut self, j: usize) -> Result<bool, Error> {
        match self.ctrl.0[j] {
            HDR0 => {
                if self.ibf.0[j] == 0 {
                    return Ok(false);
                }
                let b = self.ib.0[j] as u8;
                self.ibf.0[j] = 0;
                self.in_rem.0[j] = 0;
                self.ctrl.0[j] = HDR1;
                self.q[j] = b & 15;
                self.hdr3[j] = b & 0x20 != 0;
                self.flush[j] = b & 0x10 != 0;
                // A lane's alphabet has at least 4 bits, the narrowing takes at most 3.
                self.eab[j] = self.alphabet_bits[j] - (b >> 6);
                Ok(true)
            }
            HDR1 => {
                if self.ibf.0[j] == 0 {
                    return Ok(false);
                }
                self.ibf.0[j] = 0;
                self.model.0[j] = u32::from(self.eab[j]) * 16 + u32::from(self.q[j]);
                if self.hdr3[j] {
                    self.in_rem.0[j] = self.ib.0[j];
                    self.ctrl.0[j] = HDR2;
                } else {
                    self.in_rem.0[j] = self.ib.0[j] + 1;
                    self.ctrl.0[j] = PROC;
                }
                Ok(true)
            }
            HDR2 => {
                if self.ibf.0[j] == 0 {
                    return Ok(false);
                }
                self.ibf.0[j] = 0;
                self.in_rem.0[j] = (self.ib.0[j] << 8 | (self.in_rem.0[j] & 0xFF)) + 257;
                self.ctrl.0[j] = PROC;
                Ok(true)
            }
            PROC | DRAIN => {
                let proc = self.ctrl.0[j] == PROC;
                let x0 = self.x0.0[j];
                let reads = proc && x0 < L && self.in_rem.0[j] > 0 && self.ibf.0[j] != 0;
                let x = if reads {
                    (x0 & 0xFF_FFFF) << 8 | self.ib.0[j]
                } else {
                    x0
                };
                let produces = x > L && self.out_rem.0[j] > 0;
                if produces {
                    self.out_rem.0[j] -= 1;
                    self.sym.0[j] = u32::from(self.models.inverse(self.model.0[j] as usize, x));
                }
                self.x1.0[j] = x;
                self.symf.0[j] = if produces { u32::MAX } else { 0 };
                if reads {
                    self.in_rem.0[j] -= 1;
                    self.ibf.0[j] = 0;
                }
                Ok(self.transition(j)? || reads || produces)
            }
            _ => Ok(false),
        }
    }

    /// The end of a fragment, or of a lane, after phase 1 has decoded: what a
    /// lane in PROC does when its payload is read, and in DRAIN when its state
    /// has run down. Tells whether the lane changed state.
    fn transition(&mut self, j: usize) -> Result<bool, Error> {
        let x = self.x1.0[j];
        let last = |m: &Self| {
            if m.symf.0[j] != 0 {
                m.advance(j, x, m.sym.0[j])
            } else {
                x
            }
        };
        if self.ctrl.0[j] == PROC {
            if self.in_rem.0[j] != 0 {
                return Ok(false);
            }
            if self.out_rem.0[j] > 0 {
                if x == L {
                    self.ctrl.0[j] = HDR0;
                    if self.flush[j] {
                        self.x1.0[j] = 0;
                    }
                } else {
                    self.ctrl.0[j] = DRAIN;
                }
            } else {
                self.done[j] = true;
                self.ctrl.0[j] = IDLE;
                self.final_state[j] = last(self);
            }
            Ok(true)
        } else if x <= L {
            // A flushed fragment resets the state: it must have converged.
            if self.flush[j] && !legal_end_state(x) {
                return Err(Error::EndState { lane: j });
            }
            if self.out_rem.0[j] > 0 {
                self.ctrl.0[j] = HDR0;
                if self.flush[j] {
                    self.x0.0[j] = 0;
                    self.x1.0[j] = 0;
                }
            } else {
                self.ctrl.0[j] = IDLE;
                self.done[j] = true;
                self.final_state[j] = last(self);
            }
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

/// Decodes `alphabet_bits.len()` lanes of `target` symbols each from
/// `stream` into `rec`, `target` records of 16 bytes. Returns the bytes of
/// the stream that the lanes consumed.
pub(crate) fn decode(
    models: &ModelSet,
    alphabet_bits: &[u8],
    target: usize,
    stream: &[u8],
    rec: &mut [u8],
) -> Result<usize, Error> {
    let n = alphabet_bits.len();
    debug_assert!(n <= MAX_LANES && rec.len() == target * 16);
    let row = |v: u32| Row([v; MAX_LANES]);
    let mut m = Machine {
        n,
        alphabet_bits,
        models,
        stream,
        ctrl: row(HDR0),
        x0: row(0),
        x1: row(0),
        ib: row(0),
        ibf: row(0),
        sym: row(0),
        symf: row(0),
        in_rem: row(0),
        out_rem: row(target as u32),
        model: row(0),
        written: row(0),
        hdr3: [false; MAX_LANES],
        flush: [false; MAX_LANES],
        q: [0; MAX_LANES],
        eab: [0; MAX_LANES],
        done: [false; MAX_LANES],
        final_state: [0; MAX_LANES],
        slots: 0,
        pos: 0,
    };
    let mut quiet = 0;
    loop {
        let changed = m.clock(rec)?;
        if m.finished() {
            if let Some(lane) = (0..n).find(|&j| !legal_end_state(m.final_state[j])) {
                return Err(Error::EndState { lane });
            }
            return Ok(m.pos);
        }
        if changed {
            quiet = 0;
        } else {
            quiet += 1;
            if quiet >= PATIENCE {
                return Err(Error::Truncated);
            }
        }
    }
}
