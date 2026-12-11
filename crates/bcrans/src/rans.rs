//! The entropy layer: the lanes of a chunk, each the `decoder` module of
//! Microsoft's silicon-rans reference design, sharing one byte stream.
//!
//! This is the reference engine: it steps the lanes clock by clock exactly as
//! the hardware does, two phases a clock. Every other engine in this crate must
//! produce what it produces.
//!
//! Beyond the single lane the design has a feeder and a symbol vector, which
//! the format's specification gives as two rules:
//!
//! * in phase 0 the lanes that ask for a byte are served from the stream in
//!   lane order, at most [`FEED_WINDOW`] a clock, and a lane that asks and is
//!   not served stalls for the clock;
//! * a lane hands a symbol to its slot of the vector only while the slot is
//!   empty, and the slots are released together once every lane that is still
//!   active holds a symbol.

use crate::{error::Error, model::Model};

/// The lower bound of the state: it renormalises up to it a byte at a time.
pub(crate) const L: u32 = 1 << 24;

/// Bytes the feeder serves in one clock.
pub(crate) const FEED_WINDOW: usize = 8;

/// Clocks without any change after which the lanes are known to be stuck.
const PATIENCE: u32 = 4;

/// Whether a lane may end in state `x`: the encoder drops up to two trailing
/// zero bytes of the final state.
pub(crate) fn legal_end_state(x: u32) -> bool {
    x == L || x == L >> 8 || x == L >> 16
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ctrl {
    Idle,
    Hdr0,
    Hdr1,
    Hdr2,
    Proc,
    Drain,
}

struct Lane<'a> {
    models: &'a [Model],
    alphabet_bits: u8,
    ctrl: Ctrl,
    ib: u8,
    ib_full: bool,
    sym: u8,
    sym_full: bool,
    in_rem: u32,
    out_rem: u32,
    x0: u32,
    x1: u32,
    hdr3: bool,
    flush: bool,
    q: u8,
    eab: u8,
    model: &'a Model,
    done: bool,
    stalled: bool,
    final_state: u32,
    written: usize,
}

impl Lane<'_> {
    fn needs_byte(&self) -> bool {
        !self.ib_full
            && match self.ctrl {
                Ctrl::Hdr0 | Ctrl::Hdr1 | Ctrl::Hdr2 => true,
                Ctrl::Proc => self.in_rem > 0,
                Ctrl::Idle | Ctrl::Drain => false,
            }
    }

    /// Phase 1: the header machine, the renormalisation and the symbol. Tells
    /// whether anything happened.
    fn phase1(&mut self, lane: usize) -> Result<bool, Error> {
        match self.ctrl {
            Ctrl::Idle => Ok(false),
            Ctrl::Hdr0 => {
                if !self.ib_full {
                    return Ok(false);
                }
                let b = self.ib;
                self.ib_full = false;
                self.in_rem = 0;
                self.ctrl = Ctrl::Hdr1;
                self.q = b & 15;
                self.hdr3 = b & 0x20 != 0;
                self.flush = b & 0x10 != 0;
                // A lane's alphabet has at least 4 bits, the narrowing takes at most 3.
                self.eab = self.alphabet_bits - (b >> 6);
                Ok(true)
            }
            Ctrl::Hdr1 => {
                if !self.ib_full {
                    return Ok(false);
                }
                self.ib_full = false;
                self.model = &self.models[usize::from(self.eab) * 16 + usize::from(self.q)];
                if self.hdr3 {
                    self.in_rem = u32::from(self.ib);
                    self.ctrl = Ctrl::Hdr2;
                } else {
                    self.in_rem = u32::from(self.ib) + 1;
                    self.ctrl = Ctrl::Proc;
                }
                Ok(true)
            }
            Ctrl::Hdr2 => {
                if !self.ib_full {
                    return Ok(false);
                }
                self.ib_full = false;
                self.in_rem = (u32::from(self.ib) << 8 | (self.in_rem & 0xFF)) + 257;
                self.ctrl = Ctrl::Proc;
                Ok(true)
            }
            Ctrl::Proc | Ctrl::Drain => {
                let proc = self.ctrl == Ctrl::Proc;
                let reads = proc && self.x0 < L && self.in_rem > 0 && self.ib_full;
                let x = if reads {
                    (self.x0 & 0xFF_FFFF) << 8 | u32::from(self.ib)
                } else {
                    self.x0
                };
                let produces = x > L && self.out_rem > 0;
                let mut changed = reads || produces;
                if produces {
                    self.out_rem -= 1;
                    self.sym = self.model.inverse(x as u16);
                }
                self.x1 = x;
                self.sym_full = produces;
                let last = if produces {
                    self.model.advance(x, self.sym)
                } else {
                    x
                };
                if proc {
                    if reads {
                        self.in_rem -= 1;
                        self.ib_full = false;
                    }
                    if self.in_rem == 0 {
                        changed = true;
                        if self.out_rem > 0 {
                            if x == L {
                                self.ctrl = Ctrl::Hdr0;
                                if self.flush {
                                    self.x1 = 0;
                                }
                            } else {
                                self.ctrl = Ctrl::Drain;
                            }
                        } else {
                            self.done = true;
                            self.ctrl = Ctrl::Idle;
                            self.final_state = last;
                        }
                    }
                } else if x <= L {
                    changed = true;
                    // A flushed fragment resets the state: it must have converged.
                    if self.flush && !legal_end_state(x) {
                        return Err(Error::EndState { lane });
                    }
                    if self.out_rem > 0 {
                        self.ctrl = Ctrl::Hdr0;
                        if self.flush {
                            self.x0 = 0;
                            self.x1 = 0;
                        }
                    } else {
                        self.ctrl = Ctrl::Idle;
                        self.done = true;
                        self.final_state = last;
                    }
                }
                Ok(changed)
            }
        }
    }
}

/// Decodes `alphabet_bits.len()` lanes of `target` symbols each from
/// `stream` into `out`, lane after lane. Returns the bytes of the stream
/// that the lanes consumed.
pub(crate) fn decode(
    models: &[Model],
    alphabet_bits: &[u8],
    target: usize,
    stream: &[u8],
    out: &mut [u8],
) -> Result<usize, Error> {
    debug_assert!(alphabet_bits.len() <= 16 && out.len() == alphabet_bits.len() * target);
    let mut lanes: Vec<Lane<'_>> = alphabet_bits
        .iter()
        .map(|&alphabet_bits| Lane {
            models,
            alphabet_bits,
            ctrl: Ctrl::Hdr0,
            ib: 0,
            ib_full: false,
            sym: 0,
            sym_full: false,
            in_rem: 0,
            out_rem: target as u32,
            x0: 0,
            x1: 0,
            hdr3: false,
            flush: false,
            q: 0,
            eab: 0,
            model: &models[0],
            done: false,
            stalled: false,
            final_state: 0,
            written: 0,
        })
        .collect();
    let mut slots = 0u32;
    let mut pos = 0usize;
    let mut quiet = 0u32;
    loop {
        let mut served = 0;
        let mut changed = false;
        for (i, ln) in lanes.iter_mut().enumerate() {
            let bit = 1u32 << i;
            let blocked = ln.sym_full && slots & bit != 0;
            let needs = ln.needs_byte();
            let byte = if needs && !blocked && served < FEED_WINDOW {
                stream.get(pos).copied()
            } else {
                None
            };
            ln.stalled = (needs && byte.is_none()) || blocked;
            if ln.stalled {
                continue;
            }
            if matches!(ln.ctrl, Ctrl::Proc | Ctrl::Drain) {
                ln.x0 = if ln.sym_full {
                    ln.model.advance(ln.x1, ln.sym)
                } else {
                    ln.x1
                };
            }
            if let Some(b) = byte {
                ln.ib = b;
                ln.ib_full = true;
                pos += 1;
                served += 1;
                changed = true;
            }
            if ln.sym_full {
                slots |= bit;
                out[i * target + ln.written] = ln.sym;
                ln.written += 1;
                ln.sym_full = false;
                changed = true;
            }
        }
        let mut active = 0u32;
        let mut finished = true;
        for (i, ln) in lanes.iter_mut().enumerate() {
            if !ln.stalled {
                changed |= ln.phase1(i)?;
            }
            if !(ln.done && !ln.sym_full && slots & (1 << i) == 0) {
                active |= 1 << i;
            }
            finished &= ln.done && !ln.sym_full;
        }
        if slots != 0 && slots & active == active {
            slots = 0;
            changed = true;
        }
        if finished {
            if let Some(lane) = lanes.iter().position(|l| !legal_end_state(l.final_state)) {
                return Err(Error::EndState { lane });
            }
            return Ok(pos);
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
