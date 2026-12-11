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

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "x86_64")]
mod lanes;

use crate::{Path, error::Error, model::ModelSet};

#[cfg(target_arch = "x86_64")]
use lanes::Lanes;

/// What a machine has moved: position, slots, and the sums of the counters.
#[cfg(target_arch = "x86_64")]
type Progress = (usize, u32, u32, u32, u32);

/// How far the lanes are run in vector registers.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Scalar,
    Avx2,
    Avx512,
}

/// Whether the CPU has the registers of a path.
pub(crate) fn supported(path: Path) -> bool {
    match path {
        Path::Best | Path::Scalar => true,
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 => has_avx2(),
        #[cfg(target_arch = "x86_64")]
        Path::Avx512 => has_avx512(),
        #[cfg(not(target_arch = "x86_64"))]
        Path::Avx2 | Path::Avx512 => false,
    }
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt")
}

#[cfg(target_arch = "x86_64")]
fn has_avx512() -> bool {
    has_avx2()
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vbmi2")
}

/// The level a path runs at on this CPU: a path the CPU lacks runs scalar.
#[cfg(target_arch = "x86_64")]
fn level_of(path: Path) -> Level {
    match path {
        Path::Scalar => Level::Scalar,
        Path::Avx2 if has_avx2() => Level::Avx2,
        Path::Avx512 if has_avx512() => Level::Avx512,
        Path::Best if has_avx512() => Level::Avx512,
        Path::Best if has_avx2() => Level::Avx2,
        _ => Level::Scalar,
    }
}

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
    /// The constants of the lanes' models, for the vector kernels, and the
    /// kernel to run.
    #[cfg(target_arch = "x86_64")]
    rows: Box<lanes::Rows>,
    #[cfg(target_arch = "x86_64")]
    level: Level,
}

impl<'a> Machine<'a> {
    /// Lanes that have read nothing, with `target` symbols to produce.
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
    fn new(
        models: &'a ModelSet,
        alphabet_bits: &'a [u8],
        target: usize,
        stream: &'a [u8],
        path: Path,
    ) -> Machine<'a> {
        let row = |v: u32| Row([v; MAX_LANES]);
        Machine {
            n: alphabet_bits.len(),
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
            #[cfg(target_arch = "x86_64")]
            rows: lanes::Rows::new(),
            #[cfg(target_arch = "x86_64")]
            level: level_of(path),
        }
    }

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
        for j in 0..self.n {
            if stalled >> j & 1 == 0 {
                changed |= self.phase1(j)?;
            }
        }
        changed |= self.release();
        Ok(changed)
    }

    /// The end of a clock: once every lane that is still active holds a
    /// symbol, the slots are released together. Tells whether they were.
    fn release(&mut self) -> bool {
        let active = (0..self.n)
            .filter(|&j| !(self.done[j] && self.symf.0[j] == 0 && self.slots >> j & 1 == 0))
            .fold(0u32, |set, j| set | 1 << j);
        let released = self.slots != 0 && self.slots & active == active;
        if released {
            self.slots = 0;
        }
        released
    }

    /// Whether the vector kernel may take over: every lane is in PROC, with
    /// payload to read, or in DRAIN.
    #[cfg(target_arch = "x86_64")]
    fn burst_ready(&self) -> bool {
        let lanes = self.ctrl.0[..self.n].iter().zip(&self.in_rem.0);
        lanes.into_iter().all(|(&ctrl, &in_rem)| match ctrl {
            PROC => in_rem > 0,
            DRAIN => true,
            _ => false,
        })
    }

    /// The lanes' hand-over to a vector kernel, if they are fit for one: the
    /// lanes, and what the machine had moved before.
    #[cfg(target_arch = "x86_64")]
    fn burst_begin(&mut self, rec: &[u8]) -> Option<(Lanes, Progress)> {
        if self.level == Level::Scalar || !self.burst_ready() {
            return None;
        }
        let before = self.progress();
        Lanes::enter(self, rec).map(|lanes| (lanes, before))
    }

    #[cfg(target_arch = "x86_64")]
    fn progress(&self) -> Progress {
        let sum = |r: &Row| r.0[..self.n].iter().fold(0u32, |a, &v| a.wrapping_add(v));
        (
            self.pos,
            self.slots,
            sum(&self.in_rem),
            sum(&self.out_rem),
            sum(&self.written),
        )
    }

    /// The kernel of the machine's level on its lanes.
    #[cfg(target_arch = "x86_64")]
    fn kernel(&self, lanes: &mut Lanes, rec: &mut [u8]) -> (usize, u32) {
        match self.level {
            // SAFETY: the level is only Avx512 where the CPU has what the
            // kernel enables, and the lanes are in PROC or DRAIN.
            Level::Avx512 => unsafe { avx512::run(lanes, &self.rows, self.stream, rec) },
            // SAFETY: as above, for AVX2 and POPCNT.
            _ => unsafe { avx2::run(lanes, &self.rows, self.stream, rec) },
        }
    }

    /// Takes the lanes back from a kernel that ran `ran` clocks, and does
    /// the end of the last clock as the scalar clock does. Returns the clocks
    /// run, and whether the lanes moved at all: lanes that cannot move are
    /// stuck.
    #[cfg(target_arch = "x86_64")]
    fn burst_end(
        &mut self,
        lanes: Lanes,
        before: Progress,
        (ran, ended): (usize, u32),
        rec: &mut [u8],
    ) -> Result<(usize, bool), Error> {
        lanes.leave(self, rec);
        if ended != 0 {
            // A lane that has read its last byte, or whose state has run
            // down, ends its fragment, or itself.
            for j in (0..self.n).filter(|&j| ended >> j & 1 != 0) {
                self.transition(j)?;
            }
            self.release();
        }
        Ok((ran, ended != 0 || self.progress() != before))
    }

    /// Runs the vector kernel for as long as it may.
    #[cfg(all(test, target_arch = "x86_64"))]
    fn burst(&mut self, rec: &mut [u8]) -> Result<(usize, bool), Error> {
        let Some((mut lanes, before)) = self.burst_begin(rec) else {
            return Ok((0, false));
        };
        let ran = self.kernel(&mut lanes, rec);
        self.burst_end(lanes, before, ran, rec)
    }

    /// The element the lanes are on: lanes whose slot is full have written it.
    #[cfg(target_arch = "x86_64")]
    fn element(&self) -> usize {
        self.written.0[0] as usize - (self.slots & 1) as usize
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

/// A chunk on its way to its records: `alphabet_bits.len()` lanes of `target`
/// symbols each, from `stream` into `rec`, `target` records of 16 bytes.
///
/// On a path with vector registers the lanes run in them wherever they are in
/// step; the result is the same on every path.
pub(crate) struct Job<'a> {
    m: Machine<'a>,
    rec: Vec<u8>,
    target: usize,
    quiet: u32,
    result: Option<Result<usize, Error>>,
}

impl<'a> Job<'a> {
    /// `rec` is the working memory of the job, `target * 16` bytes at least.
    pub(crate) fn new(
        models: &'a ModelSet,
        alphabet_bits: &'a [u8],
        target: usize,
        stream: &'a [u8],
        rec: Vec<u8>,
        path: Path,
    ) -> Job<'a> {
        let n = alphabet_bits.len();
        assert!(
            (1..=MAX_LANES).contains(&n) && rec.len() >= target * 16,
            "lanes and records disagree"
        );
        // A model is chosen by the alphabet less what a header narrows: it
        // must stay among the 128 the tables hold.
        assert!(
            alphabet_bits.iter().all(|&b| (3..=7).contains(&b)),
            "alphabets of 3 to 7 bits"
        );
        Job {
            m: Machine::new(models, alphabet_bits, target, stream, path),
            rec,
            target,
            quiet: 0,
            result: None,
        }
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.result.is_some()
    }

    /// The bytes of the stream the lanes consumed, or what stopped them, and
    /// the working memory, whose first `target` records are the symbols.
    pub(crate) fn into_parts(self) -> (Result<usize, Error>, Vec<u8>) {
        (self.result.expect("a finished job"), self.rec)
    }

    /// The scalar clocks that bring the lanes to where a vector kernel can
    /// take them over, and the lanes handed over; `None` if the job is done
    /// first, or has no kernel.
    #[cfg(target_arch = "x86_64")]
    fn ready(&mut self) -> Option<(Lanes, Progress)> {
        loop {
            if self.result.is_some() {
                return None;
            }
            if let Some(taken) = self.m.burst_begin(&self.rec[..self.target * 16]) {
                return Some(taken);
            }
            self.scalar(Ok((0, false)));
        }
    }

    /// The scalar clock that follows a burst, and what tells a chunk that is
    /// done or stuck.
    fn scalar(&mut self, burst: Result<(usize, bool), Error>) {
        let result = self.scalar_clock(burst);
        if let Some(r) = result {
            self.result = Some(r);
        }
    }

    fn scalar_clock(
        &mut self,
        burst: Result<(usize, bool), Error>,
    ) -> Option<Result<usize, Error>> {
        let (ran, moved) = match burst {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        };
        if moved {
            self.quiet = 0;
        } else if ran > 0 {
            self.quiet += 1;
        }
        let rec = &mut self.rec[..self.target * 16];
        let changed = match self.m.clock(rec) {
            Ok(c) => c,
            Err(e) => return Some(Err(e)),
        };
        if self.m.finished() {
            return Some(
                match (0..self.m.n).find(|&j| !legal_end_state(self.m.final_state[j])) {
                    Some(lane) => Err(Error::EndState { lane }),
                    None => Ok(self.m.pos),
                },
            );
        }
        if changed {
            self.quiet = 0;
        } else {
            self.quiet += 1;
            if self.quiet >= PATIENCE {
                return Some(Err(Error::Truncated));
            }
        }
        None
    }
}

/// A round for one or two jobs that are not finished: the scalar clocks that
/// bring each one's lanes in step, a burst of the vector kernel (two chunks
/// in one loop where there are two and the CPU has AVX-512), and a scalar
/// clock of each.
pub(crate) fn step(a: &mut Job<'_>, b: Option<&mut Job<'_>>) {
    #[cfg(target_arch = "x86_64")]
    {
        let mut b = b;
        let ta = a.ready();
        let tb = b.as_deref_mut().and_then(Job::ready);
        let rec_a = &mut a.rec[..a.target * 16];
        match (ta, tb, b) {
            (Some((mut la, before_a)), Some((mut lb, before_b)), Some(b))
                if a.m.level == Level::Avx512 && b.m.level == Level::Avx512 =>
            {
                let rec_b = &mut b.rec[..b.target * 16];
                // SAFETY: both jobs are at the level Avx512, which is only set
                // where the CPU has what the kernel enables, and the lanes are
                // in PROC or DRAIN.
                let [ran_a, ran_b] = unsafe {
                    avx512::run_pair(
                        avx512::Side {
                            lanes: &mut la,
                            rows: &a.m.rows,
                            stream: a.m.stream,
                            rec: rec_a,
                        },
                        avx512::Side {
                            lanes: &mut lb,
                            rows: &b.m.rows,
                            stream: b.m.stream,
                            rec: rec_b,
                        },
                    )
                };
                let (ra, rb) = (
                    a.m.burst_end(la, before_a, ran_a, rec_a),
                    b.m.burst_end(lb, before_b, ran_b, rec_b),
                );
                a.scalar(ra);
                b.scalar(rb);
            }
            (ta, tb, b) => {
                let ra = ta.map(|(mut lanes, before)| {
                    let ran = a.m.kernel(&mut lanes, rec_a);
                    a.m.burst_end(lanes, before, ran, rec_a)
                });
                if let Some(ra) = ra {
                    a.scalar(ra);
                }
                if let (Some(b), Some((mut lanes, before))) = (b, tb) {
                    let rec_b = &mut b.rec[..b.target * 16];
                    let ran = b.m.kernel(&mut lanes, rec_b);
                    let rb = b.m.burst_end(lanes, before, ran, rec_b);
                    b.scalar(rb);
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        // No vector kernels: the clocks of each job, to the end.
        while !a.is_finished() {
            a.scalar(Ok((0, false)));
        }
        if let Some(b) = b {
            while !b.is_finished() {
                b.scalar(Ok((0, false)));
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::{format::Mode, model::sample_set};

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as u32
        }

        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }

        fn mask(&mut self, odds: u32) -> u32 {
            if self.below(odds) == 0 { u32::MAX } else { 0 }
        }
    }

    /// States that sit on the edges of the comparisons.
    fn edge_state(r: &mut Rng) -> u32 {
        match r.below(9) {
            0 => L - 1,
            1 => L,
            2 => L + 1,
            3 => r.next() % 4,
            4 => u32::MAX - r.below(3),
            5 => L - 1 - r.below(300),
            6 => (L >> 8) + r.below(3),
            7 => (0x101 + r.below(300)) << 16 | r.below(3),
            _ => r.next() << 8 ^ r.next(),
        }
    }

    /// The vector clocks and the scalar ones, from the same arbitrary state
    /// of lanes that are in the middle of their payloads or running down,
    /// must end in the same state with the same records.
    #[test]
    fn the_vector_clocks_step_like_the_scalar_ones() {
        for path in [Path::Avx2, Path::Avx512] {
            if path.supported() {
                vector_clocks_step_like_scalar_ones_on(path);
            }
        }
    }

    fn vector_clocks_step_like_scalar_ones_on(path: Path) {
        let models = sample_set();
        let mut r = Rng(0x9E37_79B9_7F4A_7C15);
        let (mut ended, mut failed, mut declined, mut stopped) = (0, 0, 0, 0);
        // Miri runs a few hundred times slower: a few rounds of the same kinds.
        let rounds = if cfg!(miri) { 60 } else { 6000 };
        for round in 0..rounds {
            let mode = [Mode::Bc1, Mode::Bc3, Mode::Bc4, Mode::Bc5, Mode::Bc7][round % 5];
            let bits = mode.alphabet_bits();
            let n = bits.len();
            let elem = r.below(5) as usize;
            let target = elem + 200;
            let stream: Vec<u8> = (0..16 + 8 * 60 + r.below(5) as usize)
                .map(|_| r.next() as u8)
                .collect();
            let mut m = Machine::new(&models, bits, target, &stream, Path::Scalar);
            let mut rec = vec![0u8; target * 16];
            let crowded = r.below(3);
            let mixed = r.below(4) == 0;
            let draining = r.below(3);
            for j in 0..n {
                let drain = draining == 2 || (draining == 1 && r.below(4) == 0);
                m.ctrl.0[j] = if drain { DRAIN } else { PROC };
                m.flush[j] = r.below(5) == 0;
                m.x1.0[j] = edge_state(&mut r);
                if drain && m.x1.0[j] <= L && r.below(4) != 0 {
                    m.x1.0[j] = L + 1 + r.below(1 << 20);
                }
                m.ibf.0[j] = r.mask(if crowded == 0 { 8 } else { 2 });
                m.ib.0[j] = r.next() & 0xFF;
                m.symf.0[j] = r.mask(2);
                let spread = if r.below(3) == 0 { 3 } else { 1000 };
                m.in_rem.0[j] = if drain { 0 } else { 2 + r.below(spread) };
                m.out_rem.0[j] = [0, 1, 2, r.below(50), 1000, 70_000][r.below(6) as usize];
                m.model.0[j] = (u32::from(bits[j]) - 3 + r.below(4).min(u32::from(bits[j]) - 3))
                    * 16
                    + r.below(16);
                // The symbol that waits to update the state is the one the
                // state holds, but in some rounds any symbol.
                m.sym.0[j] = if mixed {
                    r.below(1 << bits[j].min(8))
                } else {
                    u32::from(models.inverse(m.model.0[j] as usize, m.x1.0[j]))
                };
                // The slot 0 is the scalar clock's: nothing waits to update from it.
                let c = models.fw[(m.model.0[j] as usize) << 8 | m.sym.0[j] as usize] & 0xFFFF;
                if !mixed && (m.x1.0[j] & 0xFFFF) < c {
                    m.symf.0[j] = 0;
                }
                let slot = m.symf.0[j] != 0 && r.below(3) == 0;
                m.slots |= u32::from(slot) << j;
                m.written.0[j] = (elem + usize::from(slot)) as u32;
                if slot {
                    rec[elem * 16 + j] = 1 + r.below(255) as u8;
                }
            }
            let mut vector_rec = rec.clone();
            let mut v = clone_machine(&m, path);
            if !v.burst_ready() {
                continue;
            }
            let what = format!("{path:?} round {round} {mode:?}");
            let ctrl_before = m.ctrl.0;
            let Ok((ran, _)) = v.burst(&mut vector_rec) else {
                // A lane that ended with a state it may not end in: the
                // scalar clocks refuse it too, within the run.
                failed += 1;
                assert!(
                    (0..200).any(|_| m.clock(&mut rec).is_err()),
                    "{what}: the scalar clocks accept what the vector ones refuse"
                );
                continue;
            };
            if ran == 0 {
                // Declined, or stopped at the slot 0: nothing happened.
                declined += 1;
                assert_eq!(m.x1.0, v.x1.0, "{what}: a declined run moves nothing");
                assert_eq!(rec, vector_rec, "{what}: a declined run writes nothing");
                continue;
            }
            stopped += usize::from(v.ctrl.0[..n] == ctrl_before[..n]);
            ended += usize::from(v.ctrl.0[..n] != ctrl_before[..n]);
            for _ in 0..ran {
                m.clock(&mut rec).expect("a clock the vector ones ran");
            }
            for (name, a, b) in [
                ("ctrl", &m.ctrl, &v.ctrl),
                ("x1", &m.x1, &v.x1),
                ("ib", &m.ib, &v.ib),
                ("ibf", &m.ibf, &v.ibf),
                ("sym", &m.sym, &v.sym),
                ("symf", &m.symf, &v.symf),
                ("in_rem", &m.in_rem, &v.in_rem),
                ("out_rem", &m.out_rem, &v.out_rem),
            ] {
                assert_eq!(a.0[..n], b.0[..n], "{what} after {ran}: {name}");
            }
            assert_eq!(m.written.0[..n], v.written.0[..n], "{what}: written");
            assert_eq!(m.done[..n], v.done[..n], "{what}: done");
            assert_eq!(
                m.final_state[..n],
                v.final_state[..n],
                "{what}: final states"
            );
            assert_eq!(m.flush[..n], v.flush[..n], "{what}: flush");
            assert_eq!(
                (m.slots, m.pos),
                (v.slots, v.pos),
                "{what}: slots and position"
            );
            assert_eq!(rec, vector_rec, "{what}: records");
        }
        // The cases that matter did come up.
        assert!(
            cfg!(miri) || (ended > 200 && failed > 20 && stopped > 200 && declined < 3000),
            "ended {ended}, failed {failed}, stopped {stopped}, declined {declined}"
        );
    }

    /// Counters the kernel counts only so far: lanes with more payload, and
    /// more symbols to make, than it counts run on across its stops.
    #[test]
    fn lanes_with_long_counters_run_on_like_the_scalar_clocks() {
        for path in [Path::Avx2, Path::Avx512] {
            if !path.supported() {
                continue;
            }
            let models = sample_set();
            let mut r = Rng(0x1234_5678_9ABC_DEF1);
            let bits = Mode::Bc1.alphabet_bits();
            let n = bits.len();
            // Miri: a shorter stream, the same target, which the run does not reach.
            let bytes = if cfg!(miri) { 40_000 } else { 1_000_000 };
            let stream: Vec<u8> = (0..bytes).map(|_| r.next() as u8).collect();
            let target = 150_000;
            let c = lanes::COUNT_MAX;
            let mut m = Machine::new(&models, bits, target, &stream, Path::Scalar);
            let mut rec = vec![0u8; target * 16];
            for j in 0..n {
                m.ctrl.0[j] = PROC;
                m.x1.0[j] = L + 1 + r.below(1 << 24);
                // Counters the kernel counts out many times over, a lane's own or
                // the clamp's.
                m.in_rem.0[j] = [20_000, 80_000, 2_000_000][j % 3];
                m.out_rem.0[j] = [1_000_000_000, 30_000][j % 2];
                m.model.0[j] = (u32::from(bits[j]) - 3) * 16 + r.below(16);
            }
            let mut v = clone_machine(&m, path);
            let mut vector_rec = rec.clone();
            let (mut stops, mut still) = (0, 0);
            while v.pos + 2 * FEED_WINDOW <= stream.len() && stops < 300_000 && still < 100 {
                let before = (v.pos, v.slots);
                let (ran, _) = v.burst(&mut vector_rec).expect("a burst");
                for _ in 0..ran {
                    m.clock(&mut rec).expect("a clock the vector ones ran");
                }
                stops += 1;
                if ran == 0 || stops % 2 == 0 {
                    // The clock the kernel left to the scalar code.
                    m.clock(&mut rec).expect("a clock");
                    v.clock(&mut vector_rec).expect("a clock");
                }
                still = if (v.pos, v.slots) == before {
                    still + 1
                } else {
                    0
                };
                let at = format!("{path:?} stop {stops}");
                assert_eq!(m.x1.0[..n], v.x1.0[..n], "{at}: x1");
                assert_eq!(m.in_rem.0[..n], v.in_rem.0[..n], "{at}: in_rem");
                assert_eq!(m.out_rem.0[..n], v.out_rem.0[..n], "{at}: out_rem");
                assert_eq!(m.written.0[..n], v.written.0[..n], "{at}: written");
                assert_eq!((m.slots, m.pos), (v.slots, v.pos), "{at}: slots");
                assert_eq!(m.ctrl.0[..n], v.ctrl.0[..n], "{at}: ctrl");
            }
            assert_eq!(rec, vector_rec, "{path:?}: records");
            // The counters of both kinds ran past what the kernel counts.
            assert!(
                m.in_rem.0[0] < 20_000 - 4 * c && m.out_rem.0[0] < 1_000_000_000 - 4 * c,
                "{path:?}: the run was too short: {} {}",
                m.in_rem.0[0],
                m.out_rem.0[0]
            );
        }
    }

    fn clone_machine<'a>(m: &Machine<'a>, path: Path) -> Machine<'a> {
        let mut c = Machine::new(m.models, m.alphabet_bits, 0, m.stream, path);
        c.ctrl = m.ctrl;
        c.x0 = m.x0;
        c.x1 = m.x1;
        c.ib = m.ib;
        c.ibf = m.ibf;
        c.sym = m.sym;
        c.symf = m.symf;
        c.in_rem = m.in_rem;
        c.out_rem = m.out_rem;
        c.model = m.model;
        c.written = m.written;
        c.hdr3 = m.hdr3;
        c.flush = m.flush;
        c.q = m.q;
        c.eab = m.eab;
        c.done = m.done;
        c.final_state = m.final_state;
        c.slots = m.slots;
        c.pos = m.pos;
        c
    }
}
