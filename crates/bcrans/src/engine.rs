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
mod lanes;
mod plain;

use crate::{Path, error::Error, model::ModelSet};

use lanes::{Lanes, Stop};

/// What the lanes are run in once they are in step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Plain,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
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

/// The level a path runs at on this CPU: a path the CPU lacks runs plain.
#[cfg(target_arch = "x86_64")]
fn level_of(path: Path) -> Level {
    match path {
        Path::Avx2 if has_avx2() => Level::Avx2,
        Path::Avx512 if has_avx512() => Level::Avx512,
        Path::Best if has_avx512() => Level::Avx512,
        Path::Best if has_avx2() => Level::Avx2,
        _ => Level::Plain,
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn level_of(_: Path) -> Level {
    Level::Plain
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
    level: Level,
}

impl<'a> Machine<'a> {
    /// Lanes that have read nothing, with `target` symbols to produce.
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

    /// The kernel of the machine's level on its lanes.
    fn kernel(&self, lanes: &mut Lanes, rec: &mut [u8]) -> Stop {
        match self.level {
            // SAFETY: the level is only Avx512 where the CPU has what the
            // kernel enables.
            #[cfg(target_arch = "x86_64")]
            Level::Avx512 => unsafe { avx512::run(lanes, &self.rows, self.stream, rec) },
            // SAFETY: as above, for AVX2 and POPCNT.
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => unsafe { avx2::run(lanes, &self.rows, self.stream, rec) },
            Level::Plain => plain::run(lanes, self, rec),
        }
    }

    /// Makes the constants of lane `j`'s model the kernels'.
    #[cfg(target_arch = "x86_64")]
    fn set_row(&mut self, j: usize) {
        let model = self.model.0[j];
        self.rows
            .set(j, model, &self.models.segments[model as usize]);
    }

    /// What the last clock of a kernel left to do on its lanes.
    fn events(&mut self, lanes: &mut Lanes, events: u16) -> Result<(), Error> {
        let mut rest = events;
        while rest != 0 {
            self.event(lanes, rest.trailing_zeros() as usize)?;
            rest &= rest - 1;
        }
        Ok(())
    }

    /// Lane `j` holds a byte of its header, has read its payload or has run
    /// its state down: what phase 1 of a clock does then.
    fn event(&mut self, l: &mut Lanes, j: usize) -> Result<(), Error> {
        let bit = 1u16 << j;
        if l.headers & bit != 0 {
            self.ib.0[j] = u32::from(l.ib[j]);
            l.ib[j] = 0;
            l.ibf &= !bit;
            self.header(j);
            if self.ctrl.0[j] == PROC {
                l.headers &= !bit;
                l.begin_payload(j, self.in_rem.0[j]);
                #[cfg(target_arch = "x86_64")]
                self.set_row(j);
            }
            return Ok(());
        }
        if l.more_payload(j) {
            return Ok(());
        }
        // A lane that made a symbol in the clock did so from a state above
        // the floor, which the update has changed since.
        let made = l.symf & bit != 0;
        self.x1.0[j] = if made { u32::MAX } else { l.state(j) };
        self.in_rem.0[j] = 0;
        self.out_rem.0[j] = 1;
        self.transition(j)?;
        l.in_payload &= !bit;
        l.draining &= !bit;
        if self.ctrl.0[j] == DRAIN {
            l.draining |= bit;
        } else {
            l.headers |= bit;
            l.set_state(j, self.x1.0[j]);
        }
        Ok(())
    }

    /// Runs the kernel until it halts, or `events` times. Returns the clocks run.
    #[cfg(test)]
    fn burst(&mut self, rec: &mut [u8], events: usize) -> Result<usize, Error> {
        let Some(mut lanes) = Lanes::enter(self) else {
            return Ok(0);
        };
        let mut ran = 0;
        for _ in 0..events {
            let stop = self.kernel(&mut lanes, rec);
            ran += stop.ran;
            if stop.halted {
                break;
            }
            self.events(&mut lanes, stop.events)?;
        }
        lanes.leave(self);
        Ok(ran)
    }

    /// The element the lanes are on: lanes whose slot is full have written it.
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
            HDR0 | HDR1 | HDR2 => {
                if self.ibf.0[j] == 0 {
                    return Ok(false);
                }
                self.header(j);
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

    /// Lane `j`, in its header, reads the byte it holds.
    fn header(&mut self, j: usize) {
        let b = self.ib.0[j];
        self.ibf.0[j] = 0;
        match self.ctrl.0[j] {
            HDR0 => {
                self.in_rem.0[j] = 0;
                self.ctrl.0[j] = HDR1;
                self.q[j] = b as u8 & 15;
                self.hdr3[j] = b & 0x20 != 0;
                self.flush[j] = b & 0x10 != 0;
                // A lane's alphabet has at least 4 bits, the narrowing takes at most 3.
                self.eab[j] = self.alphabet_bits[j] - (b as u8 >> 6);
            }
            HDR1 => {
                self.model.0[j] = u32::from(self.eab[j]) * 16 + u32::from(self.q[j]);
                if self.hdr3[j] {
                    self.in_rem.0[j] = b;
                    self.ctrl.0[j] = HDR2;
                } else {
                    self.in_rem.0[j] = b + 1;
                    self.ctrl.0[j] = PROC;
                }
            }
            _ => {
                self.in_rem.0[j] = (b << 8 | (self.in_rem.0[j] & 0xFF)) + 257;
                self.ctrl.0[j] = PROC;
            }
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
    /// The lanes, while they are a kernel's.
    lanes: Option<Lanes>,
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
            lanes: None,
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

    /// The clocks of the machine that bring the lanes to where a kernel can
    /// take them over; `false` if the job is done first.
    fn ready(&mut self) -> bool {
        while self.lanes.is_none() && self.result.is_none() {
            self.lanes = Lanes::enter(&mut self.m);
            if self.lanes.is_none() {
                self.clock();
            }
        }
        self.result.is_none()
    }

    /// What the kernel of a pair takes of a job that is ready.
    #[cfg(target_arch = "x86_64")]
    fn side(&mut self) -> avx512::Side<'_> {
        avx512::Side {
            lanes: self.lanes.as_mut().expect("a job that is ready"),
            rows: &self.m.rows,
            stream: self.m.stream,
            rec: &mut self.rec[..self.target * 16],
        }
    }

    /// Runs the job to its end.
    fn run(&mut self) {
        while self.ready() {
            let lanes = self.lanes.as_mut().expect("a job that is ready");
            let stop = self.m.kernel(lanes, &mut self.rec[..self.target * 16]);
            self.after(stop);
        }
    }

    /// What a kernel that stopped leaves to do.
    fn after(&mut self, stop: Stop) {
        if stop.ran > 0 {
            self.quiet = 0;
        }
        let lanes = self.lanes.as_mut().expect("the lanes a kernel ran");
        if let Err(e) = self.m.events(lanes, stop.events) {
            self.result = Some(Err(e));
        } else if stop.halted {
            lanes.leave(&mut self.m);
            self.lanes = None;
            self.clock();
        }
    }

    /// A clock of the machine, and what tells a chunk that is done or stuck.
    fn clock(&mut self) {
        let m = &mut self.m;
        match m.clock(&mut self.rec[..self.target * 16]) {
            Err(e) => self.result = Some(Err(e)),
            Ok(_) if m.finished() => {
                let illegal = (0..m.n).find(|&j| !legal_end_state(m.final_state[j]));
                self.result = Some(match illegal {
                    Some(lane) => Err(Error::EndState { lane }),
                    None => Ok(m.pos),
                });
            }
            Ok(true) => self.quiet = 0,
            Ok(false) => {
                self.quiet += 1;
                if self.quiet >= PATIENCE {
                    self.result = Some(Err(Error::Truncated));
                }
            }
        }
    }
}

/// Runs one or two jobs until one is finished: two in one loop where the CPU
/// has AVX-512, one after the other elsewhere.
pub(crate) fn step(a: &mut Job<'_>, b: Option<&mut Job<'_>>) {
    let Some(b) = b else {
        return a.run();
    };
    #[cfg(target_arch = "x86_64")]
    if a.m.level == Level::Avx512 && b.m.level == Level::Avx512 {
        while a.ready() & b.ready() {
            // SAFETY: the level Avx512 is only set where the CPU has what
            // the kernel enables.
            let [stop_a, stop_b] = unsafe { avx512::run_pair(a.side(), b.side()) };
            a.after(stop_a);
            b.after(stop_b);
        }
        return;
    }
    a.run();
    b.run();
}

#[cfg(test)]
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

    /// What lane `j` goes on from: its state with the update of a symbol that
    /// waits, and its input buffer.
    fn settled(m: &Machine<'_>, j: usize) -> (u32, u32) {
        let x = m.x1.0[j];
        (
            if m.symf.0[j] != 0 {
                m.advance(j, x, m.sym.0[j])
            } else {
                x
            },
            m.ibf.0[j] & m.ib.0[j],
        )
    }

    /// The same lanes, and the same symbols handed over: what a record has
    /// past those is the kernels' to write on.
    fn assert_same(what: &str, a: (&Machine<'_>, &[u8]), b: (&Machine<'_>, &[u8])) {
        let ((m, rec), (v, vector_rec)) = (a, b);
        let n = m.n;
        for (name, a, b) in [
            ("ctrl", &m.ctrl, &v.ctrl),
            ("ibf", &m.ibf, &v.ibf),
            ("symf", &m.symf, &v.symf),
            ("in_rem", &m.in_rem, &v.in_rem),
            ("out_rem", &m.out_rem, &v.out_rem),
            ("model", &m.model, &v.model),
            ("written", &m.written, &v.written),
        ] {
            assert_eq!(a.0[..n], b.0[..n], "{what}: {name}");
        }
        for j in 0..n {
            assert_eq!(settled(m, j), settled(v, j), "{what}: lane {j}");
            let waits = m.symf.0[j] != 0;
            assert!(!waits || m.sym.0[j] == v.sym.0[j], "{what}: symbol {j}");
        }
        let flags = |m: &Machine<'_>| (m.hdr3, m.flush, m.q, m.eab, m.done, m.final_state);
        assert_eq!(flags(m), flags(v), "{what}: header and end");
        assert_eq!((m.slots, m.pos), (v.slots, v.pos), "{what}: slots");
        let e = m.element();
        assert_eq!(rec[..e * 16], vector_rec[..e * 16], "{what}: records");
        for j in (0..n).filter(|&j| m.slots >> j & 1 != 0) {
            assert_eq!(rec[e * 16 + j], vector_rec[e * 16 + j], "{what}: slot {j}");
        }
    }

    /// The clocks of the kernels and the machine's, from the same arbitrary
    /// state of lanes in their headers, in their payloads or running down,
    /// must end in the same state with the same records.
    #[test]
    fn the_kernels_step_like_the_machine() {
        for path in [Path::Scalar, Path::Avx2, Path::Avx512] {
            if path.supported() {
                kernel_steps_like_the_machine_on(path);
            }
        }
    }

    fn kernel_steps_like_the_machine_on(path: Path) {
        let models = sample_set();
        let mut r = Rng(0x9E37_79B9_7F4A_7C15);
        let (mut events, mut failed, mut declined, mut slot_zero, mut borrows) = (0, 0, 0, 0, 0);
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
            let draining = r.below(3);
            let headers = r.below(4) == 0;
            let symbols = [3, 4, 50, 170][r.below(4) as usize];
            for j in 0..n {
                let drain = draining == 2 || (draining == 1 && r.below(4) == 0);
                m.ctrl.0[j] = match r.below(3) {
                    _ if headers && r.below(3) == 0 => [HDR0, HDR1, HDR2][r.below(3) as usize],
                    _ if drain => DRAIN,
                    _ => PROC,
                };
                let payload = m.ctrl.0[j] == PROC;
                m.eab[j] = bits[j] - r.below(4) as u8;
                m.q[j] = r.below(16) as u8;
                m.hdr3[j] = r.below(2) == 0;
                m.flush[j] = r.below(5) == 0;
                m.x1.0[j] = edge_state(&mut r);
                if drain && m.x1.0[j] <= L && r.below(4) != 0 {
                    m.x1.0[j] = L + 1 + r.below(1 << 20);
                }
                m.ibf.0[j] = if payload {
                    r.mask(if crowded == 0 { 8 } else { 2 })
                } else {
                    0
                };
                m.ib.0[j] = r.next() & 0xFF;
                let spread = if r.below(3) == 0 { 3 } else { 1000 };
                m.in_rem.0[j] = match m.ctrl.0[j] {
                    PROC => 1 + r.below(spread),
                    HDR2 => r.below(256),
                    _ => 0,
                };
                m.model.0[j] = u32::from(bits[j] - r.below(4) as u8) * 16 + r.below(16);
                // On the slot 0, also a product whose low half is zero: the
                // -1 of its update borrows from the high one.
                if m.x1.0[j] & 0xFFFF == 0 && m.x1.0[j] > L && r.below(2) == 0 {
                    let freq = models
                        .advance(m.model.0[j] as usize, 1 << 16, 0)
                        .wrapping_add(1);
                    let step = 0x1_0000u32 >> freq.trailing_zeros().min(16);
                    let high = (0x101u32.next_multiple_of(step)) + step * r.below(4);
                    if high <= 0xFFFF {
                        m.x1.0[j] = high << 16;
                        borrows += usize::from(m.x1.0[j].wrapping_mul(freq) == 0);
                    }
                }
                // The symbol that waits is the one of the state, which is above
                // the floor; a lane begins a header with none.
                let holds = m.x1.0[j] > L && (payload || m.ctrl.0[j] == DRAIN);
                m.symf.0[j] = if holds { r.mask(2) } else { 0 };
                m.sym.0[j] = u32::from(models.inverse(m.model.0[j] as usize, m.x1.0[j]));
                slot_zero += usize::from(m.symf.0[j] != 0 && m.x1.0[j] & 0xFFFF == 0);
                let slot = r.below(3) == 0;
                m.slots |= u32::from(slot) << j;
                m.written.0[j] = (elem + usize::from(slot)) as u32;
                let made = u32::from(slot) + u32::from(m.symf.0[j] != 0);
                m.out_rem.0[j] = symbols + r.below(2) * r.below(20) - made;
                if slot {
                    rec[elem * 16 + j] = 1 + r.below(255) as u8;
                }
            }
            if m.slots.count_ones() as usize == n {
                m.slots &= !1;
                m.written.0[0] -= 1;
            }
            let mut vector_rec = rec.clone();
            let mut v = clone_machine(&m, path);
            let what = format!("{path:?} round {round} {mode:?}");
            let ctrl = m.ctrl.0;
            let Ok(ran) = v.burst(&mut vector_rec, 1 + r.below(12) as usize) else {
                // A lane that ended with a state it may not end in: the
                // machine refuses it too, within the run.
                failed += 1;
                assert!(
                    (0..2000).any(|_| m.clock(&mut rec).is_err()),
                    "{what}: the machine accepts what the kernel refuses"
                );
                continue;
            };
            declined += usize::from(ran == 0);
            events += usize::from(v.ctrl.0 != ctrl);
            for _ in 0..ran {
                m.clock(&mut rec).expect("a clock the kernel ran");
            }
            assert_same(
                &format!("{what} after {ran}"),
                (&m, &rec),
                (&v, &vector_rec),
            );
        }
        // The cases that matter did come up.
        assert!(
            cfg!(miri)
                || (events > 2000
                    && failed > 20
                    && declined < rounds / 2
                    && slot_zero > 100
                    && borrows > 100),
            "events {events}, failed {failed}, declined {declined}, slot 0 {slot_zero}, borrows {borrows}"
        );
    }

    /// Payloads longer than a kernel counts run on across its stops.
    #[test]
    fn long_payloads_run_on_like_the_machine() {
        for path in [Path::Scalar, Path::Avx2, Path::Avx512] {
            if !path.supported() {
                continue;
            }
            let models = sample_set();
            let mut r = Rng(0x1234_5678_9ABC_DEF1);
            let bits = Mode::Bc1.alphabet_bits();
            let n = bits.len();
            let bytes = if cfg!(miri) { 20_000 } else { 400_000 };
            let stream: Vec<u8> = (0..bytes).map(|_| r.next() as u8).collect();
            let target = 150_000;
            let mut m = Machine::new(&models, bits, target, &stream, Path::Scalar);
            let mut rec = vec![0u8; target * 16];
            for j in 0..n {
                m.ctrl.0[j] = PROC;
                m.x1.0[j] = L + 1 + r.below(1 << 24);
                m.in_rem.0[j] = [2_000_000, 80_000][j % 2];
                m.model.0[j] = u32::from(bits[j]) * 16 + r.below(16);
            }
            let mut v = clone_machine(&m, path);
            let mut vector_rec = rec.clone();
            let ran = v.burst(&mut vector_rec, usize::MAX).expect("a burst");
            for _ in 0..ran {
                m.clock(&mut rec).expect("a clock the kernel ran");
            }
            assert_same(&format!("{path:?}"), (&m, &rec), (&v, &vector_rec));
            assert!(
                v.pos + 2 * FEED_WINDOW > stream.len()
                    && 2_000_000 - m.in_rem.0[0] > 4 * lanes::COUNT_MAX,
                "{path:?}: the run was too short: {} of {}",
                v.pos,
                stream.len()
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
