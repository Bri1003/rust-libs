//! The entropy layer: the lanes of a chunk, each the `decoder` module of
//! Microsoft's silicon-rans reference design, sharing one byte stream, and the
//! symbols they decode written one record of 16 bytes an element (byte `l` of
//! the record of element `e` is lane `l`'s `e`-th symbol).
//!
//! The lanes step clock by clock as the hardware does. Beyond the single lane
//! the design has a feeder and a symbol vector, which the format's
//! specification gives as two rules:
//!
//! * the lanes that ask for a byte are served from the stream in lane order,
//!   at most eight a clock, and a lane that asks and is not served stalls for
//!   the clock;
//! * a lane hands a symbol to its slot of the vector only while the slot is
//!   empty, and the slots are released together once every lane that is still
//!   active holds a symbol.
//!
//! The hardware updates a lane's state when its symbol is handed over; here it
//! is updated in the clock that decodes the symbol. No lane looks at its state
//! in between, so the symbols are the same.
//!
//! Two functions step the lanes. [`Lanes::clock`] is the whole design, a lane
//! at a time, for the ends of a chunk. [`Lanes::run`] is the clock in vector
//! registers, for everything between: where each lane still has symbols to
//! make and the stream still has bytes to serve.

#[cfg(target_arch = "x86_64")]
mod avx512;
mod kernel;
mod plain;
mod registers;

pub(crate) use kernel::Width;

use crate::{
    error::Error,
    model::{Model, Models},
    simd::Level,
};

/// The lanes of `C` chunks, sixteen a chunk.
type Columns<const C: usize> = [[u16; 16]; C];

/// What the slots are XORed with where the compares are of signed numbers:
/// with the vector instructions before AVX-512.
const BIAS: u16 = 0x8000;

/// The lower bound of the state: it renormalises up to it a byte at a time.
const FLOOR: u32 = 1 << 24;

/// Bytes the feeder serves in one clock.
const FEED: usize = 8;

/// What a counter of payload bytes holds at most; the rest is dealt to it when
/// it is out. A small value in the tests makes every run go through that.
const COUNT_MAX: u32 = if cfg!(test) { 0x100 } else { 0xFFFF };

/// The constants of every lane's model, a lane a column, a row a segment (see
/// [`Model`]).
#[repr(C, align(64))]
struct Rows<const C: usize> {
    past: [Columns<C>; 8],
    base: [Columns<C>; 9],
    freq: [Columns<C>; 9],
    magic: [Columns<C>; 9],
}

/// The lanes of `C` chunks, side by side.
///
/// A set is a bit a lane, the lanes of chunk `c` from bit `16 * c`. A lane
/// is in exactly one of `headers`, `payload`, `draining` (its payload is
/// read and its state runs down to the floor) and `done`.
#[repr(C, align(64))]
pub(crate) struct Lanes<const C: usize> {
    /// The halves of the state, the update of the last symbol made.
    xh: Columns<C>,
    xl: Columns<C>,
    /// The byte of the input buffer, as the top byte; 0 where it is empty.
    ib: Columns<C>,
    /// The symbol that waits to be handed over.
    sym: Columns<C>,
    /// The bytes the payload has left, but for those in `Chunk::uncounted`.
    count: Columns<C>,
    rows: Rows<C>,
    /// The lanes whose input buffer is full, those that hold a symbol, and
    /// those whose slot of the symbol vector is full. A lane that the format or
    /// `C` does not have is in the last two, and so waits forever.
    fed: u32,
    holding: u32,
    slots: u32,
    /// The lanes of the format.
    valid: u32,
    headers: u32,
    payload: u32,
    draining: u32,
    done: u32,
    /// What the starts and the bases of the segments are XORed with in `rows`.
    bias: u16,
    chunks: [Chunk; C],
}

/// What a chunk has beside the columns of its lanes.
#[derive(Clone, Copy, Default)]
struct Chunk {
    /// Bytes of the stream served so far.
    pos: usize,
    /// The element the lanes are on, as an index into the records of the
    /// caller, and the one after the last.
    element: usize,
    end: usize,
    /// Symbol width of each lane, minus one.
    alphabets: [u8; 16],
    /// The model of each lane's fragment.
    model: [u8; 16],
    /// Bytes of its header a lane has read, and the low byte of a long length.
    read: [u8; 16],
    low: [u8; 16],
    /// Lanes whose header has three bytes, and whose state restarts after
    /// their fragment.
    long: u16,
    flush: u16,
    uncounted: [u32; 16],
}

/// Whether a lane may end in state `x`: the encoder drops up to two trailing
/// zero bytes of the final state.
fn legal_end_state(x: u32) -> bool {
    matches!(x, FLOOR | 0x1_0000 | 0x100)
}

impl<const C: usize> Lanes<C> {
    /// No chunk: every lane is done.
    pub(crate) fn new(level: Level) -> Lanes<C> {
        let none = [[0; 16]; C];
        Lanes {
            xh: none,
            xl: none,
            ib: none,
            sym: none,
            count: none,
            rows: Rows {
                past: [none; 8],
                base: [none; 9],
                freq: [none; 9],
                magic: [none; 9],
            },
            fed: 0,
            holding: !0 ^ !0 >> (32 - 16 * C),
            slots: !0 ^ !0 >> (32 - 16 * C),
            valid: !0 >> (32 - 16 * C),
            headers: 0,
            payload: 0,
            draining: 0,
            done: !0 >> (32 - 16 * C),
            bias: match level {
                #[cfg(target_arch = "x86_64")]
                Level::Avx512 => 0,
                Level::Portable => 0,
                _ => BIAS,
            },
            chunks: [Chunk::default(); C],
        }
    }

    /// Puts the lanes of a new chunk in place of chunk `c`: they have read
    /// nothing and have `elements` symbols each to make.
    pub(crate) fn start(&mut self, c: usize, alphabets: &[u8], elements: usize) {
        let half = 0xFFFF << (16 * c);
        let lanes = ((1u32 << alphabets.len()) - 1) << (16 * c);
        for set in [
            &mut self.fed,
            &mut self.holding,
            &mut self.slots,
            &mut self.payload,
            &mut self.draining,
            &mut self.done,
        ] {
            *set &= !half;
        }
        self.valid = self.valid & !half | lanes;
        self.headers = self.headers & !half | lanes;
        self.holding |= half & !lanes;
        self.slots |= half & !lanes;
        for columns in [&mut self.xh, &mut self.xl, &mut self.ib, &mut self.sym] {
            columns[c] = [0; 16];
        }
        self.count[c] = [1; 16];
        let mut chunk = Chunk {
            end: elements,
            ..Chunk::default()
        };
        chunk.alphabets[..alphabets.len()].copy_from_slice(alphabets);
        self.chunks[c] = chunk;
    }

    /// Takes chunk `c` away: its lanes are done, and no run stops for them.
    pub(crate) fn remove(&mut self, c: usize) {
        let half = 0xFFFF << (16 * c);
        for set in [
            &mut self.fed,
            &mut self.holding,
            &mut self.slots,
            &mut self.headers,
            &mut self.payload,
            &mut self.draining,
        ] {
            *set &= !half;
        }
        self.valid |= half;
        self.done |= half;
        self.chunks[c] = Chunk::default();
    }

    /// Bytes of its stream chunk `c` was served.
    pub(crate) fn served(&self, c: usize) -> usize {
        self.chunks[c].pos
    }

    /// The element chunk `c` is on: the records before it are whole.
    pub(crate) fn element(&self, c: usize) -> usize {
        self.chunks[c].element
    }

    /// Counts the elements of chunk `c` from `by` on: the caller has moved
    /// its records down by as many.
    pub(crate) fn rebase(&mut self, c: usize, by: usize) {
        self.chunks[c].element -= by;
        self.chunks[c].end -= by;
    }

    /// The clocks that [`Lanes::run`] may run on chunk `c`, whose stream is
    /// `stream` and which has `records` records: in none of them may a lane
    /// make its last symbol, or the feeder's window leave the stream.
    pub(crate) fn room(&self, c: usize, stream: &[u8], records: usize) -> usize {
        let chunk = &self.chunks[c];
        // A clock serves at most `FEED` bytes, from a window of twice as many,
        // and ends at most one element; a lane is at most two symbols ahead.
        let bytes = (stream.len() - chunk.pos).saturating_sub(FEED) / FEED;
        let symbols = chunk.end.saturating_sub(chunk.element + 2);
        let space = records.saturating_sub(chunk.element + 1);
        bytes.min(symbols).min(space)
    }

    fn state(&self, c: usize, j: usize) -> u32 {
        u32::from(self.xh[c][j]) << 16 | u32::from(self.xl[c][j])
    }

    fn set_state(&mut self, c: usize, j: usize, x: u32) {
        self.xh[c][j] = (x >> 16) as u16;
        self.xl[c][j] = x as u16;
    }

    /// Whether lane `j` still has symbols to make.
    fn unfinished(&self, c: usize, j: usize) -> bool {
        let chunk = &self.chunks[c];
        let ahead = |set: u32| (set >> (16 * c + j) & 1) as usize;
        chunk.element + ahead(self.slots) + ahead(self.holding) < chunk.end
    }

    /// Lane `j`, in its header, reads a byte of it.
    fn header(&mut self, c: usize, j: usize, b: u8, models: &Models) {
        let bit = 1u16 << j;
        let chunk = &mut self.chunks[c];
        let read = chunk.read[j];
        chunk.read[j] += 1;
        let bytes = match read {
            0 => {
                let set = |s: u16, on: bool| if on { s | bit } else { s & !bit };
                chunk.long = set(chunk.long, b & 0x20 != 0);
                chunk.flush = set(chunk.flush, b & 0x10 != 0);
                // A lane's alphabet has at least 4 bits, the narrowing takes
                // at most 3.
                let alphabet = chunk.alphabets[j] - (b >> 6);
                chunk.model[j] = alphabet << 4 | b & 15;
                self.set_model(c, j, models.at(alphabet << 4 | b & 15));
                return;
            }
            1 if chunk.long & bit != 0 => {
                chunk.low[j] = b;
                return;
            }
            1 => u32::from(b) + 1,
            _ => u32::from(b) << 8 | u32::from(chunk.low[j]),
        };
        let bytes = if read == 1 { bytes } else { bytes + 257 };
        self.headers &= !(1 << (16 * c + j));
        self.payload |= 1 << (16 * c + j);
        self.deal_count(c, j, bytes);
    }

    /// Makes column `j` the constants of `model`.
    fn set_model(&mut self, c: usize, j: usize, model: &Model) {
        for (row, v) in self.rows.past.iter_mut().zip(model.past) {
            row[c][j] = v ^ self.bias;
        }
        for (row, v) in self.rows.base.iter_mut().zip(model.base) {
            row[c][j] = v ^ self.bias;
        }
        for (rows, values) in [
            (&mut self.rows.freq, &model.freq),
            (&mut self.rows.magic, &model.magic),
        ] {
            for (row, v) in rows.iter_mut().zip(values) {
                row[c][j] = *v;
            }
        }
    }

    fn deal_count(&mut self, c: usize, j: usize, bytes: u32) {
        let counted = bytes.min(COUNT_MAX);
        self.count[c][j] = counted as u16;
        self.chunks[c].uncounted[j] = bytes - counted;
    }

    /// The counter of lane `j` is out in a clock in which it `made` a symbol
    /// or not: the fragment goes on if there are bytes not counted, and else
    /// its state runs down.
    fn count_out(&mut self, c: usize, j: usize, made: bool) {
        let rest = self.chunks[c].uncounted[j];
        if rest > 0 {
            return self.deal_count(c, j, rest);
        }
        let bit = 1 << (16 * c + j);
        self.payload &= !bit;
        if !self.unfinished(c, j) {
            self.done |= bit;
        } else if !made && self.state(c, j) == FLOOR {
            self.next_fragment(c, j);
        } else {
            self.draining |= bit;
        }
    }

    /// The state of lane `j` has run down to the floor.
    fn run_down(&mut self, c: usize, j: usize) -> Result<(), Error> {
        // A state that restarts must have converged.
        if self.chunks[c].flush >> j & 1 != 0 && !legal_end_state(self.state(c, j)) {
            return Err(Error::EndState { lane: j });
        }
        let bit = 1 << (16 * c + j);
        self.draining &= !bit;
        if self.unfinished(c, j) {
            self.next_fragment(c, j);
        } else {
            self.done |= bit;
        }
        Ok(())
    }

    fn next_fragment(&mut self, c: usize, j: usize) {
        self.headers |= 1 << (16 * c + j);
        self.chunks[c].read[j] = 0;
        if self.chunks[c].flush >> j & 1 != 0 {
            self.set_state(c, j, 0);
        }
    }

    /// What a run that stopped for the lanes of `events`, all of chunk `c`,
    /// left to do on them: a byte of the header to read, the end of the
    /// payload, or of the state.
    pub(crate) fn settle(&mut self, c: usize, events: u16, models: &Models) -> Result<(), Error> {
        let mut rest = events;
        while rest != 0 {
            let j = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let bit = 1u32 << (16 * c + j);
            if self.headers & bit != 0 {
                let b = (self.ib[c][j] >> 8) as u8;
                self.ib[c][j] = 0;
                self.fed &= !bit;
                self.header(c, j, b, models);
            } else if self.payload & bit != 0 {
                self.count_out(c, j, self.holding & bit != 0);
            } else {
                self.run_down(c, j)?;
            }
        }
        Ok(())
    }

    /// One clock of every lane of chunk `c`. Tells whether anything happened:
    /// if nothing did, nothing ever will. A lane that fails does not stop the
    /// others, as it does not in a run.
    pub(crate) fn clock(
        &mut self,
        c: usize,
        stream: &[u8],
        records: &mut [[u8; 16]],
        models: &Models,
    ) -> Result<bool, Error> {
        let shift = 16 * c;
        let mut served = 0;
        let mut changed = false;
        let mut failed = None;
        let valid = self.valid >> shift & 0xFFFF;
        for j in (0..16).filter(|j| valid >> j & 1 != 0) {
            let bit = 1u32 << (shift + j);
            let holds = self.holding & bit != 0;
            let blocked = holds && self.slots & bit != 0;
            let asks = self.fed & bit == 0 && (self.headers | self.payload) & bit != 0;
            let byte = if asks && !blocked && served < FEED {
                stream.get(self.chunks[c].pos).copied()
            } else {
                None
            };
            if blocked || (asks && byte.is_none()) {
                continue;
            }
            if let Some(b) = byte {
                self.ib[c][j] = u16::from(b) << 8;
                self.fed |= bit;
                self.chunks[c].pos += 1;
                served += 1;
                changed = true;
            }
            if holds {
                self.slots |= bit;
                self.holding &= !bit;
                records[self.chunks[c].element][j] = self.sym[c][j] as u8;
                changed = true;
            }
            if (self.payload | self.draining) & bit != 0 {
                match self.decode(c, j, models) {
                    Ok(any) => changed |= any,
                    Err(e) => failed = failed.or(Some(e)),
                }
            } else if let Some(b) = byte {
                self.ib[c][j] = 0;
                self.fed &= !bit;
                self.header(c, j, b, models);
            }
        }
        // Once every lane that is still active holds a symbol, the slots are
        // released together.
        let half = valid << shift;
        let idle = self.done & !self.holding;
        let released = self.slots & half != 0 && (self.slots | idle) & half == half;
        if released {
            self.slots &= !half;
            self.chunks[c].element += 1;
        }
        match failed {
            Some(e) => Err(e),
            None => Ok(changed | released),
        }
    }

    /// Lane `j`, out of its header and not waiting, renormalises its state and
    /// makes a symbol of it. Tells whether anything happened.
    fn decode(&mut self, c: usize, j: usize, models: &Models) -> Result<bool, Error> {
        let bit = 1u32 << (16 * c + j);
        let reading = self.payload & bit != 0;
        let mut x = self.state(c, j);
        let reads = reading && x < FLOOR && self.fed & bit != 0;
        if reads {
            x = x << 8 | u32::from(self.ib[c][j] >> 8);
            self.ib[c][j] = 0;
            self.fed &= !bit;
            self.count[c][j] -= 1;
        }
        let made = x > FLOOR && self.unfinished(c, j);
        if made {
            let (symbol, next) = models.at(self.chunks[c].model[j]).step(x);
            self.sym[c][j] = u16::from(symbol);
            self.holding |= bit;
            x = next;
        }
        self.set_state(c, j, x);
        if reading && self.count[c][j] == 0 {
            self.count_out(c, j, made);
        } else if !reading && !made && x <= FLOOR {
            self.run_down(c, j)?;
        } else {
            return Ok(reads | made);
        }
        Ok(true)
    }

    /// Whether the lanes of chunk `c` have handed over all their symbols, and
    /// if so whether each ended as a stream ends.
    pub(crate) fn finished(&self, c: usize) -> Option<Result<(), Error>> {
        let half = 0xFFFF << (16 * c);
        let valid = self.valid & half;
        if self.done & valid != valid || self.holding & valid != 0 {
            return None;
        }
        let illegal = (0..16)
            .filter(|j| valid >> (16 * c + j) & 1 != 0)
            .find(|&j| !legal_end_state(self.state(c, j)));
        Some(match illegal {
            Some(lane) => Err(Error::EndState { lane }),
            None => Ok(()),
        })
    }
}
