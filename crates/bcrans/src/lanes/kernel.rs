// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack in your README.
//! The clock of the lanes in vector registers, written once for every
//! instruction set (see [`super::registers`]).
//!
//! The symbol is found without a table over the slots. The segments of a model
//! (see [`crate::model`]) start at slots the registers hold; the segment of a
//! slot is the last one that starts at or before it, and the symbol inside the
//! segment is a division by the frequency all its symbols share, done as a
//! multiply by the reciprocal and one correction. The state is kept as two
//! halves of 16 bits, so that the update is one multiply of 16 bits. This
//! search and the update in the same clock are adapted from fast-bcpack's AVX2
//! decoder; see NOTICE.
//!
//! The clocks of a chunk are one chain: a clock starts from the state the last
//! one left, and the chain is longer than the work in it. So a run steps
//! several chunks in one loop, each filling what the others wait for: two in a
//! register where one is wide enough, and several registers one after another.

#[cfg(target_arch = "x86_64")]
use super::avx512::Avx512;
use super::{
    Lanes, plain,
    registers::{Masks, Registers, Taken},
};
use crate::simd::{Level, Task, Wide};

/// The streams and the records of the chunks of a [`Lanes`]: `None` for a
/// chunk that is not there.
pub(crate) type Buffers<'a, const C: usize> = [Option<(&'a [u8], &'a mut [[u8; 16]])>; C];

/// The same as the clock takes them.
type Pointers<const C: usize> = ([*const u8; C], [*mut [u8; 16]; C]);

/// The sets a run does not change.
#[derive(Clone, Copy)]
struct Sets {
    valid: u32,
    headers: u32,
    payload: u32,
    draining: u32,
}

/// The state of the lanes, in registers; that of the coder biased.
#[derive(Clone, Copy)]
struct State<R: Registers<C>, const C: usize> {
    xh: R::V,
    xl: R::V,
    ib: R::V,
    count: R::V,
    /// The last symbol each lane made.
    held: R::V,
    /// The symbols in the slots.
    record: R::B,
    /// The lanes whose input buffer is empty, those that hold a symbol, and
    /// those whose slot is full.
    empty: u32,
    holding: u32,
    slots: u32,
    /// Where each chunk is.
    streams: [*const u8; C],
    records: [*mut [u8; 16]; C],
}

/// What a clock is in the middle of: the lanes that go on, the states after
/// those that had to have read a byte, and the lanes that make a symbol of
/// theirs.
#[derive(Clone, Copy)]
struct Ready<R: Registers<C>, const C: usize> {
    go: u32,
    reads: R::M,
    x: Taken<R::V>,
    makes: R::M,
    makes_set: u32,
}

/// A symbol, and the halves of the state after it.
#[derive(Clone, Copy)]
struct Made<R: Registers<C>, const C: usize> {
    symbol: R::V,
    x: [R::V; 2],
}

/// The first half of a clock: the feeder, the symbols handed over, and the
/// renormalisation.
///
/// # Safety
///
/// For this and the parts below: the CPU has the instructions of `R`, and the
/// buffers the room that [`run`] asks for.
#[inline(always)]
unsafe fn feed<R: Registers<C>, const C: usize, const STEADY: bool>(
    l: &Sets,
    s: &mut State<R, C>,
) -> Ready<R, C> {
    // SAFETY: the caller's.
    unsafe {
        // Who holds a symbol whose slot is full, who asks for a byte, who is
        // served. The first wait, and those that asked and were not served.
        let blocked = s.holding & s.slots;
        let asks = if STEADY {
            s.empty
        } else {
            s.empty & (l.payload | l.headers)
        };
        let (bytes, served) = R::serve(&mut s.streams, asks & !blocked);
        let go = !blocked & !(asks & !served);
        let goes = R::spread(go);
        let ib = R::or(s.ib, bytes);

        // The symbols handed over. A lane that goes and holds none gives the
        // last it made: the one in its slot, if that is full.
        s.record = R::fill_bytes(goes, s.record, s.held);
        R::store_bytes(s.records, s.record);
        s.slots = R::release(&mut s.records, s.slots | go & s.holding, l.valid);

        let under = if STEADY {
            R::under(s.xh, go, goes)
        } else {
            R::under(s.xh, go & l.payload, R::spread(go & l.payload))
        };
        let x = R::take(&under, [s.xh, s.xl], ib);
        // A lane makes a symbol when its state is above the floor: here, when
        // it is not below it, which leaves out only the floor itself.
        let floor = R::splat(0x100);
        let (makes, makes_set) = if STEADY {
            R::at_least(x.high, floor, go, goes)
        } else {
            let decoding = go & (l.payload | l.draining);
            R::at_least(x.high, floor, decoding, R::spread(decoding))
        };
        s.ib = R::clear(under.among, ib);
        s.count = R::less(s.count, under.among);
        s.empty = s.empty & !served | under.set;
        Ready {
            go,
            reads: under.among,
            x,
            makes,
            makes_set,
        }
    }
}

/// The symbols in the states, whose segments have the `rows`, and the states
/// after them.
#[inline(always)]
unsafe fn update<R: Registers<C>, const C: usize>(
    r: &Ready<R, C>,
    [base, freq, magic]: [R::V; 3],
) -> Made<R, C> {
    // SAFETY: the caller's.
    unsafe {
        // The quotient is the symbol or one less: the rest is then a frequency
        // too large, and the least of it and the rest less the frequency (which
        // wraps when it is the right one) is the rest.
        let offset = R::sub(r.x.slot, base);
        let quotient = R::mul_high(offset, magic);
        let rest = R::sub(offset, R::mul_low(quotient, freq));
        let symbol = R::more_if_at_least(quotient, rest, freq);
        let rest = R::min(rest, R::sub(rest, freq));

        let (high, low) = (R::mul_high(r.x.high, freq), R::mul_low(r.x.high, freq));
        Made {
            symbol,
            x: R::sum(high, low, rest),
        }
    }
}

/// [`update`] where the slot is 0. It is that of the floor, where no symbol is
/// made; or it is the symbol 0's, the one before its first: what its update adds
/// is -1.
#[cold]
#[inline(always)]
unsafe fn update_slot_zero<R: Registers<C>, const C: usize>(
    r: &mut Ready<R, C>,
    m: &mut Made<R, C>,
    [_, freq, _]: [R::V; 3],
) {
    // SAFETY: the caller's.
    unsafe {
        let zero = R::splat(0);
        let at = R::equal(r.x.slot, R::bias(zero));
        let floor = R::both(at, R::equal(r.x.high, R::splat(0x100)));
        r.makes = R::except(r.makes, floor);
        r.makes_set &= !R::bits(floor);
        let (high, low) = (R::mul_high(r.x.high, freq), R::mul_low(r.x.high, freq));
        let borrowed = R::less(high, R::equal(low, zero));
        m.symbol = R::clear(at, m.symbol);
        m.x[0] = R::pick(at, m.x[0], R::bias(borrowed));
        m.x[1] = R::pick(at, m.x[1], R::bias(R::less(low, at)));
    }
}

/// The end of a clock. If the lanes are not `STEADY`, which is when every one of
/// them is in its payload, it returns those the clock leaves something to do on:
/// a byte of the header to read, the end of the payload or of the state. If they
/// are, only the end of the payload can come: where the count is 0.
#[inline(always)]
unsafe fn finish<R: Registers<C>, const C: usize, const STEADY: bool>(
    l: &Sets,
    s: &mut State<R, C>,
    r: &Ready<R, C>,
    m: &Made<R, C>,
) -> u32 {
    // SAFETY: the caller's.
    unsafe {
        s.xh = R::pick(r.makes, R::bias(r.x.high), m.x[0]);
        s.xl = R::pick(r.makes, r.x.low, m.x[1]);
        s.held = R::pick(r.makes, s.held, m.symbol);
        s.holding = s.holding & !r.go | r.makes_set;
        if STEADY {
            return 0;
        }
        let read_out = R::bits(R::both(r.reads, R::equal(s.count, R::splat(0))));
        read_out | r.go & (l.headers | l.draining & !r.makes_set)
    }
}

/// Runs `clocks` clocks of every chunk of `groups`, or fewer: it stops after
/// one that leaves something to do on a lane. Returns the sets of those lanes.
///
/// # Safety
///
/// The CPU has the instructions of `R`. Every chunk has room for the clocks, by
/// [`Lanes::room`] of its stream and records. All lanes are in their payload if
/// `STEADY`.
#[inline(always)]
unsafe fn run<R: Registers<C>, const C: usize, const N: usize, const STEADY: bool>(
    groups: [&mut Lanes<C>; N],
    pointers: [Pointers<C>; N],
    clocks: usize,
) -> [u32; N] {
    const { assert!(N == 1 || N == 2, "a run steps one group or two") };

    /// The value for each group; the first one's again if that is all. Not a
    /// loop, which would keep the states in memory, nor a function of a closure,
    /// which would not have the instructions.
    macro_rules! each {
        ($n:ident => $value:expr) => {{
            let first = {
                let $n = 0;
                $value
            };
            let second = if N > 1 {
                let $n = 1;
                $value
            } else {
                first
            };
            [first, second]
        }};
    }

    // SAFETY: the caller's; a clock moves a chunk on by no more than its room
    // counts for it.
    unsafe {
        // Copies, which no store of the run can change.
        let sets = each!(n => Sets {
            valid: groups[n].valid,
            headers: groups[n].headers,
            payload: groups[n].payload,
            draining: groups[n].draining,
        });
        let mut s = each!(n => enter::<R, C>(&*groups[n], pointers[n]));
        let (zero, slot_zero) = (R::splat(0), R::bias(R::splat(0)));
        let mut events = [0; 2];
        for _ in 0..clocks {
            // The groups go side by side through the parts of a clock: each part
            // waits for the one before it, and a CPU does not see far enough
            // ahead to fill that with another group's whole clock.
            if R::SIDE_BY_SIDE {
                let mut r = each!(n => feed::<R, C, STEADY>(&sets[n], &mut s[n]));
                let rows = each!(n => R::search(r[n].x.slot, &groups[n].rows));
                let mut m = each!(n => update::<R, C>(&r[n], rows[n]));
                let odd = each!(n => R::both(r[n].makes, R::equal(r[n].x.slot, slot_zero)));
                if !(R::is_empty(odd[0]) && (N == 1 || R::is_empty(odd[1]))) {
                    each!(n => update_slot_zero::<R, C>(&mut r[n], &mut m[n], rows[n]));
                }
                events = each!(n => finish::<R, C, STEADY>(&sets[n], &mut s[n], &r[n], &m[n]));
            } else {
                events = each!(n => {
                    let mut r = feed::<R, C, STEADY>(&sets[n], &mut s[n]);
                    let rows = R::search(r.x.slot, &groups[n].rows);
                    let mut m = update::<R, C>(&r, rows);
                    if !R::is_empty(R::both(r.makes, R::equal(r.x.slot, slot_zero))) {
                        update_slot_zero::<R, C>(&mut r, &mut m, rows);
                    }
                    finish::<R, C, STEADY>(&sets[n], &mut s[n], &r, &m)
                });
            }
            let stop = if STEADY {
                !R::is_empty(R::equal(R::min(s[0].count, s[1].count), zero))
            } else {
                events != [0; 2]
            };
            if stop {
                break;
            }
        }
        let mut left = [0; N];
        for (n, l) in groups.into_iter().enumerate() {
            if STEADY {
                events[n] = R::bits(R::equal(s[n].count, zero));
            }
            left[n] = events[n];
            leave::<R, C>(l, &s[n], pointers[n]);
        }
        left
    }
}

/// # Safety
///
/// For this and the next: as [`run`].
#[inline(always)]
unsafe fn enter<R: Registers<C>, const C: usize>(
    l: &Lanes<C>,
    (mut streams, mut records): Pointers<C>,
) -> State<R, C> {
    // SAFETY: the caller's.
    unsafe {
        for (c, chunk) in l.chunks.iter().enumerate() {
            streams[c] = streams[c].add(chunk.pos);
            records[c] = records[c].add(chunk.element);
        }
        State {
            xh: R::bias(R::load(&l.xh)),
            xl: R::bias(R::load(&l.xl)),
            ib: R::load(&l.ib),
            count: R::load(&l.count),
            held: R::load(&l.sym),
            record: R::load_bytes(records),
            empty: l.valid & !l.fed,
            holding: l.holding,
            slots: l.slots,
            streams,
            records,
        }
    }
}

#[inline(always)]
unsafe fn leave<R: Registers<C>, const C: usize>(
    l: &mut Lanes<C>,
    s: &State<R, C>,
    (streams, records): Pointers<C>,
) {
    // SAFETY: the caller's.
    unsafe {
        R::store(&mut l.xh, R::bias(s.xh));
        R::store(&mut l.xl, R::bias(s.xl));
        R::store(&mut l.ib, s.ib);
        R::store(&mut l.count, s.count);
        R::store(&mut l.sym, s.held);
        l.fed = l.valid & !s.empty;
        (l.holding, l.slots) = (s.holding, s.slots);
        for (c, chunk) in l.chunks.iter_mut().enumerate() {
            chunk.pos = s.streams[c].offset_from_unsigned(streams[c]);
            chunk.element = s.records[c].offset_from_unsigned(records[c]);
        }
    }
}

/// [`run`] on chunks whose room was checked.
struct Run<'a, const C: usize, const N: usize> {
    groups: [&'a mut Lanes<C>; N],
    pointers: [Pointers<C>; N],
    clocks: usize,
    steady: bool,
}

impl<const N: usize> Task for Run<'_, 1, N> {
    type Output = [u32; N];

    #[inline(always)]
    unsafe fn run<W: Wide>(self) -> [u32; N] {
        // SAFETY: the caller's, and the room was checked.
        unsafe {
            if self.steady {
                run::<Masks<W>, 1, N, true>(self.groups, self.pointers, self.clocks)
            } else {
                run::<Masks<W>, 1, N, false>(self.groups, self.pointers, self.clocks)
            }
        }
    }
}

/// # Safety
///
/// The room was checked.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,bmi1,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi2")]
unsafe fn run_avx512<const C: usize, const N: usize>(run: Run<'_, C, N>) -> [u32; N]
where
    Avx512: Registers<C>,
{
    // SAFETY: the caller's, for the instructions enabled here.
    unsafe {
        if run.steady {
            self::run::<Avx512, C, N, true>(run.groups, run.pointers, run.clocks)
        } else {
            self::run::<Avx512, C, N, false>(run.groups, run.pointers, run.clocks)
        }
    }
}

/// How many chunks a [`Lanes`] holds, and how those are run.
pub(crate) trait Width<const C: usize>: Sized {
    /// Runs every chunk of `groups` for `clocks` clocks, or fewer: it stops after
    /// one that leaves something for [`Lanes::settle`] to do, and returns the
    /// sets of the lanes it is on.
    fn run<const N: usize>(
        level: Level,
        groups: [&mut Self; N],
        buffers: [Buffers<'_, C>; N],
        clocks: usize,
    ) -> [u32; N];
}

impl<'a, const C: usize, const N: usize> Run<'a, C, N> {
    /// Checks that every chunk has room for `clocks`. One that is not there has
    /// `nowhere`: its lanes ask for no byte and end no element, so a run reads
    /// and writes only there.
    fn new(
        groups: [&'a mut Lanes<C>; N],
        buffers: [Buffers<'_, C>; N],
        clocks: usize,
        nowhere: &mut [u8; 16],
    ) -> Self {
        let nowhere: *mut [u8; 16] = nowhere;
        let none = ([nowhere.cast::<u8>().cast_const(); C], [nowhere; C]);
        let mut pointers = [none; N];
        for (n, buffers) in buffers.into_iter().enumerate() {
            for (c, buffer) in buffers.into_iter().enumerate() {
                if let Some((stream, records)) = buffer {
                    let room = groups[n].room(c, stream, records.len());
                    assert!(clocks <= room, "a run has its room");
                    pointers[n].0[c] = stream.as_ptr();
                    pointers[n].1[c] = records.as_mut_ptr();
                } else {
                    let half = 0xFFFF << (16 * c);
                    assert!(groups[n].done & half == half, "the buffers of every chunk");
                }
            }
        }
        let steady = groups.iter().all(|l| l.payload == l.valid);
        Run {
            groups,
            pointers,
            clocks,
            steady,
        }
    }
}

impl Width<1> for Lanes<1> {
    fn run<const N: usize>(
        level: Level,
        groups: [&mut Self; N],
        buffers: [Buffers<'_, 1>; N],
        clocks: usize,
    ) -> [u32; N] {
        if level == Level::Portable {
            let mut buffers = buffers.into_iter();
            return groups.map(|l| match buffers.next() {
                Some([Some((stream, records))]) => plain::run(l, stream, records, clocks),
                _ => 0,
            });
        }
        let mut nowhere = [0; 16];
        let run = Run::new(groups, buffers, clocks, &mut nowhere);
        match level {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: a level is only made where the CPU has its instructions,
            // and the room was checked.
            Level::Avx512 => unsafe { run_avx512(run) },
            _ => level.run(run),
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl Width<2> for Lanes<2> {
    fn run<const N: usize>(
        level: Level,
        groups: [&mut Self; N],
        buffers: [Buffers<'_, 2>; N],
        clocks: usize,
    ) -> [u32; N] {
        assert_eq!(level, Level::Avx512, "two chunks take a 512-bit register");
        let mut nowhere = [0; 16];
        let run = Run::new(groups, buffers, clocks, &mut nowhere);
        // SAFETY: as for one chunk.
        unsafe { run_avx512(run) }
    }
}
