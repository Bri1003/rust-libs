//! A chunk from its stream to its blocks, window by window: the lanes fill a
//! small buffer of records, and the blocks are rebuilt from it while it is in
//! the first level of cache.

use crate::{
    Request,
    error::Error,
    lanes::{Lanes, Width},
    rebuild::{Rebuild, Ring},
    simd::Level,
    tables::Tables,
};

/// Records of the window of a chunk.
const WINDOW: usize = 512;

/// Decodes every request and hands each one's result to `done`, with its
/// index. Several chunks are decoded at a time (see [`crate::lanes`]).
pub(crate) fn decode_all(
    level: Level,
    requests: &mut [Request<'_>],
    tables: &Tables,
    done: impl FnMut(usize, Result<usize, Error>),
) {
    if requests.len() <= 1 || level == Level::Portable {
        return Crew::<1, 1>::new(level).decode(requests, tables, done);
    }
    #[cfg(target_arch = "x86_64")]
    if level == Level::Avx512 {
        return Crew::<2, 2>::new(level).decode(requests, tables, done);
    }
    Crew::<1, 2>::new(level).decode(requests, tables, done);
}

/// The chunks that are decoded at the same time: `N` groups of `C`.
///
/// It lives on the stack, the lanes first: a run keeps what its registers do not
/// hold right below them. A CPU takes a load and a store 4 KiB apart for the same
/// place, and where the two were on the heap and on the stack, at distances that
/// the process decided, a run could lose a third of its speed to that.
#[repr(C)]
struct Crew<'a, const C: usize, const N: usize> {
    level: Level,
    lanes: [Lanes<C>; N],
    jobs: [[Option<Job<'a>>; C]; N],
    /// The records the lanes fill, and what the blocks refer to.
    windows: [[[[u8; 16]; WINDOW]; C]; N],
    rings: [[Ring; C]; N],
}

/// A chunk on its way.
struct Job<'a> {
    /// Its request.
    index: usize,
    stream: &'a [u8],
    rebuild: Rebuild<'a>,
    /// How far the lanes were at the last look, in bytes and in elements.
    seen: Option<(usize, usize)>,
    /// The elements before the window: their blocks are rebuilt.
    rebuilt: usize,
}

impl<'a, const C: usize, const N: usize> Crew<'a, C, N>
where
    Lanes<C>: Width<C>,
{
    fn new(level: Level) -> Self {
        Crew {
            level,
            lanes: std::array::from_fn(|_| Lanes::new(level)),
            jobs: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            windows: [[[[0; 16]; WINDOW]; C]; N],
            rings: [const { [const { Ring::new() }; C] }; N],
        }
    }

    fn decode(
        &mut self,
        requests: &'a mut [Request<'_>],
        tables: &'a Tables,
        mut done: impl FnMut(usize, Result<usize, Error>),
    ) {
        let mut waiting = requests.iter_mut().enumerate();
        loop {
            // Every place gets a chunk whose lanes a run can step, while there
            // are any.
            let mut clocks = usize::MAX;
            let mut live = [false; N];
            for (n, live) in live.iter_mut().enumerate() {
                for c in 0..C {
                    let lanes = &mut self.lanes[n];
                    let window = &mut self.windows[n][c];
                    let ring = &mut self.rings[n][c];
                    let place = &mut self.jobs[n][c];
                    loop {
                        if place.is_none() {
                            let Some((index, request)) = waiting.next() else {
                                break;
                            };
                            match Rebuild::new(self.level, request, tables, ring) {
                                Ok((stream, rebuild)) => {
                                    let (alphabets, elements) = rebuild.lanes();
                                    lanes.start(c, alphabets, elements);
                                    *place = Some(Job {
                                        index,
                                        stream,
                                        rebuild,
                                        seen: None,
                                        rebuilt: 0,
                                    });
                                }
                                Err(e) => {
                                    done(index, Err(e));
                                    continue;
                                }
                            }
                        }
                        let job = place.as_mut().expect("a chunk in its place");
                        match job.advance(lanes, c, window, ring, tables) {
                            Ok(room) => {
                                clocks = clocks.min(room);
                                *live = true;
                                break;
                            }
                            Err(end) => {
                                done(job.index, end);
                                *place = None;
                                lanes.remove(c);
                            }
                        }
                    }
                }
            }
            if live == [false; N] {
                return;
            }

            let mut windows = self.windows.each_mut();
            let jobs = &self.jobs;
            let mut n = 0;
            let mut buffers = windows.each_mut().map(|windows| {
                n += 1;
                let mut c = 0;
                windows.each_mut().map(|window| {
                    c += 1;
                    let job = jobs[n - 1][c - 1].as_ref()?;
                    Some((job.stream, &mut window[..]))
                })
            });
            let mut events = [0; N];
            if live == [true; N] {
                events = Width::run(self.level, self.lanes.each_mut(), buffers, clocks);
            } else {
                for n in (0..N).filter(|&n| live[n]) {
                    let buffers = std::mem::replace(&mut buffers[n], std::array::from_fn(|_| None));
                    [events[n]] = Width::run(self.level, [&mut self.lanes[n]], [buffers], clocks);
                }
            }
            for n in 0..N {
                for c in 0..C {
                    let events = (events[n] >> (16 * c)) as u16;
                    if events == 0 {
                        continue;
                    }
                    if let Err(e) = self.lanes[n].settle(c, events, &tables.models) {
                        let job = self.jobs[n][c].take().expect("the chunk of the lanes");
                        self.lanes[n].remove(c);
                        done(job.index, Err(e));
                    }
                }
            }
        }
    }
}

impl Job<'_> {
    /// Brings the chunk to where a run can step its lanes, and returns the
    /// clocks it has room for; or the chunk's result, if that ends it. The
    /// ends of a chunk are stepped here.
    fn advance<const C: usize>(
        &mut self,
        lanes: &mut Lanes<C>,
        c: usize,
        window: &mut [[u8; 16]; WINDOW],
        ring: &mut Ring,
        tables: &Tables,
    ) -> Result<usize, Result<usize, Error>> {
        loop {
            if lanes.element(c) >= WINDOW / 2 {
                self.rebuild(lanes, c, window, ring, tables).map_err(Err)?;
            }
            // Lanes that a run left where they were may never go on: a clock of
            // the whole design tells.
            let now = (lanes.served(c), self.rebuilt + lanes.element(c));
            let moved = self.seen.replace(now) != Some(now);
            let room = lanes.room(c, self.stream, WINDOW);
            if moved && room > 0 {
                return Ok(room);
            }
            match lanes.clock(c, self.stream, window, &tables.models) {
                Ok(true) => {}
                Ok(false) => return Err(Err(Error::Truncated)),
                Err(e) => return Err(Err(e)),
            }
            if let Some(end) = lanes.finished(c) {
                return Err(end
                    .and_then(|()| self.rebuild(lanes, c, window, ring, tables))
                    .map(|()| lanes.served(c)));
            }
        }
    }

    /// Rebuilds the blocks whose records are whole, and moves what is left of
    /// the window to its start.
    fn rebuild<const C: usize>(
        &mut self,
        lanes: &mut Lanes<C>,
        c: usize,
        window: &mut [[u8; 16]; WINDOW],
        ring: &mut Ring,
        tables: &Tables,
    ) -> Result<(), Error> {
        let element = lanes.element(c);
        let whole = self.rebuild.blocks(&window[..element], ring, tables)?;
        window.copy_within(whole..WINDOW.min(element + 1), 0);
        lanes.rebase(c, whole);
        self.rebuilt += whole;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use fast_bcpack::{encode, format::Mode};

    use crate::{Format, Path, Request, Tables, decode_many_on, decode_on};

    /// In the tests a counter of payload bytes is dealt little at a time
    /// ([`crate::lanes`]): long fragments go through it many times.
    #[test]
    fn long_fragments_are_counted_whole() {
        let bytes = encode::synthetic_tables(1);
        let theirs = fast_bcpack::Tables::parse(&bytes).expect("their tables");
        let ours = Tables::parse(&bytes).expect("our tables");
        let blocks = if cfg!(miri) { 700 } else { 20_000 };
        for (mode, bc) in [(Mode::Bc1, 1), (Mode::Bc5, 5), (Mode::Bc7, 7)] {
            let format = Format::try_from(bc).expect("a BC number");
            let chunks: Vec<Vec<u8>> = (1..=5)
                .map(|k| encode::synthetic(mode, 2 * k, blocks, 70_000, &theirs).0)
                .collect();
            let size = blocks * format.block_bytes();
            let want: Vec<Vec<u8>> = chunks
                .iter()
                .map(|chunk| {
                    let mut out = vec![0; size];
                    fast_bcpack::decode(bc, chunk, &mut out, &theirs).expect("a chunk");
                    out
                })
                .collect();
            for path in Path::all() {
                let mut out = vec![0; size];
                let end = decode_on(path, format, &chunks[0], &mut out, &ours);
                assert_eq!(end, Ok(chunks[0].len()), "{format:?} on {path:?}");
                assert!(out == want[0], "{format:?} on {path:?}");

                let mut outs = vec![vec![0; size]; chunks.len()];
                let mut requests: Vec<Request<'_>> = chunks
                    .iter()
                    .zip(&mut outs)
                    .map(|(chunk, out)| Request { format, chunk, out })
                    .collect();
                let ends = decode_many_on(path, &mut requests, &ours);
                let all: Vec<_> = chunks.iter().map(|chunk| Ok(chunk.len())).collect();
                assert_eq!(ends, all, "{format:?} on {path:?}");
                assert!(outs == want, "{format:?} on {path:?}, together");
            }
        }
    }
}
