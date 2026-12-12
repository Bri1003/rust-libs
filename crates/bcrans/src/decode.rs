//! A chunk from its stream to its blocks, window by window: the lanes fill a
//! small buffer of records, and the blocks are rebuilt from it while it is in
//! the first level of cache.

use std::cmp::Reverse;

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
    let requests = requests.iter_mut().enumerate();
    if requests.len() <= 1 || level == Level::Portable {
        return Crew::<1, 1>::new(level).decode(requests, tables, done);
    }
    // The longest first: the short ones fill the places beside them, and none is
    // left to run long after the others.
    let mut requests: Vec<_> = requests.collect();
    requests.sort_by_key(|(_, request)| Reverse(request.chunk.len()));
    let requests = requests.into_iter();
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

    fn decode<'b: 'a>(
        &mut self,
        mut waiting: impl Iterator<Item = (usize, &'a mut Request<'b>)>,
        tables: &'a Tables,
        mut done: impl FnMut(usize, Result<usize, Error>),
    ) {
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
            let buffers = windows.each_mut().map(|windows| {
                n += 1;
                let mut c = 0;
                windows.each_mut().map(|window| {
                    c += 1;
                    let stream = jobs[n - 1][c - 1]
                        .as_ref()
                        .map_or(&[][..], |job| job.stream);
                    (stream, &mut window[..])
                })
            });
            let mut events = [0; N];
            if live == [true; N] {
                events = Width::run(self.level, self.lanes.each_mut(), buffers, clocks);
            } else {
                for (n, buffers) in buffers.into_iter().enumerate().filter(|&(n, _)| live[n]) {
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
                        let mut job = self.jobs[n][c].take().expect("the chunk of the lanes");
                        let (window, ring) = (&mut self.windows[n][c], &mut self.rings[n][c]);
                        let e = job.first_error(e, &mut self.lanes[n], c, window, ring, tables);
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
            let clock = lanes.clock(c, self.stream, window, &tables.models);
            let end = match clock {
                Ok(true) => lanes.finished(c),
                Ok(false) => Some(Err(Error::Truncated)),
                Err(e) => Some(Err(e)),
            };
            return Err(match end {
                None => continue,
                Some(Ok(())) => self
                    .rebuild(lanes, c, window, ring, tables)
                    .map(|()| lanes.served(c)),
                Some(Err(e)) => Err(self.first_error(e, lanes, c, window, ring, tables)),
            });
        }
    }

    /// The error of a chunk whose lanes end in `e`: a block before that may have
    /// one of its own, and which is told must not depend on where the windows of
    /// the chunk fall.
    fn first_error<const C: usize>(
        &mut self,
        e: Error,
        lanes: &mut Lanes<C>,
        c: usize,
        window: &mut [[u8; 16]; WINDOW],
        ring: &mut Ring,
        tables: &Tables,
    ) -> Error {
        let rebuilt = self.rebuild(lanes, c, window, ring, tables);
        rebuilt.err().unwrap_or(e)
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
    use fast_bcpack::{
        encode::{self, Fragment},
        format::Mode,
    };

    use crate::{Error, Format, Path, Request, Tables, decode_many_on, decode_on};

    const MODES: [Mode; 7] = [
        Mode::Bc1,
        Mode::Bc2,
        Mode::Bc3,
        Mode::Bc4,
        Mode::Bc5,
        Mode::Bc6h,
        Mode::Bc7,
    ];

    /// The codes of BC7's lane 15 that a table file defines.
    const CONTROLS: std::ops::Range<usize> = 2304 + 704..2304 + 704 + 1024;

    /// With Miri, which takes its time for each, most controls are left out.
    fn table_bytes() -> Vec<u8> {
        let mut bytes = encode::synthetic_tables(1);
        if cfg!(miri) {
            bytes[CONTROLS][32..].fill(0);
        }
        bytes
    }

    fn tables() -> Tables {
        let (rank, dictionary) = encode::synthetic_bc2(1);
        Tables::parse(&table_bytes())
            .and_then(|t| t.with_bc2(&rank, &dictionary))
            .expect("our tables")
    }

    /// The lane's two symbols for one of the controls of [`tables`].
    fn control(rng: &mut encode::Rng) -> [u16; 2] {
        let bytes = table_bytes();
        let words = bytes[CONTROLS].chunks(2).zip(0..);
        let defined: Vec<u16> = words
            .filter_map(|(word, code)| (word != [0, 0]).then_some(code))
            .collect();
        let code = defined[rng.below(defined.len() as u64) as usize];
        [code & 31, code >> 5]
    }

    /// A stream of `blocks` blocks of small symbols, in fragments of up to
    /// `longest` of them, for the [`tables`].
    fn stream(format: Format, blocks: usize, longest: u64, rng: &mut encode::Rng) -> Vec<u8> {
        let mode = MODES[format as usize];
        let symbols = blocks * format.symbols_per_block();
        let lanes: Vec<Vec<Fragment>> = mode
            .alphabet_bits()
            .iter()
            .enumerate()
            .map(|(lane, &bits)| {
                // All the controls are the same one; a symbol of two bits is one
                // that every other lane has.
                let controls = match format {
                    Format::Bc7 => control(rng),
                    _ => [1, 9],
                };
                let mut left = symbols;
                let mut fragments = Vec::new();
                while left > 0 {
                    let len = left.min(1 + rng.below(longest) as usize);
                    let q = rng.below(16) as u8;
                    fragments.push(Fragment {
                        symbols: (symbols - left..symbols - left + len)
                            .map(|k| match lane {
                                15 => controls[k % 2],
                                _ => rng.below(4) as u16,
                            })
                            .collect(),
                        q,
                        z: rng.below(2) as u8 * u8::from(bits > 4),
                    });
                    left -= len;
                }
                fragments
            })
            .collect();
        encode::encode_lanes(mode.alphabet_bits(), &lanes).expect("a stream")
    }

    type Chunk = (Format, usize, Vec<u8>);

    /// The results of the chunks on a path and their blocks, if it has any; which
    /// must be the same alone and together.
    fn decode(
        path: Path,
        chunks: &[Chunk],
        tables: &Tables,
    ) -> Vec<(Result<usize, Error>, Vec<u8>)> {
        let of = |(format, blocks, _): &Chunk| vec![0; blocks * format.block_bytes()];
        let mut alone: Vec<Vec<u8>> = chunks.iter().map(of).collect();
        let ends: Vec<_> = chunks
            .iter()
            .zip(&mut alone)
            .map(|((format, _, stream), out)| decode_on(path, *format, stream, out, tables))
            .collect();
        let mut together: Vec<Vec<u8>> = chunks.iter().map(of).collect();
        let mut requests: Vec<Request<'_>> = chunks
            .iter()
            .zip(&mut together)
            .map(|((format, _, chunk), out)| Request {
                format: *format,
                chunk,
                out,
            })
            .collect();
        let same = decode_many_on(path, &mut requests, tables);
        assert_eq!(same, ends, "{path:?}");
        for (k, end) in ends.iter().enumerate() {
            if end.is_err() {
                (alone[k], together[k]) = (Vec::new(), Vec::new());
            }
        }
        assert!(alone == together, "{path:?}");
        ends.into_iter().zip(alone).collect()
    }

    /// Decodes the chunks on every path, which must give the same.
    fn decode_on_all(chunks: &[Chunk]) -> Vec<Result<usize, Error>> {
        let tables = tables();
        let mut results = Path::all().map(|path| (path, decode(path, chunks, &tables)));
        let (_, first) = results.next().expect("a path");
        for (path, other) in results {
            assert!(other == first, "{path:?}");
        }
        first.into_iter().map(|(end, _)| end).collect()
    }

    fn formats() -> impl Iterator<Item = Format> + Clone {
        (1..=7).map(|bc| Format::try_from(bc).expect("a BC number"))
    }

    /// The test that Miri runs on the kernels: the tables of fast-bcpack's
    /// encoder are too much for it.
    #[test]
    fn every_path_judges_noise_alike() {
        let mut rng = encode::Rng(3);
        let (blocks, rounds) = if cfg!(miri) { (12, 1) } else { (400, 50) };
        let chunks: Vec<Chunk> = formats()
            .cycle()
            .take(7 * rounds)
            .map(|format| {
                let len = rng.below(60 * blocks as u64);
                let stream = (0..len).map(|_| rng.next_u64() as u8).collect();
                (format, blocks, stream)
            })
            .collect();
        let ends = decode_on_all(&chunks);
        // The few of Miri are not enough for it.
        let ended = |end: &_| matches!(end, Err(Error::EndState { .. }));
        assert!(cfg!(miri) || ends.iter().any(ended));
    }

    #[test]
    #[cfg_attr(miri, ignore = "the tables of fast-bcpack are too much for it")]
    fn every_path_decodes_alike_alone_and_together() {
        let mut rng = encode::Rng(1);
        let mut chunks: Vec<Chunk> = formats()
            .flat_map(|format| [(format, 1, 9), (format, 300, 9), (format, 150, 200)])
            .map(|(format, blocks, longest)| {
                let stream = stream(format, blocks, longest, &mut rng);
                (format, blocks, stream)
            })
            .collect();
        for k in 0..chunks.len() {
            let (format, blocks, mut stream) = chunks[k].clone();
            let at = rng.below(stream.len() as u64) as usize;
            match k % 3 {
                0 => stream.truncate(at),
                1 => stream[at] ^= 0x40,
                _ => stream.extend([0xFF; 40]),
            }
            chunks.push((format, blocks, stream));
        }
        let ends = decode_on_all(&chunks);
        for (k, end) in ends.iter().enumerate().take(chunks.len() / 2) {
            assert_eq!(*end, Ok(chunks[k].2.len()), "{:?}", chunks[k].0);
        }
        assert!(ends.contains(&Err(Error::Truncated)));
    }

    /// In the tests a counter of payload bytes is dealt little at a time
    /// ([`crate::lanes`]): long fragments go through it many times.
    #[test]
    #[cfg_attr(miri, ignore = "the tables of fast-bcpack are too much for it")]
    fn long_fragments_are_counted_whole() {
        let tables = tables();
        let mut rng = encode::Rng(2);
        for format in [Format::Bc1, Format::Bc5, Format::Bc7] {
            let chunks: Vec<Vec<u8>> = (0..5)
                .map(|_| stream(format, 20_000, 20_000, &mut rng))
                .collect();
            let theirs = fast_bcpack::Tables::parse(&table_bytes()).expect("their tables");
            let size = 20_000 * format.block_bytes();
            let want: Vec<Vec<u8>> = chunks
                .iter()
                .map(|chunk| {
                    let mut out = vec![0; size];
                    fast_bcpack::decode(1 + format as u8, chunk, &mut out, &theirs)
                        .expect("a chunk");
                    out
                })
                .collect();
            for path in Path::all() {
                let mut outs = vec![vec![0; size]; chunks.len()];
                let mut requests: Vec<Request<'_>> = chunks
                    .iter()
                    .zip(&mut outs)
                    .map(|(chunk, out)| Request { format, chunk, out })
                    .collect();
                let ends = decode_many_on(path, &mut requests, &tables);
                let all: Vec<_> = chunks.iter().map(|chunk| Ok(chunk.len())).collect();
                assert_eq!(ends, all, "{format:?} on {path:?}");
                assert!(outs == want, "{format:?} on {path:?}");
            }
        }
    }
}
