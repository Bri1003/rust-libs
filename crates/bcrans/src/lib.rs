//! A CPU decoder for BCPack, the entropy codec that the decompression unit of
//! the Xbox Series consoles applies to block-compressed textures.
//!
//! A chunk of a BCPack stream is one byte stream shared by 12 to 16 rANS lanes
//! (the `decoder` module of Microsoft's silicon-rans design, one lane per field
//! of the block). The lanes decode to symbols that, with the format's constant
//! tables, rebuild BC1 to BC7 blocks.
//!
//! The crate holds none of those tables: the caller supplies them as one file,
//! [`Tables::parse`] reads it, and [`decode`] unpacks a chunk. [`decode_many`]
//! unpacks several, two at a time, which is faster on a CPU with AVX-512. BC2
//! has a rank table and a dictionary that the file lacks: [`Tables::with_bc2`]
//! adds them.
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let tables = bcrans::Tables::parse(&std::fs::read("tables.bin")?)?;
//! let chunk = std::fs::read("chunk.bin")?;
//! let mut blocks = vec![0u8; 4096 * 16]; // 16 bytes a block for BC7; 8 for BC1 and BC4
//! bcrans::decode(7, &chunk, &mut blocks, &tables)?;
//! # Ok(())
//! # }
//! ```

mod bc1;
pub mod bc2;
mod bc6h;
mod bc6h_layout;
mod bc7;
mod bcn;
mod engine;
mod error;
mod format;
mod model;
mod table_file;

pub use error::Error;
pub use table_file::{TABLES_SIZE, Tables};

use format::{Mode, Records};

/// The crate's version. Decoded blocks depend on it and on the tables alone, so
/// the two can key a cache of them.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Unpacks `chunk`, a stream of BC format `bc` (1 to 7, 6 being BC6H), into
/// `out`, whose length gives the block count. BC2 needs [`Tables::with_bc2`].
/// Zero padding may follow the stream; a stream that runs out, or is followed
/// by anything else, is an error. `out` is left untouched on an error.
pub fn decode(bc: u8, chunk: &[u8], out: &mut [u8], tables: &Tables) -> Result<(), Error> {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Scratch> = const { std::cell::RefCell::new(Scratch::new()) };
    }
    SCRATCH.with(|s| decode_in(&mut s.borrow_mut(), bc, chunk, out, tables))
}

/// Working memory of [`decode_in`] and [`decode_many`]: sixteen bytes per
/// element of the chunks being decoded, kept between calls so that a stream of
/// chunks does not ask the system for fresh pages each time.
#[derive(Debug, Default)]
pub struct Scratch {
    /// One buffer for each of the two chunks [`decode_many`] decodes at once.
    records: Vec<Vec<u8>>,
}

impl Scratch {
    /// Empty working memory; it grows to the largest chunks it is used on.
    pub const fn new() -> Scratch {
        Scratch {
            records: Vec::new(),
        }
    }
}

/// [`decode`] with working memory of the caller's, to be reused.
pub fn decode_in(
    scratch: &mut Scratch,
    bc: u8,
    chunk: &[u8],
    out: &mut [u8],
    tables: &Tables,
) -> Result<(), Error> {
    decode_on(Path::Best, scratch, bc, chunk, out, tables)
}

/// A chunk of [`decode_many`]: what [`decode`] takes.
#[derive(Debug)]
pub struct Request<'a> {
    /// The BC format: 1 to 7, 6 being BC6H.
    pub bc: u8,
    /// The stream of the chunk.
    pub chunk: &'a [u8],
    /// Where its blocks go; its length gives the block count.
    pub out: &'a mut [u8],
}

/// [`decode`] on several chunks, two of them at a time: the lanes of a chunk
/// are one chain of clocks, and the clocks of a second chunk fill what the
/// first waits for. Each chunk is decoded as it would be alone, and gets its
/// own result, in the order of `requests`; the `out` of one that fails is left
/// untouched. A request needs no relation to the others.
pub fn decode_many(
    requests: &mut [Request<'_>],
    tables: &Tables,
    scratch: &mut Scratch,
) -> Vec<Result<(), Error>> {
    decode_many_on(Path::Best, requests, tables, scratch)
}

/// The code a chunk is decoded with: the vector registers of the CPU, or one
/// of the paths below them. Every path gives the same result; the others are
/// there for the tests and the benchmarks to compare.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// The widest path the CPU has.
    Best,
    /// Plain registers: a lane at a time, without vector instructions.
    Scalar,
    /// Sixteen lanes in AVX2 registers.
    Avx2,
    /// The same on AVX-512 registers.
    Avx512,
}

impl Path {
    /// Whether the CPU has what the path needs.
    #[doc(hidden)]
    pub fn supported(self) -> bool {
        engine::supported(self)
    }
}

/// [`decode`] on a path of the caller's choosing.
#[doc(hidden)]
pub fn decode_on(
    path: Path,
    scratch: &mut Scratch,
    bc: u8,
    chunk: &[u8],
    out: &mut [u8],
    tables: &Tables,
) -> Result<(), Error> {
    let mut result = Ok(());
    drive(
        path,
        &mut [Request { bc, chunk, out }],
        tables,
        scratch,
        |_, r| result = r,
    );
    result
}

/// [`decode_many`] on a path of the caller's choosing.
#[doc(hidden)]
pub fn decode_many_on(
    path: Path,
    requests: &mut [Request<'_>],
    tables: &Tables,
    scratch: &mut Scratch,
) -> Vec<Result<(), Error>> {
    let mut results = vec![Ok(()); requests.len()];
    drive(path, requests, tables, scratch, |i, r| results[i] = r);
    results
}

/// What a request needs before its lanes run: its mode and its symbols.
fn prepare(r: &Request<'_>, tables: &Tables) -> Result<(Mode, usize), Error> {
    let mode = Mode::from_bc(r.bc).ok_or(Error::UnsupportedFormat(r.bc))?;
    if mode == Mode::Bc2 && tables.bc2.is_none() {
        return Err(Error::NoBc2Tables);
    }
    let block_bytes = mode.block_bytes();
    let target = r.out.len() / block_bytes * mode.symbols_per_block();
    if r.out.is_empty()
        || !r.out.len().is_multiple_of(block_bytes)
        || target > (u32::MAX / 2) as usize
    {
        return Err(Error::OutputSize {
            len: r.out.len(),
            block_bytes,
        });
    }
    Ok((mode, target))
}

/// Runs the requests, two at a time, and hands each one's result to `done`.
fn drive(
    path: Path,
    requests: &mut [Request<'_>],
    tables: &Tables,
    scratch: &mut Scratch,
    mut done: impl FnMut(usize, Result<(), Error>),
) {
    let mut pool = std::mem::take(&mut scratch.records);
    pool.resize_with(2, Vec::new);
    let mut slots: [Option<(usize, Mode, engine::Job<'_>)>; 2] = [None, None];
    let mut next = 0;
    loop {
        for slot in &mut slots {
            while slot.is_none() && next < requests.len() {
                let i = next;
                next += 1;
                match prepare(&requests[i], tables) {
                    Ok((mode, target)) => {
                        let mut rec = pool.pop().expect("a buffer for each slot");
                        if rec.len() < target * 16 {
                            rec.resize(target * 16, 0);
                        }
                        let job = engine::Job::new(
                            &tables.models,
                            mode.alphabet_bits(),
                            target,
                            requests[i].chunk,
                            rec,
                            path,
                        );
                        *slot = Some((i, mode, job));
                    }
                    Err(e) => done(i, Err(e)),
                }
            }
        }
        match &mut slots {
            [None, None] => break,
            [Some((_, _, a)), Some((_, _, b))] => engine::step(a, Some(b)),
            [Some((_, _, a)), None] | [None, Some((_, _, a))] => engine::step(a, None),
        }
        for slot in &mut slots {
            if slot.as_ref().is_some_and(|(_, _, job)| job.is_finished()) {
                let (i, mode, job) = slot.take().expect("a finished job");
                let (entropy, rec) = job.into_parts();
                let r = &mut requests[i];
                let target = r.out.len() / mode.block_bytes() * mode.symbols_per_block();
                done(
                    i,
                    entropy.and_then(|consumed| {
                        assemble(
                            mode,
                            &rec[..target * 16],
                            &r.chunk[consumed..],
                            r.out,
                            tables,
                        )
                    }),
                );
                pool.push(rec);
            }
        }
    }
    scratch.records = pool;
}

/// The blocks of a chunk's symbols, `rest` being what followed its stream.
fn assemble(
    mode: Mode,
    symbols: &[u8],
    rest: &[u8],
    out: &mut [u8],
    tables: &Tables,
) -> Result<(), Error> {
    if rest.iter().any(|&b| b != 0) {
        return Err(Error::TrailingBytes);
    }
    let records = Records::new(symbols);
    match mode {
        Mode::Bc1 => bc1::assemble(&records, &tables.bc1, out),
        Mode::Bc2 => bc2::assemble(
            &records,
            tables
                .bc2
                .as_ref()
                .expect("checked when the request was prepared"),
            out,
        ),
        Mode::Bc3 => bcn::assemble(&records, &tables.bcn[0], out),
        Mode::Bc4 => bcn::assemble(&records, &tables.bcn[1], out),
        Mode::Bc5 => bcn::assemble(&records, &tables.bcn[2], out),
        Mode::Bc6h => {
            bc6h::validate(&records)?;
            bc6h::assemble(&records, &tables.bc6h, out);
        }
        Mode::Bc7 => {
            bc7::validate(&records, &tables.bc7)?;
            bc7::assemble(&records, &tables.bc7, out);
        }
    }
    Ok(())
}
