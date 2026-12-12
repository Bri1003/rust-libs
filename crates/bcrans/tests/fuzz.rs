//! Random tables, chunks and damage against fast-bcpack, on every path the CPU
//! has, alone and together.
//!
//! `cargo test -p bcrans --test fuzz` does the same few rounds each time. With
//! `BCRANS_FUZZ_SECONDS` it goes on for so long, on every CPU, from a seed of the
//! clock's; a round that fails names its own, and `BCRANS_FUZZ_SEED` repeats it.

mod common;

use std::time::{Duration, Instant, SystemTime};

use bcrans::{Path, Request};
use common::{MODES, Pair, format, pair_of, table_bytes, verdict};
use fast_bcpack::encode;

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 8
    }

    /// A number below `n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn of<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[self.below(choices.len())]
    }
}

/// Puts other frequencies in some of the models of a table file. fast-bcpack only
/// knows the console's: with others the paths are compared with each other.
fn shake_models(bytes: &mut [u8], r: &mut Rng) {
    for model in 0..128 {
        if r.below(3) != 0 {
            continue;
        }
        let segments = model / 16 + 2;
        let mut freq = [0u32; 9];
        let mut left = 1u32 << 16;
        for k in (1..segments).rev() {
            let symbols = 1 << (k - 1);
            // One for each symbol of the segments below, and no segment with
            // more than half of the slots.
            let most = ((left - symbols) / symbols).min((1 << 15) / symbols);
            freq[k] = match r.below(4) {
                0 => 1,
                1 => most,
                2 => 1 + r.below(most as usize) as u32 / 8,
                _ => 1 + r.below(most as usize) as u32,
            };
            left -= freq[k] * symbols;
        }
        if left > 1 << 15 {
            continue;
        }
        freq[0] = left;
        for (k, f) in freq.into_iter().enumerate() {
            bytes[2 * (9 * model + k)..][..2].copy_from_slice(&(f as u16).to_le_bytes());
        }
    }
}

struct Chunk {
    bc: u8,
    stream: Vec<u8>,
    size: usize,
}

fn chunk(theirs: &fast_bcpack::Tables, r: &mut Rng) -> Chunk {
    let (mode, bc, block_bytes) = r.of(&MODES);
    let blocks = r.of(&[1, 2, 3, 5, 17, 64, 255, 256, 257, 300, 900, 3000]);
    let fragment = r.of(&[1, 2, 3, 9, 40, 300, 5000]);
    let mut stream = encode::synthetic(mode, r.next(), blocks, fragment, theirs).0;
    let at = r.below(stream.len());
    match r.below(10) {
        0 => {
            let len = r.below(4000);
            stream = (0..len).map(|_| r.next() as u8).collect();
        }
        1..=3 => {
            for _ in 0..1 + r.below(6) {
                let at = r.below(stream.len());
                stream[at] ^= 1 << r.below(8);
            }
        }
        4 => stream.truncate(at),
        5 => stream[at..].iter_mut().for_each(|b| *b = r.next() as u8),
        6 => stream.insert(at, r.next() as u8),
        7 => {
            let (byte, pad) = (r.of(&[0, 0, 1]), r.below(40));
            stream.extend(std::iter::repeat_n(byte, pad));
        }
        _ => {}
    }
    // Now and then another count than the stream was made for.
    let blocks = match r.below(12) {
        0 => 1 + r.below(2 * blocks),
        _ => blocks,
    };
    Chunk {
        bc,
        stream,
        size: blocks * block_bytes,
    }
}

/// How many streams were good, and how many were not.
fn round(seed: u64) -> [usize; 2] {
    let r = &mut Rng::new(seed);
    let mut bytes = table_bytes(seed);
    let Pair { theirs, mut ours } = pair_of(&bytes, seed);
    let shaken = r.below(4) == 0;
    if shaken {
        shake_models(&mut bytes, r);
        let (rank, dictionary) = encode::synthetic_bc2(seed);
        ours = bcrans::Tables::parse(&bytes)
            .and_then(|t| t.with_bc2(&rank, &dictionary))
            .expect("models that sum to 2^16");
    }
    let mut counts = [0; 2];
    for _ in 0..10 {
        let chunks: Vec<Chunk> = (0..1 + r.below(6)).map(|_| chunk(&theirs, r)).collect();
        let mut wants = Vec::new();
        for Chunk { bc, stream, size } in &chunks {
            let what = format!("seed {seed}, BC{bc}, {} bytes to {size}", stream.len());
            let mut want = vec![0; *size];
            let said = fast_bcpack::decode(*bc, stream, &mut want, &theirs);
            let mut first = None;
            for path in Path::all() {
                let mut out = vec![0; *size];
                let end = bcrans::decode_on(path, format(*bc), stream, &mut out, &ours);
                if !shaken {
                    assert_eq!(
                        verdict(&end, stream),
                        said.is_ok(),
                        "{what}, {path:?}: {end:?} against {said:?}"
                    );
                    assert!(said.is_err() || out == want, "{what}, {path:?}: the blocks");
                }
                let (end_first, out_first) =
                    first.get_or_insert_with(|| (end.clone(), out.clone()));
                assert_eq!(*end_first, end, "{what}, {path:?}");
                assert!(end.is_err() || *out_first == out, "{what}, {path:?}");
            }
            counts[usize::from(said.is_err())] += 1;
            wants.push(first.expect("a path"));
        }
        for path in Path::all() {
            let mut outs: Vec<Vec<u8>> = chunks.iter().map(|c| vec![0; c.size]).collect();
            let mut requests: Vec<Request<'_>> = chunks
                .iter()
                .zip(&mut outs)
                .map(|(c, out)| Request {
                    format: format(c.bc),
                    chunk: &c.stream,
                    out,
                })
                .collect();
            let ends = bcrans::decode_many_on(path, &mut requests, &ours);
            for (k, (end, out)) in wants.iter().enumerate() {
                let what = format!("seed {seed}, {k} of {}, {path:?}", chunks.len());
                assert_eq!(ends[k], *end, "{what}");
                assert!(end.is_err() || outs[k] == *out, "{what}");
            }
        }
    }
    counts
}

#[test]
fn random_chunks_decode_like_fast_bcpack() {
    let number = |name| -> Option<u64> {
        let text = std::env::var(name).ok()?;
        Some(text.parse().expect("a number"))
    };
    if let Some(seed) = number("BCRANS_FUZZ_SEED") {
        round(seed);
        return;
    }
    let Some(seconds) = number("BCRANS_FUZZ_SECONDS") else {
        let counts = (1..=20)
            .map(round)
            .fold([0; 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
        assert!(counts.iter().all(|&n| n > 100), "{counts:?} good and bad");
        return;
    };
    let clock = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .expect("a clock after 1970");
    let first = clock.as_secs() << 24;
    let end = Instant::now() + Duration::from_secs(seconds);
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|s| {
        let threads: Vec<_> = (0..threads as u64)
            .map(|thread| {
                s.spawn(move || {
                    let mut counts = [0; 2];
                    for k in 0.. {
                        if Instant::now() >= end {
                            break;
                        }
                        let [good, bad] = round(first + (thread << 16) + k);
                        counts = [counts[0] + good, counts[1] + bad];
                    }
                    counts
                })
            })
            .collect();
        let counts = threads
            .into_iter()
            .map(|t| t.join().expect("no difference"));
        let [good, bad] = counts.fold([0; 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
        println!("{good} good streams, {bad} bad ones");
    });
}
