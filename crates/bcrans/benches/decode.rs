//! The speed of `decode` and `decode_many` against fast-bcpack, in megabytes of
//! blocks a second, on the synthetic streams of fast-bcpack's encoder: for every
//! path the CPU has.
//!
//! `cargo bench -p bcrans`. The symbols of these streams are random, which
//! real textures' are not: a stream of real blocks is smaller and decodes
//! faster. Compare the columns, not the figures with another corpus's.

use std::{hint::black_box, time::Instant};

use bcrans::{Format, Path, Request};
use fast_bcpack::{encode, format::Mode};

/// The encoder's tables, with the subset counts of the BC7 dictionary entries
/// made to vary, as the tests do.
fn table_bytes(seed: u64) -> Vec<u8> {
    let mut bytes = encode::synthetic_tables(seed);
    let first = bytes.len() - 255 * 116;
    for k in 0..255 {
        bytes[first + 116 * k] |= ((k as u8).wrapping_mul(7).wrapping_add(seed as u8) % 4) << 6;
    }
    bytes
}

/// Each chunk is timed on its own, and the best of these many times counts: what
/// else the machine does then only adds to some of them.
const ROUNDS: usize = 15;

fn main() {
    let bytes = table_bytes(1);
    let (rank, dictionary) = encode::synthetic_bc2(1);
    let theirs = fast_bcpack::Tables::parse(&bytes)
        .and_then(|t| t.with_bc2(&rank, &dictionary))
        .expect("their tables");
    let ours = bcrans::Tables::parse(&bytes)
        .and_then(|t| t.with_bc2(&rank, &dictionary))
        .expect("our tables");
    let paths: Vec<Path> = Path::all().collect();
    println!(
        "bcrans {}; megabytes of blocks a second, one thread: decode / decode_many",
        bcrans::VERSION
    );
    print!("| format | fast-bcpack |");
    paths.iter().for_each(|path| print!(" {path:?} |"));
    print!("\n| --- | ---: |");
    paths.iter().for_each(|_| print!(" ---: |"));
    println!();
    for (mode, bc) in [
        (Mode::Bc1, 1),
        (Mode::Bc2, 2),
        (Mode::Bc3, 3),
        (Mode::Bc4, 4),
        (Mode::Bc5, 5),
        (Mode::Bc6h, 6),
        (Mode::Bc7, 7),
    ] {
        let format = Format::try_from(bc).expect("a BC number");
        let size = 256 << 10;
        let blocks = size / format.block_bytes();
        // Even seeds: the encoder makes the same stream of an even seed and the
        // next, and two equal chunks together would stop at the same clocks.
        let chunks: Vec<Vec<u8>> = (0..8)
            .map(|k| encode::synthetic(mode, 100 + 2 * k, blocks, 4_000, &theirs).0)
            .collect();
        let mut outs = vec![vec![0u8; size]; chunks.len()];
        // Megabytes a second of `of` blocks, from the best time of `pass`.
        let rate = |of: usize, pass: &mut dyn FnMut()| {
            let seconds = (0..ROUNDS).map(|_| {
                let start = Instant::now();
                pass();
                start.elapsed().as_secs_f64()
            });
            of as f64 / 1e6 / seconds.fold(f64::MAX, f64::min)
        };
        // The harmonic mean: the speed on all of them.
        let mean =
            |rates: Vec<f64>| rates.len() as f64 / rates.iter().map(|rate| 1.0 / rate).sum::<f64>();
        let out = &mut vec![0u8; size];
        let reference = mean(
            chunks
                .iter()
                .map(|chunk| {
                    rate(size, &mut || {
                        fast_bcpack::decode(bc, chunk, out, &theirs).expect("a synthetic stream");
                        black_box(&out);
                    })
                })
                .collect(),
        );
        print!("| {format:?} | {reference:.0} |");
        for &path in &paths {
            let alone = mean(
                chunks
                    .iter()
                    .map(|chunk| {
                        rate(size, &mut || {
                            bcrans::decode_on(path, format, chunk, out, &ours)
                                .expect("a synthetic stream");
                            black_box(&out);
                        })
                    })
                    .collect(),
            );
            let together = rate(size * chunks.len(), &mut || {
                let mut requests: Vec<Request<'_>> = chunks
                    .iter()
                    .zip(&mut outs)
                    .map(|(chunk, out)| Request { format, chunk, out })
                    .collect();
                for end in bcrans::decode_many_on(path, &mut requests, &ours) {
                    end.expect("a synthetic stream");
                }
                black_box(&outs);
            });
            print!(" {alone:.0} / {together:.0} |");
        }
        println!();
    }
}
