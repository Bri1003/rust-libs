//! The speed of `decode` and `decode_many` against fast-bcpack, in megabytes of
//! blocks a second, on the synthetic streams of fast-bcpack's encoder.
//!
//! `cargo bench -p bcrans`. The symbols of these streams are random, which
//! real textures' are not: a stream of real blocks is smaller and decodes
//! faster. Compare the columns, not the figures with another corpus's.

use std::{hint::black_box, time::Instant};

use bcrans::{Path, Request};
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

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Runs `pass` enough times for a quarter of a second and returns megabytes a
/// second of `bytes` per pass.
fn rate(bytes: usize, reps: usize, mut pass: impl FnMut()) -> f64 {
    let start = Instant::now();
    for _ in 0..reps {
        pass();
    }
    (bytes * reps) as f64 / 1e6 / start.elapsed().as_secs_f64()
}

fn main() {
    let bytes = table_bytes(1);
    let (rank, dictionary) = encode::synthetic_bc2(1);
    let theirs = fast_bcpack::Tables::parse(&bytes)
        .and_then(|t| t.with_bc2(&rank, &dictionary))
        .expect("their tables");
    let ours = bcrans::Tables::parse(&bytes)
        .and_then(|t| t.with_bc2(&rank, &dictionary))
        .expect("our tables");
    let wide = Path::Avx512.supported();
    println!(
        "bcrans {}, {} path; megabytes of blocks a second, one thread, median of 5",
        bcrans::VERSION,
        if wide {
            "AVX-512"
        } else if Path::Avx2.supported() {
            "AVX2"
        } else {
            "scalar"
        }
    );
    println!("| format | fast-bcpack | decode | decode_many |");
    println!("| --- | ---: | ---: | ---: |");
    for (name, mode, bc, block_bytes) in [
        ("BC1", Mode::Bc1, 1u8, 8usize),
        ("BC2", Mode::Bc2, 2, 16),
        ("BC3", Mode::Bc3, 3, 16),
        ("BC4", Mode::Bc4, 4, 8),
        ("BC5", Mode::Bc5, 5, 16),
        ("BC6H", Mode::Bc6h, 6, 16),
        ("BC7", Mode::Bc7, 7, 16),
    ] {
        let blocks = 32_768;
        let size = blocks * block_bytes;
        // Even seeds: the encoder makes the same stream of an even seed and the
        // next, and two equal chunks together would stop at the same clocks.
        let chunks: Vec<Vec<u8>> = (0..8)
            .map(|k| encode::synthetic(mode, 100 + 2 * k, blocks, 4_000, &theirs).0)
            .collect();
        let mut outs = vec![vec![0u8; size]; chunks.len()];
        let total = size * chunks.len();
        let mut alone = || {
            for (chunk, out) in chunks.iter().zip(&mut outs) {
                bcrans::decode(bc, chunk, out, &ours).expect("a synthetic stream");
                black_box(&out);
            }
        };
        let mut theirs_pass = || {
            let mut out = vec![0u8; size];
            for chunk in &chunks {
                fast_bcpack::decode(bc, chunk, &mut out, &theirs).expect("a synthetic stream");
                black_box(&out);
            }
        };
        let mut scratch = bcrans::Scratch::new();
        let mut outs2 = vec![vec![0u8; size]; chunks.len()];
        let mut together = || {
            let mut requests: Vec<Request<'_>> = chunks
                .iter()
                .zip(&mut outs2)
                .map(|(chunk, out)| Request { bc, chunk, out })
                .collect();
            for r in bcrans::decode_many(&mut requests, &ours, &mut scratch) {
                r.expect("a synthetic stream");
            }
            black_box(&outs2);
        };
        // A pass of each to warm up and to size the samples.
        let once = Instant::now();
        theirs_pass();
        let reps = ((0.25 / once.elapsed().as_secs_f64()) as usize).max(1);
        alone();
        together();
        let mut samples = [Vec::new(), Vec::new(), Vec::new()];
        for _ in 0..5 {
            samples[0].push(rate(total, reps, &mut theirs_pass));
            samples[1].push(rate(total, reps, &mut alone));
            samples[2].push(rate(total, reps, &mut together));
        }
        let [a, b, c] = samples.map(median);
        println!("| {name} | {a:.0} | {b:.0} | {c:.0} |");
    }
}
