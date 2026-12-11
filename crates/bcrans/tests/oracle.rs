//! The decoder against fast-bcpack 0.1.2, on the synthetic streams of its
//! encoder: every mode, headers of two and three bytes, fragments of every
//! size, padding, truncation, damage. Same bytes out, same streams refused.

use bcrans::{Path, Request};
use fast_bcpack::{
    encode::{self, Fragment},
    format::Mode,
};

struct Pair {
    theirs: fast_bcpack::Tables,
    ours: bcrans::Tables,
}

/// The synthetic table file, with the subset counts of its BC7 dictionary
/// entries (bits 6-7 of their control word) made to vary: the encoder's
/// tables leave them zero.
fn table_bytes(seed: u64) -> Vec<u8> {
    let mut bytes = encode::synthetic_tables(seed);
    let first = bytes.len() - 255 * 116;
    for k in 0..255 {
        let at = first + 116 * k;
        bytes[at] |= ((k as u8).wrapping_mul(7).wrapping_add(seed as u8) % 4) << 6;
    }
    bytes
}

fn pair(seed: u64) -> Pair {
    let bytes = table_bytes(seed);
    Pair {
        theirs: fast_bcpack::Tables::parse(&bytes).expect("their tables"),
        ours: bcrans::Tables::parse(&bytes).expect("our tables"),
    }
}

const MODES: [(Mode, u8, usize); 5] = [
    (Mode::Bc1, 1, 8),
    (Mode::Bc3, 3, 16),
    (Mode::Bc4, 4, 8),
    (Mode::Bc5, 5, 16),
    (Mode::Bc7, 7, 16),
];

/// Decodes with both and demands the same verdict and the same bytes.
#[track_caller]
fn same(p: &Pair, bc: u8, stream: &[u8], size: usize, what: &str) -> bool {
    let mut theirs = vec![0xA5u8; size];
    let mut ours = vec![0xA5u8; size];
    let t = fast_bcpack::decode(bc, stream, &mut theirs, &p.theirs);
    let o = bcrans::decode(bc, stream, &mut ours, &p.ours);
    assert_eq!(
        t.is_ok(),
        o.is_ok(),
        "{what}: fast-bcpack {t:?}, bcrans {o:?}"
    );
    for path in [Path::Scalar, Path::Avx2, Path::Avx512] {
        if !path.supported() {
            continue;
        }
        let mut other = vec![0xA5u8; size];
        let r = bcrans::decode_on(
            path,
            &mut bcrans::Scratch::new(),
            bc,
            stream,
            &mut other,
            &p.ours,
        );
        assert_eq!(o, r, "{what}: the best path and {path:?} disagree");
        assert!(other == ours, "{what}: the best path and {path:?} differ");
    }
    if t.is_ok() {
        assert!(theirs == ours, "{what}: the blocks differ");
    } else {
        assert!(
            ours.iter().all(|&b| b == 0xA5),
            "{what}: out touched on an error"
        );
    }
    t.is_ok()
}

#[test]
fn every_mode_decodes_like_fast_bcpack() {
    for seed in 1..=4u64 {
        let p = pair(seed);
        for &(mode, bc, bytes) in &MODES {
            for blocks in [1usize, 2, 3, 16, 255, 256, 257, 700] {
                for max_frag in [1usize, 2, 7, 64, 300, 70_000] {
                    let (stream, _) = encode::synthetic(
                        mode,
                        seed * 1000 + blocks as u64,
                        blocks,
                        max_frag,
                        &p.theirs,
                    );
                    let ok = same(
                        &p,
                        bc,
                        &stream,
                        blocks * bytes,
                        &format!("BC{bc} seed {seed} blocks {blocks} frag {max_frag}"),
                    );
                    assert!(ok, "a valid synthetic stream was refused");
                }
            }
        }
    }
}

#[test]
fn long_chunks_decode_like_fast_bcpack() {
    let p = pair(5);
    for &(mode, bc, bytes) in &MODES {
        for (blocks, max_frag) in [(20_000usize, 70_000usize), (20_000, 3_000), (9_000, 40)] {
            let (stream, _) =
                encode::synthetic(mode, 31 + blocks as u64, blocks, max_frag, &p.theirs);
            let ok = same(
                &p,
                bc,
                &stream,
                blocks * bytes,
                &format!("BC{bc} blocks {blocks} frag {max_frag}"),
            );
            assert!(ok, "a valid synthetic stream was refused");
        }
    }
}

#[test]
fn padding_is_accepted_and_anything_else_after_the_stream_is_not() {
    let p = pair(9);
    for &(mode, bc, bytes) in &MODES {
        let (stream, _) = encode::synthetic(mode, 77, 300, 50, &p.theirs);
        let size = 300 * bytes;
        assert!(same(&p, bc, &stream, size, "plain"));
        for pad in [1usize, 2, 7, 100] {
            let mut padded = stream.clone();
            padded.extend(std::iter::repeat_n(0u8, pad));
            assert!(same(&p, bc, &padded, size, "zero padding"));
            let last = padded.len() - 1;
            padded[last] = 1;
            assert!(!same(&p, bc, &padded, size, "dirty padding"));
        }
    }
}

#[test]
fn truncated_streams_are_refused_by_both() {
    let p = pair(5);
    for &(mode, bc, bytes) in &MODES {
        let (stream, _) = encode::synthetic(mode, 31, 40, 9, &p.theirs);
        let size = 40 * bytes;
        for cut in (0..stream.len()).step_by(3).chain([stream.len() - 1]) {
            same(
                &p,
                bc,
                &stream[..cut],
                size,
                &format!("BC{bc} cut at {cut}"),
            );
        }
    }
}

#[test]
fn damaged_streams_get_the_same_verdict() {
    let p = pair(6);
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let (mut refused, mut accepted) = (0, 0);
    for &(mode, bc, bytes) in &MODES {
        let (stream, _) = encode::synthetic(mode, 12, 60, 11, &p.theirs);
        let size = 60 * bytes;
        for _ in 0..400 {
            let mut s = stream.clone();
            for _ in 0..1 + next() % 3 {
                let at = (next() % s.len() as u64) as usize;
                s[at] ^= 1 << (next() % 8);
            }
            if same(&p, bc, &s, size, &format!("BC{bc} damaged")) {
                accepted += 1;
            } else {
                refused += 1;
            }
        }
    }
    // The check is only worth something if both verdicts occur.
    assert!(
        refused > 100 && accepted > 10,
        "refused {refused}, accepted {accepted}"
    );
}

#[test]
fn bad_sizes_and_formats_are_refused() {
    let p = pair(2);
    let (stream, _) = encode::synthetic(Mode::Bc1, 1, 4, 8, &p.theirs);
    let mut out = vec![0u8; 32];
    assert!(bcrans::decode(2, &stream, &mut out, &p.ours).is_err());
    assert!(bcrans::decode(6, &stream, &mut out, &p.ours).is_err());
    assert!(bcrans::decode(0, &stream, &mut out, &p.ours).is_err());
    assert!(bcrans::decode(8, &stream, &mut out, &p.ours).is_err());
    assert!(bcrans::decode(1, &stream, &mut [], &p.ours).is_err());
    assert!(bcrans::decode(1, &stream, &mut out[..31], &p.ours).is_err());
}

/// A stream from lane symbols, in fragments of 97.
fn restream(mode: Mode, lanes: &[Vec<u16>]) -> Vec<u8> {
    let fragments: Vec<Vec<Fragment>> = lanes
        .iter()
        .map(|s| {
            s.chunks(97)
                .map(|c| Fragment {
                    symbols: c.to_vec(),
                    q: 3,
                    z: 0,
                })
                .collect()
        })
        .collect();
    encode::encode_lanes(mode.alphabet_bits(), &fragments).expect("encodes")
}

#[test]
fn a_bad_bc7_control_refuses_the_chunk_whole() {
    let p = pair(3);
    let (_, lanes) = encode::synthetic(Mode::Bc7, 5, 300, 50, &p.theirs);
    let size = 300 * 16;
    assert!(same(
        &p,
        7,
        &restream(Mode::Bc7, &lanes),
        size,
        "the control stream, as it is"
    ));
    // The reserved bit of the O symbol.
    let mut reserved = lanes.clone();
    reserved[15][2 * 123 + 1] |= 16;
    assert!(!same(
        &p,
        7,
        &restream(Mode::Bc7, &reserved),
        size,
        "reserved bit"
    ));
    // A code the table has no header for: find one, put it in the last block.
    let used: std::collections::HashSet<u16> = lanes[15]
        .chunks(2)
        .map(|c| (c[1] & 15) << 5 | (c[0] & 31))
        .collect();
    let bytes = table_bytes(3);
    let words = &bytes[2304 + 704..2304 + 704 + 1024];
    let unused = (0..512u16)
        .find(|&code| words[2 * code as usize] == 0 && words[2 * code as usize + 1] == 0)
        .expect("512 codes, 285 used");
    let _ = used;
    let mut unknown = lanes.clone();
    unknown[15][2 * 299] = unused & 31;
    unknown[15][2 * 299 + 1] = unused >> 5;
    assert!(!same(
        &p,
        7,
        &restream(Mode::Bc7, &unknown),
        size,
        "unknown control"
    ));
}

#[test]
fn extreme_symbols_wrap_the_same_way() {
    let p = pair(4);
    for &(mode, bc, bytes) in &MODES {
        let blocks = 600;
        let (_, base) = encode::synthetic(mode, 8, blocks, 50, &p.theirs);
        for pattern in 0..3 {
            let lanes: Vec<Vec<u16>> = base
                .iter()
                .enumerate()
                .map(|(l, s)| {
                    // BC7's control lane stays as it is: it is no residual.
                    if mode == Mode::Bc7 && l == 15 {
                        return s.clone();
                    }
                    let top = (1u16 << (mode.alphabet_bits()[l] + 1)) - 1;
                    s.iter()
                        .enumerate()
                        .map(|(i, &v)| match pattern {
                            0 => top,
                            1 => 0,
                            _ => {
                                if i % 3 == 0 {
                                    top
                                } else {
                                    v & 1
                                }
                            }
                        })
                        .collect()
                })
                .collect();
            let ok = same(
                &p,
                bc,
                &restream(mode, &lanes),
                blocks * bytes,
                &format!("BC{bc} pattern {pattern}"),
            );
            assert!(ok, "BC{bc} pattern {pattern} was refused");
        }
    }
}

#[test]
fn chunks_decoded_together_decode_like_chunks_decoded_alone() {
    let p = pair(11);
    // Chunks of every mode, short and long, some damaged: a batch of them
    // runs two at a time and each one must give what fast-bcpack gives.
    let mut chunks: Vec<(u8, Vec<u8>, usize)> = Vec::new();
    for round in 0..14u64 {
        let (mode, bc, bytes) = MODES[(round as usize * 3) % MODES.len()];
        let blocks = [1usize, 40, 700, 5_000, 300, 19_000, 2][round as usize % 7];
        let (mut stream, _) = encode::synthetic(
            mode,
            500 + round,
            blocks,
            [3usize, 90, 4_000][round as usize % 3],
            &p.theirs,
        );
        if round % 5 == 4 {
            // Cut short: the same refusal, and nothing written.
            stream.truncate(stream.len() / 2);
        }
        chunks.push((bc, stream, blocks * bytes));
    }
    chunks.push((9, vec![0; 8], 64));
    for take in [1usize, 2, 3, 5, chunks.len()] {
        for path in [Path::Best, Path::Scalar, Path::Avx2, Path::Avx512] {
            if !path.supported() {
                continue;
            }
            let mut outs: Vec<Vec<u8>> = chunks[..take].iter().map(|c| vec![0xA5u8; c.2]).collect();
            let mut requests: Vec<Request<'_>> = chunks[..take]
                .iter()
                .zip(outs.iter_mut())
                .map(|(c, out)| Request {
                    bc: c.0,
                    chunk: &c.1,
                    out,
                })
                .collect();
            let results =
                bcrans::decode_many_on(path, &mut requests, &p.ours, &mut bcrans::Scratch::new());
            drop(requests);
            assert_eq!(results.len(), take);
            for (k, ((bc, stream, size), out)) in chunks[..take].iter().zip(&outs).enumerate() {
                let mut theirs = vec![0xA5u8; *size];
                let t = fast_bcpack::decode(*bc, stream, &mut theirs, &p.theirs);
                let what = format!("{path:?} of {take}: chunk {k} (BC{bc})");
                assert_eq!(
                    t.is_ok(),
                    results[k].is_ok(),
                    "{what}: {t:?} against {:?}",
                    results[k]
                );
                if t.is_ok() {
                    assert!(&theirs == out, "{what}: the blocks differ");
                } else {
                    assert!(
                        out.iter().all(|&b| b == 0xA5),
                        "{what}: out touched on an error"
                    );
                }
            }
        }
    }
}
