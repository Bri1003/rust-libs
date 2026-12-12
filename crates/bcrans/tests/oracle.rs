//! The decoder against fast-bcpack 0.1.2, on the synthetic streams of its
//! encoder: every mode, headers of two and three bytes, fragments of every
//! size, padding, truncation, damage. Same bytes out, same streams refused.

use bcrans::{Error, Format, Path, Request};
use fast_bcpack::{
    encode::{self, Fragment},
    format::{self, Mode},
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
    let (rank, dictionary) = encode::synthetic_bc2(seed);
    Pair {
        theirs: fast_bcpack::Tables::parse(&bytes)
            .and_then(|t| t.with_bc2(&rank, &dictionary))
            .expect("their tables"),
        ours: bcrans::Tables::parse(&bytes)
            .and_then(|t| t.with_bc2(&rank, &dictionary))
            .expect("our tables"),
    }
}

const MODES: [(Mode, u8, usize); 7] = [
    (Mode::Bc1, 1, 8),
    (Mode::Bc2, 2, 16),
    (Mode::Bc3, 3, 16),
    (Mode::Bc4, 4, 8),
    (Mode::Bc5, 5, 16),
    (Mode::Bc6h, 6, 16),
    (Mode::Bc7, 7, 16),
];

/// What fast-bcpack says of the stream that bcrans judged: it also refuses one
/// with anything but zeros after it, of which bcrans tells where it ends.
fn verdict(ours: &Result<usize, Error>, stream: &[u8]) -> bool {
    ours.as_ref()
        .is_ok_and(|&end| stream[end..].iter().all(|&b| b == 0))
}

fn format(bc: u8) -> Format {
    Format::try_from(bc).expect("a BC number")
}

/// Decodes with both, on every path the CPU has, and demands the same verdict and
/// the same bytes.
#[track_caller]
fn same(p: &Pair, bc: u8, stream: &[u8], size: usize, what: &str) -> bool {
    let mut theirs = vec![0xA5u8; size];
    let mut ours = vec![0xA5u8; size];
    let t = fast_bcpack::decode(bc, stream, &mut theirs, &p.theirs);
    let o = bcrans::decode(format(bc), stream, &mut ours, &p.ours);
    assert_eq!(
        t.is_ok(),
        verdict(&o, stream),
        "{what}: fast-bcpack {t:?}, bcrans {o:?}"
    );
    for path in Path::all() {
        let mut other = vec![0xA5u8; size];
        let r = bcrans::decode_on(path, format(bc), stream, &mut other, &p.ours);
        assert_eq!(o, r, "{what}: the best path and {path:?} disagree");
        if o.is_ok() {
            assert!(other == ours, "{what}: the best path and {path:?} differ");
        }
    }
    if t.is_ok() {
        assert!(theirs == ours, "{what}: the blocks differ");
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
fn the_end_of_the_stream_is_told_whatever_follows() {
    let p = pair(9);
    for &(mode, bc, bytes) in &MODES {
        let (stream, _) = encode::synthetic(mode, 77, 300, 50, &p.theirs);
        let size = 300 * bytes;
        for pad in [0usize, 1, 2, 7, 100] {
            for byte in [0u8, 1, 0xFF] {
                let mut padded = stream.clone();
                padded.extend(std::iter::repeat_n(byte, pad));
                let ok = same(&p, bc, &padded, size, &format!("BC{bc}, {pad} of {byte}"));
                assert_eq!(ok, pad == 0 || byte == 0);
                for path in Path::all() {
                    let mut out = vec![0; size];
                    let end = bcrans::decode_on(path, format(bc), &padded, &mut out, &p.ours);
                    assert_eq!(end, Ok(stream.len()), "BC{bc} on {path:?}");
                }
            }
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
fn bad_sizes_are_refused() {
    let p = pair(2);
    for &(mode, bc, block_bytes) in &MODES {
        let (stream, _) = encode::synthetic(mode, 1, 4, 8, &p.theirs);
        let mut out = vec![0u8; 4 * block_bytes];
        for len in [0, 1, 4 * block_bytes - 1] {
            assert_eq!(
                bcrans::decode(format(bc), &stream, &mut out[..len], &p.ours),
                Err(Error::OutputSize { len, block_bytes })
            );
        }
    }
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
                    // The control lane of BC6H and BC7 stays as it is: it is no
                    // residual.
                    if matches!(mode, Mode::Bc6h | Mode::Bc7) && l == 15 {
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
    // Chunks of every mode, short and long, some damaged: several run at a time
    // and each one must give what fast-bcpack gives.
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
            // Cut short: the same refusal.
            stream.truncate(stream.len() / 2);
        }
        chunks.push((bc, stream, blocks * bytes));
    }
    // Not a whole number of blocks.
    chunks.push((7, vec![0; 8], 63));
    for take in [0usize, 1, 2, 3, 4, 5, chunks.len()] {
        for path in Path::all() {
            let mut outs: Vec<Vec<u8>> = chunks[..take].iter().map(|c| vec![0xA5u8; c.2]).collect();
            let mut requests: Vec<Request<'_>> = chunks[..take]
                .iter()
                .zip(outs.iter_mut())
                .map(|(c, out)| Request {
                    format: format(c.0),
                    chunk: &c.1,
                    out,
                })
                .collect();
            let results = bcrans::decode_many_on(path, &mut requests, &p.ours);
            drop(requests);
            assert_eq!(results.len(), take);
            for (k, ((bc, stream, size), out)) in chunks[..take].iter().zip(&outs).enumerate() {
                let mut theirs = vec![0xA5u8; *size];
                let t = fast_bcpack::decode(*bc, stream, &mut theirs, &p.theirs);
                let what = format!("{path:?} of {take}: chunk {k} (BC{bc})");
                assert_eq!(
                    t.is_ok(),
                    verdict(&results[k], stream),
                    "{what}: {t:?} against {:?}",
                    results[k]
                );
                if t.is_ok() {
                    assert!(&theirs == out, "{what}: the blocks differ");
                }
            }
        }
    }
}

/// Lane symbols for `blocks` blocks of a mode with `lanes` lanes, all zero.
fn rows(lanes: usize, blocks: usize) -> Vec<Vec<u16>> {
    vec![vec![0; blocks * 2]; lanes]
}

/// Block `b`'s references in lanes 0 and 1.
fn refs(s: &mut [Vec<u16>], b: usize, endpoint: usize, index: usize) {
    let (d, x) = format::reference_codes(endpoint, index);
    for (l, v) in [(0, d), (1, x)] {
        let (e, o) = format::deinterleave(v);
        s[l][2 * b] = e;
        s[l][2 * b + 1] = o;
    }
}

#[test]
fn every_bc6h_control_is_judged_alike() {
    let p = pair(21);
    for mode in 0..32u16 {
        for part in 0..32u16 {
            let mut s = rows(16, 1);
            s[15] = vec![mode, part];
            let ok = same(
                &p,
                6,
                &restream(Mode::Bc6h, &s),
                16,
                &format!("BC6H mode {mode} partition {part}"),
            );
            assert_eq!(ok, mode < 14, "mode {mode} partition {part}");
        }
    }
}

#[test]
fn one_region_bc6h_modes_ignore_the_partition() {
    let p = pair(22);
    for mode in 10..14u16 {
        let blocks = |part: u16| {
            let mut s = rows(16, 1);
            s[15] = vec![mode, part];
            s[2][1] = 3;
            s[14][0] = 5;
            let mut out = [0u8; 16];
            bcrans::decode(Format::Bc6h, &restream(Mode::Bc6h, &s), &mut out, &p.ours)
                .expect("a block");
            out
        };
        for part in 1..32 {
            assert_eq!(blocks(part), blocks(0), "mode {mode} partition {part}");
        }
    }
}

#[test]
fn every_dictionary_slot_is_reached_alike() {
    let p = pair(23);
    for (mode, bc, lanes, control) in [(Mode::Bc2, 2u8, 15, None), (Mode::Bc6h, 6, 16, Some(10))] {
        for slot in 1..=255usize {
            for (ep, ix) in [(slot, 0), (0, slot), (slot, 255 - slot + 1)] {
                // Two blocks: the second reaches back into the chunk too.
                let mut s = rows(lanes, 2);
                if let Some(c) = control {
                    s[15][0] = c;
                    s[15][2] = c;
                }
                refs(&mut s, 0, ep, ix);
                refs(&mut s, 1, 1, ep % 2 + 1);
                s[2][1] = 1;
                s[5][0] = 3;
                let ok = same(
                    &p,
                    bc,
                    &restream(mode, &s),
                    32,
                    &format!("BC{bc} slot {slot} ({ep}, {ix})"),
                );
                assert!(ok);
            }
        }
    }
}

#[test]
fn bc2_follows_the_endpoint_reference_for_alpha_and_the_index_one_for_positions() {
    let mut rank = [[0u8; 4]; 256];
    rank[5] = [1, 2, 3, 0];
    let mut dictionary: bcrans::Bc2Dictionary = [([0; 16], [0; 6], [0; 16]); 255];
    dictionary[0] = ([15; 16], [1, 2, 3, 4, 5, 6], [1; 16]);
    let ours = bcrans::Tables::parse(&table_bytes(1))
        .and_then(|t| t.with_bc2(&rank, &dictionary))
        .expect("tables");
    let mut s = rows(15, 2);
    refs(&mut s, 0, 1, 0);
    s[2][0] = format::zigzag(1); // pixel 0's alpha
    s[10][0] = format::zigzag(-1); // R0
    s[11][1] = format::zigzag(2); // G1
    s[13][0] = 5; // top-left quadrant
    refs(&mut s, 1, 1, 2);
    let stream = restream(Mode::Bc2, &s);
    let block = |alpha: u64, c0: u16, c1: u16, codes: u32| {
        [
            &alpha.to_le_bytes()[..],
            &c0.to_le_bytes(),
            &c1.to_le_bytes(),
            &codes.to_le_bytes(),
        ]
        .concat()
    };
    let (c0, c1) = (2 << 5 | 3, 4 << 11 | 7 << 5 | 6);
    let want = [
        block(0x7777_7777_7777_7778, c0, c1, 2 | 3 << 2 | 1 << 8),
        block(0x7777_7777_7777_7778, c0, c1, 0xaaaa_aaaa),
    ]
    .concat();
    let mut out = vec![0u8; 32];
    bcrans::decode(Format::Bc2, &stream, &mut out, &ours).expect("decodes");
    assert_eq!(out, want);
}

#[test]
fn bc2_needs_its_tables_and_checks_them() {
    let bytes = table_bytes(1);
    let bare = bcrans::Tables::parse(&bytes).expect("tables");
    let p = pair(1);
    let (stream, _) = encode::synthetic(Mode::Bc2, 1, 4, 64, &p.theirs);
    let mut out = [0u8; 64];
    assert_eq!(
        bcrans::decode(Format::Bc2, &stream, &mut out, &bare),
        Err(bcrans::Error::NoBc2Tables)
    );
    assert!(
        fast_bcpack::decode(
            2,
            &stream,
            &mut [0u8; 64],
            &fast_bcpack::Tables::parse(&bytes).unwrap()
        )
        .is_err()
    );
    assert!(bcrans::decode(Format::Bc2, &stream, &mut out, &p.ours).is_ok());

    let with = |rank: &[[u8; 4]; 256], dictionary: &bcrans::Bc2Dictionary| {
        let theirs = fast_bcpack::Tables::parse(&bytes)
            .unwrap()
            .with_bc2(rank, dictionary)
            .is_ok();
        let ours = bcrans::Tables::parse(&bytes)
            .unwrap()
            .with_bc2(rank, dictionary)
            .is_ok();
        assert_eq!(theirs, ours, "the two crates judge the BC2 tables alike");
        ours
    };
    let rank = [[0u8; 4]; 256];
    let dictionary: bcrans::Bc2Dictionary = [([0; 16], [0; 6], [0; 16]); 255];
    assert!(with(&rank, &dictionary));
    let mut bad = rank;
    bad[255][3] = 4;
    assert!(!with(&bad, &dictionary));
    for (field, value) in [
        (0, 16),
        (16, 32),
        (17, 64),
        (18, 32),
        (19, 32),
        (20, 64),
        (21, 32),
        (22, 4),
    ] {
        for (v, ok) in [(value - 1, true), (value, false)] {
            let mut d = dictionary;
            let e = &mut d[254];
            match field {
                0..16 => e.0[field] = v,
                16..22 => e.1[field - 16] = v,
                _ => e.2[field - 22] = v,
            }
            assert_eq!(with(&rank, &d), ok, "field {field} = {v}");
        }
    }
}

/// The paths that the test run counts on, so that one which is not there fails it
/// instead of going untested: `BCRANS_PATHS` names them.
#[test]
fn the_paths_the_run_names_are_there() {
    let all: Vec<String> = Path::all().map(|path| format!("{path:?}")).collect();
    for path in std::env::var("BCRANS_PATHS")
        .iter()
        .flat_map(|p| p.split(','))
    {
        assert!(all.iter().any(|p| p == path), "{path} is not among {all:?}");
    }
}

#[test]
fn table_files_are_judged_alike() {
    let bytes = table_bytes(3);
    let verdict = |b: &[u8]| {
        (
            fast_bcpack::Tables::parse(b).is_ok(),
            bcrans::Tables::parse(b).is_ok(),
        )
    };
    assert_eq!(verdict(&bytes), (true, true));
    assert_eq!(verdict(&bytes[1..]), (false, false));
    assert_eq!(verdict(&[bytes.clone(), vec![0]].concat()), (false, false));
    // The models and the rank tables, sampled; the control words; and every
    // byte of three dictionary entries of each format.
    let dictionary = 2304 + 704 + 1024;
    let mut offsets: Vec<usize> = (0..dictionary).step_by(23).collect();
    let mut section = dictionary;
    for entry in [22, 40, 18, 36, 58, 116] {
        for k in [0, 1, 254] {
            offsets.extend(section + k * entry..section + (k + 1) * entry);
        }
        section += 255 * entry;
    }
    assert_eq!(section, bytes.len());
    let (mut refused, mut accepted) = (0, 0);
    for at in offsets {
        for how in [0xFFu8, 0x80, 0x01] {
            let mut b = bytes.clone();
            b[at] = match how {
                0x01 => b[at].wrapping_add(1),
                x => b[at] ^ x,
            };
            let (theirs, ours) = verdict(&b);
            assert_eq!(theirs, ours, "byte {at} changed by {how:#x}");
            if ours {
                accepted += 1;
            } else {
                refused += 1;
            }
        }
    }
    assert!(
        refused > 300 && accepted > 300,
        "refused {refused}, accepted {accepted}"
    );
}
