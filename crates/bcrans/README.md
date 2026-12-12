# bcrans

A CPU decoder for **BCPack**, the rANS codec that the media decompression unit of
the Xbox Series consoles applies to block-compressed textures. It turns a chunk's
entropy-coded bytes into BC1 to BC7 blocks.

A chunk is one byte stream shared by 12 to 16 rANS lanes, one lane per field of
the block. The lanes decode to symbols; with the format's constant tables the
symbols rebuild the blocks.

| Format | Status |
| --- | --- |
| BC1, BC3, BC4, BC5, BC6H, BC7 | decoded |
| BC2 | decoded, with the two tables the table file lacks: `Tables::with_bc2` |

The crate holds none of the format's tables. The caller supplies them as one
file; [`Tables::parse`](src/tables.rs) documents its layout and checks it.
BC2's rank and dictionary tables are not in that file: without
`Tables::with_bc2`, a BC2 chunk is refused with `Error::NoBc2Tables`.

## Usage

```toml
[dependencies]
bcrans = { git = "https://github.com/Bri1003/rust-libs", tag = "bcrans-v0.2.0" }
```

```rust
use bcrans::Format;

let tables = bcrans::Tables::parse(&std::fs::read("tables.bin")?)?;
let mut blocks = vec![0u8; block_count * Format::Bc7.block_bytes()];
let read = bcrans::decode(Format::Bc7, &chunk, &mut blocks, &tables)?;
```

`decode` writes the blocks into a buffer whose length gives the block count, and
returns how many bytes of the chunk the stream has. What follows the stream is not
looked at: a caller to whom it matters has `&chunk[read..]`. On an error the
blocks in the buffer are of no use. `bcrans::VERSION` with the table file fixes
what a decode returns: key a cache of decoded blocks with both.

Several chunks decode faster with `decode_many`, which runs up to four at a time
(see below) and gives each its own result, in the order of the requests:

```rust
let mut requests = [
    bcrans::Request { format: Format::Bc1, chunk: &first, out: &mut first_blocks },
    bcrans::Request { format: Format::Bc7, chunk: &second, out: &mut second_blocks },
];
let results = bcrans::decode_many(&mut requests, &tables);
```

The memory a decode works in is fixed, whatever the sizes of the chunks, and on
the stack: up to about 100 KiB. `decode` allocates nothing.

It builds with Rust 1.89 or newer, the first with stable AVX-512 intrinsics, and
depends on no other crate.

## Speed

The widest path that the CPU has is picked at run time: AVX-512 (as Ice Lake and
Zen 4 have it), AVX2, SSE4.1, NEON, or plain code for everything else. The lanes
and the blocks both go through vector registers. Every path gives the same bytes
and the same errors.

The lanes of a chunk are one chain of clocks, and the chain is longer than the
work in it: `decode_many` runs the clocks of other chunks in the same loop, which
fill what the first waits for. It runs four at a time on AVX-512, two in a
register, and two at a time on the other vector paths. It gains the most from
chunks of like sizes, and nothing from one large chunk among small ones.

`cargo bench -p bcrans` decodes synthetic streams, made by the encoder of
fast-bcpack, with this crate and with fast-bcpack, on one thread. Megabytes of
blocks a second on a Zen 5 desktop CPU, `decode` / `decode_many`:

| Format | fast-bcpack 0.2.0 | AVX-512 | AVX2 | SSE4.1 | Plain |
| --- | ---: | ---: | ---: | ---: | ---: |
| BC1 | 403 | 601 / 1007 | 540 / 644 | 361 / 370 | 92 / 92 |
| BC2 | 391 | 635 / 1000 | 578 / 677 | 377 / 378 | 73 / 73 |
| BC3 | 387 | 650 / 1085 | 585 / 698 | 379 / 385 | 98 / 98 |
| BC4 | 395 | 621 / 1057 | 567 / 668 | 366 / 367 | 95 / 95 |
| BC5 | 411 | 657 / 1092 | 589 / 699 | 378 / 385 | 97 / 97 |
| BC6H | 224 | 488 / 803 | 410 / 482 | 265 / 268 | 37 / 38 |
| BC7 | 170 | 449 / 768 | 369 / 432 | 224 / 227 | 39 / 39 |

The symbols of these streams are random, which real textures' are not: a real
stream is smaller and decodes faster, and the figures are for comparing the
columns. On a corpus of real streams, on the same CPU and one thread, the speed
of this crate over fast-bcpack's on the same instructions, or on the nearest ones
below that it has a path for (the lower of two runs; `decode_many` on batches of
sixteen chunks of any size):

| Path | BC1 | BC3 | BC5 | BC6H | BC7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AVX-512, `decode` | 1.47 | 1.66 | 1.55 | 2.01 | 2.84 |
| AVX-512, `decode_many` | 2.27 | 1.56 | 2.72 | 2.35 | 3.83 |
| AVX2, `decode` | 1.34 | 1.49 | 1.41 | 1.73 | 2.38 |
| AVX2, `decode_many` | 1.59 | 1.53 | 1.73 | 1.94 | 2.69 |
| SSE4.1, `decode` | 2.55 | 3.33 | 3.08 | 4.33 | 3.99 |
| SSE4.1, `decode_many` | 2.70 | 3.39 | 3.31 | 4.37 | 4.11 |
| plain | 0.71 | 0.97 | 0.89 | 0.62 | 0.75 |

fast-bcpack has an AVX2 path and a scalar one. The corpus has only three chunks
of BC3 and four of BC6H, too few to fill a batch.

The plain path is there for the CPUs and the targets without any of the others.
It is slower than fast-bcpack's scalar one, which looks symbols up in tables of
megabytes: here no path has those.

## Tests

```sh
cargo test -p bcrans
BCRANS_FUZZ_SECONDS=600 cargo test -p bcrans --test fuzz -- --nocapture
RUSTFLAGS="-C target-feature=+avx2,+popcnt" cargo +nightly miri test -p bcrans --lib
```

The tests decode synthetic streams and tables, made by the encoder of
[fast-bcpack](https://github.com/SergeAx/fast-bcpack) 0.2.0, with both crates and
demand the same bytes and the same refusals: every format, headers of two and
three bytes, fragments of every size, truncation, damage, on every path the CPU
has and with chunks decoded together. The fuzz test does the same on random
streams, good and damaged, for as long as it is told. Below that, each vector
operation is held to the plain one, the kernels of the lanes to the clock of the
design, state by state, and the rebuild of each format to a field-by-field one,
for every control of BC6H and BC7.

CI runs the AVX2, SSE4.1 and plain paths on Linux and Windows, the NEON one on
macOS, and the unit tests under Miri, also for a big-endian CPU. Its machines need not have AVX-512: that
path is tested where it is there. The repository holds no game data and none of
the format's tables.

## Credits

See [NOTICE](NOTICE): silicon-rans (Microsoft) for the lane decoder, bcpack-rs
(Ahmet Dedeler) for the description of the format, and
[fast-bcpack](https://github.com/SergeAx/fast-bcpack) (Sergey Aksenov), from
which the BC2 and BC6H reconstruction is ported and the kernels' symbol search and
state update are adapted (those files keep its header), and whose encoder and
decoder the tests and the benchmark are held against.

## License

MIT ([LICENSE-MIT](../../LICENSE-MIT)) or Apache-2.0
([LICENSE-APACHE](../../LICENSE-APACHE)), at your option.
