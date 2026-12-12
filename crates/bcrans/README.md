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
file; [`Tables::parse`](src/table_file.rs) documents its layout and checks it.
BC2's rank and dictionary tables are not in that file: without
`Tables::with_bc2`, a BC2 chunk is refused with `Error::NoBc2Tables`.

## Usage

```toml
[dependencies]
bcrans = { git = "https://github.com/Bri1003/rust-libs", tag = "bcrans-v0.1.0" }
```

```rust
let tables = bcrans::Tables::parse(&std::fs::read("tables.bin")?)?;
let mut blocks = vec![0u8; block_count * 16]; // 8 bytes a block for BC1 and BC4
bcrans::decode(7, &chunk, &mut blocks, &tables)?; // the BC number: 1 to 7 (6 is BC6H)
```

`decode` writes the blocks into a buffer whose length gives the block count, and
leaves it untouched on an error. Zero padding may follow the stream; anything
else after it is an error. `bcrans::VERSION` with the table file fixes what a
decode returns: key a cache of decoded blocks with both.

A request of several chunks decodes faster with `decode_many`, which runs two
chunks at a time (see below) and gives each its own result:

```rust
let mut scratch = bcrans::Scratch::new(); // working memory, kept between calls
let mut requests = [
    bcrans::Request { bc: 1, chunk: &first, out: &mut first_blocks },
    bcrans::Request { bc: 1, chunk: &second, out: &mut second_blocks },
];
let results = bcrans::decode_many(&mut requests, &tables, &mut scratch);
```

`decode_in` is `decode` with a `Scratch` of the caller's; `decode` keeps one per
thread.

It builds with Rust 1.89 or newer, the first with stable AVX-512 intrinsics.

## Speed

The kernel that runs the lanes is picked when a chunk starts: AVX-512 (F, BW, VL,
VBMI2, BMI2) where the CPU has it, AVX2 (with POPCNT) where it does not, plain
scalar code otherwise, which is also what every other target runs. Every path
gives the same bytes and the same errors.

The lanes of a chunk are one chain of clocks, and on AVX-512 the chain is longer
than the work in it: `decode_many` runs the clocks of a second chunk in the same
loop, which fill what the first waits for. On a CPU without AVX-512 it decodes
the chunks one after the other.

`cargo bench -p bcrans` decodes synthetic streams, made by the encoder of
fast-bcpack, with this crate and with fast-bcpack, on one thread (megabytes of
blocks a second, median of five; a Zen 5 desktop CPU, AVX-512 path):

| Format | fast-bcpack 0.1.2 | `decode` | `decode_many` |
| --- | ---: | ---: | ---: |
| BC1 | 386 | 438 | 552 |
| BC2 | 376 | 487 | 608 |
| BC3 | 375 | 446 | 555 |
| BC4 | 378 | 460 | 572 |
| BC5 | 395 | 497 | 632 |
| BC6H | 221 | 258 | 291 |
| BC7 | 168 | 203 | 227 |

The symbols of these streams are random, which real textures' are not: a real
stream is smaller and decodes faster, and the figures are for comparing the
columns. On a corpus of real streams, on the same CPU and one thread, the speed
of this crate over fast-bcpack's, by path (the lower of two runs):

| Path | BC1 | BC3 | BC5 | BC6H | BC7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AVX-512, `decode` | 1.14 | 1.15 | 1.23 | 1.21 | 1.41 |
| AVX-512, `decode_many` | 1.47 | 1.51 | 1.62 | 1.47 | 1.50 |
| AVX2 | 1.04 | 1.07 | 1.11 | 1.10 | 1.34 |
| scalar (against its scalar path) | 1.14 | 1.43 | 1.31 | 1.28 | 1.25 |

fast-bcpack has no AVX-512 path: the first two rows are against its AVX2 one.

## Tests

```sh
cargo test --release -p bcrans
```

The tests decode synthetic streams and tables, made by the encoder of
[fast-bcpack](https://github.com/SergeAx/fast-bcpack) 0.1.2, with both crates and
demand the same bytes and the same refusals: every format, headers of two and
three bytes, fragments of every size, padding, truncation, damage, on every path
the CPU has and with chunks decoded together. The kernels are also held to
the scalar clocks from arbitrary states of the lanes, and the BC7 rebuild to the
field-by-field one for every control. The repository holds no game data and none
of the format's tables.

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
