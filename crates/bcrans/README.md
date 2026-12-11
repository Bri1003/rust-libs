# bcrans

A CPU decoder for **BCPack**, the rANS codec that the media decompression unit of
the Xbox Series consoles applies to block-compressed textures. It turns a chunk's
entropy-coded bytes into BC1, BC3, BC4, BC5 and BC7 blocks.

A chunk is one byte stream shared by 12 or 16 rANS lanes, one lane per field of
the block. The lanes decode to symbols; with the format's constant tables the
symbols rebuild the blocks.

| Format | Status |
| --- | --- |
| BC1, BC3, BC4, BC5, BC7 | decoded |
| BC2, BC6H | not decoded: `decode` returns `Error::UnsupportedFormat` |

The crate holds none of the format's tables. The caller supplies them as one
file; [`Tables::parse`](src/table_file.rs) documents its layout and checks it.

## Usage

```toml
[dependencies]
bcrans = { git = "https://github.com/Bri1003/rust-libs", tag = "bcrans-v0.1.0" }
```

```rust
let tables = bcrans::Tables::parse(&std::fs::read("tables.bin")?)?;
let mut blocks = vec![0u8; block_count * 16]; // 8 bytes a block for BC1 and BC4
bcrans::decode(7, &chunk, &mut blocks, &tables)?; // the BC number: 1, 3, 4, 5 or 7
```

`decode` writes the blocks into a buffer whose length gives the block count, and
leaves it untouched on an error. Zero padding may follow the stream; anything
else after it is an error. `bcrans::VERSION` with the table file fixes what a
decode returns: key a cache of decoded blocks with both.

It builds with Rust 1.88 or newer.

## Tests

```sh
cargo test --release -p bcrans
```

The tests decode synthetic streams and tables, made by the encoder of
[fast-bcpack](https://github.com/SergeAx/fast-bcpack) 0.1.2, with both crates and
demand the same bytes and the same refusals: every format, headers of two and
three bytes, fragments of every size, padding, truncation, damage. The repository
holds no game data and none of the format's tables.

## Credits

See [NOTICE](NOTICE): silicon-rans (Microsoft) for the lane decoder, bcpack-rs
(Ahmet Dedeler) for the description of the format.

## License

MIT ([LICENSE-MIT](../../LICENSE-MIT)) or Apache-2.0
([LICENSE-APACHE](../../LICENSE-APACHE)), at your option.
