# rust-libs

Reusable Rust libraries, one crate per folder in `crates/`.

| Crate | What it is |
| --- | --- |
| [`hold`](crates/hold) | A global allocator that keeps the blocks it frees, and gives back to the system, a little at a time, those the program no longer uses. |
| [`haul`](crates/haul) | Reads files at the speed of the disk, the urgent parts first, into memory made once: for games and programs that stream. |
| [`bcrans`](crates/bcrans) | A decoder for BCPack, the rANS streams of the Xbox Series decompression unit: BC1 to BC7 blocks. |
| [`ulp`](crates/ulp) | Fast mathematics that gives the same bits on every machine: the transcendentals in place of `libm`'s, curves read from tables, functions of physics. |

## Depending on a crate

The crates are not published on crates.io: take them from git, pinned to a
tag.

```toml
[dependencies]
hold = { git = "https://github.com/Bri1003/rust-libs", tag = "hold-v0.4.3" }
haul = { git = "https://github.com/Bri1003/rust-libs", tag = "haul-v0.1.0" }
bcrans = { git = "https://github.com/Bri1003/rust-libs", tag = "bcrans-v0.2.0" }
ulp = { git = "https://github.com/Bri1003/rust-libs", tag = "ulp-v0.1.0" }
```

Each crate is versioned on its own; its tags are named
`<crate>-vX.Y.Z`.

## License

MIT ([LICENSE-MIT](LICENSE-MIT)) or Apache-2.0
([LICENSE-APACHE](LICENSE-APACHE)), at your option. `bcrans` and `ulp`
also owe the notices in theirs ([bcrans](crates/bcrans/NOTICE),
[ulp](crates/ulp/NOTICE)).
