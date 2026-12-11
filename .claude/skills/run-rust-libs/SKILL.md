---
name: run-rust-libs
description: Run, build, test, smoke-test or benchmark the crates of rust-libs (hold, a global allocator). Use to confirm a change to `hold` works in a real program that uses it, not only in its tests.
---

Library workspace, nothing to launch: it is driven by a throwaway program that
installs `hold::Hold` as its global allocator. Verified on Windows 11 with
cargo 1.94, from the Bash tool. Paths are relative to the repo root.

## Run (agent path)

```bash
bash .claude/skills/run-rust-libs/smoke.sh
```

Builds in release under `target/run-skill/` and ends with `SMOKE OK`; a failed
claim panics (exit 101). It checks that a freed 1 MiB block is held and taken
again (same address, zeroed, no new system take), that small blocks freed
across threads stay intact, and that `release` lowers `held`.

## Direct invocation

To try a change from outside the crate, write a `main.rs` in the scratchpad
with the `#[global_allocator]` lines of `smoke.rs` and pass it:

```bash
bash .claude/skills/run-rust-libs/smoke.sh path/to/main.rs
```

Only the public API is reachable this way; internals are tested by the module
tests in `crates/hold/src`.

## Test and measure

```bash
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --all --check
cargo bench -p hold -- large-reuse
```

The bench runs Hold, mimalloc and the system allocator on the cases whose name
contains the argument (names in `crates/hold/benches/compare.rs`; no argument:
all). Compare the allocators of one run, not times across runs.

## Gotchas

- `hold::misses()` is a pair: `.0` large takes made by the system, `.1` pages of
  small blocks. A `println!` between two reads can move `.1`.
- `release` frees only the large blocks: `held()` stays well above 0 because of
  the small blocks' pages.
- Counters are process-wide: that is why each test file has one test, and why a
  check of them belongs in its own program.
- `hold_limit()` depends on the version and the machine: do not assert a value.
