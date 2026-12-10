# hold

A global allocator that keeps the large blocks it frees and makes the small
ones in pages of its own.

On Windows the system heap gives back the pages of a freed block and makes
them again, zeroed, at the next take: taking and filling 192 KiB costs about
31-37 µs every time, against about 2 µs with a block used again. `Hold`
keeps freed blocks from 4 KiB to 256 MiB in free lists per size class (a
cache per thread, then 16 shared shards), and serves blocks under 4 KiB from
per-thread pages on the plan of mimalloc. The large blocks it holds free are
bounded (a 32nd of the machine's memory, 64-384 MiB), and what stays unused
for a whole period (10 s, or a number of ticks of your own clock) goes back
to the system. With the limit full, the blocks nobody took for a hundredth of
the period (100 ms) give their place to the ones being freed, so the limit
holds what the program uses now.

```rust
#[global_allocator]
static ALLOC: hold::Hold = hold::Hold;
```

`held`, `rounding`, `misses` and `walks` say what it holds and how it is
doing; `advance_ticks` drives the decay from a clock of your own work (steps
of a loop, requests) instead of the machine's time; `release` gives the free
large blocks back.

A process that ends its other threads where they are on the way out
(`TerminateThread`) calls `process_exiting` first, from the thread that goes
on: a thread ended inside the allocator leaves a lock taken for ever. From
then on hold waits for nothing, frees are ignored and new blocks are pages of
their own from the system. A thread ended that way at any other time is not
covered.

## Measurements

`cargo bench -p hold` runs Hold, mimalloc and the system allocator on the
same cases, one process each (`benches/compare.rs`). Windows 11, Ryzen 7
9800X3D, median of 7 runs, with other builds loading the machine: compare
the allocators within a row, not the times with those of another run.

| Case | Hold ns/op | mimalloc ns/op | system ns/op | MiB kept (Hold / mimalloc / system) |
| --- | --- | --- | --- | --- |
| `small-pair` | 8.3 | 7.6 | 34.1 | 1 / 3 / 1 |
| `small-churn` | 19.5 | 21.5 | 75.4 | 5 / 6 / 2 |
| `medium-churn` | 79.6 | 85.8 | 1183.3 | 38 / 57 / 5 |
| `large-reuse` | 261.9 | 251.2 | 350.8 | 1 / 7 / 1 |
| `large-staggered` | 36.6 | 34.6 | 116.6 | 1 / 7 / 1 |
| `large-vary` | 2243.4 | 2493.7 | 157109.8 | 3 / 4 / 1 |
| `realloc-large` | 24569.1 | 44451.9 | 212383.6 | 29 / 30 / 2 |
| `mt-churn` | 1.5 | 1.7 | 5.9 | 36 / 47 / 4 |
| `cross-thread` | 4.2 | 4 | 10.7 | 16 / 18 / 4 |
| `larson` | 2.3 | 2.6 | 6.6 | 37 / 55 / 10 |
| `thread-turnover` | 802.7 | 854.7 | 869.9 | 1 / 3 / 1 |
| `realloc-grow` | 1099.1 | 1369 | 12358.1 | 3 / 18 / 2 |
| `burst` | 22.7 | 28.2 | 298.4 | 14 / 61 / 14 |

`large-reuse` writes a byte of each block every 4 KiB exactly, so all its
writes fall in one set of the first cache, and there Hold is behind. The
same case with the writes 4160 bytes apart is `large-staggered`, where it is
not; why the first costs Hold more than mimalloc was not found. Nothing was
measured on Linux or macOS.

## Unsafe and limits

- It is an allocator: `unsafe` inside, every block with a `// SAFETY:`
  comment; the API is safe. The module tests pass under Miri (Linux target,
  `-Zmiri-permissive-provenance -Zmiri-ignore-leaks`: the free lists keep
  their blocks to the end; without the mimalloc dev-dependency, which needs
  a C compiler for the target); the system calls Miri does not know are
  stubbed there.
- Windows is the platform it is built, tested and measured on. CI also
  builds and tests it on Linux and macOS (on Apple targets with locks of its
  own, since the standard mutex allocates there); the code for Android and
  the BSDs with futex locks (FreeBSD, OpenBSD, DragonFly) is there but
  neither built nor tested. The other unix targets do not compile
  (`compile_error!`). Where there is neither Windows nor unix, free pages
  are never given back.
- A thread whose first small allocation happens after its thread-local
  destructors have run (a late destructor of foreign code) is never cleaned
  up: its pages are lost to the other threads.
- Small blocks freed by another thread wait for the page's owner to take
  them back: a live thread does so as it takes blocks, and for a few pages
  of each class when it needs a new one. Until then their memory stays.
- A large block is rounded up to its class, at most a quarter more; on
  Windows, from 256 KiB, only the pages the block asks for are committed. A
  block reused for a smaller size keeps the pages it has made: `held` counts
  them while it is free, and `rounding` does not while it is in use.
- Blocks over 256 MiB, blocks from 4 KiB aligned over 64 and smaller ones
  aligned over 4 KiB go to the system allocator as they are. A small block
  aligned over 16 is rounded up to a power of two.
- A thread's cache of large blocks is its own without locked instructions,
  by a barrier over the process that others pay (`FlushProcessWriteBuffers`,
  `membarrier`); elsewhere it takes a mutex.
- On Windows each large block from 256 KiB commits one page more, where it
  keeps the count of its pages: `held`, `rounding` and the limit do not see
  it.
- State is process-wide: the limits, the decay period and the counters are
  shared by every thread. Up to 64 threads have a cache of large blocks of
  their own; the others go by the shared shards.
