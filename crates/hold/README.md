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
to the system. With the limit full, blocks nobody took for a hundredth of
the period (100 ms) give their place to the ones being freed, up to an eighth
of the limit at a time (more for a block larger than that), so the limit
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
then on hold waits for nothing: frees are ignored and new blocks come from new
pages of the system (small ones share them). The memory is not given back: the
call is for a process about to end, and a thread ended that way at any other
time is not covered.

## Measurements

`cargo bench -p hold` runs Hold, mimalloc and the system allocator on the
same cases, one process each (`benches/compare.rs`). Windows 11, Ryzen 7
9800X3D, 32 GB, median of 7 runs, machine otherwise idle.

| Case | Hold ns/op | mimalloc ns/op | system ns/op | MiB kept (Hold / mimalloc / system) |
| --- | --- | --- | --- | --- |
| `small-pair` | 3.8 | 3.7 | 19.9 | 1 / 3 / 1 |
| `small-churn` | 11.2 | 13.3 | 41.7 | 5 / 6 / 2 |
| `medium-churn` | 49.2 | 61.7 | 695.7 | 38 / 57 / 5 |
| `large-reuse` | 267.1 | 216.0 | 256.4 | 1 / 7 / 1 |
| `large-staggered` | 22.1 | 22.7 | 78.1 | 1 / 7 / 1 |
| `large-vary` | 1749.3 | 1902.5 | 113784.6 | 3 / 4 / 1 |
| `realloc-large` | 17181.3 | 29941.2 | 137291.4 | 29 / 30 / 3 |
| `mt-churn` | 1.3 | 1.5 | 5.0 | 36 / 47 / 6 |
| `cross-thread` | 3.5 | 3.3 | 7.9 | 15 / 17 / 4 |
| `larson` | 1.7 | 1.9 | 5.2 | 38 / 32 / 10 |
| `thread-turnover` | 450.3 | 440.3 | 511.3 | 1 / 3 / 1 |
| `realloc-grow` | 837.2 | 992.4 | 7562.0 | 3 / 18 / 2 |
| `burst` | 13.9 | 15.4 | 170.9 | 14 / 61 / 14 |

`large-reuse` is the case of the table where Hold is behind. It writes a byte
of each block every 4 KiB exactly, so all its writes fall in one set of the
first cache. Writing to one block costs the same whoever gave it (Hold,
mimalloc, the system or `VirtualAlloc`), and a take and a give back with no
write costs Hold 17 ns against mimalloc's 14 up to 224 KiB (22 against 14
from 300 KiB; from 1 MiB mimalloc takes about 200). What is left moves with
the addresses the blocks get: in a second harness with the same loop Hold came
out ahead (about 250 ns against 300). With the writes 4160 bytes apart
(`large-staggered`) the two are level.

### A whole program

A program that translates shaders on 8 threads (about 90 s of wall time and
720 s of CPU, most of its memory in large blocks that come and go), same
machine, medians of 5 runs of each build, taking turns:

| Allocator | Wall s | Peak working set MB | Peak commit MB | Page faults |
| --- | --- | --- | --- | --- |
| mimalloc | 90.7 | 1620 | 1812 | 5.5 million |
| hold 0.2.0 | 89.9 | 1726 | 1861 | 3.1 million |
| hold 0.3.0 | 89.9 | 1554 | 1679 | 2.5 million |

The time does not change: that work is not bound by its allocator. Nothing
was measured on Linux or macOS, or on a program where a stall of one frame
matters.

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
- With the limit full, blocks unused for a hundredth of the period are given
  up for the ones being freed. A program with more than the limit between
  phases that take turns more slowly than that makes some of its blocks anew
  at each turn, up to an eighth of the limit at a step. With a clock of your
  own (`advance_ticks`), a step comes 12 ticks after the last at the earliest,
  however fast the ticks are.
- State is process-wide: the limits, the decay period and the counters are
  shared by every thread. Up to 64 threads have a cache of large blocks of
  their own; the others go by the shared shards.
