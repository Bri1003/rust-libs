# hold

A global allocator that keeps the large blocks it frees and makes the small
ones in pages of its own.

On Windows the system heap gives back the pages of a freed block and makes
them again, zeroed, at the next take: taking and filling 192 KiB costs about
31-37 µs every time, against about 2 µs with a block used again. `Hold`
keeps freed blocks from 4 KiB to 256 MiB in free lists per size class (a
cache per thread, then 16 shared shards), and serves blocks under 4 KiB from
per-thread pages on the plan of mimalloc. The large blocks it holds free are
bounded (a 32nd of the machine's memory, 64-512 MiB), and what stays unused
for a whole period (10 s, or a number of ticks of your own clock) goes back
to the system.

```rust
#[global_allocator]
static ALLOC: hold::Hold = hold::Hold;
```

`held`, `rounding`, `misses` and `walks` say what it holds and how it is
doing; `advance_ticks` drives the decay from a clock of your own work (steps
of a loop, requests) instead of the machine's time; `release` gives the free
large blocks back.

## Measurements

`cargo bench -p hold` runs Hold, mimalloc and the system allocator on the
same cases, one process each (`benches/compare.rs`). Windows 11, Ryzen 7
9800X3D, median of 9 runs; they move by about 20% from one set of runs to
the next.

| Case | Hold ns/op | mimalloc ns/op | system ns/op | MiB kept (Hold / mimalloc / system) |
| --- | --- | --- | --- | --- |
| `small-pair` | 9.9 | 6.3 | 35 | 1 / 3 / 1 |
| `small-churn` | 17.4 | 17.3 | 66.5 | 5 / 6 / 1 |
| `medium-churn` | 67.9 | 76.1 | 873.4 | 38 / 57 / 8 |
| `large-reuse` | 294.4 | 253.3 | 368.6 | 1 / 7 / 1 |
| `mt-churn` | 7 | 7.9 | 17.8 | 25 / 47 / 4 |
| `cross-thread` | 11.6 | 10.9 | 29.2 | 20 / 21 / 4 |
| `larson` | 113.2 | 70 | 91 | 36 / 10 / 9 |
| `thread-turnover` | 696.9 | 716.7 | 723.3 | 1 / 4 / 1 |
| `realloc-grow` | 1075.8 | 1259.9 | 10148.9 | 3 / 18 / 1 |
| `burst` | 23.7 | 22.5 | 246.8 | 14 / 61 / 14 |

Mimalloc stays ahead on a small block taken and given back in a tight loop,
and on the allocator's own cost for large blocks (about 19 ns a pair against
15, the page writes excluded). Nothing was measured on Linux or macOS.

## Unsafe and limits

- It is an allocator: `unsafe` inside, every block with a `// SAFETY:`
  comment; the API is safe. The module tests but one slow stress test pass
  under Miri (Linux target, permissive provenance); the system calls Miri
  does not know are stubbed there.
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
  block reused for a smaller size gives back the pages past it from 64 KiB
  on; under that they stay, and `held` does not count them.
- Blocks over 256 MiB, blocks from 4 KiB aligned over 64 and smaller ones
  aligned over 4 KiB go to the system allocator as they are. A small block
  aligned over 16 is rounded up to a power of two.
- A thread's cache of large blocks is its own without locked instructions,
  by a barrier over the process that others pay (`FlushProcessWriteBuffers`,
  `membarrier`); elsewhere it takes a mutex.
- State is process-wide: the limits, the decay period and the counters are
  shared by every thread. Up to 64 threads have a cache of large blocks of
  their own; the others go by the shared shards.
