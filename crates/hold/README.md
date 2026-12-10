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
| `small-pair` | 6.6 | 4.2 | 24.7 | 1 / 3 / 1 |
| `small-churn` | 12.3 | 13.2 | 43.7 | 5 / 6 / 2 |
| `medium-churn` | 63.9 | 70.1 | 964.3 | 38 / 57 / 7 |
| `large-reuse` | 261.5 | 220 | 295.8 | 1 / 7 / 1 |
| `mt-churn` | 1.8 | 1.9 | 5.8 | 36 / 47 / 4 |
| `cross-thread` | 3.3 | 3.2 | 8.6 | 15 / 17 / 4 |
| `larson` | 1.8 | 2.1 | 5.8 | 37 / 32 / 9 |
| `thread-turnover` | 658.5 | 706.2 | 786.6 | 1 / 3 / 1 |
| `realloc-grow` | 914.4 | 1127.8 | 9551.3 | 3 / 18 / 1 |
| `burst` | 18.9 | 18.5 | 212.3 | 14 / 61 / 14 |

Mimalloc stays ahead on a small block taken and given back in a tight loop,
and on the allocator's own cost for large blocks (about 31 ns a pair against
20, the page writes excluded). Nothing was measured on Linux or macOS.

## Unsafe and limits

- It is an allocator: `unsafe` inside, every block with a `// SAFETY:`
  comment; the API is safe. It is not checked under Miri.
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
  block reused for a smaller size keeps the pages committed before, which
  `held` does not count.
- Blocks over 256 MiB, blocks from 4 KiB aligned over 64 and smaller ones
  aligned over 4 KiB go to the system allocator as they are. A small block
  aligned over 16 is rounded up to a power of two.
- State is process-wide: the limits, the decay period and the counters are
  shared by every thread. Up to 64 threads have a cache of large blocks of
  their own; the others go by the shared shards.
