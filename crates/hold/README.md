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

One application's workload on Windows 11: a burst of about 600 allocations
(2.2 MB), on a pool of 16 threads and on one thread, in paired runs (35
rounds, 95% sign-test intervals). They were taken before the code moved to
this repository, and the benchmark is not part of it.

- Against mimalloc: even, every interval contains 0 (for example +0.005 ms
  [-0.027, +0.027] on the pool). It does not beat mimalloc: what is left of
  the allocator's time in that burst (about 26 µs) is the same order as the
  interval.
- Against the Windows system heap: about 0.2 ms faster per burst on one
  thread, with the interval excluding 0.
- Memory kept after the burst: 0.0-0.3 MiB, against 3.1-3.8 MiB for
  mimalloc.

## Unsafe and limits

- It is an allocator: `unsafe` inside, every block with a `// SAFETY:`
  comment; the API is safe. It is not checked under Miri.
- Windows is the platform it is built, tested and measured on. CI also
  builds and tests it on Linux; the code for Android and the BSDs with futex
  locks (FreeBSD, OpenBSD, DragonFly) is there but neither built nor tested.
  macOS and the other unix targets do not compile (`compile_error!`): there
  the standard mutex allocates, which would recurse into the allocator.
  Elsewhere free pages are never given back.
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
- Blocks over 256 MiB, large blocks aligned over 64 and small ones aligned
  over 16 go to the system allocator as they are.
- State is process-wide: the limits, the decay period and the counters are
  shared by every thread. Up to 64 threads have a cache of large blocks of
  their own; the others go by the shared shards.
