# hold

A global allocator that keeps the blocks it frees, and gives back to the
system, a little at a time, those the program no longer uses.

A system that takes back the pages of a freed block makes them again, zeroed,
at the next take: on Windows, taking 1 MiB and writing to each of its pages costs
about 116 µs every time, against about 2 µs with a block used again. `Hold` keeps
what is freed:

- **Up to 32 KiB**, blocks come from pages of blocks of one size, a heap of them
  per thread, on the plan of mimalloc. There are no locks there: a block freed
  by another thread goes back by one atomic operation, and a page whose blocks
  are all out belongs to nobody until some come back.
- **Up to 256 MiB**, blocks of their own, held in free lists per size class: a
  cache per thread, then 16 shared parts.
- **Past that**, the system, each time.

What it holds is bounded (the large blocks by a 32nd of the memory the process
may use, its container's included, 64-384 MiB) and decays: what stays unused
for a whole period (10 s, or a number of ticks of your own clock) goes back to
the system, in pieces of 256 KiB with a pause between them, so no take pays for
all of it. With the limit full, large blocks nobody took for a hundredth of the
period (100 ms) give their place to the ones being freed, up to an eighth of the
limit at a time (more for a block larger than that). If the system runs out of
memory, what is held goes back at once and the take is tried again.

```rust
#[global_allocator]
static ALLOC: hold::Hold = hold::Hold;
```

`held`, `rounding`, `misses` and `uncached` say what it holds and how it is
doing; `advance_ticks` drives the decay from a clock of your own work (steps
of a loop, requests) instead of the machine's time; `decay` does a whole step of
it now, and `release` gives the free large blocks back.

## Threads that are gone

A process that exits with other threads running, or ends them where they are
(`TerminateThread`) on its way out, owes hold nothing. A thread gone while inside
the allocator leaves a lock of hold taken for ever, so no wait of hold lasts for
ever: after half a second the one waiting does without what it was after (a free
block stays where it is, a new one comes from elsewhere), and the next ones do
not wait. Nor does hold keep a queue of waiters, whose entries would be on the
stacks of threads that are gone. And it takes no memory from a heap of the
process, whose locks such a thread may have left taken too. What it does not
cover is the rest of the process: whatever waits with `WaitOnAddress`, the
standard library's `Mutex` included, can still hang or crash a program whose
threads were ended.

The child of a `fork`, where only one thread is left, goes on using hold as the
parent does: the thread that forks waits for the others to come out of what they
share, and keeps them out until the child is made. As with the allocators of the
systems, a signal handler that forks while its own thread is in the allocator
would wait for ever. So would a handler that a C library gave to
`pthread_atfork` before the program's first block, if it allocates with hold.

`process_exiting`, called from the thread that goes on before the first is
ended, avoids those waits: from then on frees are ignored and new blocks come
from new pages of the system (small ones share them). The memory is not given
back: the call is for a process about to end.

## Measurements

`cargo bench -p hold` runs Hold, mimalloc and the system allocator on the
same cases, one process each (`benches/compare.rs`). Windows 11, Ryzen 7
9800X3D, 32 GB, median of 7 runs, machine otherwise idle; the cases from
`mt-churn` to `mt-large-churn` use more than one thread, up to 16.

| Case | Hold ns/op | mimalloc ns/op | system ns/op | MiB kept (Hold / mimalloc / system) |
| --- | --- | --- | --- | --- |
| `small-pair` | 3.5 | 4.3 | 20.0 | 1 / 3 / 1 |
| `small-churn` | 12.7 | 13.2 | 41.5 | 5 / 6 / 1 |
| `medium-churn` | 45.0 | 62.8 | 726.8 | 40 / 57 / 7 |
| `large-reuse` | 295.3 | 214.5 | 270.9 | 1 / 7 / 1 |
| `large-staggered` | 19.7 | 22.6 | 78.5 | 1 / 7 / 1 |
| `large-vary` | 1869.3 | 1916.2 | 116006.8 | 3 / 4 / 1 |
| `realloc-large` | 17042.0 | 30395.3 | 134960.5 | 29 / 30 / 3 |
| `realloc-grow` | 809.2 | 1024.1 | 7549.9 | 3 / 18 / 2 |
| `burst` | 12.4 | 16.0 | 180.8 | 15 / 61 / 14 |
| `arrays` | 0.2 | 0.6 | 0.2 | 10 / 15 / 1 |
| `thread-turnover` | 487.9 | 484.5 | 534.7 | 1 / 3 / 1 |
| `mt-churn` | 1.3 | 1.5 | 5.0 | 36 / 47 / 5 |
| `mt-burst` | 1.9 | 5.2 | 17.1 | 40 / 65 / 5 |
| `larson` | 1.6 | 1.8 | 5.2 | 29 / 32 / 9 |
| `cross-thread` | 2.9 | 3.4 | 7.9 | 19 / 16 / 4 |
| `cross-large` | 1872.2 | 2053.4 | 96601.0 | 8 / 13 / 1 |
| `mt-large-pair` | 2.8 | 123.3 | 5932.5 | 17 / 24 / 1 |
| `mt-large-churn` | 84.6 | 195.2 | 7223.7 | 183 / 833 / 2 |
| `tail-phases` | 1767.2 | 1718.5 | 51036.6 | 385 / 257 / 3 |
| `tail-event` | 142.9 | 148.9 | 241.8 | 47 / 44 / 4 |

`large-reuse` is the case where Hold is well behind. It writes a byte of each
block every 4 KiB exactly, so all its writes fall in one set of the first cache,
and which addresses the blocks have decides the time. With the writes 4160
bytes apart (`large-staggered`) Hold is ahead.

`small-churn` moves between 10 and 13 ns with where the compiler puts the code,
the source being the same.

The longest single take or give, in the two cases where memory goes back to the
system while the program works (phases that take turns, each with 100 MiB of
blocks of its own sizes; 600 MB of small blocks freed at once, then light work):

| Case | Hold ms | mimalloc ms | system ms |
| --- | --- | --- | --- |
| `tail-phases` | 0.2 | 0.3 | 5.1 |
| `tail-event` | 0.3 | 29.8 | 0.4 |

### A whole program

A program that translates shaders on 8 threads (about 90 s of wall time and
720 s of CPU, most of its memory in large blocks that come and go), same
machine, medians of 5 runs of each build, taking turns:

| Allocator | Wall s | Peak working set MB | Peak commit MB | Page faults |
| --- | --- | --- | --- | --- |
| mimalloc | 90.7 | 1620 | 1812 | 5.5 million |
| hold 0.2.0 | 89.9 | 1726 | 1861 | 3.1 million |
| hold 0.3.0 | 89.9 | 1554 | 1679 | 2.5 million |

The time does not change: that work is not bound by its allocator. 0.4.0
was not measured there, nor anything on Linux or macOS.

## Unsafe and limits

- It is an allocator: `unsafe` inside, every block with a `// SAFETY:`
  comment; the API is safe. The module tests pass under Miri, in CI too (Linux
  target, `-Zmiri-permissive-provenance -Zmiri-ignore-leaks`: what is held
  stays to the end); the system calls Miri does not know are stubbed there. The
  parts where threads meet without a lock (`remote.rs`, `bias.rs`) are tried by
  loom in every order the memory model allows, with up to three preemptions.
- Windows is the platform it is built and measured on. CI also builds and tests
  it on Linux and macOS. For Android, iOS, FreeBSD, OpenBSD, NetBSD, DragonFly
  and illumos it compiles, and has never run. Where there is neither Windows nor
  unix, free pages are never given back.
- Rust 1.93 or later: the standard library of the ones before aborts, on Windows,
  where an allocator has something to do at the end of a thread.
- A thread whose first small allocation happens after its thread-local
  destructors have run (a late destructor of foreign code) is never cleaned
  up: its pages are lost to the other threads.
- Small blocks another thread frees in a page its owner still takes from wait
  for the owner: it takes them back when it runs out of room there, and looks
  at a few pages of each class when it needs a new one. Until then their memory
  stays.
- A block of up to 32 KiB is rounded up to its class, about a quarter more at
  most past 96 bytes, and aligned over 16 (over 64 from 4 KiB) it may be twice
  as large. A large one takes addresses for its class, and memory for what was
  asked and up to two pages of 4 KiB more. Used again for a smaller size it
  keeps the pages it has made: `held` counts them while it is free, and
  `rounding` does not while it is in use.
- Blocks over 256 MiB, and those aligned over 32 KiB, are made by the system
  each time and given back at each free.
- What goes back from the pages of small blocks is their memory, not their
  addresses: with few of those (`RLIMIT_AS`, 32 bits) what a burst of small
  blocks took is not there for large ones.
- A thread's cache of large blocks is its own without locked instructions,
  by a barrier over the process that others pay (`FlushProcessWriteBuffers`,
  `membarrier`); elsewhere it takes a lock.
- With the limit full, blocks unused for a hundredth of the period are given
  up for the ones being freed. A program with more than the limit between
  phases that take turns more slowly than that makes some of its blocks anew
  at each turn, up to an eighth of the limit at a step. With a clock of your
  own (`advance_ticks`), a step comes 12 ticks after the last at the earliest,
  however fast the ticks are.
- The pieces of a step of decay are given back by the threads that allocate, on
  their slow paths: in a program that stops allocating, what is held stays until
  it allocates again, or calls `tick` or `decay`.
- State is process-wide: the limits, the decay period and the counters are
  shared by every thread. Up to 64 threads have a cache of large blocks of
  their own; the others go by the shared parts (`uncached` counts them and
  their takes).
