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
- **Up to 256 MiB**, a block is a run of 64 KiB grains in regions the threads
  share, in 16 parts with a lock each. A free one stays first in its thread's
  cache; past that it is one with the free memory next to it, and serves blocks
  of any size. A block grows and shrinks where it is when what follows is free.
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
| `small-pair` | 3.1 | 4.2 | 20.0 | 1 / 3 / 1 |
| `small-churn` | 13.2 | 13.2 | 42.8 | 5 / 6 / 1 |
| `medium-churn` | 44.9 | 62.3 | 716.4 | 40 / 57 / 6 |
| `large-reuse` | 291.8 | 216.2 | 265.9 | 1 / 7 / 1 |
| `large-staggered` | 19.4 | 22.4 | 79.6 | 1 / 7 / 1 |
| `large-vary` | 1825.8 | 1911.6 | 113006.7 | 3 / 4 / 1 |
| `realloc-large` | 18634.7 | 30840.1 | 132517.1 | 29 / 30 / 3 |
| `realloc-grow` | 818.7 | 1004.3 | 8087.8 | 3 / 18 / 1 |
| `burst` | 11.5 | 15.6 | 180.7 | 15 / 61 / 14 |
| `arrays` | 0.2 | 0.6 | 0.2 | 10 / 15 / 1 |
| `thread-turnover` | 687.5 | 699.8 | 722.5 | 1 / 3 / 1 |
| `mt-churn` | 1.3 | 1.5 | 5.0 | 36 / 47 / 5 |
| `mt-burst` | 1.8 | 5.2 | 17.1 | 42 / 64 / 4 |
| `larson` | 1.6 | 1.9 | 5.2 | 29 / 32 / 10 |
| `cross-thread` | 3.0 | 3.3 | 7.9 | 19 / 16 / 4 |
| `cross-large` | 1915.2 | 2098.6 | 88967.3 | 9 / 13 / 1 |
| `mt-large-pair` | 2.9 | 122.5 | 6058.8 | 16 / 24 / 1 |
| `mt-large-churn` | 84.8 | 186.0 | 7302.0 | 177 / 802 / 18 |
| `tail-phases` | 1780.8 | 1696.4 | 51118.9 | 385 / 257 / 3 |
| `tail-event` | 146.7 | 149.4 | 249.9 | 47 / 44 / 3 |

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
| `tail-phases` | 0.2 | 0.04 | 5.2 |
| `tail-event` | 0.3 | 26.0 | 0.4 |

### Linux and macOS

The same cases, in ns/op, on the machines GitHub gives to CI, virtual and less
steady: Ubuntu on an EPYC 9V45, macOS on an M2 Pro.

| Case | Linux: Hold | mimalloc | system | macOS: Hold | mimalloc | system |
| --- | --- | --- | --- | --- | --- | --- |
| `small-pair` | 3.6 | 4.2 | 3.5 | 6.6 | 6.2 | 14.8 |
| `small-churn` | 14.2 | 12.9 | 17.9 | 9.1 | 11.2 | 57.5 |
| `medium-churn` | 57.6 | 69.2 | 178.8 | 48.2 | 59.6 | 139.2 |
| `large-reuse` | 333.1 | 234.7 | 401.8 | 119.9 | 150.2 | 301.1 |
| `large-staggered` | 20.1 | 23.5 | 9.8 | 26.1 | 18.4 | 171.0 |
| `large-vary` | 2113 | 2426 | 2049 | 863.0 | 1341 | 1013 |
| `realloc-large` | 17031 | 20239 | 512.4 | 27494 | 46069 | 13733 |
| `realloc-grow` | 956.4 | 1143 | 137.6 | 1735 | 1953 | 203.0 |
| `burst` | 15.7 | 16.6 | 530.4 | 15.6 | 17.7 | 46.9 |
| `arrays` | 0.2 | 0.7 | 0.7 | 0.3 | 0.6 | 0.9 |
| `thread-turnover` | 269.9 | 294.9 | 286.9 | 385.9 | 454.8 | 508.3 |
| `mt-churn` | 5.4 | 6.1 | 9.4 | 2.5 | 4.5 | 19.0 |
| `mt-burst` | 6.4 | 17.3 | 301.0 | 5.8 | 34.1 | 173.8 |
| `larson` | 5.8 | 6.7 | 10.2 | 3.5 | 5.3 | 35.0 |
| `cross-thread` | 10.9 | 15.1 | 65.2 | 14.4 | 31.8 | 28.9 |
| `cross-large` | 3094 | 3350 | 109383 | 2239 | 2733 | 2536 |
| `mt-large-pair` | 18.8 | 130.7 | 9.1 | 8.1 | 702.8 | 1382 |
| `mt-large-churn` | 353.9 | 569.7 | 11258 | 184.4 | 481.8 | 1704 |
| `tail-phases` | 2649 | 2236 | 8434 | 1261 | 1512 | 1405 |
| `tail-event` | 134.3 | 135.8 | 182.0 | 164.7 | 164.0 | 211.4 |

Where Hold is behind: the system grows a large block without copying it
(`realloc-large`, `realloc-grow`), and that of Linux is quicker with one large
block at a time (`large-staggered`, `mt-large-pair`). `small-churn` depends on
the processor: on an EPYC of the two generations before (7763, 9V74) it takes
Hold 30 to 39 ns, and mimalloc 20 to 27.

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
was not measured there.

## Unsafe and limits

- It is an allocator: `unsafe` inside, every block with a `// SAFETY:`
  comment; the API is safe. The module tests pass under Miri, in CI too (Linux
  target, `-Zmiri-permissive-provenance -Zmiri-ignore-leaks`: what is held
  stays to the end); the system calls Miri does not know are stubbed there. The
  parts where threads meet without a lock (`remote.rs`, `bias.rs`) are tried by
  loom in every order the memory model allows, with up to three preemptions.
- Windows is the platform it is made for and measured on most. CI builds and
  tests it on Linux and macOS too. For Android, iOS, FreeBSD, OpenBSD, NetBSD,
  DragonFly and illumos it compiles, and has never run. Where there is neither
  Windows nor unix, free pages are never given back.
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
  blocks took is not there for large ones. The addresses of large blocks go back
  a region at a time, once nothing in it is in use. A region has 64 MiB of them
  or more; with 32 bits, on the BSDs and illumos, and on Linux with `RLIMIT_AS`
  or strict overcommit, the first ones have 4 MiB.
- On Linux, `mlockall(MCL_FUTURE)` has the system fill at once what hold only
  reserves: 4 MiB at a time for small blocks, 64 MiB or more for large ones;
  with `MCL_ONFAULT` it does not. Memory locked in place goes back from Linux
  5.18 on; before, it stays.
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
