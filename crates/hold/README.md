# hold

A global allocator that keeps the blocks it frees, and gives back to the
system, a little at a time, those the program no longer uses.

A system that takes back the pages of a freed block makes them again, zeroed,
at the next take: on Windows, taking 1 MiB and writing to each of its pages costs
about 116 µs every time, against about 2 µs with a block used again. `Hold` keeps
what is freed:

- **Up to 64 KiB**, blocks come from pages of blocks of one size, a heap of them
  per thread, on the plan of mimalloc. There are no locks there: a block freed
  by another thread goes back by one atomic operation, and a page whose blocks
  are all out belongs to nobody until some come back.
- **Up to 256 MiB**, a block is a run of 64 KiB grains in regions the threads
  share, in 16 parts with a lock each. A free one stays first in its thread's
  cache; past that it is one with the free memory next to it, and serves blocks
  of any size. Of blocks another thread took a cache keeps 1 MiB, so one that only
  gives back does not keep the memory from the one that takes. Before the system makes memory for one of 1 MiB or more, the full
  caches of all the threads are emptied into the regions; if it still has to, it
  adds what is missing where most of the memory is, and up to 4 MiB of small
  pages that a phase now over has left go back to it. A block grows and shrinks
  where it is when what follows is free.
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
threads were ended. Nor does it cover the system: a thread ended half way through its own
start or end leaves the loader's work undone, and `ExitProcess` then waits for it
for ever, whichever the allocator (end only threads that are past their start).
`tests/stepped.rs` tries what hold answers for: it runs a thread an instruction at
a time and ends it at each, inside what happens once in a process too.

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
| `small-pair` | 3.3 | 4.1 | 20.7 | 1 / 3 / 1 |
| `small-churn` | 13.4 | 13.2 | 43.6 | 4 / 6 / 1 |
| `medium-churn` | 49.8 | 64.7 | 796.6 | 39 / 57 / 6 |
| `large-reuse` | 285.4 | 220.4 | 270.3 | 1 / 7 / 1 |
| `large-staggered` | 20.7 | 23.5 | 79.8 | 1 / 7 / 1 |
| `large-vary` | 1818.5 | 1989.5 | 119686.8 | 3 / 4 / 1 |
| `realloc-large` | 852.4 | 33143.1 | 146122.3 | 9 / 30 / 2 |
| `realloc-grow` | 314.1 | 1047.5 | 7734.0 | 7 / 18 / 2 |
| `burst` | 12.3 | 17.2 | 195.6 | 15 / 61 / 1 |
| `arrays` | 0.2 | 0.6 | 0.2 | 10 / 15 / 1 |
| `thread-turnover` | 906.4 | 950.0 | 959.8 | 2 / 3 / 1 |
| `mt-churn` | 1.4 | 1.6 | 5.3 | 36 / 47 / 4 |
| `mt-burst` | 2.1 | 5.5 | 18.4 | 39 / 65 / 5 |
| `larson` | 1.7 | 2.0 | 5.6 | 30 / 32 / 10 |
| `cross-thread` | 3.0 | 3.2 | 8.4 | 19 / 16 / 5 |
| `cross-large` | 1992.4 | 2164.7 | 107125.0 | 11 / 14 / 1 |
| `mt-large-pair` | 3.1 | 122.6 | 7275.5 | 17 / 25 / 1 |
| `mt-large-churn` | 87.2 | 182.2 | 7588.2 | 192 / 844 / 20 |
| `mt-large-grow` | 5613.7 | 6356.4 | 23895.0 | 386 / 381 / 5 |
| `tail-phases` | 1625.1 | 1716.2 | 53050.9 | 239 / 257 / 3 |
| `tail-event` | 148.2 | 150.2 | 249.4 | 48 / 44 / 3 |

`large-reuse` is a case where Hold is behind. It writes a byte of each block
every 4 KiB exactly, so all its writes fall in one set of the first cache, and
which addresses the blocks have decides the time. The calls themselves, with one
byte written, are 2 ns of it more than mimalloc's (15.9 against 13.8). With the
writes 4160 bytes apart (`large-staggered`) Hold is ahead.

`mt-large-grow` (jobs of different sizes side by side, with buffers that double up
to 16 MiB) was measured on 0.4.1, with other programs running. What counts there
is the peak: 675 MiB, against 727 of hold 0.4.0 and 842 of mimalloc. The other
rows are of 0.4.0: 0.4.1, run against it, showed no difference beyond the noise,
and 0.4.2 only in those below.

What 0.4.2 changed, against 0.4.1 and mimalloc taking turns, median of 11 runs,
again with other programs running: between a quarter and three quarters of the
runs the times differ by 3-15%, more in `big-vary` and in 0.4.1's
`mt-cross-large`.

| Case | 0.4.2 ns/op | 0.4.1 ns/op | mimalloc ns/op | Peak MiB (0.4.2 / 0.4.1 / mimalloc) |
| --- | --- | --- | --- | --- |
| `mt-cross-large` | 96.6 | 1270 | 119 | 90 / 467 / 276 |
| `aligned` | 29.9 | 3256 | 58.7 | 7 / 6 / 6 |
| `big-vary` | 125483 | 139744 | 130734 | 73 / 191 / 73 |
| `mt-burst` | 1.7 | 2.4 | 6.4 | 44 / 45 / 68 |
| `burst` | 14.3 | 15.5 | 19.9 | 18 / 18 / 28 |
| `large-staggered` | 18.7 | 20.0 | 22.7 | 5 / 5 / 5 |

`mt-cross-large` is eight pairs of threads, one taking blocks of 64 to 512 KiB and
the other giving them back; `aligned` blocks of 128 KiB aligned to 64;
`big-vary` blocks of 32 to 68 MiB, one at a time. That gain has a price: a cache
that keeps little of what other threads took makes `cross-large` 1-5% slower than
in 0.4.1, and `mt-large-churn` 1-16%, with a tenth less memory (21 pairs of runs,
95% interval).

What 0.4.3 changed, against 0.4.2 and mimalloc taking turns, median of 9 runs with
other programs running, so the times are longer than above:

| Case | 0.4.3 ns/op | 0.4.2 ns/op | mimalloc ns/op | Peak MiB (0.4.3 / 0.4.2 / mimalloc) |
| --- | --- | --- | --- | --- |
| `mt-cross-medium` | 15.5 | 36.1 | 21.7 | 44 / 36 / 67 |
| `aligned-small` | 3.5 | 6.0 | 4.3 | 5 / 5 / 5 |
| `live-medium` | 161 | 212 | 300 | 597 / 620 / 597 |
| `medium-churn` | 48.2 | 55.0 | 72.8 | 45 / 43 / 58 |
| `first-large` | 26270 | 29960 | 24220 | 939 / 898 / 964 |
| `live-large` | 508 | 495 | 693 | 1124 / 1088 / 1075 |

`mt-cross-medium` is `mt-cross-large` with blocks of 32 to 64 KiB; `aligned-small`
small blocks aligned to 64; `live-medium` and `live-large` half a gigabyte and
more of live blocks replaced at random; `first-large` large blocks on memory never
used before.

Where mimalloc is ahead: `first-large`, by about a tenth, and `large-reuse`. In
the first the time is the system's, which makes the pages: the same calls with no
allocator around them cost as much for the same memory, and less only with more of
it made than is asked for.

`small-churn` moves between 10 and 13 ns with where the compiler puts the code,
the source being the same.

The longest single take or give, in the two cases where memory goes back to the
system while the program works (phases that take turns, each with 100 MiB of
blocks of its own sizes; 600 MB of small blocks freed at once, then light work):

| Case | Hold ms | mimalloc ms | system ms |
| --- | --- | --- | --- |
| `tail-phases` | 0.2 | 0.1 | 5.3 |
| `tail-event` | 0.2 | 26.7 | 1.1 |

### Linux and macOS

The same cases, in ns/op, on the machines GitHub gives to CI, virtual and less
steady: Ubuntu on a Xeon 8573C, macOS on an M1.

| Case | Linux: Hold | mimalloc | system | macOS: Hold | mimalloc | system |
| --- | --- | --- | --- | --- | --- | --- |
| `small-pair` | 6.7 | 7.2 | 7.1 | 7.5 | 6.7 | 18.8 |
| `small-churn` | 24.4 | 19.2 | 25.3 | 10.3 | 12.1 | 63.6 |
| `medium-churn` | 94.2 | 114.2 | 303.8 | 57.8 | 75.4 | 160.8 |
| `large-reuse` | 183.7 | 210.3 | 186.9 | 124.8 | 160.0 | 342.6 |
| `large-staggered` | 44.6 | 46.4 | 17.9 | 33.2 | 25.1 | 190.6 |
| `large-vary` | 1121 | 1488 | 1178 | 1060 | 1608 | 1284 |
| `realloc-large` | 681.7 | 90404 | 537.3 | 242.5 | 45349 | 12737 |
| `realloc-grow` | 255.4 | 2091 | 84.7 | 169.0 | 2115 | 234.9 |
| `burst` | 23.0 | 31.4 | 562.3 | 16.9 | 20.9 | 53.5 |
| `arrays` | 0.4 | 0.5 | 0.6 | 0.6 | 1.3 | 1.3 |
| `thread-turnover` | 433.6 | 469.5 | 448.2 | 361.5 | 397.6 | 387.2 |
| `mt-churn` | 8.6 | 9.9 | 15.1 | 3.2 | 5.0 | 30.2 |
| `mt-burst` | 10.8 | 37.5 | 318.0 | 9.4 | 45.8 | 116.0 |
| `larson` | 10.2 | 10.4 | 17.2 | 3.7 | 5.2 | 34.0 |
| `cross-thread` | 30.3 | 42.4 | 119.0 | 12.4 | 21.5 | 32.0 |
| `cross-large` | 2435 | 3252 | 125354 | 3311 | 3856 | 3461 |
| `mt-large-pair` | 25.2 | 305.4 | 17.2 | 26.0 | 783.3 | 639.8 |
| `mt-large-churn` | 488.6 | 573.5 | 12829 | 431.8 | 861.4 | 1316 |
| `tail-phases` | 2371 | 3331 | 11385 | 2184 | 3798 | 2660 |
| `tail-event` | 202.9 | 210.9 | 317.8 | 303.3 | 266.3 | 318.9 |

Where Hold is behind: the system of Linux is quicker with one large block at a
time (`large-staggered`, `mt-large-pair`), and grows one by moving its pages
(`realloc-large`, `realloc-grow`). `small-churn` depends on the processor: on
an EPYC 7763 it takes Hold 38 ns and mimalloc 27. There mimalloc is ahead in
`tail-phases` too, 2.0 µs against 2.3, and on macOS in `large-staggered`.

### A whole program

A program that translates shaders on 8 threads (about 90 s of wall time and
720 s of CPU, most of its memory in large blocks that come and go), same
machine, medians of 5 runs of each build, taking turns:

| Allocator | Wall s | Peak working set MB | Peak commit MB | Page faults |
| --- | --- | --- | --- | --- |
| mimalloc | 90.7 | 1620 | 1812 | 5.5 million |
| hold 0.2.0 | 89.9 | 1726 | 1861 | 3.1 million |
| hold 0.3.0 | 89.9 | 1554 | 1679 | 2.5 million |

The time does not change: that work is not bound by its allocator.

A later version of the same program, again 5 runs of each taking turns, with
other programs running: the time says nothing there, the memory does.

| Allocator | Peak working set MB | Peak commit MB | Page faults |
| --- | --- | --- | --- |
| hold 0.3.1 | 1567 | 1632 | 1.9 million |
| hold 0.4.0 | 1702 | 1746 | 3.1 million |
| hold 0.4.1 | 1541 | 1580 | 1.5 million |

0.4.0 was worse than the version before it: the free memory was there, but in the
other threads' caches or in pieces next to memory not made yet, and the system
was asked for a whole block anew.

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
- A block of up to 64 KiB is rounded up to its class, about a quarter more at
  most past 96 bytes, and aligned over 16 (over 64 from 4 KiB) it may be twice
  as large. A large one takes addresses for its class, and memory for what was
  asked and up to two pages of 4 KiB more. Used again for a smaller size it
  keeps the pages it has made: `held` counts them while it is free, and
  `rounding` does not while it is in use.
- The free memory of blocks of up to 64 KiB is not under the limit on what is held:
  only the decay gives it back, and up to 4 MiB at a time a large block that needs
  new memory. `release` leaves it. Half a gigabyte of blocks of 32 to 64 KiB freed
  at once stays until then.
- On Windows the last grain of a large block has all its memory when at least half
  of it is needed: up to 32 KiB more a block, for faults that cost half as much.
- Blocks over 256 MiB, and those aligned over 64 KiB, are made by the system
  each time and given back at each free.
- What goes back from the pages of small blocks is their memory, not their
  addresses: with few of those (`RLIMIT_AS`, 32 bits) what a burst of small
  blocks took is not there for large ones. The addresses of large blocks go back
  a region at a time, once nothing in it is in use. A region has 64 MiB of them
  or more, on Windows and macOS 256; with 32 bits, on the BSDs and illumos, and on Linux with `RLIMIT_AS`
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
