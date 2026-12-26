# haul

Reads files at the speed of the disk, the urgent parts first, into memory made
once: for games and programs that stream.

A disk is at full speed with a few reads at a time. With more, each waits for the
others, and one that is needed now waits with them: behind 4000 reads of 140 KiB,
on a disk of 1.5 GB/s, more than a third of a second. haul keeps on the disk what it
needs to go at full speed and no more, and the rest in a queue whose order can
still change:

- **The order is the program's.** Each read has a rank: urgent or not, then a
  number (the lower goes first), then who came first. While it waits it can be
  given another, or be cancelled, and then it never goes to the disk. Urgent
  reads do not wait for the others: they have a limit of their own, as large. When
  that is full the others still have one read at a time on the disk, unless the
  urgent have seven eighths of the reads the system takes together: 28 with threads.
- **The limit is measured**: what the disk reads in 4 ms and one long read more, from
  2 MiB to 8 MiB, and half of the arena at most. That is about as long as an urgent
  read waits for what is on the disk before it: less on a disk of more than 2 GB/s,
  more on one of less than 460 MB/s, for a disk with heads needs some reads to go to
  the nearest of. As long as the disk answers in less, a limit too
  small for its full speed grows by itself. When others use the disk too it follows,
  and when the disk is left with nothing while more waits, for the thread that reads
  runs late or what it reads is in memory, it doubles. With a limit you fix yourself no
  clock is read, but while a place in memory is kept for a read, as said below, and no
  other can go: the same calls and the same ends of reads give the same reads.
- **Reads that are near are one**, up to 256 KiB, with up to two pages of 4 KiB
  between them that nobody asked for. If it goes wrong each is read again by
  itself, and only those that cannot be read have the error. Those longer than that
  go in pieces, each in its turn.
- **Nothing is copied, and nothing is allocated** once it is made, but by `open`.
  The bytes come past the cache of the system, where it can be gone around, into
  one arena, and a `Block` is a part of it, given back when it is dropped. Any
  place and any length will do: whole pages are read, and the block is what was
  asked for.
- **Or through that cache, file by file**: `Hauler::open_cached` is for files smaller
  than the memory that is free and read again and again, by the next run of the program
  too. What is there is copied by the system, and the rest comes from the disk and
  stays.
- **Who is slow to collect stops the reads**: what waits has no memory, and with
  the arena full nothing more is read, but for the urgent, which have an eighth of
  it to themselves. `Stats::wanted` says so.
- **Long reads and short ones do not stop each other.** A read needs its memory in a
  row. While there is none for the first, those of a shorter class (up to 16, 64
  and 256 KiB, and longer) go before it; once they have had an eighth of the arena,
  a place is kept for it, that nobody else gets; for an urgent one it is kept at
  once. If the place is all that is left and no read ends for a quarter of a second,
  it is given up until twice as much has gone by.
- **From the disk to the GPU in one copy**: the arena is memory of the process,
  aligned to 4 KiB, that a graphics API can import
  (`VK_EXT_external_memory_host`); `Block::offset` is where to copy from.

```rust
use haul::{Config, Hauler, Rank, Read};

let hauler = Hauler::new(Config::new().arena(256 << 20))?;
let file = hauler.open("tiles.bin")?;
let mut tickets = Vec::new();
let rank = Rank { urgent: false, order: tick };
hauler.submit(&[Read { file, at, len, rank, tag: 7 }], &mut tickets)?;
// On any thread; one outcome for each read, cancelled ones too.
let done = hauler.next().unwrap();
let bytes: haul::Block = done.data?;
```

One thread starts the reads and is told when they end: by a completion port on
Windows, by io_uring on Linux. Where io_uring is missing, as before Linux 5.11,
or forbidden, as in many containers, and on the other unixes, 32 threads wait for
a read each. On Windows the thread has a priority one above the normal: where all
processors are busy it would wait for its turn at each read, and every read with
it. `Hauler::system` says which it is, and `Hauler::stats` what it is doing and
what it has measured. One `Hauler` is for one disk: two on the same do not know
of each other, and each fills it as if it were its own.

## When it is of no use

- **A few files that are always in memory**: `open_cached` reads them, with two
  threads to wake and a copy. `std::fs::read`, or a mapping, is quicker.
- **One read at a time**, each needed to know the next: the program's own thread
  does it with one call, and with haul two threads have to be woken for each.
- **Writing, sockets, async code**: it has none of it. The outcomes come from a
  call that waits, `next`, or from one that does not, `try_next`.

It does not decompress, check or cache: that is for who collects, on threads of
its own.

## Measurements

Not taken yet on a quiet machine. The programs that take them:

- `cargo bench -p haul`: what it costs to decide which read is next, with 100 to
  100,000 in the queue.
- `cargo run --release -- --dir <where> --gib 32`, in `crates/haul/compare`: haul
  and other ways to read a file on a disk, one process each, taking turns. It is a
  package of its own, since some of those ask for a later Rust.

Of reads through the cache there are only trials, with some hundreds of reads of 16 to
256 KiB, and not on a quiet machine. On Windows 11, with a completion port and no haul,
from two SSDs, what was not in memory took from 15% less to 8% more than past the
cache, and what was there from a tenth to a half of that time. With haul, on a virtual
machine with Linux and a disk of 3.5 GB/s, what was not there took a third to a half
more, and what was there two thirds or less.

The file is to be some hours old, the disk to have had little written to it
meanwhile, and nothing else to be at work on it. An SSD keeps what is written where
it is quick to read, and moves it later: of one file, on one disk, the completion
port alone read 4.4 GB/s just after it was written, and 1.4 when it had been moved.
So the first run makes the file, and says how old it is; the one to believe is
another day's. And Windows optimizes the drives now and then by itself: while it did,
reads here went at a tenth of their speed or less.

4000 reads of 140 KiB wait all the time, and every 3 ms comes an urgent one; median
(worst) of 10 runs.

| Way | Threads | MB/s | p99 of the urgent, µs | CPU a read, µs |
| --- | --- | --- | --- | --- |
| `haul` | 1 | - | - | - |
| `haul`, through the cache | 1 | - | - | - |
| completion port, 64 at a time | 0 | - | - | - |
| `compio`, 64 at a time | 1 | - | - | - |
| `orr_io`, 64 at a time | 1 | - | - | - |
| 8 threads, past the cache | 8 | - | - | - |
| 32 threads, past the cache | 32 | - | - | - |
| `memmap2`, 32 threads | 32 | - | - | - |
| 8 threads, through the cache, first come first served | 8 | - | - | - |

## Unsafe and limits

- `unsafe` is in the arena and in the calls to the systems, every block with a
  `// SAFETY:` comment; the API is safe. The parts that decide (what to read next,
  what goes together, how much is on the disk, which pages are free) forbid it.
- It is tried on a disk made up for the tests, with a clock of its own, that ends
  reads in any order, short, in error or never: thousands of seeds, each played
  twice for the same reads in the same order. It is tried on real files, with the
  free pages of the arena shut to the program and to the reads that start then,
  with a file locked by another or cut short, and with a look at the memory after a
  system is dropped in the middle of its reads. loom goes through the ways the
  threads can meet, those of the fallback too, on the code that runs: all those
  with no more than two or three switches from a thread that could have gone on.
  Miri goes through all but what is asked of the systems: the memory of the arena,
  the completion port, io_uring and going around the cache.
- The memory of a read is the system's until the read ends, cancelled or not. The
  drop of a `Hauler` asks for what is on the disk to end and waits for it: a disk
  that does not answer holds it there.
- An urgent read does not overtake what the disk has already: it waits for that, at
  most the limit of the others and that of the urgent.
- A read that does not end holds its memory, and its part of the limit until the
  disk has read four times the limit without it, and for a second at least if the
  limit is measured: then 8 MiB are enough once nothing else ends. If as many as fill
  the limit stop at the same time, those of their kind, urgent or not, wait until one
  ends or the others have read as much; and so, now and then, if the first of the
  urgent waits for memory.
- A read is as long as half of the arena at most (`Error::TooLong` past that).
- It is to be the only one that reads its files, and to open each always the same way.
  Windows keeps pages of a file that another program, or this one, has read the
  ordinary way, and with them there each read past the cache costs several times as
  much. There a file nobody has open leaves the cache when it is opened past it.
- `open_cached` is for what fits in the memory that is free: of more, little is there
  when it is needed, and it takes the place of what is of others. What is in memory is
  copied by the thread that reads, on Windows within the call that starts the read, so
  `Stats::starting` is longer: some 20 µs for 256 KiB. Without io_uring or a completion
  port it is by the thread that waits for that read.
- When some reads are of memory and others of the disk, the measured limit is what
  both give in 4 ms, and most of it is of the disk: an urgent read may wait for 8 MiB,
  that take 6 ms at 1.3 GB/s, 16 at 520 MB/s, 56 at 150 MB/s, and more than half a
  second on a hard disk with short reads all over it, at 15 MB/s. On one of less than
  8 MB/s there may be more than that, and so with a limit that is fixed on any slow
  disk: what is read of memory counts as read by it, and its own reads seem not to end.
  So it is with a disk that stops for a while: each second has some 8 MiB more wait for
  it, if many times as much is read of memory meanwhile.
- An error is told, with the code of the system, and a read that had it by itself is
  not tried again.
- If the thread that reads breaks, every read without an outcome has
  `Error::Broken`, and no other is taken.
- Files stay open as long as their `Hauler`, or until `Hauler::close_file` and the
  end of their reads. On Windows others can still write, replace and delete them.
  What a read gives of a part that is being written is for who writes it to know.
- Files the system compresses or encrypts, and those on some disks of a network, may
  be read within the call that starts the read: then one goes at a time. On Windows
  `Stats::starting` tells: it is the time in those calls, some microseconds each when
  all is well.
- With a disk that takes longer than 4 ms to answer, as one far away on a network, the
  measured limit may be too small, down to the least it can be: with 10 ms that is
  200 MB/s. `Stats::window` tells: it stays at 2 MiB, or a little more, with reads in
  the queue. With one of more than 2 GB/s 8 MiB may be too little, if they last it less
  than it takes to answer. For both a fixed one is better: twice the bandwidth by the
  time the disk takes to answer, as 20 MB for 1 GB/s and 10 ms. With half of that some
  give 60% of what they can.
- When the disk gives all at once much less than before, since others use it, what is
  on it already takes as many times longer: an urgent read that comes then waits for
  that, those after it do not.
- The urgent go before the others for memory too: with the arena always full, and
  tens of urgent reads always in the queue, a long one that is not urgent waits
  until they are fewer.
- Who keeps blocks and waits for the next outcome waits for ever if the reads that
  are left have no memory: blocks are to be let go for the reads to go on.
- Reads go past the cache with `FILE_FLAG_NO_BUFFERING` on Windows, `O_DIRECT` on
  Linux and Android and `F_NOCACHE` on the systems of Apple. On the other unixes,
  and for a file that cannot be opened so, they go through the cache like any
  other; on Linux and Android also for one that opens and then refuses the reads.
- Windows is the platform it is made for, and the one it is to be measured on. CI
  runs its tests there, on Linux, by the ring of today, by the plainer one older
  kernels have and by threads, and on macOS. On the other unixes it only compiles.
- Rust 1.93 or later.
