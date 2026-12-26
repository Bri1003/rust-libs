//! haul and other ways to read a file, on a disk.
//!
//! ```text
//! cd crates/haul/compare
//! cargo run --release -- --dir D:/somewhere --gib 16
//! ```
//!
//! Three kinds of run, of reads of 140 KiB and of 16 KiB:
//!
//! - `full`: 4000 reads wait all the time, and every 3 ms or so comes an urgent
//!   one. Bandwidth and the wait of the urgent are of the same run: either alone
//!   is easy to have.
//! - `alone`: one read after the other.
//! - `cached`: one after the other, of what the system has in its cache.
//!
//! Every way that has no order of its own is given a queue with the urgent first,
//! but for `plain`, which is what most programs do. Each run is a process; the
//! ways take turns, those past the cache of the system first. The file is made in
//! the directory and left there. A run ends when it has read all of it, so that none
//! finds in the cache what it has read already: it is to be larger than what the disk
//! reads in the time of a run.

mod harness;
mod lanes;
#[cfg(any(windows, target_os = "linux"))]
mod orr;
mod pools;
#[cfg(windows)]
mod port;
mod tasks;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use haul::{Config, Hauler, Rank, Read};

use harness::{Job, Measured, Reader};

const LENS: [u32; 2] = [140 << 10, 16 << 10];

/// Of the file, for what is to be in the cache.
const CACHED: u64 = 256 << 20;

/// A way to read: its name, its threads and what makes it.
struct Way {
    name: &'static str,
    threads: usize,
    make: fn(&Path, u32) -> Box<dyn Reader>,
}

const fn way(name: &'static str, threads: usize, make: fn(&Path, u32) -> Box<dyn Reader>) -> Way {
    Way {
        name,
        threads,
        make,
    }
}

const HAUL: Way = way("haul", 1, |path, _| Box::new(Haul::new(path, false)));

/// Of files opened through the cache of the system.
const HAUL_CACHE: Way = way("haul-cache", 1, |path, _| Box::new(Haul::new(path, true)));

/// Those with many reads at a time.
const FULL: &[Way] = &[
    HAUL,
    HAUL_CACHE,
    #[cfg(windows)]
    way("port-16", 0, |path, len| {
        Box::new(port::Port::new(path, 16, len))
    }),
    #[cfg(windows)]
    way("port-64", 0, |path, len| {
        Box::new(port::Port::new(path, 64, len))
    }),
    way("compio-64", 1, |path, _| {
        Box::new(tasks::Compio::new(path, 64))
    }),
    #[cfg(any(windows, target_os = "linux"))]
    way("orr-64", 1, |path, _| Box::new(orr::Orr::new(path, 64))),
    way("pool-8", 8, |path, _| Box::new(pools::Direct::new(path, 8))),
    way("pool-32", 32, |path, _| {
        Box::new(pools::Direct::new(path, 32))
    }),
    way("mmap-32", 32, |path, _| {
        Box::new(pools::Mapped::new(path, 32))
    }),
    way("plain-8", 8, |path, _| Box::new(pools::Plain::new(path, 8))),
];

/// Those with one at a time.
const ONE: &[Way] = &[
    HAUL,
    HAUL_CACHE,
    way("pread", 0, |path, len| {
        Box::new(pools::InPlace::new(path, true, len))
    }),
    way("pread-cache", 0, |path, len| {
        Box::new(pools::InPlace::new(path, false, len))
    }),
    way("mmap-1", 1, |path, _| Box::new(pools::Mapped::new(path, 1))),
];

/// The most the disk gives: the best of these.
const RAW: [usize; 9] = [1, 2, 4, 8, 16, 32, 64, 128, 256];

/// So many reads at a time and nothing else.
fn raw(path: &Path, depth: usize, len: u32) -> Box<dyn Reader> {
    #[cfg(windows)]
    return Box::new(port::Port::new(path, depth, len));
    #[cfg(not(windows))]
    {
        let _ = len;
        Box::new(tasks::Compio::new(path, depth))
    }
}

struct Haul {
    hauler: Hauler,
    file: haul::FileId,
}

impl Haul {
    fn new(path: &Path, cache: bool) -> Self {
        let hauler = Hauler::new(Config::default()).unwrap();
        let file = if cache {
            hauler.open_cached(path)
        } else {
            hauler.open(path)
        };
        Self {
            hauler,
            file: file.unwrap(),
        }
    }
}

impl Reader for Haul {
    fn submit(&self, jobs: &[Job]) {
        let read = |job: &Job| Read {
            file: self.file,
            at: job.at,
            len: job.len,
            rank: Rank {
                urgent: job.urgent,
                order: 0,
            },
            tag: job.tag(),
        };
        let mut tickets = Vec::with_capacity(1);
        let sent = match jobs {
            [job] => self.hauler.submit(&[read(job)], &mut tickets),
            jobs => {
                let reads: Vec<Read> = jobs.iter().map(read).collect();
                self.hauler.submit(&reads, &mut tickets)
            }
        };
        sent.unwrap();
    }

    fn next(&self, look: &mut dyn FnMut(&[u8])) -> u64 {
        let done = self.hauler.next().unwrap();
        look(&done.data.unwrap());
        done.tag
    }
}

struct Args {
    dir: PathBuf,
    gib: u64,
    runs: usize,
    seconds: f64,
    /// Ways to run; all if there is none.
    only: Vec<String>,
}

impl Args {
    fn new() -> Self {
        let mut args = Self {
            dir: std::env::temp_dir(),
            gib: 8,
            runs: 10,
            seconds: 3.0,
            only: Vec::new(),
        };
        let mut given = std::env::args().skip(1);
        while let Some(name) = given.next() {
            let mut value = || given.next().unwrap_or_else(|| panic!("{name} what?"));
            match name.as_str() {
                "--dir" => args.dir = value().into(),
                "--gib" => args.gib = value().parse().unwrap(),
                "--runs" => args.runs = value().parse().unwrap(),
                "--seconds" => args.seconds = value().parse().unwrap(),
                "--only" => args.only = value().split(',').map(Into::into).collect(),
                _ => panic!("no {name}: --dir, --gib, --runs, --seconds, --only"),
            }
        }
        assert!(args.runs > 0 && args.gib > 0, "one at least");
        args
    }
}

/// A kind of run of one way with reads of one length, and what its runs gave.
struct Row {
    kind: &'static str,
    len: u32,
    name: String,
    threads: usize,
    runs: Vec<Measured>,
}

impl Row {
    fn new(kind: &'static str, len: u32, way: &Way) -> Self {
        Self {
            kind,
            len,
            name: way.name.into(),
            threads: way.threads,
            runs: Vec::new(),
        }
    }

    /// When it goes in its round: first those that read past the cache, for one that
    /// comes after a way through it may find pages there, and each read is then slower.
    fn turn(&self) -> u8 {
        let through = ["haul-cache", "pread-cache", "mmap-1", "mmap-32", "plain-8"];
        match self.kind {
            "cached" => 2,
            _ => u8::from(through.contains(&&*self.name)),
        }
    }

    /// The middle of the runs and the worst of them.
    fn sum(&self, of: impl Fn(&Measured) -> f64, more_is_better: bool) -> (f64, f64) {
        let mut all: Vec<f64> = self.runs.iter().map(of).collect();
        all.sort_by(f64::total_cmp);
        let worst = if more_is_better {
            all.first()
        } else {
            all.last()
        };
        (all[all.len() / 2], *worst.unwrap())
    }
}

fn rows(args: &Args) -> Vec<Row> {
    let mut rows = Vec::new();
    for len in LENS {
        for depth in RAW {
            rows.push(Row {
                name: format!("raw-{depth}"),
                ..Row::new("full", len, &HAUL)
            });
        }
        rows.extend(FULL.iter().map(|way| Row::new("full", len, way)));
        rows.extend(ONE.iter().map(|way| Row::new("alone", len, way)));
        rows.extend(ONE.iter().map(|way| Row::new("cached", len, way)));
    }
    if args.only.is_empty() {
        return rows;
    }
    // `raw` is all the `raw-`, and `raw-1` that one only; `haul` both of its ways.
    let is = |row: &Row, only: &str| {
        let rest = row.name.strip_prefix(only);
        rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('-'))
    };
    for only in &args.only {
        assert!(rows.iter().any(|row| is(row, only)), "no way is {only}");
    }
    rows.retain(|row| args.only.iter().any(|only| is(row, only)));
    rows
}

/// A run, in this process: `run <kind> <name> <file> <length> <seconds>`.
fn run(args: &[String]) -> Measured {
    let [kind, name, path, len, seconds] = args else {
        panic!("{args:?}");
    };
    let (path, len) = (Path::new(path), len.parse().unwrap());
    let time = Duration::from_secs_f64(seconds.parse().unwrap());
    let bytes = path.metadata().unwrap().len();
    let make = || {
        if let Some(depth) = name.strip_prefix("raw-") {
            return raw(path, depth.parse().unwrap(), len);
        }
        let mut ways = FULL.iter().chain(ONE);
        (ways.find(|way| way.name == name).unwrap().make)(path, len)
    };
    lanes::forget(path).unwrap();
    match kind.as_str() {
        "full" => harness::full(&*make(), bytes, len, time),
        "alone" => harness::alone(&*make(), bytes, len, time, false),
        "cached" => {
            let bytes = bytes.min(CACHED);
            let reader = make();
            lanes::remember(path, bytes);
            harness::alone(&*reader, bytes, len, time, true)
        }
        _ => panic!("{kind}"),
    }
}

fn main() {
    let given: Vec<String> = std::env::args().skip(1).collect();
    if given.first().is_some_and(|first| first == "run") {
        println!("{}", run(&given[1..]));
        // With the reads that wait: nobody is to have them.
        std::process::exit(0);
    }
    let args = Args::new();
    let mut rows = rows(&args);
    let path = args.dir.join("haul-compare.bin");
    if let Err(error) = harness::make(&path, args.gib << 30) {
        panic!("{}: {error}", path.display());
    }
    let own = std::env::current_exe().unwrap();
    let mut turns: Vec<usize> = (0..rows.len()).collect();
    turns.sort_by_key(|&row| rows[row].turn());
    for _ in 0..args.runs {
        for &row in &turns {
            let row = &mut rows[row];
            let out = Command::new(&own)
                .args(["run", row.kind, &row.name])
                .arg(&path)
                .args([row.len.to_string(), args.seconds.to_string()])
                .output()
                .unwrap();
            let line = String::from_utf8_lossy(&out.stdout);
            let measured = Measured::parse(&line).unwrap_or_else(|| {
                let why = String::from_utf8_lossy(&out.stderr);
                panic!("{} of {}: {line}{why}", row.kind, row.name)
            });
            row.runs.push(measured);
        }
    }
    print(&rows, &args, &path);
}

fn print(rows: &[Row], args: &Args, path: &Path) {
    let made = path.metadata().and_then(|there| there.modified()).unwrap();
    let hours = made.elapsed().map_or(0, |age| age.as_secs() / 3600);
    println!(
        "\nMedian (worst) of {} runs, {}, written {hours} hours ago",
        args.runs,
        path.display()
    );
    if hours < 4 {
        println!(
            "An SSD reads what was just written faster than it will later: run it again then."
        );
    }
    for len in LENS {
        let of = |kind| {
            rows.iter()
                .filter(move |row| row.kind == kind && row.len == len)
        };
        let speed = |row: &Row| row.sum(|run| run.speed, true).0;
        let raw: Vec<f64> = of("full")
            .filter(|row| row.name.starts_with("raw-"))
            .map(speed)
            .collect();
        // With some of them left out nobody knows.
        let most = raw.iter().copied().fold(0.0, f64::max);
        let known = raw.len() == RAW.len();
        for kind in ["full", "alone", "cached"] {
            if of(kind).next().is_none() {
                continue;
            }
            println!("\n{kind}, {} KiB\n", len >> 10);
            println!("| Way | Threads | MB/s | of the most | p50 µs | p99 µs | CPU µs a read |");
            println!("| --- | --- | --- | --- | --- | --- | --- |");
            for row in of(kind) {
                let (speed, least) = row.sum(|run| run.speed / 1e6, true);
                let (half, _) = row.sum(|run| run.waits[0], false);
                let (wait, longest) = row.sum(|run| run.waits[1], false);
                let (cpu, dearest) = row.sum(|run| run.cpu, false);
                let part = if known && kind == "full" {
                    format!("{:.0}%", speed * 1e8 / most)
                } else {
                    "-".into()
                };
                println!(
                    "| `{}` | {} | {speed:.0} ({least:.0}) | {part} | {half:.0} | {wait:.0} ({longest:.0}) | {cpu:.1} ({dearest:.1}) |",
                    row.name, row.threads,
                );
            }
        }
    }
}
