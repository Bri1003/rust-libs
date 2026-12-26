//! Many reads at once of what the system has in its cache, on a machine with other
//! things to do: how long to the first and to the last, by haul and by threads that
//! read in place. A trial, not to be kept.
//!
//! `burst <directory> <rounds>`

use std::fs::File;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

use haul::{Config, Hauler, Rank, Read};

const LEN: usize = 140 << 10;
const READS: usize = 400;
const BURSTS: usize = 6;

/// Some work on what was read, as a program that checks it.
fn work(bytes: &[u8]) -> u64 {
    let word = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
    let mix = |sum: u64, b| {
        (sum ^ word(b))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(23)
    };
    (0..3).fold(0, |sum, _| bytes.chunks_exact(8).fold(sum, mix))
}

fn threads() -> usize {
    (std::thread::available_parallelism().unwrap().get() / 2).clamp(2, 8)
}

fn haul(path: &Path) -> [f64; 2] {
    let hauler = Arc::new(Hauler::new(Config::new()).unwrap());
    let file = hauler.open_cached(path).unwrap();
    let (tell, told) = mpsc::channel();
    let takers: Vec<_> = (0..threads())
        .map(|_| {
            let (hauler, tell) = (hauler.clone(), tell.clone());
            std::thread::spawn(move || {
                while let Some(done) = hauler.next() {
                    std::hint::black_box(work(&done.data.unwrap()));
                    tell.send(Instant::now()).unwrap();
                }
            })
        })
        .collect();
    std::thread::sleep(Duration::from_millis(30));
    let read = |i: usize| Read {
        file,
        at: (i * LEN) as u64,
        len: LEN as u32,
        rank: Rank {
            urgent: false,
            order: 0,
        },
        tag: i as u64,
    };
    // Every other one, or they would be read together.
    let reads: Vec<Read> = (0..READS).map(|i| read(2 * i)).collect();
    let start = Instant::now();
    hauler.submit(&reads, &mut Vec::new()).unwrap();
    let times = ends(start, &told);
    hauler.close();
    takers.into_iter().for_each(|t| t.join().unwrap());
    times
}

fn ends(start: Instant, told: &mpsc::Receiver<Instant>) -> [f64; 2] {
    let ends: Vec<Instant> = (0..READS).map(|_| told.recv().unwrap()).collect();
    let ms = |at: &Instant| at.duration_since(start).as_secs_f64() * 1e3;
    [
        ms(ends.iter().min().unwrap()),
        ms(ends.iter().max().unwrap()),
    ]
}

#[cfg(windows)]
fn read_at(file: &File, bytes: &mut [u8], at: u64) {
    use std::os::windows::fs::FileExt;
    assert_eq!(file.seek_read(bytes, at).unwrap(), bytes.len());
}

#[cfg(unix)]
fn read_at(file: &File, bytes: &mut [u8], at: u64) {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(bytes, at).unwrap();
}

fn pool(path: &Path) -> [f64; 2] {
    let next = Arc::new(AtomicUsize::new(READS));
    let gate = Arc::new((Mutex::new(0), Condvar::new()));
    let (tell, told) = mpsc::channel();
    let takers: Vec<_> = (0..threads())
        .map(|_| {
            let (next, gate, tell) = (next.clone(), gate.clone(), tell.clone());
            let file = File::open(path).unwrap();
            std::thread::spawn(move || {
                let mut bytes = vec![0; LEN];
                let mut open = gate.0.lock().unwrap();
                while *open == 0 {
                    open = gate.1.wait(open).unwrap();
                }
                drop(open);
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= READS {
                        return;
                    }
                    read_at(&file, &mut bytes, (2 * i * LEN) as u64);
                    std::hint::black_box(work(&bytes));
                    tell.send(Instant::now()).unwrap();
                }
            })
        })
        .collect();
    std::thread::sleep(Duration::from_millis(30));
    next.store(0, Ordering::Relaxed);
    let start = Instant::now();
    *gate.0.lock().unwrap() = 1;
    gate.1.notify_all();
    let times = ends(start, &told);
    takers.into_iter().for_each(|t| t.join().unwrap());
    times
}

/// Keep processors busy until they are dropped.
struct Load(Vec<Child>);

impl Load {
    fn new(count: usize) -> Self {
        let own = std::env::current_exe().unwrap();
        let spin = |_| {
            let mut spin = Command::new(&own);
            spin.arg("spin").stdin(Stdio::piped()).spawn().unwrap()
        };
        Self((0..count).map(spin).collect())
    }
}

impl Drop for Load {
    fn drop(&mut self) {
        for child in &mut self.0 {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args[0] == "spin" {
        std::thread::spawn(|| {
            let _ = std::io::stdin().read_line(&mut String::new());
            std::process::exit(0);
        });
        static SUM: AtomicU64 = AtomicU64::new(0);
        loop {
            SUM.fetch_add(1, Ordering::Relaxed);
        }
    }
    if args[0] == "run" {
        let path = Path::new(&args[2]);
        for _ in 0..BURSTS {
            let [first, last] = if args[1] == "pool" {
                pool(path)
            } else {
                haul(path)
            };
            println!("{first} {last}");
        }
        return;
    }
    let path = Path::new(&args[0]).join("haul-burst.bin");
    let rounds: usize = args[1].parse().unwrap();
    std::fs::write(&path, vec![1u8; 2 * READS * LEN]).unwrap();
    std::hint::black_box(std::fs::read(&path).unwrap());
    let all = std::thread::available_parallelism().unwrap().get();
    println!(
        "{all} processors, {} threads that take, {} bursts of {READS} reads",
        threads(),
        rounds * BURSTS
    );
    println!(
        "| Busy | Way | first ms p50 | p90 | last ms p50 | p90 |\n| --- | --- | --- | --- | --- | --- |"
    );
    let ways = ["pool", "haul 0", "haul 1", "haul 2"];
    for busy in [0, all / 2, all, 2 * all] {
        let load = Load::new(busy);
        let mut got = [const { [const { Vec::new() }; 2] }; 4];
        for round in 0..rounds {
            for turn in 0..ways.len() {
                let way = (round + turn) % ways.len();
                let (name, priority) = ways[way].split_once(' ').unwrap_or((ways[way], "0"));
                let out = Command::new(std::env::current_exe().unwrap())
                    .args(["run", name])
                    .arg(&path)
                    .env("HAUL_PRIORITY", priority)
                    .output()
                    .unwrap();
                assert!(
                    out.status.success(),
                    "{}",
                    String::from_utf8_lossy(&out.stderr)
                );
                for line in String::from_utf8(out.stdout).unwrap().lines() {
                    let (first, last) = line.split_once(' ').unwrap();
                    got[way][0].push(first.parse::<f64>().unwrap());
                    got[way][1].push(last.parse::<f64>().unwrap());
                }
            }
        }
        drop(load);
        for (way, mut got) in ways.iter().zip(got) {
            got.iter_mut().for_each(|all| all.sort_by(f64::total_cmp));
            let at = |k: usize, part: usize| got[k][got[k].len() * part / 10];
            println!(
                "| {busy} | {way} | {:.2} | {:.2} | {:.1} | {:.1} |",
                at(0, 5),
                at(0, 9),
                at(1, 5),
                at(1, 9)
            );
        }
    }
    std::fs::remove_file(path).unwrap();
}
