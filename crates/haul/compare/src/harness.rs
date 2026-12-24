//! What every way of reading goes through: thousands of reads waiting all the
//! time and now and then an urgent one, with the disk's speed, how long the
//! urgent waited and what the processor did, all of the same run.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

pub const PAGE: u64 = 4096;

/// Reads waiting besides the ones on the disk.
const WAITING: usize = 4000;

/// Before anything is counted.
const WARM_UP: Duration = Duration::from_millis(700);

#[derive(Debug, Clone, Copy)]
pub struct Job {
    /// Where it starts, on a page: also its name, with the lowest bit for the
    /// urgent.
    pub at: u64,
    pub len: u32,
    pub urgent: bool,
}

impl Job {
    pub fn tag(&self) -> u64 {
        self.at | u64::from(self.urgent)
    }
}

/// A way to read a file.
pub trait Reader: Sync {
    fn submit(&self, jobs: &[Job]);

    /// Waits for one to end, shows its bytes and says which it was.
    fn next(&self, look: &mut dyn FnMut(&[u8])) -> u64;
}

/// The parts of a file, all over it, none twice before all are read.
struct Places {
    len: u32,
    parts: u64,
    given: AtomicU64,
    salt: u64,
}

impl Places {
    fn new(bytes: u64, len: u32) -> Self {
        let clock = std::time::UNIX_EPOCH.elapsed().unwrap_or_default();
        Self {
            len,
            parts: bytes / u64::from(len).next_multiple_of(PAGE),
            given: AtomicU64::new(0),
            salt: clock.as_nanos() as u64,
        }
    }

    /// A run is to end here: what comes next the system has seen already.
    fn over(&self) -> bool {
        self.given.load(Relaxed) >= self.parts
    }

    fn job(&self, urgent: bool) -> Job {
        let mut part = self.given.fetch_add(1, Relaxed) % self.parts;
        let bits = u64::BITS - self.parts.leading_zeros();
        // Each step gives every number of so many bits one other; those past the
        // end go on until they are not.
        loop {
            part ^= self.salt >> (u64::BITS - bits);
            for by in [0xbf58_476d_1ce4_e5b9, 0x94d0_49bb_1331_11eb_u64] {
                part = part.wrapping_mul(by) & (u64::MAX >> (u64::BITS - bits));
                part ^= part >> bits.div_ceil(2);
            }
            if part < self.parts {
                break;
            }
        }
        Job {
            at: part * u64::from(self.len).next_multiple_of(PAGE),
            len: self.len,
            urgent,
        }
    }
}

fn mixed(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Eight bytes of the file, that say where they are. A disk that compresses finds
/// nothing in them.
fn word(at: u64) -> [u8; 8] {
    mixed(at ^ 0x5bd1_e995).to_le_bytes()
}

pub fn make(path: &Path, bytes: u64) -> io::Result<()> {
    if path.metadata().is_ok_and(|there| there.len() == bytes) {
        return Ok(());
    }
    let mut file = File::create(path)?;
    let mut part = vec![0; 8 << 20];
    for from in (0..bytes).step_by(part.len()) {
        for (i, to) in part.as_chunks_mut().0.iter_mut().enumerate() {
            *to = word(from + i as u64 * 8);
        }
        file.write_all(&part)?;
    }
    file.sync_all()
}

/// What a run gave.
#[derive(Debug, Clone, Copy, Default)]
pub struct Measured {
    /// Bytes per second.
    pub speed: f64,
    /// How long half of the urgent waited at most, then 99 in 100, then all; in
    /// microseconds.
    pub waits: [f64; 3],
    /// Microseconds of the processor for a read.
    pub cpu: f64,
}

impl Measured {
    fn new(reads: u32, len: u32, time: Duration, cpu: Duration, mut waits: Vec<Duration>) -> Self {
        waits.sort_unstable();
        let part = |of: usize| {
            let at = (waits.len() * of / 100).min(waits.len().saturating_sub(1));
            waits.get(at).map_or(0.0, |wait| wait.as_secs_f64() * 1e6)
        };
        Self {
            speed: f64::from(reads) * f64::from(len) / time.as_secs_f64(),
            waits: [part(50), part(99), part(100)],
            cpu: cpu.as_secs_f64() * 1e6 / f64::from(reads),
        }
    }

    /// From what it prints as.
    pub fn parse(line: &str) -> Option<Self> {
        let mut numbers = line.split_whitespace().map_while(|n| n.parse().ok());
        let mut next = || numbers.next();
        Some(Self {
            speed: next()?,
            waits: [next()?, next()?, next()?],
            cpu: next()?,
        })
    }
}

impl fmt::Display for Measured {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [half, most, all] = self.waits;
        write!(f, "{} {half} {most} {all} {}", self.speed, self.cpu)
    }
}

/// The next to end, checked.
fn next(reader: &dyn Reader, len: u32) -> u64 {
    // Which it is comes after its bytes.
    let mut ends = ([0; 8], [0; 8], 0);
    let tag = reader.next(&mut |bytes| {
        ends.0.copy_from_slice(&bytes[..8]);
        ends.1.copy_from_slice(&bytes[bytes.len() - 8..]);
        ends.2 = bytes.len();
    });
    let at = tag & !1;
    let right = (word(at), word(at + u64::from(len) - 8), len as usize);
    assert_eq!(ends, right, "at {at}");
    tag
}

/// Reads of `len` bytes all over the file for so long, or until all of it is
/// read, with thousands that wait. The reader is left with those: the process ends with it.
pub fn full(reader: &dyn Reader, bytes: u64, len: u32, time: Duration) -> Measured {
    let places = Places::new(bytes, len);
    let jobs: Vec<Job> = (0..WAITING).map(|_| places.job(false)).collect();
    let asked: Mutex<HashMap<u64, Instant>> = Mutex::default();
    let start = Instant::now();
    let end = start + WARM_UP + time;
    reader.submit(&jobs);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(WARM_UP);
            for i in 0.. {
                let now = Instant::now();
                if now >= end || places.over() {
                    break;
                }
                let job = places.job(true);
                asked.lock().unwrap().insert(job.tag(), now);
                reader.submit(&[job]);
                std::thread::sleep(Duration::from_micros(1000 + mixed(i) % 4000));
            }
        });
        let mut waits = Vec::new();
        let mut counted = None;
        let mut reads = 0;
        loop {
            let tag = next(reader, len);
            let now = Instant::now();
            if tag & 1 == 1 {
                let at = asked.lock().unwrap().remove(&tag).expect("asked for once");
                waits.push(now - at);
            } else {
                reader.submit(&[places.job(false)]);
            }
            reads += 1;
            if counted.is_none() && places.over() {
                enough(Duration::ZERO, time);
            }
            match counted {
                None if now >= start + WARM_UP => {
                    counted = Some((now, cpu()));
                    reads = 0;
                }
                Some((from, before)) if now >= end || places.over() => {
                    // Those still out have waited too.
                    waits.extend(asked.lock().unwrap().values().map(|at| now - *at));
                    enough(now - from, time);
                    assert!(
                        !waits.is_empty(),
                        "no urgent read in {time:?}: longer, please"
                    );
                    return Measured::new(reads, len, now - from, cpu() - before, waits);
                }
                _ => {}
            }
        }
    })
}

/// What a run that read all of the file before half of its time says is not to
/// be believed.
fn enough(took: Duration, time: Duration) {
    assert!(
        took >= time / 2,
        "all of the file was read after {took:?} of the {time:?} asked for: a larger one, please"
    );
}

/// One read after the other, over so much of the file; if `again`, more than
/// once.
pub fn alone(reader: &dyn Reader, bytes: u64, len: u32, time: Duration, again: bool) -> Measured {
    let places = Places::new(bytes, len);
    let (start, before) = (Instant::now(), cpu());
    let mut waits = Vec::new();
    while start.elapsed() < time && (again || !places.over()) {
        let job = places.job(false);
        let from = Instant::now();
        reader.submit(&[job]);
        next(reader, len);
        waits.push(from.elapsed());
    }
    let reads = waits.len() as u32;
    let took = start.elapsed();
    enough(took, time);
    Measured::new(reads, len, took, cpu() - before, waits)
}

/// What the processor did for this process, in it and in the system.
#[cfg(windows)]
fn cpu() -> Duration {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let mut times = [FILETIME::default(); 4];
    let [made, gone, system, own] = &mut times;
    // SAFETY: four places for four times.
    unsafe { GetProcessTimes(GetCurrentProcess(), made, gone, system, own) };
    let ticks = |t: &FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    Duration::from_nanos((ticks(&times[2]) + ticks(&times[3])) * 100)
}

#[cfg(unix)]
fn cpu() -> Duration {
    // SAFETY: a struct of numbers, filled by the call.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &raw mut usage);
        usage
    };
    let time = |t: libc::timeval| Duration::new(t.tv_sec as u64, t.tv_usec as u32 * 1000);
    time(usage.ru_utime) + time(usage.ru_stime)
}
