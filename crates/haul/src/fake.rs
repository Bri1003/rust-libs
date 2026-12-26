//! A disk for the tests: its time is a number, and how long a read takes, how it
//! ends and in which order come from a seed. The same calls end the same way.

use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::plan::{Limits, PAGE, Piece};
use crate::rng::Rng;
use crate::store::Store;
use crate::system::{Door, Ended, System};

/// What a read that was called back gives.
pub(crate) const ABORTED: i32 = -2;

/// What a read that goes wrong gives.
pub(crate) const BROKEN: i32 = -1;

/// The disk, for the test to set and to look at.
pub(crate) struct World {
    pub(crate) rng: Rng,
    pub(crate) limits: Limits,
    /// Nanoseconds from the start of the world.
    pub(crate) clock: u64,
    /// Nanoseconds from a read to its first byte, all that are there at once.
    pub(crate) latency: u64,
    /// The latency is up to so many percent more.
    pub(crate) jitter: u64,
    /// Bytes per second, of one read after the other.
    pub(crate) bandwidth: u64,
    /// Nanoseconds after which the thread goes on, when what it waited for is
    /// there.
    pub(crate) late: u64,
    /// One read in so many fails; 0 for none.
    pub(crate) broken: u64,
    /// One in so many gives less than it should.
    pub(crate) short: u64,
    /// One in so many ends only if called back.
    pub(crate) stuck: u64,
    /// Bytes of each file that is open.
    pub(crate) files: Vec<Option<u64>>,
    /// Which were opened through the cache of the system: they are all there.
    pub(crate) cached: Vec<bool>,
    /// Reads started before each file was closed.
    pub(crate) closed: Vec<usize>,
    /// Every read started.
    pub(crate) started: Vec<Piece>,
    /// Those that did not give what is in the file.
    pub(crate) wronged: Vec<Piece>,
    /// Somebody would have waited for ever, but for a call.
    pub(crate) blocked: bool,
    /// Whether anybody asked what time it is.
    pub(crate) asked_time: bool,
    /// Who asks what time it is breaks.
    pub(crate) timeless: bool,
    flying: Vec<Flying>,
    /// Of each part of the disk, when it has given all it was asked for. A read is for
    /// one of them, by chance, so with few reads some have nothing to do; each has its
    /// share of the bandwidth.
    pub(crate) parts: Vec<u64>,
    pub(crate) woken: bool,
}

struct Flying {
    piece: Piece,
    /// Never, if it is stuck.
    end: Option<u64>,
    got: Result<u32, i32>,
}

pub(crate) struct Disk {
    world: Arc<Mutex<World>>,
    store: Arc<Store>,
}

pub(crate) struct Call(pub(crate) Arc<Mutex<World>>);

/// The byte of a file at a place: eight in a row say where they are.
pub(crate) fn byte(file: u32, at: u64) -> u8 {
    let word = (at / 8 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(file) << 56;
    word.to_le_bytes()[(at % 8) as usize]
}

/// The places in some bytes of a file that are written and looked at: all, and
/// for Miri, which takes its time, those at the ends of each page.
pub(crate) fn places(at: u64, len: u64) -> impl Iterator<Item = u64> {
    let page = PAGE as u64;
    let edge = if cfg!(miri) { 8 } else { page / 2 };
    let end = at + len;
    (at / page..end.div_ceil(page))
        .flat_map(move |p| [(p * page, edge), ((p + 1) * page - edge, edge)])
        .flat_map(move |(from, long)| from.max(at)..(from + long).min(end))
}

impl World {
    /// A disk like a good one of today: 1.5 GB/s, and 0.3 ms to the first
    /// byte.
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            rng: Rng::new(seed),
            limits: Limits {
                gap: 2,
                most: 64,
                depth: 256,
            },
            clock: 0,
            latency: 320_000,
            jitter: 10,
            bandwidth: 1_530_000_000,
            late: 0,
            broken: 0,
            short: 0,
            stuck: 0,
            files: Vec::new(),
            cached: Vec::new(),
            closed: Vec::new(),
            started: Vec::new(),
            wronged: Vec::new(),
            blocked: false,
            asked_time: false,
            timeless: false,
            flying: Vec::new(),
            parts: vec![0],
            woken: false,
        }
    }

    pub(crate) fn flying(&self) -> usize {
        self.flying.len()
    }

    /// The calls so far ended the wait of the last turn, as they do when the
    /// thread is in it: they do not end the next.
    pub(crate) fn heard(&mut self) {
        self.woken = false;
    }

    fn one_in(&mut self, n: u64) -> bool {
        n > 0 && self.rng.one_in(n)
    }

    fn start(&mut self, piece: Piece) {
        for other in &self.flying {
            let (a, b) = (pages(&piece), pages(&other.piece));
            assert!(a.end <= b.start || b.end <= a.start, "{a:?} and {b:?}");
        }
        let bytes = self.files[piece.file as usize].expect("it is open");
        let there = bytes.saturating_sub(piece.at);
        let mut got = Ok(there.min(piece.len.into()) as u32);
        if self.one_in(self.broken) {
            got = Err(BROKEN);
        } else if self.one_in(self.short) {
            got = got.map(|got| self.rng.below(u64::from(got) + 1) as u32);
        }
        if got != Ok(there.min(piece.len.into()) as u32) {
            self.wronged.push(piece);
        }
        if self.cached[piece.file as usize] {
            // The call copies them, at 10 GB/s.
            self.clock += 3_000 + u64::from(piece.len) / 10;
            self.started.push(piece);
            let end = Some(self.clock);
            self.flying.push(Flying { piece, end, got });
            return;
        }
        let more = self.latency * self.rng.below(self.jitter + 1) / 100;
        let parts = self.parts.len() as u64;
        let part = if parts == 1 {
            0
        } else {
            self.rng.below(parts) as usize
        };
        let first = self.parts[part].max(self.clock + self.latency + more);
        let ended = first + u64::from(piece.len) * 1_000_000_000 / (self.bandwidth / parts);
        self.parts[part] = ended;
        let end = (!self.one_in(self.stuck)).then_some(ended);
        self.started.push(piece);
        self.flying.push(Flying { piece, end, got });
        // The call takes its time too.
        self.clock += 3_000;
    }
}

fn pages(piece: &Piece) -> std::ops::Range<u32> {
    piece.page..piece.page + piece.len / PAGE as u32
}

impl Disk {
    fn world(&self) -> MutexGuard<'_, World> {
        self.world.lock().unwrap()
    }

    /// Writes to the pages of a piece: the file as far as it was read, and
    /// something else after it.
    fn write(&self, piece: &Piece, got: u32) {
        // SAFETY: by the caller of `start`, until the piece ends.
        let bytes = unsafe {
            let at = self.store.as_ptr().as_ptr();
            let at = at.add(piece.page as usize * PAGE);
            std::slice::from_raw_parts_mut(at, piece.len as usize)
        };
        bytes.fill(0xee);
        for at in places(piece.at, got.into()) {
            bytes[(at - piece.at) as usize] = byte(piece.file, at);
        }
    }
}

impl Door for Call {
    /// The path is how many bytes the file has.
    fn open(&self, path: &Path, cached: bool) -> io::Result<u32> {
        let len = path.to_str().and_then(|len| len.parse().ok());
        let mut world = self.0.lock().unwrap();
        let len: u64 = len.ok_or(io::ErrorKind::NotFound)?;
        let free = world.files.iter().position(Option::is_none);
        let number = free.unwrap_or(world.files.len());
        if number == world.files.len() {
            world.files.push(None);
            world.cached.push(false);
        }
        (world.files[number], world.cached[number]) = (Some(len), cached);
        Ok(number as u32)
    }

    fn close(&self, file: u32) {
        let mut world = self.0.lock().unwrap();
        assert!(world.flying.iter().all(|flying| flying.piece.file != file));
        assert!(world.files[file as usize].take().is_some());
        let started = world.started.len();
        world.closed.push(started);
    }

    fn close_all(&self) {
        self.0.lock().unwrap().files.clear();
    }

    fn wake(&self) {
        self.0.lock().unwrap().woken = true;
    }

    fn name(&self) -> &'static str {
        "made up"
    }
}

pub(crate) fn disk(world: &Arc<Mutex<World>>, store: &Arc<Store>) -> Box<dyn System> {
    Box::new(Disk {
        world: world.clone(),
        store: store.clone(),
    })
}

// SAFETY: a piece is out of `flying` when it is in `ended`, and only those in
// `flying` are written.
unsafe impl System for Disk {
    fn limits(&self) -> Limits {
        self.world().limits
    }

    unsafe fn start(&mut self, pieces: &[Piece]) {
        for piece in pieces {
            self.world().start(*piece);
            self.write(piece, 0);
        }
    }

    fn wait(&mut self, ended: &mut Vec<Ended>, most: u64) {
        let mut guard = self.world();
        let world = &mut *guard;
        let next = world.flying.iter().filter_map(|f| f.end).min();
        let limit = (most < u64::MAX).then(|| world.clock + most);
        let next = next.into_iter().chain(limit).min();
        let woken = std::mem::take(&mut world.woken);
        world.blocked = !woken && next.is_none();
        if let Some(next) = next
            && !woken
            && next > world.clock
        {
            world.clock = next + world.late;
        }
        world.clock += 1_000;
        let mut over: Vec<Flying> = world
            .flying
            .extract_if(.., |f| f.end.is_some_and(|end| end <= world.clock))
            .collect();
        over.sort_by_key(|f| f.end);
        let room = ended.capacity() - ended.len();
        world.flying.extend(over.drain(room.min(over.len())..));
        drop(guard);
        for Flying { piece, got, .. } in over {
            self.write(&piece, got.unwrap_or(0));
            ended.push(Ended { id: piece.id, got });
        }
    }

    fn abort(&mut self) {
        let mut world = self.world();
        let clock = world.clock;
        for flying in &mut world.flying {
            // Some had the time to end.
            if flying.end.is_none_or(|end| end > clock + 100_000) {
                flying.got = Err(ABORTED);
            }
            flying.end = Some(clock);
        }
    }

    fn now(&self) -> u64 {
        let mut world = self.world();
        world.asked_time = true;
        let (clock, timeless) = (world.clock, world.timeless);
        // The world does not break with who asks.
        drop(world);
        assert!(!timeless, "made to break");
        clock
    }
}
