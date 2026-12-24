//! Threads that wait for their reads.

use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use crate::harness::{Job, PAGE, Reader};
use crate::lanes::{Lanes, Pages, Spare, open_direct, read_at};

/// Reads past the cache into memory used again, each thread with a handle of
/// its own: of one Windows does a read at a time.
pub struct Direct(Arc<(Lanes<Pages>, Spare)>);

impl Direct {
    pub fn new(path: &Path, threads: usize) -> Self {
        let shared = Arc::new((Lanes::new(true), Spare::default()));
        for _ in 0..threads {
            let (shared, file) = (shared.clone(), open_direct(path).unwrap());
            std::thread::spawn(move || {
                loop {
                    let job = shared.0.job();
                    let mut pages = shared.1.take(job.len);
                    read_at(&file, job.at, &mut pages[..]).unwrap();
                    shared.0.end(&job, pages);
                }
            });
        }
        Self(shared)
    }
}

impl Reader for Direct {
    fn submit(&self, jobs: &[Job]) {
        self.0.0.submit(jobs);
    }

    fn next(&self, look: &mut dyn FnMut(&[u8])) -> u64 {
        let (tag, pages) = self.0.0.next();
        look(&pages);
        self.0.1.give(pages);
        tag
    }
}

/// As most programs do: first come first served, through the cache, each read
/// to a vector of its own.
pub struct Plain(Arc<Lanes<Vec<u8>>>);

impl Plain {
    pub fn new(path: &Path, threads: usize) -> Self {
        let lanes = Arc::new(Lanes::new(false));
        for _ in 0..threads {
            let (lanes, file) = (lanes.clone(), std::fs::File::open(path).unwrap());
            std::thread::spawn(move || {
                loop {
                    let job: Job = lanes.job();
                    let mut bytes = vec![0; job.len as usize];
                    read_at(&file, job.at, &mut bytes).unwrap();
                    lanes.end(&job, bytes);
                }
            });
        }
        Self(lanes)
    }
}

impl Reader for Plain {
    fn submit(&self, jobs: &[Job]) {
        self.0.submit(jobs);
    }

    fn next(&self, look: &mut dyn FnMut(&[u8])) -> u64 {
        let (tag, bytes) = self.0.next();
        look(&bytes);
        tag
    }
}

/// The file mapped in memory: a thread looks at each page, and waits for it.
pub struct Mapped {
    lanes: Arc<Lanes<(usize, usize)>>,
    map: Arc<Mmap>,
}

impl Mapped {
    pub fn new(path: &Path, threads: usize) -> Self {
        let file = std::fs::File::open(path).unwrap();
        // SAFETY: nobody writes the file while it is read.
        let map = Arc::new(unsafe { Mmap::map(&file) }.unwrap());
        let lanes = Arc::new(Lanes::new(true));
        for _ in 0..threads {
            let (lanes, map) = (lanes.clone(), map.clone());
            std::thread::spawn(move || {
                loop {
                    let job: Job = lanes.job();
                    let from = job.at as usize;
                    let bytes = &map[from..][..job.len as usize];
                    for page in bytes.chunks(PAGE as usize) {
                        std::hint::black_box(page[0]);
                    }
                    lanes.end(&job, (from, job.len as usize));
                }
            });
        }
        Self { lanes, map }
    }
}

impl Reader for Mapped {
    fn submit(&self, jobs: &[Job]) {
        self.lanes.submit(jobs);
    }

    fn next(&self, look: &mut dyn FnMut(&[u8])) -> u64 {
        let (tag, (from, len)) = self.lanes.next();
        look(&self.map[from..][..len]);
        tag
    }
}

/// The thread that asks reads: nothing is less work, and nothing is in the
/// meantime.
pub struct InPlace {
    lanes: Lanes<()>,
    file: std::fs::File,
    spare: Spare,
    len: u32,
}

impl InPlace {
    pub fn new(path: &Path, direct: bool, len: u32) -> Self {
        let file = if direct {
            open_direct(path)
        } else {
            std::fs::File::open(path)
        };
        Self {
            lanes: Lanes::new(true),
            file: file.unwrap(),
            spare: Spare::default(),
            len,
        }
    }
}

impl Reader for InPlace {
    fn submit(&self, jobs: &[Job]) {
        self.lanes.submit(jobs);
    }

    fn next(&self, look: &mut dyn FnMut(&[u8])) -> u64 {
        let job = self.lanes.job();
        let mut pages = self.spare.take(self.len);
        read_at(&self.file, job.at, &mut pages[..]).unwrap();
        look(&pages);
        self.spare.give(pages);
        job.tag()
    }
}
