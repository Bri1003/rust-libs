//! orr_io: the ring of the system on a thread, reads into its arena.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, Mutex};

use orr_io::{AlignedBuf, Read, ReadBuffers, ReadFile, Ring, Wake};

use crate::harness::{Job, Reader};
use crate::lanes::Lanes;

pub struct Orr(Arc<Shared>);

struct Shared {
    lanes: Lanes<AlignedBuf>,
    wake: Wake,
}

impl Orr {
    /// Its own queue is first come first served: it is given so many at a time,
    /// the urgent first.
    pub fn new(path: &Path, depth: usize) -> Self {
        let shared = Arc::new(Shared {
            lanes: Lanes::new(true),
            wake: Wake::default(),
        });
        let file = Arc::new(ReadFile::open(path).unwrap());
        std::thread::spawn({
            let shared = shared.clone();
            move || serve(&shared, &file, depth)
        });
        Self(shared)
    }
}

fn serve(shared: &Arc<Shared>, file: &Arc<ReadFile>, depth: usize) {
    let buffers = ReadBuffers::new(64 << 20).unwrap();
    let mut ring = Ring::native(&buffers).expect("a ring of the system");
    let ended: Arc<Mutex<VecDeque<()>>> = Arc::default();
    let mut out = 0;
    loop {
        out -= ended.lock().unwrap().drain(..).count();
        while out < depth
            && let Some(job) = shared.lanes.try_job()
        {
            let (shared, ended) = (shared.clone(), ended.clone());
            out += 1;
            ring.push(Read {
                file: file.clone(),
                offset: job.at,
                len: job.len as usize,
                into: None,
                done: Box::new(move |bytes| {
                    ended.lock().unwrap().push_back(());
                    shared.lanes.end(&job, bytes.unwrap());
                }),
            });
        }
        ring.pump();
        if ended.lock().unwrap().is_empty() {
            shared.wake.wait(Some(&ring));
        }
    }
}

impl Reader for Orr {
    fn submit(&self, jobs: &[Job]) {
        self.0.lanes.submit(jobs);
        self.0.wake.set();
    }

    fn next(&self, look: &mut dyn FnMut(&[u8])) -> u64 {
        let (tag, bytes) = self.0.lanes.next();
        look(bytes.as_slice());
        tag
    }
}
