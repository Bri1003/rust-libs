//! compio: an executor on a thread, so many tasks that read.

use std::future::poll_fn;
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::task::{Poll, Waker};

use compio::buf::{IoBuf, IoBufMut, SetLen};
use compio::io::AsyncReadAt;
use compio::runtime::Runtime;

use crate::harness::{Job, Reader};
use crate::lanes::{Lanes, Pages, Spare};

struct Shared {
    lanes: Lanes<Pages>,
    spare: Spare,
    /// Tasks with nothing to read.
    idle: Mutex<Vec<Waker>>,
}

pub struct Compio(Arc<Shared>);

impl Compio {
    pub fn new(path: &Path, tasks: usize) -> Self {
        let shared = Arc::new(Shared {
            lanes: Lanes::new(true),
            spare: Spare::default(),
            idle: Mutex::default(),
        });
        let path = path.to_owned();
        std::thread::spawn({
            let shared = shared.clone();
            move || Runtime::new().unwrap().block_on(all(shared, path, tasks))
        });
        Self(shared)
    }
}

async fn all(shared: Arc<Shared>, path: PathBuf, tasks: usize) {
    let mut how = compio::fs::OpenOptions::new();
    how.read(true);
    #[cfg(windows)]
    how.custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING);
    #[cfg(target_os = "linux")]
    how.custom_flags(libc::O_DIRECT);
    let file = how.open(path).await.unwrap();
    let tasks: Vec<_> = (0..tasks)
        .map(|_| compio::runtime::spawn(serve(shared.clone(), file.clone())))
        .collect();
    for task in tasks {
        let _ = task.await;
    }
}

async fn serve(shared: Arc<Shared>, file: compio::fs::File) {
    loop {
        let job = poll_fn(|context| {
            if let Some(job) = shared.lanes.try_job() {
                return Poll::Ready(job);
            }
            shared.idle.lock().unwrap().push(context.waker().clone());
            // One may have come before there was somebody to wake.
            shared.lanes.try_job().map_or(Poll::Pending, Poll::Ready)
        })
        .await;
        let (got, pages) = file
            .read_at(shared.spare.take(job.len), job.at)
            .await
            .into();
        assert_eq!(got.unwrap(), job.len as usize);
        shared.lanes.end(&job, pages);
    }
}

impl Reader for Compio {
    fn submit(&self, jobs: &[Job]) {
        self.0.lanes.submit(jobs);
        for task in self.0.idle.lock().unwrap().drain(..) {
            task.wake();
        }
    }

    fn next(&self, look: &mut dyn FnMut(&[u8])) -> u64 {
        let (tag, pages) = self.0.lanes.next();
        look(&pages);
        self.0.spare.give(pages);
        tag
    }
}

impl IoBuf for Pages {
    fn as_init(&self) -> &[u8] {
        self
    }
}

impl SetLen for Pages {
    unsafe fn set_len(&mut self, _: usize) {}
}

impl IoBufMut for Pages {
    fn as_uninit(&mut self) -> &mut [MaybeUninit<u8>] {
        let bytes: &mut [u8] = self;
        // SAFETY: the same memory; only bytes of a file are written there.
        unsafe { &mut *(std::ptr::from_mut(bytes) as *mut [MaybeUninit<u8>]) }
    }
}
