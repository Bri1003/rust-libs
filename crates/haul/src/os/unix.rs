//! Files, on the systems with no file system cache to go around but by asking.

use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::path::Path;

/// Opens a file to read it through the cache of the system or, where that can be,
/// past it.
pub(crate) fn open(path: &Path, cached: bool) -> io::Result<File> {
    if cached {
        File::open(path).inspect(as_asked)
    } else {
        past_cache(path)
    }
}

/// Has a file read as far as it is asked: what goes next is for the queue to say. The
/// system takes the pieces of a long read for the start of the whole file, and reads
/// on: a third more, with reads of a little over 256 KiB.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn as_asked(file: &File) {
    // SAFETY: the call takes numbers, and changes only how this file is read; without
    // it the reads give the same.
    unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
}

/// As above, where there is no way that was tried.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn as_asked(_: &File) {}

/// A file system that cannot read past the cache reads the file as any other.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn past_cache(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    let direct = File::options()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path);
    match direct {
        Err(error) if error.raw_os_error() == Some(libc::EINVAL) => File::open(path),
        other => other,
    }
}

/// As above.
#[cfg(target_vendor = "apple")]
fn past_cache(path: &Path) -> io::Result<File> {
    let file = File::open(path)?;
    // SAFETY: the call takes a number, and changes only how this file is
    // cached; without it the reads are the same.
    unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
    Ok(file)
}

/// As above, where there is no way.
#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
fn past_cache(path: &Path) -> io::Result<File> {
    File::open(path)
}

/// Whether a file is read past the cache in whole sectors only: then a read
/// that ends inside one ends with the file.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn is_direct(file: &impl AsRawFd) -> bool {
    flags(file.as_raw_fd()) & libc::O_DIRECT != 0
}

/// Has a file read through the cache from here on, if it was not: some file
/// systems open one to be read past it, and then refuse the reads.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn through_cache(file: &impl AsRawFd) {
    let file = file.as_raw_fd();
    let flags = flags(file);
    if flags & libc::O_DIRECT != 0 {
        // SAFETY: the call takes numbers, and changes only how this file is
        // read.
        unsafe { libc::fcntl(file, libc::F_SETFL, flags & !libc::O_DIRECT) };
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn flags(file: std::os::fd::RawFd) -> i32 {
    // SAFETY: the call takes a number, and changes nothing. It fails only with
    // one of no file, and here it is of one.
    unsafe { libc::fcntl(file, libc::F_GETFL) }.max(0)
}

/// As above: here the system goes through the cache by itself where it has to.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub(crate) fn is_direct(_: &impl AsRawFd) -> bool {
    false
}

/// As above.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub(crate) fn through_cache(_: &impl AsRawFd) {}

#[cfg(all(test, any(target_os = "linux", target_os = "android")))]
mod tests {
    use std::os::unix::fs::OpenOptionsExt;

    use super::*;

    /// Requirement: a file is read past the cache wherever that can be, until it
    /// is told otherwise, and through it if it was opened for that.
    #[test]
    fn files_are_read_past_the_cache() {
        let path = std::env::temp_dir().join(format!("haul-direct-{}", std::process::id()));
        std::fs::write(&path, [1; 4096]).unwrap();
        let direct = File::options()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(&path);
        // Where the disk of the test must be one that can.
        if std::env::var_os("HAUL_DIRECT").is_some() {
            assert!(direct.is_ok());
        }
        assert!(!is_direct(&open(&path, true).unwrap()));
        let file = open(&path, false).unwrap();
        assert_eq!(is_direct(&file), direct.is_ok());
        through_cache(&file);
        assert!(!is_direct(&file));
        std::fs::remove_file(&path).unwrap();
    }

    /// Requirement: of a file read through the cache there is what was asked for, and
    /// nothing after it.
    #[test]
    #[cfg_attr(miri, ignore = "it has no such calls")]
    fn nothing_is_read_ahead() {
        use std::os::unix::fs::FileExt;
        const PAGES: usize = 1024;
        let path = std::env::temp_dir().join(format!("haul-ahead-{}", std::process::id()));
        std::fs::write(&path, vec![1; PAGES << 12]).unwrap();
        let file = open(&path, true).unwrap();
        file.sync_all().unwrap();
        // SAFETY: the call takes numbers: the file leaves the cache.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        let there = || {
            let mut there = [0u8; PAGES];
            // SAFETY: the file is as long as the mapping, which nobody else has and
            // which is gone before the return; there is a byte for each page.
            unsafe {
                let (long, fd) = (PAGES << 12, file.as_raw_fd());
                let at = libc::mmap(
                    std::ptr::null_mut(),
                    long,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    fd,
                    0,
                );
                assert_ne!(at, libc::MAP_FAILED);
                assert_eq!(libc::mincore(at, long, there.as_mut_ptr()), 0);
                libc::munmap(at, long);
            }
            there.iter().filter(|page| **page & 1 == 1).count()
        };
        // Some file systems are the cache.
        let empty = there() == 0;
        assert!(empty || std::env::var_os("HAUL_DIRECT").is_none());
        if empty {
            // As a read that goes in two pieces.
            file.read_exact_at(&mut [0; 64 << 12], 100 << 12).unwrap();
            file.read_exact_at(&mut [0; 1 << 12], 164 << 12).unwrap();
            assert_eq!(there(), 65);
        }
        std::fs::remove_file(&path).unwrap();
    }
}
