//! Files, on the systems with no file system cache to go around but by asking.

use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::path::Path;

/// Opens a file to read it through the cache of the system or, where that can be,
/// past it.
pub(crate) fn open(path: &Path, cached: bool) -> io::Result<File> {
    if cached {
        File::open(path)
    } else {
        past_cache(path)
    }
}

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
}
