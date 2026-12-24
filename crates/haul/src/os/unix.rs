//! Files, on the systems with no file system cache to go around but by asking.

use std::fs::File;
use std::io;
use std::path::Path;

/// Opens a file to read it past the cache of the system, where that can be: a
/// file system that cannot reads it as any other.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn open(path: &Path) -> io::Result<File> {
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
pub(crate) fn open(path: &Path) -> io::Result<File> {
    use std::os::fd::AsRawFd;
    let file = File::open(path)?;
    // SAFETY: the call takes a number, and changes only how this file is
    // cached; without it the reads are the same.
    unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
    Ok(file)
}

/// As above, where there is no way.
#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
pub(crate) fn open(path: &Path) -> io::Result<File> {
    File::open(path)
}
