//! How much memory the process may use.

/// Bytes of memory the process may use: the machine's, or less if it runs in
/// a container that has less. `None` where the system does not say.
pub(crate) fn physical_bytes() -> Option<u64> {
    let machine = machine();
    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    if let Some(container) = cgroup::limit() {
        return Some(machine.map_or(container, |m| m.min(container)));
    }
    machine
}

/// Address space costs nothing. Elsewhere there is little of it, or it may be
/// limited (`RLIMIT_AS`) or counted as memory (strict overcommit).
pub(crate) const ROOMY: bool = cfg!(all(
    any(windows, target_vendor = "apple"),
    target_pointer_width = "64"
));

/// Address space is worth saving now: not [`ROOMY`], and on Linux limited or
/// counted indeed. A program may set its limit at any time: not to be kept.
pub(crate) fn addresses_are_few() -> bool {
    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    if cfg!(target_pointer_width = "64") {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: a struct of integers, filled by the call.
        let known = unsafe { libc::getrlimit(libc::RLIMIT_AS, &raw mut limit) } == 0;
        return known && limit.rlim_cur != libc::RLIM_INFINITY || strict_overcommit();
    }
    !ROOMY
}

/// The system counts as memory all that is reserved. Looked at once: later the
/// program may have given up opening files.
#[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
fn strict_overcommit() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    /// The first character of the file, 0 until it is read.
    static MODE: AtomicU8 = AtomicU8::new(0);
    if MODE.load(Relaxed) == 0 {
        let mut mode = [b'0'; 8];
        cgroup::read(b"/proc/sys/vm/overcommit_memory\0", &mut mode);
        MODE.store(mode[0], Relaxed);
    }
    MODE.load(Relaxed) == b'2'
}

#[cfg(all(windows, not(miri)))]
fn machine() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: a struct of integers: all zeros is a value.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = u32::try_from(size_of::<MEMORYSTATUSEX>()).ok()?;
    // SAFETY: `status` is a `MEMORYSTATUSEX` with its length set, which
    // the call fills.
    let ok = unsafe { GlobalMemoryStatusEx(&raw mut status) };
    (ok != 0).then_some(status.ullTotalPhys)
}

#[cfg(all(unix, not(miri)))]
fn machine() -> Option<u64> {
    // SAFETY: `sysconf` reads a value of the system; no memory is touched.
    let (pages, page) = unsafe {
        (
            libc::sysconf(libc::_SC_PHYS_PAGES),
            libc::sysconf(libc::_SC_PAGESIZE),
        )
    };
    let (pages, page) = (u64::try_from(pages).ok()?, u64::try_from(page).ok()?);
    Some(pages * page)
}

#[cfg(any(miri, not(any(windows, unix))))]
fn machine() -> Option<u64> {
    None
}

/// The limit of the process's control group (Linux), read without
/// allocating: this is the allocator.
#[cfg(any(test, all(any(target_os = "linux", target_os = "android"), not(miri))))]
mod cgroup {
    /// The number a limit file holds; `None` for `max` and for what is no
    /// number.
    pub(super) fn parse(text: &[u8]) -> Option<u64> {
        std::str::from_utf8(text).ok()?.trim().parse().ok()
    }

    /// The path of the group in `/proc/self/cgroup`: of the one hierarchy
    /// of version 2 (`0::/path`).
    pub(super) fn path(text: &[u8]) -> Option<&[u8]> {
        text.split(|b| *b == b'\n')
            .find_map(|line| line.strip_prefix(b"0::"))
    }

    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    pub(super) fn limit() -> Option<u64> {
        // In a container the group's own files are at the root; else at its
        // path, and what is over it may say less.
        let root = limit_at(b"/sys/fs/cgroup/memory.max\0")
            .or_else(|| limit_at(b"/sys/fs/cgroup/memory/memory.limit_in_bytes\0"));
        let mut buffer = [0; 1024];
        let own = read(b"/proc/self/cgroup\0", &mut buffer)
            .and_then(path)
            .and_then(|mut path| {
                let mut least: Option<u64> = None;
                while path.len() > 1 {
                    let mut name = [0; 1100];
                    let parts: [&[u8]; 3] = [b"/sys/fs/cgroup", path, b"/memory.max"];
                    let mut n = 0;
                    for part in parts {
                        name[n..n + part.len()].copy_from_slice(part);
                        n += part.len();
                    }
                    if let Some(limit) = limit_at(&name[..=n]) {
                        least = Some(least.map_or(limit, |l| l.min(limit)));
                    }
                    path = &path[..path.iter().rposition(|b| *b == b'/')?];
                }
                least
            });
        [root, own].into_iter().flatten().min()
    }

    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    fn limit_at(name: &[u8]) -> Option<u64> {
        parse(read(name, &mut [0; 32])?)
    }

    /// The start of the file `name` (ended by a zero).
    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    pub(super) fn read<'a>(name: &[u8], buffer: &'a mut [u8]) -> Option<&'a [u8]> {
        assert_eq!(name.last(), Some(&0));
        // SAFETY: the name ends with a zero; the file is closed once, and what
        // is read goes into the buffer, as long as it says.
        let n = unsafe {
            let file = libc::open(name.as_ptr().cast(), libc::O_RDONLY | libc::O_CLOEXEC);
            if file < 0 {
                return None;
            }
            let n = libc::read(file, buffer.as_mut_ptr().cast(), buffer.len());
            libc::close(file);
            n
        };
        buffer.get(..usize::try_from(n).ok()?)
    }
}

#[cfg(test)]
mod tests {
    use super::cgroup::{parse, path};

    #[test]
    fn a_limit_file_says_a_number_or_none() {
        assert_eq!(parse(b"134217728\n"), Some(128 << 20));
        assert_eq!(parse(b"max\n"), None);
        assert_eq!(parse(b""), None);
    }

    #[test]
    fn the_group_is_the_one_of_version_2() {
        let text = b"4:memory:/old\n0::/system.slice/a.service\n";
        assert_eq!(path(text), Some(&b"/system.slice/a.service"[..]));
        assert_eq!(path(b"4:memory:/old\n"), None);
    }
}
