//! The system haul runs on.

#[cfg(all(target_os = "linux", not(miri)))]
mod linux;
#[cfg(all(unix, not(miri)))]
mod unix;
#[cfg(all(windows, not(miri)))]
mod windows;

#[cfg(all(unix, not(miri)))]
pub(crate) use unix::{is_direct, open, through_cache};

/// The systems there are here, the best first.
pub(crate) const SYSTEMS: &[fn() -> std::io::Result<crate::hauler::Parts>] = &[
    #[cfg(all(windows, not(miri)))]
    windows::system,
    #[cfg(all(target_os = "linux", not(miri)))]
    linux::system,
    #[cfg(any(unix, miri))]
    crate::pool::system,
];

/// Those only older systems come to, where they can be had: for the tests.
#[cfg(test)]
pub(crate) const OLDER: &[fn() -> std::io::Result<crate::hauler::Parts>] = &[
    #[cfg(all(target_os = "linux", not(miri)))]
    linux::plain,
];

/// Ends the process if it is dropped and not forgotten. A system that cannot
/// wait for its reads must not go on: they would be written in memory that is
/// of others by then.
#[cfg(all(any(windows, target_os = "linux"), not(miri)))]
struct OrAbort;

#[cfg(all(any(windows, target_os = "linux"), not(miri)))]
impl Drop for OrAbort {
    fn drop(&mut self) {
        std::process::abort();
    }
}
