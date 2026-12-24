//! The system haul runs on.

#[cfg(all(target_os = "linux", not(miri)))]
mod linux;
#[cfg(all(unix, not(miri)))]
mod unix;
#[cfg(all(windows, not(miri)))]
mod windows;

#[cfg(all(unix, not(miri)))]
pub(crate) use unix::open;
#[cfg(all(windows, not(miri)))]
pub(crate) use windows::system;

#[cfg(any(unix, miri))]
pub(crate) fn system() -> std::io::Result<crate::hauler::Parts> {
    #[cfg(all(target_os = "linux", not(miri)))]
    if let Ok(ring) = linux::system() {
        return Ok(ring);
    }
    crate::pool::system()
}
