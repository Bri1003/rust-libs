//! The system haul runs on.

#[cfg(all(target_os = "linux", not(miri)))]
mod linux;
#[cfg(all(unix, not(miri)))]
mod unix;

#[cfg(all(unix, not(miri)))]
pub(crate) use unix::open;

use std::io;
use std::sync::Arc;

use crate::hauler::Make;
use crate::system::Door;

pub(crate) fn system() -> io::Result<(Arc<dyn Door>, Make)> {
    #[cfg(all(target_os = "linux", not(miri)))]
    if let Ok(ring) = linux::system() {
        return Ok(ring);
    }
    crate::pool::system()
}
