//! The system haul runs on.

#[cfg(all(unix, not(miri)))]
mod unix;
#[cfg(all(unix, not(miri)))]
pub(crate) use unix::open;

use std::io;
use std::sync::Arc;

use crate::hauler::Make;
use crate::pool::{Files, Pool};
use crate::system::Door;

pub(crate) fn system() -> io::Result<(Arc<dyn Door>, Make)> {
    let files = Arc::new(Files::default());
    let make: Make = {
        let files = files.clone();
        Box::new(move |store| Ok(Box::new(Pool::new(files, store)?)))
    };
    Ok((files, make))
}
