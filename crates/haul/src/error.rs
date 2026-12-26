use std::fmt;
use std::io;

/// Why a read gave no bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// [`cancel`](crate::Hauler::cancel) came first, or the end of the
    /// hauler.
    Cancelled,
    /// The file ends inside the read, or before it.
    Short {
        /// Bytes of the read that are in the file.
        got: u32,
    },
    /// Longer than half of the arena.
    TooLong,
    /// The thread that reads is gone, by a defect of haul or of what it runs on;
    /// what it had to say was printed.
    Broken,
    /// The code the system gave: `GetLastError` on Windows, `errno` elsewhere.
    Os(i32),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "the read was cancelled"),
            Self::Short { got } => write!(f, "the file ends after {got} bytes of the read"),
            Self::TooLong => write!(f, "the read is longer than half of the arena"),
            Self::Broken => write!(f, "the thread that reads is gone"),
            Self::Os(code) => io::Error::from_raw_os_error(*code).fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<Error> for io::Error {
    fn from(error: Error) -> Self {
        let kind = match error {
            // Not `Interrupted`, which std's own loops try again.
            Error::Cancelled | Error::Broken => io::ErrorKind::Other,
            Error::Short { .. } => io::ErrorKind::UnexpectedEof,
            Error::TooLong => io::ErrorKind::InvalidInput,
            Error::Os(code) => return Self::from_raw_os_error(code),
        };
        Self::new(kind, error)
    }
}
