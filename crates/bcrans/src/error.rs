use std::fmt;

/// Why a stream or a table file was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The BC format number is not one this crate decodes: BC1 to BC7 are, 6
    /// being BC6H.
    UnsupportedFormat(u8),
    /// The output buffer is empty or not a whole number of blocks.
    OutputSize {
        /// Length of the buffer.
        len: usize,
        /// Bytes of one block of the format.
        block_bytes: usize,
    },
    /// The table file is malformed: what is wrong with it.
    Tables(&'static str),
    /// The stream ended before every lane had its symbols, or its lanes wait
    /// for each other and can never go on.
    Truncated,
    /// A lane ended in a state that no valid stream ends in.
    EndState {
        /// The lane.
        lane: usize,
    },
    /// Something other than zero padding follows the stream.
    TrailingBytes,
    /// A BC7 control code that the table file has no header for, or that has
    /// its reserved bit set; or a BC6H mode or partition that is undefined.
    Control {
        /// The block that carries it.
        block: usize,
    },
    /// BC2 is asked for and the tables lack its rank table and dictionary,
    /// which the table file does not hold (see `Tables::with_bc2`).
    NoBc2Tables,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnsupportedFormat(bc) => write!(f, "BC{bc} is not supported"),
            Error::OutputSize { len, block_bytes } => write!(
                f,
                "the output is {len} bytes, not a whole number of {block_bytes}-byte blocks"
            ),
            Error::Tables(what) => write!(f, "bad table file: {what}"),
            Error::Truncated => f.write_str("the stream ends before its lanes do"),
            Error::EndState { lane } => write!(f, "lane {lane} ends in an illegal state"),
            Error::TrailingBytes => f.write_str("the stream is followed by more than zero padding"),
            Error::Control { block } => write!(f, "block {block} has an undefined control"),
            Error::NoBc2Tables => f.write_str("BC2 needs its tables (Tables::with_bc2)"),
        }
    }
}

impl std::error::Error for Error {}
