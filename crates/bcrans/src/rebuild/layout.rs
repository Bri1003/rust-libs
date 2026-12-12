//! Where a block has the bits of its state, for the formats with many layouts.

/// What a run of a block's bits holds, from bit 0 of the block up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Field {
    /// What the symbols of the control say: the mode, the partition and so on.
    Header { bits: u32, value: u16 },
    /// `bits` bits of the state, from bit `from` of its byte `byte` up.
    State { byte: usize, from: u32, bits: u32 },
}

/// The bits of a block: those of the header in their place, and the byte of the
/// state that holds each of the others, with its place there.
pub(super) struct Layout {
    pub(super) header: u128,
    pub(super) from: [(u8, u8); 128],
}

impl Layout {
    /// From the fields of the block. `zero` is a byte that is 0 in every state,
    /// for the bits of the header.
    pub(super) fn new(fields: &[Field], zero: usize) -> Layout {
        let mut layout = Layout {
            header: 0,
            from: [(zero as u8, 0); 128],
        };
        let mut at = 0;
        for &f in fields {
            match f {
                Field::Header { bits, value } => {
                    layout.header |= u128::from(value) << at;
                    at += bits as usize;
                }
                Field::State { byte, from, bits } => {
                    for k in from..from + bits {
                        layout.from[at] = ((byte as u32 + k / 8) as u8, (k % 8) as u8);
                        at += 1;
                    }
                }
            }
        }
        debug_assert_eq!(at, 128);
        layout
    }

    /// The halves of the header.
    pub(super) fn header_words(&self) -> [u64; 2] {
        [self.header as u64, (self.header >> 64) as u64]
    }
}
