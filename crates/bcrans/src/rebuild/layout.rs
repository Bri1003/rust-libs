//! Where a block has the bits of its state, for the formats with many layouts.

/// What a run of a block's bits holds, from bit 0 of the block up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Field {
    /// What the symbols of the control say: the mode, the partition and so on.
    Header { bits: u32, value: u16 },
    /// `bits` bits of the state, from bit `from` of its byte `byte` up.
    State { byte: usize, from: u32, bits: u32 },
}

impl Field {
    fn bits(&self) -> u32 {
        let (Field::Header { bits, .. } | Field::State { bits, .. }) = *self;
        bits
    }
}

/// The halves of a block that has nothing but what `fields` have of its header.
pub(super) fn header(fields: &[Field]) -> [u64; 2] {
    let (mut header, mut at) = (0, 0);
    for f in fields {
        if let Field::Header { value, .. } = *f {
            header |= u128::from(value) << at;
        }
        at += f.bits();
    }
    [header as u64, (header >> 64) as u64]
}

/// For each bit of a block of these `fields`, the byte of the state that holds it
/// and its place there; for those of the header `zero`, a byte that is 0 in every
/// state.
pub(super) fn sources(fields: &[Field], zero: usize) -> [(u8, u8); 128] {
    let mut sources = [(zero as u8, 0); 128];
    let mut at = 0;
    for f in fields {
        if let Field::State { byte, from, bits } = *f {
            for k in 0..bits {
                let bit = from + k;
                sources[(at + k) as usize] = ((byte as u32 + bit / 8) as u8, (bit % 8) as u8);
            }
        }
        at += f.bits();
    }
    debug_assert_eq!(at, 128);
    sources
}
