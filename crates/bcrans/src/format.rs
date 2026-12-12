//! What the formats share: the lanes of each, the two references every block
//! record starts with, and the residual codes.
//!
//! Every lane emits one symbol per 8 unpacked bytes: a 16-byte block has two
//! symbols per lane, called E (first) and O (second), an 8-byte block one.
//!
//! A record starts with two references, both distances back in stream order:
//! the *index reference* `x` (lane 1) and the *endpoint reference*
//! `(x + unzigzag(lane 0)) mod 256`. Distance 0 means the zero state; a
//! distance within the chunk names that block before; a longer one reaches
//! before the chunk, into a fixed dictionary of 255 entries.

use crate::error::Error;

/// A block-compressed texture format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    /// BC1: two 5:6:5 colours and 2-bit indices, 8 bytes a block.
    Bc1,
    /// BC2: BC1's colour and 4-bit alpha values. Needs [`Tables::with_bc2`](crate::Tables::with_bc2).
    Bc2,
    /// BC3: BC1's colour and BC4's alpha.
    Bc3,
    /// BC4: one channel, 8 bytes a block.
    Bc4,
    /// BC5: two channels of BC4.
    Bc5,
    /// BC6H: three half-float channels.
    Bc6h,
    /// BC7.
    Bc7,
}

impl Format {
    /// Bytes of a block: 8 for BC1 and BC4, 16 for the others.
    pub const fn block_bytes(self) -> usize {
        match self {
            Format::Bc1 | Format::Bc4 => 8,
            _ => 16,
        }
    }

    /// Symbols each lane emits per block.
    pub(crate) const fn symbols_per_block(self) -> usize {
        self.block_bytes() / 8
    }

    /// Symbol width of each lane, minus one (the `alphabet_bits` of the hardware).
    pub(crate) const fn alphabets(self) -> &'static [u8] {
        match self {
            Format::Bc1 => &[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7],
            Format::Bc2 => &[3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 4, 7, 7],
            Format::Bc3 => &[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7],
            Format::Bc4 => &[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5],
            Format::Bc5 => &[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5],
            Format::Bc6h => &[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4],
            Format::Bc7 => &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4],
        }
    }
}

/// The format of a BC number: 1 to 7, 6 being BC6H.
impl TryFrom<u8> for Format {
    type Error = Error;

    fn try_from(bc: u8) -> Result<Format, Error> {
        Ok(match bc {
            1 => Format::Bc1,
            2 => Format::Bc2,
            3 => Format::Bc3,
            4 => Format::Bc4,
            5 => Format::Bc5,
            6 => Format::Bc6h,
            7 => Format::Bc7,
            _ => return Err(Error::UnsupportedFormat(bc)),
        })
    }
}

/// Zigzag code to signed value: 0, 1, 2, 3, 4 to 0, -1, +1, -2, +2.
#[inline]
pub(crate) const fn unzigzag(v: u8) -> i32 {
    (v >> 1) as i32 ^ -((v & 1) as i32)
}

/// Two 4-bit symbols as one byte: `even` on bits 0, 2, 4, 6, `odd` on 1, 3, 5, 7.
#[inline]
pub(crate) const fn interleave(even: u8, odd: u8) -> u8 {
    static PAIRS: [u8; 256] = {
        let mut t = [0; 256];
        let mut pair = 0;
        while pair < 256 {
            let mut bit = 0;
            while bit < 8 {
                t[pair] |= ((pair >> bit & 1) << (2 * (bit % 4) + bit / 4)) as u8;
                bit += 1;
            }
            pair += 1;
        }
        t
    };
    PAIRS[(even & 15 | odd << 4) as usize]
}

/// The references `(endpoint, index)` of a record from the lane-0 value `d`
/// and the lane-1 value `x`.
#[inline]
pub(crate) fn references(d: u8, x: u8) -> (usize, usize) {
    (
        usize::from(x.wrapping_add(unzigzag(d) as u8)),
        usize::from(x),
    )
}

/// The references of a record of two elements, E and O.
#[inline]
pub(crate) fn references_of_pair([e, o]: &[[u8; 16]; 2]) -> (usize, usize) {
    references(interleave(e[0], o[0]), interleave(e[1], o[1]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nibbles_interleave() {
        assert_eq!(interleave(0b1111, 0), 0b0101_0101);
        assert_eq!(interleave(0, 0b1111), 0b1010_1010);
        assert_eq!(interleave(0b0001, 0b0010), 0b0000_1001);
        // Only the low four bits count.
        assert_eq!(interleave(0xF0, 0xF0), 0);
    }

    #[test]
    fn zigzag_alternates_around_zero() {
        let v: Vec<i32> = (0..7).map(unzigzag).collect();
        assert_eq!(v, [0, -1, 1, -2, 2, -3, 3]);
        assert_eq!(references(0, 5), (5, 5));
        assert_eq!(references(1, 5), (4, 5));
        assert_eq!(references(2, 5), (6, 5));
        // Distances wrap modulo 256.
        assert_eq!(references(1, 0), (255, 0));
    }

    #[test]
    fn the_formats_are_the_bc_numbers() {
        for bc in 0..=u8::MAX {
            let format = Format::try_from(bc);
            assert_eq!(format.is_ok(), (1..=7).contains(&bc));
            // A header narrows the alphabet by at most 3 bits, and a model has
            // at most 8: a lane must have 4 to 8 bits.
            if let Ok(format) = format {
                assert!(format.alphabets().iter().all(|b| (3..=7).contains(b)));
            }
        }
    }
}
