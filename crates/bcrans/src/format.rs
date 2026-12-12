//! What the BCPack modes share: lane layouts, the two references every block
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

/// The formats this crate decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Bc1,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
    Bc6h,
    Bc7,
}

/// Symbol width of each lane, minus one (the `alphabet_bits` of the hardware).
const BC1: [u8; 12] = [7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7];
const BC2: [u8; 15] = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 4, 7, 7];
const BC3: [u8; 12] = [3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7];
const BC4: [u8; 12] = [7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5];
const BC5: [u8; 12] = [3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5];
const BC6H: [u8; 16] = [3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4];
const BC7: [u8; 16] = [3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4];

impl Mode {
    /// The mode of BC format number `bc`, if this crate decodes it.
    pub(crate) fn from_bc(bc: u8) -> Option<Mode> {
        match bc {
            1 => Some(Mode::Bc1),
            2 => Some(Mode::Bc2),
            3 => Some(Mode::Bc3),
            4 => Some(Mode::Bc4),
            5 => Some(Mode::Bc5),
            6 => Some(Mode::Bc6h),
            7 => Some(Mode::Bc7),
            _ => None,
        }
    }

    pub(crate) fn block_bytes(self) -> usize {
        match self {
            Mode::Bc1 | Mode::Bc4 => 8,
            _ => 16,
        }
    }

    /// Symbols each lane emits per block.
    pub(crate) fn symbols_per_block(self) -> usize {
        self.block_bytes() / 8
    }

    pub(crate) fn alphabet_bits(self) -> &'static [u8] {
        match self {
            Mode::Bc1 => &BC1,
            Mode::Bc2 => &BC2,
            Mode::Bc3 => &BC3,
            Mode::Bc4 => &BC4,
            Mode::Bc5 => &BC5,
            Mode::Bc6h => &BC6H,
            Mode::Bc7 => &BC7,
        }
    }
}

/// The decoded symbols of a chunk: one record of 16 bytes per element, byte
/// `l` of the record of element `e` being lane `l`'s `e`-th symbol. A block of
/// 8 bytes is one element, a block of 16 bytes two (E, then O).
pub(crate) struct Records<'a> {
    data: &'a [u8],
}

impl<'a> Records<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Records<'a> {
        Records { data }
    }

    pub(crate) fn elements(&self) -> usize {
        self.data.len() / 16
    }

    #[inline]
    pub(crate) fn element(&self, e: usize) -> &[u8; 16] {
        self.data[e * 16..][..16].try_into().expect("16 bytes")
    }
}

/// Zigzag code to signed value: 0, 1, 2, 3, 4 to 0, -1, +1, -2, +2.
#[inline]
pub(crate) const fn unzigzag(v: u8) -> i32 {
    (v >> 1) as i32 ^ -((v & 1) as i32)
}

/// Two 4-bit symbols as one byte: `even` on bits 0, 2, 4, 6, `odd` on 1, 3, 5, 7.
#[inline]
pub(crate) fn interleave(even: u8, odd: u8) -> u8 {
    let spread = |v: u8| {
        let v = u32::from(v & 15);
        let v = (v | v << 2) & 0x33;
        ((v | v << 1) & 0x55) as u8
    };
    spread(even) | spread(odd) << 1
}

/// A byte split back into its even-bit and odd-bit nibbles.
#[cfg(test)]
#[inline]
pub(crate) fn deinterleave(b: u8) -> (u8, u8) {
    let gather = |v: u8| {
        let v = u32::from(v) & 0x55;
        let v = (v | v >> 1) & 0x33;
        ((v | v >> 2) & 0x0F) as u8
    };
    (gather(b), gather(b >> 1))
}

/// The record's references `(endpoint, index)` from the lane-0 value `d` and
/// the lane-1 value `x`.
#[inline]
pub(crate) fn references(d: u8, x: u8) -> (usize, usize) {
    (
        ((i32::from(x) + unzigzag(d)) & 0xFF) as usize,
        usize::from(x),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nibbles_interleave_and_back() {
        for b in 0..=255u8 {
            let (e, o) = deinterleave(b);
            assert_eq!(interleave(e, o), b);
        }
        assert_eq!(interleave(0b1111, 0), 0b0101_0101);
        assert_eq!(interleave(0, 0b1111), 0b1010_1010);
        assert_eq!(interleave(0b0001, 0b0010), 0b0000_1001);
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
    fn every_lane_has_the_alphabet_the_headers_assume() {
        // A header narrows the alphabet by at most 3 bits, and a model has
        // at most 8: a lane must have 4 to 8 bits.
        for mode in [
            Mode::Bc1,
            Mode::Bc2,
            Mode::Bc3,
            Mode::Bc4,
            Mode::Bc5,
            Mode::Bc6h,
            Mode::Bc7,
        ] {
            assert!(mode.alphabet_bits().iter().all(|b| (3..=7).contains(b)));
        }
    }
}
