//! What the AVX-512 rebuilds share: a block as a choice of the bits of its
//! state, which VBMI and BITALG make in two instructions for every 64.

use core::arch::x86_64::*;

/// 64 bytes of constants.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(super) struct Line(pub(super) [u8; 64]);

impl Line {
    pub(super) fn of_words(words: [u64; 8]) -> Line {
        Line(std::array::from_fn(|k| words[k / 8].to_le_bytes()[k % 8]))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    pub(super) fn load(&self) -> __m512i {
        // SAFETY: 64 bytes, aligned.
        unsafe { _mm512_load_si512(self.0.as_ptr().cast()) }
    }
}

/// For each of 64 bits, the byte of the state it is in and its place there.
#[derive(Clone, Copy)]
pub(super) struct Bits {
    byte: Line,
    /// Within the eight bytes chosen for the bit and its seven neighbours.
    bit: Line,
}

impl Bits {
    /// Those of a half of a block, from all of its [`super::layout::sources`].
    pub(super) fn new(sources: &[(u8, u8); 128], half: usize) -> Bits {
        let of = &sources[64 * half..];
        Bits {
            byte: Line(std::array::from_fn(|k| of[k].0)),
            bit: Line(std::array::from_fn(|k| (k % 8 * 8) as u8 + of[k].1)),
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg")]
    pub(super) fn of(&self, state: __m512i) -> u64 {
        let bytes = _mm512_permutexvar_epi8(self.byte.load(), state);
        _mm512_bitshuffle_epi64_mask(bytes, self.bit.load())
    }
}

/// The matrix of `f`, which must be linear over the bits of a byte, for the
/// affine instruction: its byte `7 - k` selects the bits that bit `k` of the
/// result is the parity of.
pub(super) fn matrix(f: impl Fn(u8) -> u8) -> u64 {
    let columns: [u8; 8] = std::array::from_fn(|j| f(1 << j));
    u64::from_le_bytes(std::array::from_fn(|row| {
        (0..8).fold(0, |acc, j| acc | (columns[j] >> (7 - row) & 1) << j)
    }))
}
