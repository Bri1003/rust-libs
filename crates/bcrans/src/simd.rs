//! The vector registers the decoder is written in: 32 bytes at a time, on
//! whatever instructions the CPU has.
//!
//! A backend is a register of 16 bytes ([`Half`]) and its one-instruction
//! operations ([`Ops`]); [`Pair`](pair::Pair) makes 32 bytes of two. AVX2 has them in one
//! register. AVX-512 uses AVX2's and a few better instructions, and has code of
//! its own where its masks and permutations change the algorithm.

mod level;
#[cfg(target_arch = "aarch64")]
mod neon;
mod pair;
mod plain;
#[cfg(target_arch = "x86_64")]
mod x86;

pub(crate) use level::{Level, Task};

/// A vector in memory.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub(crate) struct Bytes(pub(crate) [u8; 32]);

impl Bytes {
    pub(crate) const ZERO: Bytes = Bytes([0; 32]);

    pub(crate) fn of_words(words: [u64; 4]) -> Bytes {
        Bytes(std::array::from_fn(|k| words[k / 8].to_le_bytes()[k % 8]))
    }

    pub(crate) fn of_halves(halves: [u16; 16]) -> Bytes {
        Bytes(std::array::from_fn(|k| halves[k / 2].to_le_bytes()[k % 2]))
    }

    /// The same 16 bytes in each half, −1 for a byte that [`Ops::shuffle`]
    /// leaves 0.
    pub(crate) const fn twice(at: [i8; 16]) -> Bytes {
        Bytes::each(at, at)
    }

    pub(crate) const fn each(low: [i8; 16], high: [i8; 16]) -> Bytes {
        let mut b = [0; 32];
        let mut k = 0;
        while k < 16 {
            b[k] = low[k].cast_unsigned();
            b[k + 16] = high[k].cast_unsigned();
            k += 1;
        }
        Bytes(b)
    }
}

/// The operations on bytes, on halves (`u16`), or on words (`u64`) side by side,
/// which no more than a half of a register of 32 bytes takes part in.
///
/// A *mask* is a vector with every bit of a byte or of a half equal.
///
/// # Safety
///
/// For these traits, every function may only be called where the CPU has the
/// instructions of the implementation, and so that they inline: from a
/// [`Task`].
pub(crate) trait Ops: Copy {
    unsafe fn splat(v: u8) -> Self;
    unsafe fn splat_halves(v: u16) -> Self;
    /// The same bytes in each 8, and in each 16.
    unsafe fn splat_word(v: [u8; 8]) -> Self;
    unsafe fn splat_16(v: &[u8; 16]) -> Self;

    unsafe fn and(self, b: Self) -> Self;
    unsafe fn or(self, b: Self) -> Self;
    unsafe fn xor(self, b: Self) -> Self;
    /// `self` where `b` is not.
    unsafe fn except(self, b: Self) -> Self;
    /// `b` where the mask `self` is set, `a` elsewhere.
    unsafe fn pick(self, a: Self, b: Self) -> Self;

    unsafe fn add_bytes(self, b: Self) -> Self;
    unsafe fn sub_bytes(self, b: Self) -> Self;
    unsafe fn add_halves(self, b: Self) -> Self;
    unsafe fn sub_halves(self, b: Self) -> Self;
    unsafe fn add_words(self, b: Self) -> Self;

    /// The low and the high 16 bits of the products of the halves.
    unsafe fn mul_low(self, b: Self) -> Self;
    unsafe fn mul_high(self, b: Self) -> Self;
    /// The products of the low 32 bits of the words.
    unsafe fn mul_words(self, b: Self) -> Self;
    /// The sums of the neighbours' products: of bytes under 128 with the bytes
    /// `by`, as halves, if they are under 2^15; of halves under 2^15, as 32 bits.
    unsafe fn join_bytes(self, by: Self) -> Self;
    unsafe fn join_halves(self, by: Self) -> Self;

    unsafe fn min(self, b: Self) -> Self;
    /// The mask of the bytes that are equal.
    unsafe fn equal_bytes(self, b: Self) -> Self;
    /// The masks of the halves that are equal, that are not less, and that are
    /// greater as signed ones.
    unsafe fn equal(self, b: Self) -> Self;
    unsafe fn at_least(self, b: Self) -> Self;
    unsafe fn greater(self, b: Self) -> Self;

    unsafe fn shift_left_halves<const N: i32>(self) -> Self;
    unsafe fn shift_right_halves<const N: i32>(self) -> Self;
    /// The words by a count each, under 128: one of 64 or more leaves 0.
    unsafe fn shift_left_words(self, by: Self) -> Self;
    unsafe fn shift_right_words(self, by: Self) -> Self;

    /// In each 16 bytes, the bytes of it at `at`, which are under 16; 0 where
    /// the top bit of `at` is set.
    unsafe fn shuffle(self, at: Self) -> Self;
    /// [`Ops::shuffle`] by the low four bits of an `at` that may be over 15.
    unsafe fn shuffle_wrapping(self, at: Self) -> Self;
    /// In each 16 bytes, the last eight and then 0.
    unsafe fn second_words(self) -> Self;

    /// Every byte, which is under 64, through a table.
    unsafe fn lookup_64(self, table: &[u8; 64]) -> Self;
}

/// 16 bytes in a register.
pub(crate) trait Half: Ops {
    /// Reads and writes 16 bytes, at any alignment.
    unsafe fn load(a: *const u8) -> Self;
    unsafe fn store(self, a: *mut u8);
    unsafe fn words(self) -> [u64; 2];
    /// Whether every bit is 0.
    unsafe fn is_zero(self) -> bool;
    /// The halves of `self` and then of `high`, all under 256, as bytes.
    unsafe fn narrow(self, high: Self) -> Self;
    /// The halves of two masks as a bit each.
    unsafe fn set(self, high: Self) -> u32;
    /// The top bit of each byte.
    unsafe fn tops(self) -> u32;
}

/// 32 bytes in registers.
pub(crate) trait Wide: Ops {
    type Half: Half;

    unsafe fn join(low: Self::Half, high: Self::Half) -> Self;
    unsafe fn low(self) -> Self::Half;
    unsafe fn high(self) -> Self::Half;
    /// Whether every bit is 0.
    unsafe fn is_zero(self) -> bool;
    /// The top bit of each byte.
    unsafe fn tops(self) -> u32;
    /// Reads and writes 32 bytes, at any alignment.
    unsafe fn load(a: *const u8) -> Self;
    unsafe fn store(self, a: *mut u8);

    #[inline(always)]
    unsafe fn of(a: &Bytes) -> Self {
        // SAFETY: the caller's.
        unsafe { Self::load(a.0.as_ptr()) }
    }
    #[inline(always)]
    unsafe fn of_words(a: &[u64; 4]) -> Self {
        let bytes = a.map(u64::to_le);
        // SAFETY: the caller's.
        unsafe { Self::load(bytes.as_ptr().cast()) }
    }
    #[inline(always)]
    unsafe fn store_words(self, a: &mut [u64; 4]) {
        // SAFETY: the caller's.
        unsafe { self.store(a.as_mut_ptr().cast()) }
        *a = a.map(u64::from_le);
    }
    #[inline(always)]
    unsafe fn of_pair(low: &[u8; 16], high: &[u8; 16]) -> Self {
        // SAFETY: the caller's.
        unsafe {
            Self::join(
                Self::Half::load(low.as_ptr()),
                Self::Half::load(high.as_ptr()),
            )
        }
    }
    #[inline(always)]
    unsafe fn store_pair(self, low: &mut [u64; 2], high: &mut [u64; 2]) {
        // SAFETY: the caller's.
        unsafe {
            self.low().store(low.as_mut_ptr().cast());
            self.high().store(high.as_mut_ptr().cast());
        }
        *low = low.map(u64::from_le);
        *high = high.map(u64::from_le);
    }
    /// The bytes 4 to 7 of each half through a table; 0 in the others.
    #[inline(always)]
    unsafe fn lookup_ranks(self, table: &[u8; 256]) -> Self {
        // SAFETY: the caller's.
        unsafe {
            Self::of_words(&ranks(
                [self.low().words()[0], self.high().words()[0]],
                table,
            ))
        }
    }
}

/// The bytes 4 to 7 of two words through a table, as the first words of the
/// halves of a vector.
#[inline(always)]
fn ranks(words: [u64; 2], table: &[u8; 256]) -> [u64; 4] {
    let mut found = [0; 4];
    for (k, word) in words.into_iter().enumerate() {
        for byte in 4..8 {
            let rank = (word >> (8 * byte)) as u8;
            found[2 * k] |= u64::from(table[usize::from(rank)]) << (8 * byte);
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rebuild::tests::Rng;

    /// Every operation on the same vectors, as the traits allow them.
    struct Everything<'a> {
        a: Bytes,
        b: Bytes,
        c: Bytes,
        table: &'a [u8; 256],
    }

    impl Task for Everything<'_> {
        type Output = Vec<(&'static str, [u8; 32])>;

        #[inline(always)]
        unsafe fn run<W: Wide>(self) -> Self::Output {
            let mut results = Vec::new();
            // SAFETY: the caller's, and the vectors are of 32 bytes.
            unsafe {
                let (a, b, c) = (W::of(&self.a), W::of(&self.b), W::of(&self.c));
                let mut put = |name, v: W| {
                    let mut bytes = [0; 32];
                    v.store(bytes.as_mut_ptr());
                    results.push((name, bytes));
                };
                let number = |v: u32| W::of_words(&[v.into(), 0, 0, 0]);
                let small = W::splat(0x7F);
                put("splat", W::splat(self.a.0[0]));
                put(
                    "splat_halves",
                    W::splat_halves(u16::from_le_bytes([self.a.0[0], self.a.0[1]])),
                );
                put(
                    "splat_word",
                    W::splat_word(*self.a.0.first_chunk().unwrap()),
                );
                put("splat_16", W::splat_16(self.a.0.first_chunk().unwrap()));
                put("and", a.and(b));
                put("or", a.or(b));
                put("xor", a.xor(b));
                put("except", a.except(b));
                put("pick", a.equal_bytes(b).pick(b, c));
                put("add_bytes", a.add_bytes(b));
                put("sub_bytes", a.sub_bytes(b));
                put("add_halves", a.add_halves(b));
                put("sub_halves", a.sub_halves(b));
                put("add_words", a.add_words(b));
                put("mul_low", a.mul_low(b));
                put("mul_high", a.mul_high(b));
                put("mul_words", a.mul_words(b));
                put("join_bytes", a.and(small).join_bytes(b.and(small)));
                let positive = W::splat_halves(0x7FFF);
                put("join_halves", a.and(positive).join_halves(b.and(positive)));
                put("min", a.min(b));
                put("equal_bytes", a.equal_bytes(b));
                put("equal", a.equal(b));
                put("at_least", a.at_least(b));
                put("greater", a.greater(b));
                put("shift_left_halves", a.shift_left_halves::<3>());
                put("shift_right_halves", a.shift_right_halves::<9>());
                let by = b.and(W::of_words(&[127; 4]));
                put("shift_left_words", a.shift_left_words(by));
                put("shift_right_words", a.shift_right_words(by));
                put("shuffle", a.shuffle(b.and(W::splat(0x8F))));
                put("shuffle_wrapping", a.shuffle_wrapping(b));
                put("second_words", a.second_words());
                put(
                    "lookup_64",
                    a.and(W::splat(63))
                        .lookup_64(self.table.first_chunk().unwrap()),
                );
                put("lookup_ranks", a.lookup_ranks(self.table));
                put("join", W::join(a.high(), b.low()));
                put("tops", number(a.tops()));
                put(
                    "is_zero",
                    number(u32::from(a.is_zero()) | u32::from(a.xor(a).is_zero()) << 1),
                );
                let one = W::of_words(&[0, 0, 0, 1 << 63]);
                put("is_zero of a bit", number(u32::from(one.is_zero())));

                let (low, high) = (a.low(), a.high());
                let byte = W::splat_halves(0xFF);
                let narrow = low.and(byte.low()).narrow(high.and(byte.low()));
                put("narrow", W::join(narrow, narrow));
                let mask = a.equal(b);
                put("set", number(mask.low().set(mask.high())));
                put("half tops", number(high.tops()));
                put("half is_zero", number(high.is_zero().into()));
                let ([w0, w1], [w2, w3]) = (low.words(), high.words());
                put("words", W::of_words(&[w3, w2, w1, w0]));
            }
            results
        }
    }

    #[test]
    fn every_level_does_what_the_portable_one_does() {
        let mut r = Rng::new(1);
        let table = std::array::from_fn(|_| r.next() as u8);
        for round in 0..if cfg!(miri) { 20 } else { 2000 } {
            let mut vector = || Bytes(std::array::from_fn(|_| r.next() as u8));
            let (a, mut b, c) = (vector(), vector(), vector());
            // Equal bytes and halves, and extreme ones, now and then.
            let pattern = r.next();
            for k in 0..32 {
                match pattern >> (2 * (k / 2)) & 3 {
                    0 => b.0[k] = a.0[k],
                    1 if round % 3 == 0 => b.0[k] = [0, 0xFF, 0x7F, 0x80][k % 4],
                    _ => {}
                }
            }
            let run = |level: Level| {
                level.run(Everything {
                    a,
                    b,
                    c,
                    table: &table,
                })
            };
            let want = run(Level::Portable);
            for level in Level::all() {
                for (got, want) in run(level).iter().zip(&want) {
                    assert_eq!(got, want, "{level:?}: {:?}, {:?}, {:?}", a.0, b.0, c.0);
                }
            }
        }
    }
}
