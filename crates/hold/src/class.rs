//! Where a block comes from, by its size and alignment. Both come back at
//! `dealloc` and `realloc`: no header and no lookup.

use crate::os;

/// Size classes per doubling.
const STEPS: usize = 4;

/// The classes of the slab: [`PLAIN`] of 16, 32, 48 and 64 bytes and then
/// four per doubling up to 4 KiB, for the blocks aligned to 16 at most; six of
/// the powers of two from 128, for those aligned up to a page; and the
/// medium ones, four per doubling up to 64 KiB, aligned to 64.
pub(crate) const SLAB: usize = MEDIUM + 4 * STEPS;

const PLAIN: usize = 28;

/// The first of the medium classes.
pub(crate) const MEDIUM: usize = PLAIN + 6;

/// Bytes past the step of the classes: a buffer of a power of two with a few
/// bytes after it (the trailer of an allocator that wraps this one) stays in
/// the class of the power of two, instead of the next one, a quarter larger
/// (`Vec` grows by doubling).
const SMALL_SLACK: usize = 16;
const SLACK: usize = 64;

/// The alignment of the plain classes.
const SMALL_ALIGN: usize = 16;

/// The alignment of the medium classes and of the large blocks.
pub const ALIGN: usize = 64;

/// The largest plain class.
const SMALL_MAX: usize = (4 << 10) + SMALL_SLACK;

/// The largest block of the slab: past it a block is *large*.
pub const SLAB_MAX: usize = (64 << 10) + SLACK;

/// The largest large block: past it a block is rare enough that the system
/// can make it each time.
pub const MAX: usize = 256 << 20;

/// `log2` of the power of two over which the large classes start: the first
/// four are of blocks aligned to more than those of the slab.
const LARGE_LOW: u32 = (32usize << 10).trailing_zeros();

/// The classes of the large blocks.
pub(crate) const LARGE: usize = (MAX.trailing_zeros() - LARGE_LOW) as usize * STEPS;

/// The largest alignment of a large block, and so the farthest from the start
/// of its run ([`os::GRAIN`]) that one begins.
const LARGE_ALIGN: usize = os::GRAIN;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// In a page of the slab.
    Slab(usize),
    /// Of its own, held when free.
    Large(usize),
    /// Of its own, made and given back each time.
    Huge,
}

impl Class {
    #[inline(always)]
    pub(crate) const fn of(size: usize, align: usize) -> Self {
        if let Some(class) = small(size, align) {
            return Self::Slab(class);
        }
        if size <= SLAB_MAX && align <= ALIGN {
            return Self::Slab(MEDIUM_OF[(size - SLACK).div_ceil(MEDIUM_STEP)] as usize);
        }
        // More aligned, a block starts that far into its run.
        let room = if align > ALIGN { align } else { 0 };
        if align > LARGE_ALIGN || size > MAX - room {
            return Self::Huge;
        }
        let size = size + room;
        Self::Large(if size <= (1 << LARGE_LOW) + SLACK {
            0
        } else {
            step_of(size - SLACK, LARGE_LOW)
        })
    }
}

/// The class of a block of up to 4 KiB aligned to as many at most: what most
/// are.
#[inline(always)]
pub(crate) const fn small(size: usize, align: usize) -> Option<usize> {
    let class = if align <= SMALL_ALIGN {
        if size > SMALL_MAX {
            return None;
        }
        // Every plain class is a multiple of 16.
        PLAIN_OF[size.div_ceil(16)]
    } else {
        // Blocks of a power of two start at its multiples in their page.
        let size = if size > align { size } else { align };
        if size > POWER_MAX {
            return None;
        }
        POWER_OF[(size - 1).ilog2() as usize]
    } as usize;
    // SAFETY: the tables have no other (checked below).
    unsafe { std::hint::assert_unchecked(class < MEDIUM) };
    Some(class)
}

/// The class of `base` bytes, over 2^low, counted from there: four per
/// doubling.
const fn step_of(base: usize, low: u32) -> usize {
    // 2^k < base <= 2^(k+1).
    let k = (base - 1).ilog2();
    let step = 1usize << (k - 2);
    // `base.div_ceil(step)` is 5..=8 in the doubling.
    (k - low) as usize * STEPS + base.div_ceil(step) - (STEPS + 1)
}

/// The bytes of step `n` counted from 2^low: the inverse of [`step_of`].
const fn step_size(n: usize, low: u32) -> usize {
    let k = low + (n / STEPS) as u32;
    (n % STEPS + STEPS + 1) << (k - 2)
}

/// The plain class of each multiple of 16 up to [`SMALL_MAX`].
const PLAIN_OF: [u8; SMALL_MAX / 16 + 1] = {
    let mut table = [0; SMALL_MAX / 16 + 1];
    let mut i = 1;
    while i < table.len() {
        let size = i * 16;
        table[i] = if size <= 64 {
            i - 1
        } else if size - SMALL_SLACK <= 64 {
            4
        } else {
            4 + step_of(size - SMALL_SLACK, 6)
        } as u8;
        assert!((table[i] as usize) < PLAIN);
        i += 1;
    }
    table
};

/// The largest block of a power of two.
const POWER_MAX: usize = 4 << 10;

/// The class of the blocks of 2^(i + 1) bytes, for alignments over
/// [`SMALL_ALIGN`].
const POWER_OF: [u8; POWER_MAX.ilog2() as usize] = {
    let mut table = [0; POWER_MAX.ilog2() as usize];
    let mut i = 0;
    while i < table.len() {
        // Up to 64 bytes a plain class is as aligned as it is large.
        table[i] = match 2usize << i {
            n if n <= 64 => n / 16 - (n >= 16) as usize,
            _ => PLAIN + i - 6,
        } as u8;
        assert!((table[i] as usize) < MEDIUM);
        i += 1;
    }
    table
};

/// What every medium class is a multiple of, but for the slack.
const MEDIUM_STEP: usize = 1 << 10;

/// The medium class of each multiple of [`MEDIUM_STEP`].
const MEDIUM_OF: [u8; SLAB_MAX / MEDIUM_STEP + 1] = {
    let mut table = [0; SLAB_MAX / MEDIUM_STEP + 1];
    let mut i = 4;
    while i < table.len() {
        // The first is for what has just passed 4 KiB.
        let step = if i == 4 {
            0
        } else {
            step_of(i * MEDIUM_STEP, 12)
        };
        table[i] = (MEDIUM + step) as u8;
        i += 1;
    }
    table
};

const SLAB_SIZES: [u32; SLAB] = {
    let mut table = [0; SLAB];
    let mut class = 0;
    while class < SLAB {
        table[class] = if class < 4 {
            (class + 1) * 16
        } else if class < PLAIN {
            step_size(class - 4, 6) + SMALL_SLACK
        } else if class < MEDIUM {
            128 << (class - PLAIN)
        } else {
            step_size(class - MEDIUM, 12) + SLACK
        } as u32;
        class += 1;
    }
    table
};

/// The size of the blocks of a class of the slab.
#[inline(always)]
pub(crate) const fn slab_size(class: usize) -> usize {
    SLAB_SIZES[class] as usize
}

/// The bytes a large block of `class` has room for.
pub(crate) const fn large_size(class: usize) -> usize {
    step_size(class, LARGE_LOW) + SLACK
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requirement: every size has the least class that holds it, at most a
    /// quarter more past 64 bytes and the slack, and the classes go up.
    #[test]
    fn a_size_has_the_least_class_that_holds_it() {
        // The sizes of a kind of classes, in order.
        fn check(
            sizes: impl Iterator<Item = usize>,
            align: usize,
            held: impl Fn(Class) -> (usize, usize),
        ) {
            let mut last = 0;
            for size in sizes {
                let (n, room) = held(Class::of(size, align));
                assert!(room >= size, "{size} in {room}");
                assert!(
                    size <= 64 || (room - SLACK.min(room - size)) * 4 <= size * 5 + 64,
                    "{size} in {room}"
                );
                assert!(n >= last, "the classes go down at {size}");
                last = n;
            }
        }
        let slab = |c| match c {
            Class::Slab(n) => (n, slab_size(n)),
            other => panic!("{other:?}"),
        };
        let large = |c| match c {
            Class::Large(n) => (n, large_size(n)),
            other => panic!("{other:?}"),
        };
        check(1..=SMALL_MAX, 8, slab);
        check(SMALL_MAX + 1..=SLAB_MAX, 8, slab);
        check(
            (0..)
                .map(|n| SLAB_MAX + 1 + n * 4001)
                .take_while(|s| *s <= MAX),
            8,
            large,
        );
        // Each class is what the size just under it, and the one past the
        // class before, gets.
        for n in 1..PLAIN {
            assert_eq!(Class::of(slab_size(n), 16), Class::Slab(n));
            assert_eq!(Class::of(slab_size(n - 1) + 1, 16), Class::Slab(n));
        }
        for n in MEDIUM..SLAB {
            assert_eq!(Class::of(slab_size(n), 64), Class::Slab(n));
        }
        for n in STEPS..LARGE {
            assert_eq!(Class::of(large_size(n) - SLACK, 8), Class::Large(n));
            assert_eq!(Class::of(large_size(n - 1) + 1, 8), Class::Large(n));
        }
        assert_eq!(Class::of(SLAB_MAX, 8), Class::Slab(SLAB - 1));
        assert_eq!(Class::of(MAX, 8), Class::Large(LARGE - 1));
        assert_eq!(Class::of(MAX + 1, 8), Class::Huge);
        // A power of two and a byte more: the class of the power of two.
        assert_eq!(Class::of(1 << 10, 8), Class::of((1 << 10) + 1, 8));
        assert_eq!(Class::of(1 << 20, 8), Class::of((1 << 20) + 1, 8));
    }

    /// Requirement: an aligned block has a class whose blocks start at such
    /// multiples, or room to start at one.
    #[test]
    fn an_aligned_block_has_room_to_be_aligned() {
        for align in (5..30).map(|k| 1usize << k) {
            for size in [1, 100, 4000, 4096, 5000, 32 << 10, 100_000, 5 << 20] {
                match Class::of(size, align) {
                    Class::Slab(c) if c >= MEDIUM => {
                        assert!(align <= ALIGN && slab_size(c).is_multiple_of(ALIGN));
                        assert!(slab_size(c) >= size);
                    }
                    Class::Slab(c) => {
                        assert!(slab_size(c) >= size && slab_size(c).is_multiple_of(align));
                    }
                    Class::Large(c) => {
                        assert!(align <= LARGE_ALIGN);
                        assert!(align <= ALIGN || large_size(c) >= size + align);
                    }
                    Class::Huge => assert!(align > LARGE_ALIGN),
                }
            }
        }
        assert_eq!(Class::of(1, 8192), Class::Large(0));
        assert_eq!(Class::of(32 << 10, 4096), Class::Large(0));
        assert_eq!(Class::of(40 << 10, 4096), Class::Large(1));
        assert_eq!(Class::of(MAX, 4096), Class::Huge);
    }
}
