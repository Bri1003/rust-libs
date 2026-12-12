//! Which registers a CPU has, and the one way into code that uses them.

#[cfg(target_arch = "aarch64")]
use super::neon::Neon;
#[cfg(target_arch = "x86_64")]
use super::x86::{Xmm, Ymm};
use super::{Wide, pair::Pair, plain::Plain};
use crate::Path;

/// The instructions the decoder uses. One is only made where the CPU has them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Level {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Sse41,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

/// Code that any of the registers can run.
pub(crate) trait Task {
    type Output;

    /// Runs the task. To be `#[inline(always)]`, as all it calls that takes a
    /// `W`: only so does it get the instructions of its caller.
    ///
    /// # Safety
    ///
    /// The CPU has the instructions of `W`.
    unsafe fn run<W: Wide>(self) -> Self::Output;
}

impl Level {
    /// The level of a path, if the CPU has it.
    pub(crate) fn of(path: Path) -> Option<Level> {
        match path {
            Path::Best => Path::WIDEST_FIRST.into_iter().find_map(Level::of),
            Path::Portable => Some(Level::Portable),
            #[cfg(target_arch = "x86_64")]
            Path::Sse41 => (is_x86_feature_detected!("ssse3")
                && is_x86_feature_detected!("sse4.1")
                && is_x86_feature_detected!("popcnt"))
            .then_some(Level::Sse41),
            #[cfg(target_arch = "x86_64")]
            Path::Avx2 => (is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt"))
                .then_some(Level::Avx2),
            #[cfg(target_arch = "x86_64")]
            Path::Avx512 => (is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("popcnt")
                && is_x86_feature_detected!("bmi1")
                && is_x86_feature_detected!("bmi2")
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vbmi")
                && is_x86_feature_detected!("avx512vbmi2")
                && is_x86_feature_detected!("avx512bitalg")
                && is_x86_feature_detected!("gfni"))
            .then_some(Level::Avx512),
            #[cfg(target_arch = "aarch64")]
            Path::Neon => Some(Level::Neon),
            _ => None,
        }
    }

    /// The levels the CPU has.
    #[cfg(test)]
    pub(crate) fn all() -> impl Iterator<Item = Level> {
        Path::WIDEST_FIRST.into_iter().filter_map(Level::of)
    }

    /// Runs a task in the registers of the level.
    #[inline]
    pub(crate) fn run<T: Task>(self, task: T) -> T::Output {
        // SAFETY: a level is only made where the CPU has its instructions.
        unsafe {
            match self {
                Level::Portable => task.run::<Pair<Plain>>(),
                #[cfg(target_arch = "x86_64")]
                Level::Sse41 => sse41(task),
                #[cfg(target_arch = "x86_64")]
                Level::Avx2 => avx2(task),
                #[cfg(target_arch = "x86_64")]
                Level::Avx512 => avx512(task),
                #[cfg(target_arch = "aarch64")]
                Level::Neon => neon(task),
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3,sse4.1,popcnt")]
fn sse41<T: Task>(task: T) -> T::Output {
    // SAFETY: the instructions are enabled here, and so below.
    unsafe { task.run::<Pair<Xmm>>() }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
fn avx2<T: Task>(task: T) -> T::Output {
    // SAFETY: as above.
    unsafe { task.run::<Ymm<false>>() }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,bmi1,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi")]
fn avx512<T: Task>(task: T) -> T::Output {
    // SAFETY: as above.
    unsafe { task.run::<Ymm<true>>() }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn neon<T: Task>(task: T) -> T::Output {
    // SAFETY: as above.
    unsafe { task.run::<Pair<Neon>>() }
}
