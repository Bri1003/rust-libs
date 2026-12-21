//! The fused multiply and add, the same on every system.

/// `a b + c` rounded once.
pub(crate) trait Fused {
    /// `self × by + and`, rounded once.
    fn fused(self, by: f64, and: f64) -> f64;
}

impl Fused for f64 {
    // `f64::mul_add` is the instruction where the build has it. Where it has not, it calls the `fma`
    // of the system's C library, and not all of those round once (mingw's does not).
    #[inline(always)]
    fn fused(self, by: f64, and: f64) -> f64 {
        if cfg!(any(target_feature = "fma", target_arch = "aarch64")) {
            self.mul_add(by, and)
        } else {
            libm::fma(self, by, and)
        }
    }
}
