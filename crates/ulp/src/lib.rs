//! The mathematics of a simulation that must give the same bits on every machine, fast.
//!
//! - [`exp`], [`expm1`], [`log`], [`log1p`], [`pow`] and [`cbrt`] are 1.5 to 5 times faster than those of
//!   the crate [`libm`], each within 1 unit in the last place.
//! - [`Curve`] reads a smooth function from a table with its first two derivatives, and [`debye`]
//!   and [`ln_i0_scaled`] are integrals and series read from one.
//! - Every other function of `libm` is here as it is there, so the crate takes its place: change
//!   `libm::` to `ulp::`. One of them is written again here when a measure says it is worth it.
//!
//! # The same bits
//!
//! Every operation is an addition, a product, a division, a square root or a fused multiply and
//! add, which IEEE 754 defines to the last bit: the results do not depend on the processor, the
//! system or the compiler's options. The tests hold them to a hash. What is not promised:
//!
//! - the sign and the payload of a NaN;
//! - x86 without SSE2, whose registers round otherwise;
//! - that a new version gives the bits of the one before. The `libm` under it is pinned to one
//!   version for that.
//!
//! # Speed
//!
//! The fused multiply and add is an instruction on every 64-bit ARM and, on x86-64, from Haswell
//! (2013) on, where the build must be told: `-C target-cpu=x86-64-v3`, or
//! `-C target-feature=+fma`. Without it the bits are the same, computed in software, and all but
//! `pow` are slower than those of `libm`.
//!
//! ```
//! assert_eq!(ulp::pow(2.0, 10.0), 1024.0);
//! assert_eq!(ulp::log(ulp::exp(1.0)), 1.0);
//! ```

#![forbid(unsafe_code)]

mod cbrt;
mod curve;
mod exp;
mod fused;
mod log;
mod pow;
mod special;
mod tables;

pub use cbrt::cbrt;
pub use curve::Curve;
pub use exp::{exp, expm1};
#[doc(no_inline)]
pub use libm::*;
pub use log::{log, log1p};
pub use pow::pow;
pub use special::{debye, ln_i0_scaled};
