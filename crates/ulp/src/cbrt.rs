//! The cube root.

use crate::fused::Fused;

/// `∛x`, within 0.6 units in the last place.
///
/// `x^(−1/3)` to 3 % from the exponent, twice through a series of the fourth order, which takes no
/// division, and one step of Newton on the root with its cube in two parts.
#[inline]
pub fn cbrt(x: f64) -> f64 {
    let size = x.abs();
    // (A NaN is of neither.)
    if !(1.0e-250..=f64::MAX).contains(&size) {
        return apart(x);
    }
    root(size).copysign(x)
}

/// [`cbrt`] of a number next to none, of the endless and of no number.
#[cold]
fn apart(x: f64) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    // 2¹⁶² and 2⁻⁵⁴.
    let (up, down) = (
        f64::from_bits((1023 + 162) << 52),
        f64::from_bits((1023 - 54) << 52),
    );
    if x.abs() < 1.0e-250 {
        cbrt(x * up) * down
    } else {
        x
    }
}

#[inline]
fn root(x: f64) -> f64 {
    let mut y = f64::from_bits(0x553e_f0ff_289d_d796 - x.to_bits() / 3);
    for _ in 0..2 {
        // y ← y (1 − h)^(−1/3), h = 1 − x y³.
        let h = (x * y).fused(-(y * y), 1.0);
        let series = h.fused(h.fused(14.0 / 81.0, 2.0 / 9.0), 1.0 / 3.0);
        y = (y * h).fused(series, y);
    }
    let y2 = y * y;
    let c = x * y2;
    let square = c * c;
    let rest = c.fused(c, -square);
    let miss = rest.fused(c, square.fused(c, -x));
    // The slope of the cube is 3 c², and 1 / c² is y².
    (miss * y2).fused(-1.0 / 3.0, c)
}
