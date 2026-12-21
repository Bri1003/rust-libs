//! `eˣ` and `eˣ − 1`, from the double precision `exp` of Arm's optimized routines.
//! Copyright (c) 2018, Arm Limited, MIT licence (see the NOTICE).

use crate::fused::Fused;
use crate::tables::EXP;

/// `128 / ln 2`, and `−ln 2 / 128` in two parts, the first of few bits.
const PER_TURN: f64 = std::f64::consts::LOG2_E * 128.0;
const TURN: [f64; 2] = [-0.005_415_212_348_111_709, -1.286_402_311_163_834_6e-14];
/// Added to a number it leaves its nearest whole one in the low bits.
const SHIFT: f64 = 6_755_399_441_055_744.0;
/// `eʳ − 1 − r` within `ln 2 / 256`, from `r²`.
const EXP_SERIES: [f64; 4] = [
    0.499_999_999_999_967_86,
    0.166_666_666_666_658_86,
    0.041_666_680_841_067_4,
    0.008_333_335_853_059_549,
];

/// `eˣ`.
#[inline]
pub fn exp(x: f64) -> f64 {
    raised(x, 0.0, 0)
}

/// `e^(x + rest)`, `rest` under a rounding of `x`; `turned` in the place of the sign, `2¹⁸`, for
/// its opposite.
#[inline]
pub(crate) fn raised(x: f64, rest: f64, turned: u64) -> f64 {
    let size = x.abs();
    // (A NaN is of neither.)
    let plain = (5.551_115_123_125_783e-17..512.0).contains(&size);
    if !plain && let Some(end) = beyond(x) {
        return if turned == 0 { end } else { -end };
    }
    let (ki, bits, more) = reduced(x, rest, turned);
    if plain {
        let scale = f64::from_bits(bits);
        scale.fused(more, scale)
    } else {
        far(more, bits, ki)
    }
}

/// `e^(x + rest)` as `scale (1 + more)`: the turns of `ln 2 / 128` in `x`, the bits of `scale`, whose
/// exponent may be past the normal ones, and `more`.
#[inline]
fn reduced(x: f64, rest: f64, turned: u64) -> (u64, u64, f64) {
    // x = k ln 2 / 128 + r.
    let shifted = PER_TURN.fused(x, SHIFT);
    let ki = shifted.to_bits();
    let k = shifted - SHIFT;
    let r = k.fused(TURN[1], k.fused(TURN[0], x)) + rest;
    #[allow(clippy::cast_possible_truncation, reason = "seven bits")]
    let [tail, head] = EXP[(ki % 128) as usize];
    let bits = head.wrapping_add(ki.wrapping_add(turned) << 45);
    let r2 = r * r;
    let [c2, c3, c4, c5] = EXP_SERIES;
    let high = (r2 * r2).fused(r.fused(c5, c4), f64::from_bits(tail) + r);
    (ki, bits, r2.fused(r.fused(c3, c2), high))
}

/// `eˣ − 1`, within 1 unit in the last place.
#[inline]
pub fn expm1(x: f64) -> f64 {
    let size = x.abs();
    // (A NaN is of neither.)
    if !(5.551_115_123_125_783e-17..40.0).contains(&size) {
        return if size < 1.0 {
            x
        } else if x < 0.0 {
            -1.0
        } else {
            // One is under half the last place.
            exp(x)
        };
    }
    if size < 0.02 {
        // Next to none the head of the table takes from the remainder what it added to it: the series.
        let low = x.fused(x.fused(1.0 / 120.0, 1.0 / 24.0), 1.0 / 6.0);
        let high = x.fused(x.fused(1.0 / 40_320.0, 1.0 / 5_040.0), 1.0 / 720.0);
        let series = x.fused((x * x * x).fused(high, low), 0.5);
        return (x * x).fused(series, x);
    }
    let (_, bits, more) = reduced(x, 0.0, 0);
    let scale = f64::from_bits(bits);
    // One taken from the scale, and what its rounding left out: rounded twice the sum was not monotone.
    let whole = scale - 1.0;
    let one = whole - scale;
    let left = (scale - (whole - one)) + (-1.0 - one);
    scale.fused(more, left) + whole
}

/// `eˣ` where it is one, none or endless to the last digit.
#[cold]
fn beyond(x: f64) -> Option<f64> {
    if x.abs() < 1.0 || x.is_nan() {
        Some(1.0 + x)
    } else if x >= 1024.0 {
        Some(f64::INFINITY)
    } else if x <= -1024.0 {
        Some(0.0)
    } else {
        None
    }
}

/// `scale (1 + more)` where the exponent of `scale`, of bits `bits`, may be past the normal ones.
#[cold]
fn far(more: f64, bits: u64, ki: u64) -> f64 {
    if ki & 0x8000_0000 == 0 {
        let scale = f64::from_bits(bits.wrapping_sub(1009 << 52));
        return f64::from_bits((1009 + 1023) << 52) * scale.fused(more, scale);
    }
    let scale = f64::from_bits(bits.wrapping_add(1022 << 52));
    let mut y = scale + scale * more;
    if y.abs() < 1.0 {
        // Rounded once, to the digits the result has under the normal numbers.
        let one = 1.0_f64.copysign(y);
        let mut lo = scale - y + scale * more;
        let hi = one + y;
        lo += one - hi + y;
        y = (hi + lo) - one;
        if y == 0.0 {
            y = 0.0_f64.copysign(scale);
        }
    }
    f64::MIN_POSITIVE * y
}
