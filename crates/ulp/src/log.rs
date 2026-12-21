//! `ln x` and `ln(1 + x)`, from the double precision `log` of Arm's optimized routines.
//! Copyright (c) 2018, Arm Limited, MIT licence (see the NOTICE).

use crate::fused::Fused;
use crate::tables::LOG;

/// `ln 2` in two parts, the first of few bits.
pub(crate) const LN2: [f64; 2] = [0.693_147_180_559_890_3, 5.497_923_018_708_371e-14];
/// `ln(1 + r) − r` within 1/256, from `r²`.
const LOG_SERIES: [f64; 5] = [
    -0.500_000_000_000_000_1,
    0.333_333_333_318_255_93,
    -0.249_999_999_962_295_5,
    0.200_003_045_118_144_96,
    -0.166_670_548_276_276_67,
];
/// `ln(1 + r)` within 1/16, from `r²`.
const LOG_NEAR: [f64; 11] = [
    -0.5,
    0.333_333_333_333_335_2,
    -0.249_999_999_999_984_32,
    0.199_999_999_993_203_28,
    -0.166_666_666_699_297_06,
    0.142_857_150_765_608_68,
    -0.124_999_978_639_825_55,
    0.111_107_120_329_360_46,
    -0.100_004_867_578_181_93,
    0.091_819_940_061_954_67,
    -0.083_283_630_622_893_41,
];
/// The number of `2⁵²`, which brings one under the normal ones among them.
pub(crate) const NORMAL: f64 = 4_503_599_627_370_496.0;

/// The interval of 128 of a number of bits `ix` counted from `first`, its power of two, and what
/// is left of it.
#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "seven bits, and the twelve of an exponent"
)]
pub(crate) fn split(ix: u64, first: u64) -> (usize, f64, f64) {
    let from = ix.wrapping_sub(first);
    let i = (from >> 45) as usize % 128;
    let k = ((from as i64) >> 52) as f64;
    (i, k, f64::from_bits(ix.wrapping_sub(from & (0xfff << 52))))
}

/// `ln x`.
#[inline]
pub fn log(x: f64) -> f64 {
    if (0.9375..1.064_697_265_625).contains(&x) {
        return log_near(x - 1.0);
    }
    let mut ix = x.to_bits();
    if !(f64::MIN_POSITIVE..f64::INFINITY).contains(&x) {
        if x == 0.0 {
            return f64::NEG_INFINITY;
        }
        if x == f64::INFINITY {
            return x;
        }
        if x.is_nan() || x < 0.0 {
            return f64::NAN;
        }
        ix = (x * NORMAL).to_bits().wrapping_sub(52 << 52);
    }
    log_of(ix, 0.0)
}

/// `ln(1 + x)`, within 0.6 units in the last place.
#[inline]
pub fn log1p(x: f64) -> f64 {
    if (-0.0625..0.064_697_265_625).contains(&x) {
        return if x.abs() < 5.551_115_123_125_783e-17 {
            x
        } else {
            log_near(x)
        };
    }
    if !(-1.0..f64::INFINITY).contains(&x) || x == -1.0 {
        return log(1.0 + x);
    }
    // What the sum left out, a share of it.
    let sum = 1.0 + x;
    let out = if x > 1.0 {
        x - sum + 1.0
    } else {
        1.0 - sum + x
    };
    log_of(sum.to_bits(), out / sum)
}

/// `ln` of the normal number of bits `ix`, and `more`, next to none.
#[inline]
fn log_of(ix: u64, more: f64) -> f64 {
    let (i, k, z) = split(ix, 0x3fe6_0000_0000_0000);
    let [inverse, ln_c] = LOG[i];
    let r = z.fused(inverse, -1.0);
    let w = k.fused(LN2[0], ln_c);
    let hi = w + r;
    let lo = k.fused(LN2[1], w - hi + r) + more;
    let r2 = r * r;
    let [a0, a1, a2, a3, a4] = LOG_SERIES;
    let series = r2.fused(r.fused(a4, a3), r.fused(a2, a1));
    (r * r2).fused(series, r2.fused(a0, lo)) + hi
}

/// `ln(1 + r)` within a sixteenth of one, where its two parts would cancel.
fn log_near(r: f64) -> f64 {
    let r2 = r * r;
    let r3 = r * r2;
    let b = &LOG_NEAR;
    let last = r3.fused(b[10], r2.fused(b[9], r.fused(b[8], b[7])));
    let middle = r3.fused(last, r2.fused(b[6], r.fused(b[5], b[4])));
    let y = r3 * r3.fused(middle, r2.fused(b[3], r.fused(b[2], b[1])));
    // r − r²/2 in two parts: the square of the head of `r` is exact.
    let w = r * 134_217_728.0;
    let head = r + w - w;
    let tail = r - head;
    let w = head * head * b[0];
    let hi = r + w;
    let lo = (b[0] * tail).fused(head + r, r - hi + w);
    y + lo + hi
}
