//! `xʸ`, from the double precision `pow` of Arm's optimized routines.
//! Copyright (c) 2018, Arm Limited, MIT licence (see the NOTICE).

use crate::exp::raised;
use crate::fused::Fused;
use crate::log::{LN2, NORMAL, split};
use crate::tables::POW;
use libm::floor;

/// `ln(1 + r) − r` of [`pow`], from `r²`, scaled by the powers of −1/2 its evaluation takes.
const POW_SERIES: [f64; 7] = [
    -0.5,
    -0.666_666_666_666_667_9,
    0.500_000_000_000_000_7,
    0.799_999_999_532_397_6,
    -0.666_666_666_348_773_9,
    -1.142_909_628_459_501,
    1.000_041_526_367_554_2,
];

/// `xʸ`.
#[inline]
pub fn pow(x: f64, y: f64) -> f64 {
    let size = y.abs();
    if !((f64::MIN_POSITIVE..f64::INFINITY).contains(&x)
        && (2.710_505_431_213_761e-20..9.223_372_036_854_776e18).contains(&size))
    {
        return pow_apart(x, y);
    }
    let [hi, lo] = ln_twice(x.to_bits());
    let product = y * hi;
    raised(product, y.fused(lo, y.fused(hi, -product)), 0)
}

/// `xʸ` of a number that is not a normal positive one, or to a power next to none or past all.
#[cold]
fn pow_apart(x: f64, y: f64) -> f64 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    // A whole power, and an odd one.
    let whole = y.abs() >= NORMAL || floor(y) == y;
    let odd = whole && y.abs() < 2.0 * NORMAL && floor(0.5 * y) * 2.0 != y;
    let size = x.abs();
    let sign = if x.is_sign_negative() && odd {
        -1.0
    } else {
        1.0
    };
    if size == 0.0 || size == f64::INFINITY {
        return sign
            * if (size == 0.0) == (y > 0.0) {
                0.0
            } else {
                f64::INFINITY
            };
    }
    if x < 0.0 && !whole {
        return f64::NAN;
    }
    if size == 1.0 {
        return sign;
    }
    if y.abs() >= 9.223_372_036_854_776e18 {
        return if (size > 1.0) == (y > 0.0) {
            f64::INFINITY
        } else {
            0.0
        };
    }
    if y.abs() < 2.710_505_431_213_761e-20 {
        return 1.0;
    }
    let bits = if size < f64::MIN_POSITIVE {
        (size * NORMAL).to_bits().wrapping_sub(52 << 52)
    } else {
        size.to_bits()
    };
    let [hi, lo] = ln_twice(bits);
    let product = y * hi;
    let rest = y.fused(lo, y.fused(hi, -product));
    raised(product, rest, if sign < 0.0 { 1 << 18 } else { 0 })
}

/// `ln x` in two parts, of some 68 bits, of the number of bits `ix`.
#[inline]
fn ln_twice(ix: u64) -> [f64; 2] {
    let (i, k, z) = split(ix, 0x3fe6_9555_0000_0000);
    let [inverse, ln_c, ln_c_rest] = POW[i];
    let r = z.fused(inverse, -1.0);
    let t1 = k.fused(LN2[0], ln_c);
    let t2 = t1 + r;
    let lo1 = k.fused(LN2[1], ln_c_rest);
    let lo2 = t1 - t2 + r;
    let a = &POW_SERIES;
    let ar = a[0] * r;
    let ar2 = r * ar;
    let ar3 = r * ar2;
    let hi = t2 + ar2;
    let lo3 = ar.fused(r, -ar2);
    let lo4 = t2 - hi + ar2;
    let last = ar2.fused(r.fused(a[6], a[5]), r.fused(a[4], a[3]));
    let p = ar3 * ar2.fused(last, r.fused(a[2], a[1]));
    let lo = lo1 + lo2 + lo3 + lo4 + p;
    let y = hi + lo;
    [y, hi - y + lo]
}
