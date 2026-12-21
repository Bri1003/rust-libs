//! The functions written here against `libm`'s, at the ends of the numbers, and their bits.

use ulp::{Curve, cbrt, debye, exp, expm1, ln_i0_scaled, log, log1p, pow};

/// Units in the last place of `b` from `a` to `b`; endless if one alone is a number, or finite.
fn apart(a: f64, b: f64) -> f64 {
    if a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()) {
        return 0.0;
    }
    if !(a.is_finite() && b.is_finite()) {
        return f64::INFINITY;
    }
    let unit = f64::from_bits(b.abs().to_bits() + 1) - b.abs();
    (a - b).abs() / unit
}

/// A spread of numbers over `[lo, hi]`, not on any grid of the tables.
fn spread(lo: f64, hi: f64) -> impl Iterator<Item = f64> {
    (0..200_000_u32).map(move |i| lo + (hi - lo) * (f64::from(i) * 0.618_033_988_749_895).fract())
}

/// They are `libm`'s to the sum of the two errors, over all the numbers.
#[test]
fn they_are_those_of_libm() {
    let mut worst = [0.0_f64; 7];
    for x in spread(-745.5, 710.0) {
        worst[0] = worst[0].max(apart(exp(x), libm::exp(x)));
    }
    for x in spread(-740.0, 709.0).map(libm::exp).chain(spread(0.9, 1.1)) {
        worst[1] = worst[1].max(apart(log(x), libm::log(x)));
    }
    for (x, y) in spread(-300.0, 300.0).zip(spread(-3.0, 3.1).skip(77)) {
        let x = libm::exp(x);
        worst[2] = worst[2].max(apart(pow(x, y), libm::pow(x, y)));
        worst[3] = worst[3].max(apart(pow(x, 2.0 / 3.0), libm::pow(x, 2.0 / 3.0)));
    }
    for x in spread(-45.0, 45.0)
        .chain(spread(-0.1, 0.1))
        .chain(spread(-1.0e-9, 1.0e-9))
    {
        worst[4] = worst[4].max(apart(expm1(x), libm::expm1(x)));
    }
    for x in (spread(-0.999_999, 3.0).chain(spread(-0.1, 0.1)))
        .chain(spread(-40.0, 700.0).map(libm::exp))
    {
        worst[5] = worst[5].max(apart(log1p(x), libm::log1p(x)));
    }
    for x in spread(-740.0, 709.0)
        .map(libm::exp)
        .chain(spread(-9.0, 9.0))
    {
        worst[6] = worst[6].max(apart(cbrt(x), libm::cbrt(x)));
    }
    assert!(worst.iter().all(|&w| w <= 1.8), "{worst:?}");
}

/// The exact values, and the ends: none, the endless, what is no number.
#[test]
fn the_ends_are_the_standard_s() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let special = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        3.0,
        -3.0,
        0.5,
        -0.5,
        inf,
        -inf,
        nan,
        1.0e300,
        -1.0e300,
        1.0e-300,
        5.0e-324,
        -5.0e-324,
        2.0e-310,
        1.0e-20,
        -1.0e-20,
        1.0e19,
        9_007_199_254_740_991.0,
        9_007_199_254_740_992.0,
        745.2,
        -745.2,
        709.8,
        -708.5,
        -1075.0,
        1024.0,
        -1024.0,
    ];
    for x in special {
        assert!(
            apart(exp(x), libm::exp(x)) <= 1.0,
            "exp {x}: {} {}",
            exp(x),
            libm::exp(x)
        );
        assert!(
            apart(log(x), libm::log(x)) <= 1.0,
            "log {x}: {} {}",
            log(x),
            libm::log(x)
        );
        for (a, b) in [
            (expm1(x), libm::expm1(x)),
            (log1p(x), libm::log1p(x)),
            (cbrt(x), libm::cbrt(x)),
        ] {
            assert!(apart(a, b) <= 1.0, "{x}: {a} {b}");
        }
        for y in special {
            let (a, b) = (pow(x, y), libm::pow(x, y));
            assert!(apart(a, b) <= 1.0, "pow {x} {y}: {a} {b}");
            assert!(
                a.is_nan() || a.is_sign_negative() == b.is_sign_negative(),
                "pow {x} {y}"
            );
        }
    }
    for n in 0..1000 {
        assert_eq!(
            pow(2.0, f64::from(n)),
            f64::from_bits((1023 + n as u64) << 52)
        );
        assert_eq!(pow(f64::from(n), 2.0), f64::from(n) * f64::from(n));
    }
    assert_eq!([exp(0.0), log(1.0), pow(10.0, 3.0)], [1.0, 0.0, 1000.0]);
}

/// None falls where its argument grows, across the cells of the tables and at the last place.
#[test]
fn they_do_not_fall() {
    type Function = fn(f64) -> f64;
    let fs: [(Function, f64, f64); 5] = [
        (exp, -745.0, 709.0),
        (expm1, -40.0, 40.0),
        (log, 0.01, 40.0),
        (log1p, -0.99, 40.0),
        (cbrt, -40.0, 40.0),
    ];
    for (i, (f, lo, hi)) in fs.into_iter().enumerate() {
        for x in spread(lo, hi) {
            assert!(f(x) <= f(x.next_up()), "{i} at {x}");
        }
        // The ends of the cells of `exp`, half a turn from the points of its table.
        for k in -400..400 {
            let edge = (f64::from(k) + 0.5) * std::f64::consts::LN_2 / 128.0;
            let mut x = if i < 2 { edge } else { edge.exp() };
            for _ in 0..8 {
                x = x.next_down();
            }
            for _ in 0..16 {
                assert!(f(x) <= f(x.next_up()), "{i} at {x}");
                x = x.next_up();
            }
        }
    }
}

/// The bits of a few values: they are the same on every machine, build and compiler.
#[test]
fn the_bits_are_these() {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut add = |of: &[f64]| {
        for v in of {
            hash = (hash ^ v.to_bits()).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let sine = Curve::new(-40.0, 0.125, 640, |x| {
        [ulp::sin(x), ulp::cos(x), -ulp::sin(x)]
    });
    for (x, y) in spread(-40.0, 40.0).zip(spread(0.01, 30.0)) {
        add(&[exp(x), expm1(x), log(y), log1p(y), pow(y, 0.1 * x), cbrt(x)]);
        add(&[debye(2.0 * y), ulp::sin(x), ulp::atan2(x, y), ulp::tanh(x)]);
        add(&ln_i0_scaled(y));
        add(&sine.at(x));
    }
    // Under the normal numbers and at the other end.
    for (x, y) in spread(-745.0, -700.0).zip(spread(700.0, 709.0)) {
        add(&[
            exp(x),
            exp(y),
            pow(2.0, 1.44 * x),
            cbrt(exp(x)),
            log(exp(x)),
        ]);
    }
    assert_eq!(hash, 0xd65c_25ba_ca81_3461, "{hash:#x}");
}
