//! Functions of physics that are integrals or series, read from a [`Curve`].

use crate::{Curve, expm1, log};
use std::f64::consts::PI;
use std::sync::OnceLock;

/// Where [`debye`] ends and its limit starts: `e^(−x) x³` is under the last place of it there.
const DEBYE_END: f64 = 48.0;

/// Debye's function `D₃(x) = 3/x³ ∫₀ˣ t³/(eᵗ − 1) dt`, within 10⁻¹⁴ of itself: the energy of a mode
/// of a Debye solid at `x = θ/T`, per `k T`. Of an `x` under none it is no number.
pub fn debye(x: f64) -> f64 {
    static DEBYE: OnceLock<Curve> = OnceLock::new();
    if x >= DEBYE_END {
        return PI * PI * PI * PI / 5.0 / x / x / x;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    DEBYE
        .get_or_init(|| {
            let step = 1.0 / 32.0;
            let (mut from, mut area) = (0.0, 0.0);
            Curve::new(0.0, step, 48 * 32, |x| {
                if x == 0.0 {
                    return [1.0, -0.375, 0.1];
                }
                area += gauss(from, x, |t| t * t * t / expm1(t));
                from = x;
                let y = 3.0 * area / (x * x * x);
                let occupied = 1.0 / expm1(x);
                let d = 3.0 * (occupied - y / x);
                [y, d, 3.0 * ((y / x - d) / x - occupied * (1.0 + occupied))]
            })
        })
        .value(x)
}

/// The integral of `f` from `a` to `b` by Gauss and Legendre at 8 points: exact for a polynomial of
/// degree 15.
fn gauss(a: f64, b: f64, f: impl Fn(f64) -> f64) -> f64 {
    const RULE: [[f64; 2]; 4] = [
        [0.183_434_642_495_649_8, 0.362_683_783_378_362],
        [0.525_532_409_916_329, 0.313_706_645_877_887_3],
        [0.796_666_477_413_626_7, 0.222_381_034_453_374_48],
        [0.960_289_856_497_536_3, 0.101_228_536_290_376_26],
    ];
    let (middle, half) = (0.5 * (a + b), 0.5 * (b - a));
    half * RULE
        .iter()
        .map(|[node, weight]| weight * (f(middle - half * node) + f(middle + half * node)))
        .sum::<f64>()
}

/// Above it `I₀` is read by Hankel's expansion, in `1/u`, below it by its series: there the two agree
/// to the last place.
const LARGE: f64 = 20.0;

/// `ln(e^(−u) √(2πu) I₀(u))`, of the modified Bessel function of order 0, and its slope in `u`:
/// next to nothing at a large `u`, where it goes as `1/8u`. It is what the classical rotor in a field
/// `cos φ` has more than the oscillator at its bottom.
///
/// The value is within 3·10⁻¹⁴ and the slope within 10⁻¹², not of themselves: both cross none, near
/// 0.26 and 0.79. At none they are the endless ones they go to, and under it no numbers.
pub fn ln_i0_scaled(u: f64) -> [f64; 2] {
    if u < 0.0 {
        return [f64::NAN; 2];
    }
    static CURVES: OnceLock<[Curve; 2]> = OnceLock::new();
    let [near, far] = CURVES.get_or_init(|| {
        let near = Curve::new(0.0, 1.0 / 32.0, 20 * 32, |u| {
            let [zero, one] = series(u);
            let ratio = one / zero;
            let over = if u == 0.0 { 0.5 } else { ratio / u };
            [log(zero) - u, ratio - 1.0, 1.0 - over - ratio * ratio]
        });
        let far = Curve::new(0.0, 1.0 / (64.0 * LARGE), 64, |v| {
            let [z, z1, z2] = hankel(v);
            let d = z1 / z;
            [log(z), d, z2 / z - d * d]
        });
        [near, far]
    });
    if u < LARGE {
        let [y, d, _] = near.at(u);
        [y + 0.5 * log(2.0 * PI * u), d + 0.5 / u]
    } else {
        let v = 1.0 / u;
        let [y, d, _] = far.at(v);
        [y, -v * v * d]
    }
}

/// `I₀(u)` and `I₁(u)` by their series in `u²/4`, up to [`LARGE`].
fn series(u: f64) -> [f64; 2] {
    [0.0, 1.0].map(|nu| {
        let (q, mut term) = (0.25 * u * u, if nu == 0.0 { 1.0 } else { 0.5 * u });
        let mut sum = term;
        for k in 1..=80 {
            let k = f64::from(k);
            term *= q / (k * (k + nu));
            sum += term;
            // The terms fall from here, and one below half the last place adds nothing.
            if k * k > q && term < 5.0e-17 * sum {
                break;
            }
        }
        sum
    })
}

/// `e^(−u) √(2πu) I₀(u)` with its first two derivatives in `v = 1/u`, by Hankel's expansion: past
/// [`LARGE`] its terms fall below the last place of the sum before they grow.
fn hankel(v: f64) -> [f64; 3] {
    let (mut a, mut power) = (1.0, [1.0, 0.0, 0.0]);
    let mut sum = power;
    for k in 1..=20 {
        let k = f64::from(k);
        let odd = 2.0 * k - 1.0;
        a *= odd * odd / (8.0 * k);
        // vᵏ and its derivatives, from those of the power before.
        power = [
            power[0] * v,
            power[1] * v + power[0],
            power[2] * v + 2.0 * power[1],
        ];
        for (s, p) in sum.iter_mut().zip(power) {
            *s += a * p;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The curve is the integral, on every cell and between its nodes.
    #[test]
    fn debye_is_its_integral() {
        for i in 1..700 {
            let x = 0.0713 * f64::from(i);
            let area: f64 = (0..64)
                .map(|k| {
                    let [a, b] = [k, k + 1].map(|k| x * f64::from(k) / 64.0);
                    gauss(a, b, |t| t * t * t / expm1(t))
                })
                .sum();
            let exact = 3.0 * area / (x * x * x);
            assert!(
                (debye(x) / exact - 1.0).abs() < 1.0e-14,
                "{x}: {} {exact}",
                debye(x)
            );
        }
        // The published value at one, and no `x`.
        assert!(
            (debye(1.0) - 0.674_415_564_077_814_7).abs() < 1.0e-14,
            "{}",
            debye(1.0)
        );
        assert_eq!(debye(0.0), 1.0);
        assert_eq!(debye(f64::INFINITY), 0.0);
        assert!(debye(1.0e103) > 0.0);
        assert!(
            [-5.0, f64::NEG_INFINITY, f64::NAN]
                .iter()
                .all(|&x| debye(x).is_nan())
        );
    }

    /// The two curves are the sums they are made of, and meet where one passes to the other.
    #[test]
    fn the_bessel_function_is_its_sums() {
        let (below, above) = (ln_i0_scaled(LARGE * (1.0 - 1.0e-15)), ln_i0_scaled(LARGE));
        for (a, b) in below.into_iter().zip(above) {
            assert!((a - b).abs() < 2.0e-15, "{a} {b}");
        }
        for i in 1..2000 {
            let u = 0.0201 * f64::from(i);
            let [value, slope] = ln_i0_scaled(u);
            let (wanted, along) = if u < LARGE {
                let [zero, one] = series(u);
                (
                    log(zero) - u + 0.5 * log(2.0 * PI * u),
                    one / zero - 1.0 + 0.5 / u,
                )
            } else {
                let [z, z1, _] = hankel(1.0 / u);
                (log(z), -z1 / z / (u * u))
            };
            assert!((value - wanted).abs() < 3.0e-14, "{u}: {value} {wanted}");
            assert!((slope - along).abs() < 3.0e-12, "{u}: {slope} {along}");
        }
        assert_eq!(ln_i0_scaled(0.0), [f64::NEG_INFINITY, f64::INFINITY]);
        assert!(ln_i0_scaled(-1.0).iter().all(|v| v.is_nan()));
        // I₀(1) and I₀(30), published.
        for (u, i0) in [
            (1.0_f64, 1.266_065_877_752_008_4),
            (30.0, 7.816_722_978_239_77e11),
        ] {
            let value = ln_i0_scaled(u)[0];
            let exact = log(i0) - u + 0.5 * log(2.0 * PI * u);
            assert!((value - exact).abs() < 2.0e-14, "{u}: {value} {exact}");
        }
    }
}
