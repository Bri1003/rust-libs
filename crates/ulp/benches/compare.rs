//! The functions of ulp against those of libm and of the standard library, over 100 000 numbers in
//! no order: nanoseconds a call, the best of 50 passes.

use std::hint::black_box;
use std::time::Instant;

/// A function summed over the numbers.
type Pass<'a> = &'a dyn Fn(&[f64]) -> f64;

fn main() {
    // Bases over some 26 orders of magnitude, and exponents.
    let wide: Vec<f64> = (0..100_000_u32)
        .map(|i| 60.0 * (f64::from(i) * 0.618_033_988_749_895).fract() - 30.0)
        .collect();
    let positive: Vec<f64> = wide.iter().map(|&x| libm::exp(x)).collect();
    println!("{:<8} {:>8} {:>8} {:>8}", "", "ulp", "libm", "std");
    let row = |name: &str, of: &[f64], fs: [Pass; 3]| {
        let [a, b, c] = fs.map(|f| time(of, f));
        println!("{name:<8} {a:>8.2} {b:>8.2} {c:>8.2}");
    };
    macro_rules! sum {
        ($f:expr) => {
            &|xs: &[f64]| xs.iter().map(|&x| $f(x)).sum()
        };
    }
    row(
        "exp",
        &wide,
        [sum!(ulp::exp), sum!(libm::exp), sum!(f64::exp)],
    );
    row(
        "expm1",
        &wide,
        [sum!(ulp::expm1), sum!(libm::expm1), sum!(f64::exp_m1)],
    );
    row(
        "log",
        &positive,
        [sum!(ulp::log), sum!(libm::log), sum!(f64::ln)],
    );
    row(
        "log1p",
        &positive,
        [sum!(ulp::log1p), sum!(libm::log1p), sum!(f64::ln_1p)],
    );
    row(
        "pow",
        &positive,
        [
            sum!(|x| ulp::pow(x, 0.7)),
            sum!(|x| libm::pow(x, 0.7)),
            sum!(|x: f64| x.powf(0.7)),
        ],
    );
    row(
        "cbrt",
        &positive,
        [sum!(ulp::cbrt), sum!(libm::cbrt), sum!(f64::cbrt)],
    );
    println!("debye    {:>8.2}", time(&positive, sum!(ulp::debye)));
    println!(
        "ln_i0    {:>8.2}",
        time(&positive, sum!(|x| ulp::ln_i0_scaled(x)[0]))
    );
}

/// Nanoseconds a number of a pass of `f` over `of`.
fn time(of: &[f64], f: &dyn Fn(&[f64]) -> f64) -> f64 {
    let best = (0..50)
        .map(|_| {
            let from = Instant::now();
            black_box(f(black_box(of)));
            from.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min);
    best / of.len() as f64 * 1.0e9
}
