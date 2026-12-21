//! A smooth function of one number, read from a table.

use crate::fused::Fused;

/// A smooth function on even nodes, with its first two derivatives there: in each cell the
/// quintic of Hermite through its ends, kept as its six coefficients. What would be a sum, an
/// integral or a search at each read is some nanoseconds, and the curve is `C²`: the values, the
/// slopes and the bends of two cells meet to their rounding.
///
/// Between nodes `h` apart it is `h⁶/46080` of the sixth derivative from the function.
///
/// ```
/// let sine = ulp::Curve::new(0.0, 1.0 / 32.0, 128, |x| [x.sin(), x.cos(), -x.sin()]);
/// assert!((sine.value(1.234) - 1.234_f64.sin()).abs() < 1.0e-13);
/// ```
#[derive(Debug, Clone)]
pub struct Curve {
    first: f64,
    per: f64,
    cells: Vec<[f64; 6]>,
}

impl Curve {
    /// The curve on `cells` cells of `step` from `first`: `f`, asked at each node in order, gives
    /// the value and the first two derivatives.
    ///
    /// # Panics
    ///
    /// Without a cell, or with a step that is no number or none.
    pub fn new(first: f64, step: f64, cells: usize, mut f: impl FnMut(f64) -> [f64; 3]) -> Self {
        assert!(cells > 0, "a curve has at least a cell");
        assert!(
            step != 0.0 && step.is_finite(),
            "the nodes of a curve are apart"
        );
        let mut node = |i: usize| {
            let [y, d, dd] = f(first + step * real(i));
            [y, step * d, 0.5 * step * step * dd]
        };
        let mut near = node(0);
        let cells = (1..=cells)
            .map(|i| {
                let ([y, d, b], [y1, d1, b1]) = (near, node(i));
                near = [y1, d1, b1];
                let (rise, turn, bend) = (y1 - y - d - b, d1 - d - 2.0 * b, b1 - b);
                [
                    y,
                    d,
                    b,
                    10.0 * rise - 4.0 * turn + bend,
                    -15.0 * rise + 7.0 * turn - 2.0 * bend,
                    6.0 * rise - 3.0 * turn + bend,
                ]
            })
            .collect();
        Self {
            first,
            per: 1.0 / step,
            cells,
        }
    }

    /// The first node.
    pub fn first(&self) -> f64 {
        self.first
    }

    /// The last node.
    pub fn last(&self) -> f64 {
        self.first + real(self.cells.len()) / self.per
    }

    /// The cell of `x`, the first or the last for one past the nodes, and the share of it.
    #[inline]
    fn cell(&self, x: f64) -> (&[f64; 6], f64) {
        let at = (x - self.first) * self.per;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a cast of a float saturates"
        )]
        let i = (at as usize).min(self.cells.len() - 1);
        (&self.cells[i], at - real(i))
    }

    /// The function at `x`. Before the nodes the quintic of the first cell goes on, past them that of
    /// the last.
    #[inline]
    pub fn value(&self, x: f64) -> f64 {
        let (c, u) = self.cell(x);
        let high = u.fused(u.fused(c[5], c[4]), c[3]);
        u.fused(u.fused(u.fused(high, c[2]), c[1]), c[0])
    }

    /// [`Self::value`] with its first two derivatives.
    #[inline]
    pub fn at(&self, x: f64) -> [f64; 3] {
        let (c, u) = self.cell(x);
        let bend = u.fused(
            u.fused(u.fused(20.0 * c[5], 12.0 * c[4]), 6.0 * c[3]),
            2.0 * c[2],
        );
        let slope = u.fused(
            u.fused(
                u.fused(u.fused(5.0 * c[5], 4.0 * c[4]), 3.0 * c[3]),
                2.0 * c[2],
            ),
            c[1],
        );
        let high = u.fused(u.fused(c[5], c[4]), c[3]);
        let value = u.fused(u.fused(u.fused(high, c[2]), c[1]), c[0]);
        [value, slope * self.per, bend * self.per * self.per]
    }
}

#[inline]
#[allow(clippy::cast_precision_loss, reason = "a table has under 2⁵² cells")]
fn real(i: usize) -> f64 {
    i as f64
}
