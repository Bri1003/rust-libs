//! The static rANS models of the lanes.
//!
//! A model is a table of frequencies over segments of the alphabet: segment 0
//! is the symbol 0, segment k >= 1 holds the symbols [2^(k-1), 2^k), all of
//! them with the segment's frequency. The table file carries the frequencies;
//! the cumulative bases follow from them, and the probabilities sum to 2^16.

/// Models in the table file: alphabets of 1 to 8 bits, 16 each.
pub(crate) const MODELS: usize = 8 * 16;

/// Most segments of a model: alphabets of up to 8 bits.
pub(crate) const MAX_SEGMENTS: usize = 9;

/// A model as what its slots, the low 16 bits of a state, are searched with.
///
/// The slot 0 is reserved: the symbol 0, whose interval would start there,
/// starts one later and is one slot narrower. So the base and the frequency of
/// segment 0 are those its update takes, and the slot 0 itself belongs to the
/// symbol 0 with an update of its own (see [`Model::step`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Model {
    /// The slot before the first of segments 1 to 8: a slot is in the last
    /// segment whose value it exceeds. `0xFFFF` for a segment the model lacks.
    pub(crate) past: [u16; MAX_SEGMENTS - 1],
    /// For each segment, the slot where the symbol 0 would start if all the
    /// symbols below the segment had its frequency (modulo 2^16: it may be
    /// before the slot 0), that frequency and its reciprocal (see
    /// [`reciprocal`]). The symbol of a slot is then its distance from the
    /// base over the frequency, with nothing to add for the segment.
    pub(crate) base: [u16; MAX_SEGMENTS],
    pub(crate) freq: [u16; MAX_SEGMENTS],
    pub(crate) magic: [u16; MAX_SEGMENTS],
}

/// `65536 / f`, at most 0xFFFF: the high half of its product with an offset is
/// the quotient of the offset by `f`, or one less.
fn reciprocal(f: u16) -> u16 {
    (0x1_0000 / u32::from(f)).min(0xFFFF) as u16
}

impl Model {
    /// The model of alphabet index `alphabet` (an alphabet of `alphabet + 1`
    /// bits) from its segment frequencies, or what is wrong with them.
    pub(crate) fn new(alphabet: usize, freq: [u16; MAX_SEGMENTS]) -> Result<Model, &'static str> {
        let segments = alphabet + 2;
        let mut model = Model {
            past: [0xFFFF; MAX_SEGMENTS - 1],
            base: [0; MAX_SEGMENTS],
            freq,
            magic: [0; MAX_SEGMENTS],
        };
        let mut base = 0u32;
        for (k, &f) in freq.iter().enumerate() {
            if (k < segments) != (f != 0) {
                return Err("a model's frequencies do not fill its segments");
            }
            if f == 0 {
                continue;
            }
            if k > 0 {
                // The distances from the base are to fit 16 bits. A distribution
                // that falls with the symbol, as all of the format do, is far
                // from a segment that has more slots than all the others.
                if u32::from(f) * symbols(k) > 1 << 15 {
                    return Err("a segment of a model has more than half of its slots");
                }
                // A base past the last slot is refused below, with its sum.
                model.past[k - 1] = (base as u16).wrapping_sub(1);
                model.base[k] = base.wrapping_sub(u32::from(f) * symbols(k)) as u16;
                model.magic[k] = reciprocal(f);
            }
            base += u32::from(f) * symbols(k);
        }
        if base != 1 << 16 {
            return Err("a model's probabilities do not sum to one");
        }
        model.base[0] = 1;
        model.freq[0] -= 1;
        Ok(model)
    }

    /// The symbol that the state `x` holds and the state after it.
    pub(crate) fn step(&self, x: u32) -> (u8, u32) {
        let (high, slot) = (x >> 16, x as u16);
        if slot == 0 {
            return (0, (u32::from(self.freq[0]) * high).wrapping_sub(1));
        }
        let k = self.past.iter().filter(|&&p| slot > p).count();
        let offset = slot.wrapping_sub(self.base[k]);
        let f = self.freq[k];
        // All of the segment 0 is the symbol 0.
        let (symbol, rest) = match k {
            0 => (0, offset),
            _ => (offset / f, offset % f),
        };
        (symbol as u8, u32::from(f) * high + u32::from(rest))
    }
}

/// Symbols of segment `k`.
fn symbols(k: usize) -> u32 {
    if k == 0 { 1 } else { 1 << (k - 1) }
}

/// The models of the table file: model `q` of alphabet index `a` at `16 a + q`.
pub(crate) struct Models(Box<[Model; MODELS]>);

impl Models {
    pub(crate) fn new(models: Vec<Model>) -> Models {
        Models(models.try_into().expect("a model set has every model"))
    }

    pub(crate) fn at(&self, index: u8) -> &Model {
        &self.0[usize::from(index)]
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Frequencies that fall with the symbol: steep or flat by `q`.
    fn frequencies(alphabet: usize, q: u32) -> [u16; MAX_SEGMENTS] {
        let mut freq = [0; MAX_SEGMENTS];
        let mut left = 1u32 << 16;
        for k in (1..alphabet + 2).rev() {
            let share = (1 << 15) / (alphabet as u32 + 1);
            let share = (share >> (q * k as u32 / 4)).max(symbols(k));
            freq[k] = (share / symbols(k)) as u16;
            left -= u32::from(freq[k]) * symbols(k);
        }
        freq[0] = left as u16;
        freq
    }

    /// The models of a table file.
    pub(crate) fn models() -> Models {
        let model = |k| Model::new(k / 16, frequencies(k / 16, k as u32 % 16));
        Models::new((0..MODELS).map(|k| model(k).expect("a model")).collect())
    }

    #[test]
    fn a_step_undoes_the_encoder() {
        // Miri takes its time for every slot.
        let (alphabets, steepness) = if cfg!(miri) {
            (2..3, 1..2)
        } else {
            (0..8, 0..4)
        };
        for alphabet in alphabets {
            for q in steepness.clone() {
                let freq = frequencies(alphabet, q);
                let model = Model::new(alphabet, freq).expect("a model");
                // The slots in order, by the definition of the format.
                let mut slot = 0u32;
                for symbol in 0..1u32 << (alphabet + 1) {
                    let f = u32::from(freq[(u32::BITS - symbol.leading_zeros()) as usize]);
                    for offset in 0..f {
                        let x = 0xABCD << 16 | slot;
                        let want = match slot {
                            // The slot 0 is the symbol 0's, whose interval starts
                            // at 1 and is one slot less.
                            0 => (0, 0xABCD * (f - 1) - 1),
                            _ if symbol == 0 => (0, 0xABCD * (f - 1) + offset - 1),
                            _ => (symbol as u8, 0xABCD * f + offset),
                        };
                        assert_eq!(model.step(x), want, "alphabet {alphabet}, slot {slot}");
                        slot += 1;
                    }
                }
                assert_eq!(slot, 1 << 16);
            }
        }
    }

    #[test]
    fn models_that_are_none_are_refused() {
        let good = frequencies(7, 1);
        assert!(Model::new(7, good).is_ok());
        assert!(Model::new(6, good).is_err(), "a segment too many");
        for k in 0..MAX_SEGMENTS {
            let mut freq = good;
            freq[k] -= 1;
            assert!(Model::new(7, freq).is_err(), "a sum too small");
            freq[k] = 0;
            assert!(Model::new(7, freq).is_err(), "an empty segment");
        }
        // Half of the slots in a segment is the most there can be.
        let two = |f0, f1| [f0, f1, 0, 0, 0, 0, 0, 0, 0];
        assert!(Model::new(0, two(0x8000, 0x8000)).is_ok());
        assert!(Model::new(0, two(0x7FFF, 0x8001)).is_err());
    }
}
