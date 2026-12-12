//! The static rANS models of the lanes.
//!
//! A model is a table of frequencies over segments of the alphabet: segment 0
//! is the symbol 0, segment k >= 1 holds the symbols [2^(k-1), 2^k), all of
//! them with the segment's frequency. The table file carries the frequencies;
//! the cumulative bases follow from them, and the probabilities sum to 2^16.

/// Number of probability bits: the state's low 16 bits select the symbol.
pub(crate) const PROB_BITS: u32 = 16;

/// Most segments of a model: alphabets of up to 8 bits.
/// Models in the table file: alphabets of 1 to 8 bits, 16 each.
pub(crate) const MODELS: usize = 8 * 16;

pub(crate) const MAX_SEGMENTS: usize = 9;

/// One model: alphabet of `segments - 1` bits.
#[derive(Clone, Debug)]
pub(crate) struct Model {
    segments: usize,
    freq: [u16; MAX_SEGMENTS],
    base: [u32; MAX_SEGMENTS + 1],
}

impl Model {
    /// The tables of this model: for every `cf` the symbol, and for every
    /// symbol its `(f, c)` as the state update uses them, `f << 16 | c`.
    fn fill(&self, lut: &mut [u8], fw: &mut [u32]) {
        for seg in 0..self.segments {
            let (start, count) = if seg == 0 {
                (0, 1)
            } else {
                (1usize << (seg - 1), 1usize << (seg - 1))
            };
            let f = u32::from(self.freq[seg]);
            for k in 0..count {
                let c = self.base[seg] + f * k as u32;
                lut[c as usize..(c + f) as usize].fill((start + k) as u8);
                let (f, c) = if c == 0 { (f - 1, 1) } else { (f, c) };
                fw[start + k] = f << 16 | c;
            }
        }
    }

    /// The model of alphabet index `eab` (an alphabet of `eab + 1` bits) from
    /// its segment frequencies, or what is wrong with them.
    pub(crate) fn new(eab: usize, freq: [u16; MAX_SEGMENTS]) -> Result<Model, &'static str> {
        let segments = eab + 2;
        if segments > MAX_SEGMENTS {
            return Err("a model has an alphabet of more than 8 bits");
        }
        let mut base = [0u32; MAX_SEGMENTS + 1];
        for k in 0..MAX_SEGMENTS {
            if (k < segments) != (freq[k] != 0) {
                return Err("a model's frequencies do not fill its segments");
            }
            let symbols = if k == 0 { 1 } else { 1u32 << (k - 1) };
            base[k + 1] = base[k] + symbols * u32::from(freq[k]);
        }
        if base[MAX_SEGMENTS] != 1 << PROB_BITS {
            return Err("a model's probabilities do not sum to one");
        }
        Ok(Model {
            segments,
            freq,
            base,
        })
    }

    /// The symbol whose interval holds `cf`, the low 16 bits of the state.
    #[inline]
    #[cfg(test)]
    pub(crate) fn inverse(&self, cf: u16) -> u8 {
        let cf = u32::from(cf);
        let mut seg = 0;
        for k in 1..self.segments {
            if cf >= self.base[k] {
                seg = k;
            }
        }
        let start = if seg == 0 { 0 } else { 1u32 << (seg - 1) };
        (start + (cf - self.base[seg]) / u32::from(self.freq[seg])) as u8
    }

    /// The state after decoding `sym` from `x`. The slot 0 of the cumulative
    /// range is reserved: the symbol whose interval would start there starts
    /// one later and is one narrower.
    #[inline]
    #[cfg(test)]
    pub(crate) fn advance(&self, x: u32, sym: u8) -> u32 {
        let sym = u32::from(sym);
        let seg = (32 - sym.leading_zeros()) as usize;
        let start = if seg == 0 { 0 } else { 1u32 << (seg - 1) };
        let f = u32::from(self.freq[seg]);
        let c = self.base[seg] + f * (sym - start);
        let (f, c) = if c == 0 { (f - 1, 1) } else { (f, c) };
        f.wrapping_mul(x >> PROB_BITS)
            .wrapping_add(x & 0xFFFF)
            .wrapping_sub(c)
    }
}

/// A model as the search the vector kernel makes in 16-bit lanes, without a
/// table: the segment of a slot is the count of segment starts at or below
/// it, what the segment holds is its row of the tables here, and the symbol
/// inside the segment a division, done as a multiply by the reciprocal and
/// one correction. Adapted from fast-bcpack's AVX2 decoder; see NOTICE.
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(
    not(target_arch = "x86_64"),
    allow(dead_code, reason = "only the vector kernels read them")
)]
pub(crate) struct Segments {
    /// `(start - 1) ^ 0x8000` of segments 1 to 8, for a signed compare of
    /// `cf ^ 0x8000`; `0x7FFF`, which nothing exceeds, for a segment the model lacks.
    pub(crate) starts: [u16; 8],
    /// What the search finds in segments 0 to 8: the base the offset counts
    /// from, the frequency and its reciprocal. Segment 0 is the symbol 0
    /// without its first slot (slot 0 is never searched): it starts at 1 and
    /// is one slot narrower, which is what its update takes; it holds one
    /// symbol, so its quotient is 0 and its reciprocal 0.
    pub(crate) at_base: [u16; 9],
    pub(crate) at_freq: [u16; 9],
    pub(crate) at_magic: [u16; 9],
}

/// `65536 / f`, at most 0xFFFF: `mulhi(offset, magic)` is the quotient or one
/// less.
fn magic_of(f: u16) -> u16 {
    match f {
        0 => 0,
        f => (0x1_0000 / u32::from(f)).min(0xFFFF) as u16,
    }
}

impl Segments {
    fn new(model: &Model) -> Segments {
        let mut s = Segments {
            starts: [0x7FFF; 8],
            ..Segments::default()
        };
        s.at_base[0] = 1;
        s.at_freq[0] = model.freq[0] - 1;
        for k in 1..model.segments {
            s.at_base[k] = model.base[k] as u16;
            s.at_freq[k] = model.freq[k];
            s.at_magic[k] = magic_of(model.freq[k]);
            s.starts[k - 1] = (model.base[k] as u16).wrapping_sub(1) ^ 0x8000;
        }
        s
    }

    /// The search on one slot, as the vector kernel makes it: the symbol, the
    /// frequency of the update and what the update adds to it (the slot less
    /// the symbol's cumulative frequency). Slot 0 is not searched: its update
    /// has no such addend.
    #[cfg(test)]
    pub(crate) fn search(&self, cf: u16) -> (u16, u16, u16) {
        let slot = (cf ^ 0x8000) as i16;
        let seg = (0..8).filter(|&k| slot > self.starts[k] as i16).count();
        let (base, f, magic) = (self.at_base[seg], self.at_freq[seg], self.at_magic[seg]);
        let first = [0u16, 1, 2, 4, 8, 16, 32, 64, 128][seg];
        let offset = cf.wrapping_sub(base);
        let q = ((u32::from(offset) * u32::from(magic)) >> 16) as u16;
        let rest = offset.wrapping_sub(q.wrapping_mul(f));
        (
            first + q + u16::from(rest >= f),
            f,
            rest.min(rest.wrapping_sub(f)),
        )
    }
}

/// Models as lookup tables, every model's after the other's.
#[derive(Debug)]
pub(crate) struct ModelSet {
    /// `lut[m << 16 | cf]`: the symbol of model `m` whose interval holds `cf`.
    /// Padded, so that a 4-byte load at any index is in bounds.
    pub(crate) lut: Vec<u8>,
    /// `fw[m << 8 | sym]`: the `f << 16 | c` of the symbol.
    pub(crate) fw: Vec<u32>,
    /// The models as the vector kernel searches them.
    #[cfg_attr(
        not(target_arch = "x86_64"),
        allow(dead_code, reason = "only the vector kernels read them")
    )]
    pub(crate) segments: Vec<Segments>,
}

impl ModelSet {
    pub(crate) fn new(models: &[Model]) -> ModelSet {
        assert_eq!(models.len(), MODELS, "a model set has every model");
        let mut lut = vec![0u8; models.len() << 16 | 4];
        let mut fw = vec![0u32; models.len() << 8];
        for (m, model) in models.iter().enumerate() {
            model.fill(
                &mut lut[m << 16..(m + 1) << 16],
                &mut fw[m << 8..(m + 1) << 8],
            );
        }
        ModelSet {
            lut,
            fw,
            segments: models.iter().map(Segments::new).collect(),
        }
    }

    /// The state after decoding `sym` from `x` with model `m`.
    #[inline]
    pub(crate) fn advance(&self, m: usize, x: u32, sym: u8) -> u32 {
        let fc = self.fw[m << 8 | usize::from(sym)];
        (fc >> 16)
            .wrapping_mul(x >> PROB_BITS)
            .wrapping_add(x & 0xFFFF)
            .wrapping_sub(fc & 0xFFFF)
    }

    /// A state that holds `sym` and from which [`advance`](Self::advance)
    /// gives `x`: the one before it, or its neighbour if that one held the slot 0.
    pub(crate) fn before(&self, m: usize, x: u32, sym: u8) -> u32 {
        let fc = self.fw[m << 8 | usize::from(sym)];
        let (f, c) = (fc >> 16, fc & 0xFFFF);
        if f == 0 {
            // The symbol has no slot but the 0, whose update gives one state.
            return 0x101 << PROB_BITS;
        }
        (x / f) << PROB_BITS | (c + x % f)
    }

    /// The symbol of model `m` for the state `x`.
    #[inline]
    pub(crate) fn inverse(&self, m: usize, x: u32) -> u8 {
        self.lut[m << 16 | (x & 0xFFFF) as usize]
    }
}

/// Models for the tests: valid, and different from each other.
#[cfg(test)]
/// A valid model of an alphabet of `eab + 1` bits: every segment but the
/// last takes a pseudo-random share, a multiple of what keeps the sum whole.
pub(crate) fn sample(eab: usize, seed: u32) -> Model {
    let segments = eab + 2;
    let last = 1u32 << eab;
    let mut freq = [0u16; MAX_SEGMENTS];
    let mut shares = 0;
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    for (k, f) in freq.iter_mut().enumerate().take(segments - 1) {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        let r = 1 + (s >> 24) % 40;
        shares += r;
        *f = (r * last / if k == 0 { 1 } else { 1 << (k - 1) }) as u16;
    }
    freq[segments - 1] = ((1 << 16) / last - shares) as u16;
    // The symbol 0 without its first slot: an odd frequency as it is, an even
    // one, or none at all.
    let moved = match seed % 4 {
        0 => freq[0] - 1,
        1 | 2 => u16::MAX,
        _ => 0,
    };
    freq[0] = freq[0].wrapping_sub(moved);
    freq[1] = freq[1].wrapping_add(moved);
    Model::new(eab, freq).expect("a valid model")
}

/// A full set of sample models.
#[cfg(test)]
#[cfg_attr(
    not(target_arch = "x86_64"),
    allow(dead_code, reason = "the vector kernels' tests use it")
)]
pub(crate) fn sample_set() -> ModelSet {
    let models: Vec<Model> = (0..8)
        .flat_map(|eab| (0..16).map(move |q| sample(eab, 17 * eab as u32 + q)))
        .collect();
    ModelSet::new(&models)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_agree_with_the_arithmetic_for_every_state() {
        let models: Vec<Model> = (0..8)
            .flat_map(|eab| (0..16).map(move |q| sample(eab, 17 * eab as u32 + q)))
            .collect();
        let set = ModelSet::new(&models);
        for (m, model) in models.iter().enumerate() {
            for cf in 0..=0xFFFFu32 {
                assert_eq!(
                    set.inverse(m, cf),
                    model.inverse(cf as u16),
                    "model {m} cf {cf}"
                );
            }
            for sym in 0..(1u32 << (model.segments - 1)) {
                for x in [
                    1u32,
                    0x0100_0000,
                    0x1234_5678,
                    0xFFFF_FFFF,
                    0x8000_0000,
                    0x0001_0000,
                    0xDEAD_BEEF,
                ] {
                    assert_eq!(
                        set.advance(m, x, sym as u8),
                        model.advance(x, sym as u8),
                        "model {m} sym {sym}"
                    );
                }
            }
        }
    }

    /// The state before an update, as the kernels give it back: it holds the
    /// symbol, is above the floor and has the same update.
    #[test]
    fn the_state_before_an_update_is_one_that_makes_it() {
        let mut models: Vec<Model> = (0..MODELS / 16)
            .flat_map(|eab| (0..16).map(move |q| sample(eab, 17 * eab as u32 + q)))
            .collect();
        // A symbol 0 with no slot but the 0.
        let mut freq = [0u16; MAX_SEGMENTS];
        (freq[0], freq[1]) = (1, 65535);
        models[0] = Model::new(0, freq).expect("a valid model");
        let set = ModelSet::new(&models);
        for m in 0..models.len() {
            for cf in 0..=0xFFFFu32 {
                let x = [0x0101_0000, 0xABCD_0000, 0xFFFF_0000][cf as usize % 3] | cf;
                let sym = set.inverse(m, x);
                let updated = set.advance(m, x, sym);
                let before = set.before(m, updated, sym);
                assert!(before > 1 << 24, "model {m} slot {cf}");
                assert_eq!(set.inverse(m, before), sym, "model {m} slot {cf}");
                assert_eq!(set.advance(m, before, sym), updated, "model {m} slot {cf}");
                assert!(cf == 0 || before == x, "model {m} slot {cf}");
            }
        }
    }

    /// The search the vector kernel makes gives the table's symbol, and an
    /// update that is the table's, for every slot of every model.
    #[test]
    fn the_segment_search_agrees_with_the_tables() {
        let mut models: Vec<Model> = (0..8)
            .flat_map(|eab| (0..16).map(move |q| sample(eab, 17 * eab as u32 + q)))
            .collect();
        // The extremes: a symbol that takes almost everything, or nothing but a slot.
        for freq0 in [1u16, 2, 255, 256, 32768, 65534, 65535] {
            let mut freq = [0u16; MAX_SEGMENTS];
            freq[0] = freq0;
            freq[1] = (65536 - u32::from(freq0)) as u16;
            if let Ok(m) = Model::new(0, freq) {
                models.push(m);
            }
        }
        for (i, model) in models.iter().enumerate() {
            let segments = Segments::new(model);
            // Slot 0 is not searched: its update's addend is -1, which the
            // kernel leaves to the scalar clock.
            for cf in 1..=u16::MAX {
                let (sym, f, r) = segments.search(cf);
                assert_eq!(sym, u16::from(model.inverse(cf)), "model {i} slot {cf}");
                // The table's update: `f * (x >> 16) + cf - c`.
                let x = 0xABCD_0000 | u32::from(cf);
                let by_table = model.advance(x, sym as u8);
                let by_search = u32::from(f).wrapping_mul(0xABCD).wrapping_add(u32::from(r));
                assert_eq!(by_search, by_table, "model {i} slot {cf}");
            }
        }
    }

    #[test]
    fn a_model_that_does_not_sum_to_one_is_refused() {
        let mut m = sample(3, 1);
        m.freq[2] += 1;
        assert!(Model::new(3, m.freq).is_err());
        let mut freq = [0u16; MAX_SEGMENTS];
        freq[0] = 1;
        assert!(Model::new(0, freq).is_err());
    }
}
