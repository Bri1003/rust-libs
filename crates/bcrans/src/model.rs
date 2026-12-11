//! The static rANS models of the lanes.
//!
//! A model is a table of frequencies over segments of the alphabet: segment 0
//! is the symbol 0, segment k >= 1 holds the symbols [2^(k-1), 2^k), all of
//! them with the segment's frequency. The table file carries the frequencies;
//! the cumulative bases follow from them, and the probabilities sum to 2^16.

/// Number of probability bits: the state's low 16 bits select the symbol.
pub(crate) const PROB_BITS: u32 = 16;

/// Most segments of a model: alphabets of up to 8 bits.
pub(crate) const MAX_SEGMENTS: usize = 9;

/// One model: alphabet of `segments - 1` bits.
#[derive(Clone, Debug)]
pub(crate) struct Model {
    segments: usize,
    freq: [u16; MAX_SEGMENTS],
    base: [u32; MAX_SEGMENTS + 1],
}

impl Model {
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
