// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// bcpack-rs by Ahmet Dedeler (https://github.com/Ahmet-Dedeler, https://ahmetdedeler.com)
// Source: https://github.com/Ahmet-Dedeler/bcpack-rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack and bcpack-rs in your README.
//! BC6H: lane symbols to blocks. The state and the residuals are fast-bcpack's
//! native BC6H reconstruction, which adapts one by HolyRoses (MIT); see NOTICE.
//!
//! Sixteen lanes, two symbols (E, O) per lane and block:
//!
//! | lane | content |
//! |---|---|
//! | 0, 1 | the two references (see [`crate::format`]) |
//! | 2-4 | endpoint 0 of R, G, B: the bits of E and O interleaved |
//! | 5-7 | endpoint 1 of R, G, B, the same |
//! | 8-10 | endpoints 2 (E) and 3 (O) of R, G, B |
//! | 11-14 | the indices (see [`super::pixels`]) |
//! | 15 | the mode (E) and the partition (O) |
//!
//! **State.** A block's state is its endpoints and its indices, signed and
//! aligned to the top of 16 and of 8 bits. Its first three words are the
//! channels, the endpoints 0 to 3 in each, and words 4 and 5 the indices.
//!
//! **Endpoints.** A field is the reference's plus the residual, cut to the bits
//! that the mode gives it. The modes with one region have their two endpoints
//! again in the place of the other two, the first of them cut to the width of
//! those: so a later block with two regions is predicted.
//!
//! **Blocks.** A block has the fields and the indices unsigned, their top bit
//! flipped.

#[cfg(target_arch = "x86_64")]
mod avx512;
mod modes;
mod wide;

use modes::{BITS, OPS, PARTITIONS, PREFIX};

use super::{
    Ring,
    layout::{Field, Layout},
    pixels::index_byte,
};
use crate::simd::Level;

const MODES: usize = 14;
const REGIONS: usize = 32;

/// A byte of every state that is 0.
const ZERO: usize = 24;

/// The byte of a state that endpoint `e` of channel `c` starts at.
const fn endpoint_byte(c: usize, e: usize) -> usize {
    8 * c + 2 * e
}

/// The state of a dictionary entry: endpoints by channel, and indices of four
/// bits.
pub(crate) fn state(endpoints: &[[u16; 4]; 3], indices: &[i8; 16]) -> [u64; 8] {
    let mut bytes = [0; 64];
    for (c, channel) in endpoints.iter().enumerate() {
        for (e, v) in channel.iter().enumerate() {
            bytes[endpoint_byte(c, e)..][..2].copy_from_slice(&v.to_le_bytes());
        }
    }
    for (pixel, v) in indices.iter().enumerate() {
        bytes[index_byte(0, pixel)] = (v << 4).cast_unsigned();
    }
    std::array::from_fn(|w| u64::from_le_bytes(std::array::from_fn(|k| bytes[8 * w + k])))
}

/// What the symbols of lane 15 select.
#[derive(Clone, Copy)]
struct Control {
    mode: usize,
    partition: usize,
}

impl Control {
    /// `None` if the format does not define it.
    fn of([e, o]: &[[u8; 16]; 2]) -> Option<Control> {
        let c = Control {
            mode: e[15].into(),
            partition: o[15].into(),
        };
        (c.mode < MODES && c.partition < REGIONS).then_some(c)
    }

    fn one_region(self) -> bool {
        self.mode >= 10
    }

    /// The bits of endpoint `e` of channel `c`.
    fn endpoint_bits(self, c: usize, e: usize) -> u32 {
        BITS[if e == 0 { 0 } else { c + 1 }][self.mode].into()
    }

    fn index_bits(self) -> u32 {
        if self.one_region() { 4 } else { 3 }
    }

    /// The pixels whose index has no top bit stored.
    fn anchors(self) -> u16 {
        if self.one_region() {
            return 1;
        }
        let partition = &PARTITIONS[self.partition];
        (0..16).fold(0, |set, p| set | u16::from(partition[p] >> 7) << p)
    }

    /// The fields of the block, in their order.
    fn fields(self) -> Vec<Field> {
        let mut fields = vec![Field::Header {
            bits: if self.mode < 2 { 2 } else { 5 },
            value: PREFIX[self.mode].into(),
        }];
        fields.extend(OPS[self.mode].iter().map(|&[c, e, _, bits, from]| {
            let (c, e, bits) = (usize::from(c), usize::from(e), u32::from(bits));
            if c == 3 {
                return Field::Header {
                    bits,
                    value: self.partition as u16,
                };
            }
            Field::State {
                byte: endpoint_byte(c, e),
                from: 16 - self.endpoint_bits(c, e) + u32::from(from),
                bits,
            }
        }));
        let bits = self.index_bits();
        fields.extend((0..16).map(|pixel| Field::State {
            byte: index_byte(0, pixel),
            from: 8 - bits,
            bits: bits - u32::from(self.anchors() >> pixel & 1),
        }));
        fields
    }

    fn layout(self) -> Layout {
        Layout::new(&self.fields(), ZERO)
    }

    /// What the two halves of each channel are, for the state a block leaves: the
    /// endpoint each field copies, and the bits it moves up by.
    fn copies(self) -> [[(usize, u32); 4]; 3] {
        std::array::from_fn(|c| {
            if !self.one_region() {
                return [(0, 0), (1, 0), (2, 0), (3, 0)];
            }
            let up = self.endpoint_bits(c, 0) - self.endpoint_bits(c, 1);
            [(0, 0), (1, 0), (0, up), (1, 0)]
        })
    }
}

/// The constant tables of BC6H.
pub(crate) struct Tables {
    wide: wide::Tables,
    #[cfg(target_arch = "x86_64")]
    avx512: avx512::Tables,
    pub(crate) dictionary: Box<[[u64; 8]; 256]>,
}

impl Tables {
    pub(crate) fn new(dictionary: Box<[[u64; 8]; 256]>) -> Tables {
        Tables {
            wide: wide::Tables::new(),
            #[cfg(target_arch = "x86_64")]
            avx512: avx512::Tables::new(),
            dictionary,
        }
    }
}

/// Rebuilds the blocks of `records` (see [`super::bcn::blocks`]), or tells the
/// first whose mode or partition the format does not define.
pub(crate) fn blocks(
    level: Level,
    records: &[[u8; 16]],
    first: usize,
    ring: &mut Ring,
    t: &Tables,
    out: &mut [u8],
) -> Result<(), usize> {
    let records = records.as_chunks().0;
    if let Some(block) = records.iter().position(|r| Control::of(r).is_none()) {
        return Err(block);
    }
    let out = &mut out.as_chunks_mut().0[..records.len()];
    match level {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: a level is only made where the CPU has its instructions.
        Level::Avx512 => unsafe { avx512::rebuild(records, first, ring.slots(), &t.avx512, out) },
        _ => level.run(wide::Blocks {
            records,
            first,
            ring,
            tables: &t.wide,
            out,
        }),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! The rebuilds against the straightforward one, field by field.

    use super::*;
    use crate::{
        format,
        rebuild::{dictionary, tests::Rng},
    };

    #[derive(Clone, Copy, Default)]
    struct State {
        endpoints: [[u16; 4]; 3],
        /// Of four bits.
        indices: [i8; 16],
    }

    fn rebuild(c: Control, [e, o]: &[[u8; 16]; 2], endpoints: &State, indices: &State) -> State {
        let mut st = State::default();
        let unzigzag = |v: u16| v >> 1 ^ 0u16.wrapping_sub(v & 1);
        let interleave = |even: u8, odd: u8| {
            (0..8).fold(0, |acc, k| {
                acc | u16::from(even >> k & 1) << (2 * k) | u16::from(odd >> k & 1) << (2 * k + 1)
            })
        };
        for ch in 0..3 {
            let codes = [
                interleave(e[2 + ch], o[2 + ch]),
                interleave(e[5 + ch], o[5 + ch]),
                e[8 + ch].into(),
                o[8 + ch].into(),
            ];
            for (end, code) in codes.into_iter().enumerate() {
                let aligned = 16 - c.endpoint_bits(ch, end);
                let sum = endpoints.endpoints[ch][end].wrapping_add(unzigzag(code) << aligned);
                st.endpoints[ch][end] = sum >> aligned << aligned;
            }
            if c.one_region() {
                let field = st.endpoints[ch][0] >> (16 - c.endpoint_bits(ch, 0));
                st.endpoints[ch][2] = field << (16 - c.endpoint_bits(ch, 1));
                st.endpoints[ch][3] = st.endpoints[ch][1];
            }
        }
        for pixel in 0..16 {
            let (row, column) = (pixel / 4, pixel % 4);
            let symbol = [e, o][column / 2][11 + row];
            let odd = (column % 2 == 0) != (row == 3);
            let code = (0..4).fold(0, |acc, k| {
                acc | (symbol >> (2 * k + u8::from(odd)) & 1) << k
            });
            let dropped = 4 - c.index_bits();
            let sum = (i32::from(indices.indices[pixel]) >> dropped) + format::unzigzag(code);
            st.indices[pixel] = ((sum << (4 + dropped)) as i8) >> 4;
        }
        st
    }

    fn pack(c: Control, st: &State) -> [u8; 16] {
        let (mut block, mut at) = (u128::from(PREFIX[c.mode]), if c.mode < 2 { 2 } else { 5 });
        let mut put = |value: u16, bits: u32| {
            block |= (u128::from(value) & ((1 << bits) - 1)) << at;
            at += bits;
        };
        for &[ch, end, _, bits, from] in OPS[c.mode] {
            let (ch, end) = (usize::from(ch), usize::from(end));
            if ch == 3 {
                put(c.partition as u16, bits.into());
            } else {
                let field = (st.endpoints[ch][end] ^ 0x8000) >> (16 - c.endpoint_bits(ch, end));
                put(field >> from, bits.into());
            }
        }
        let bits = c.index_bits();
        for (pixel, index) in st.indices.into_iter().enumerate() {
            let anchor = if c.one_region() {
                pixel == 0
            } else {
                PARTITIONS[c.partition][pixel] & 0x80 != 0
            };
            let code = (index + 8) >> (4 - bits);
            put(code as u16, bits - u32::from(anchor));
        }
        assert_eq!(at, 128);
        block.to_le_bytes()
    }

    fn entry(r: &mut Rng) -> State {
        State {
            endpoints: std::array::from_fn(|_| std::array::from_fn(|_| r.next() as u16)),
            indices: std::array::from_fn(|_| (r.next() as i8) >> 4),
        }
    }

    #[test]
    fn every_level_rebuilds_what_the_fields_say() {
        let mut r = Rng::new(6);
        for near in [false, true] {
            let entries: Vec<State> = (0..255).map(|_| entry(&mut r)).collect();
            let t = Tables::new(
                dictionary(|k| Ok(state(&entries[k].endpoints, &entries[k].indices))).unwrap(),
            );
            let mut records: Vec<[[u8; 16]; 2]> = (0..if cfg!(miri) { 500 } else { 5000 })
                .map(|_| [0, 1].map(|_| std::array::from_fn(|_| r.next() as u8)))
                .collect();
            for (k, [e, o]) in records.iter_mut().enumerate() {
                // Every mode with every partition.
                (e[15], o[15]) = ((k % MODES) as u8, (k / MODES % REGIONS) as u8);
                for lane in 0..if near { 2 } else { 0 } {
                    (e[lane], o[lane]) = (e[lane] & 3, o[lane] & 1);
                }
            }

            let mut states: Vec<State> = entries.iter().rev().copied().collect();
            let mut want = Vec::new();
            for record in &records {
                let back = |by: usize| match by {
                    0 => State::default(),
                    _ => states[states.len() - by],
                };
                let (er, xr) = format::references_of_pair(record);
                let c = Control::of(record).expect("a control");
                let st = rebuild(c, record, &back(er), &back(xr));
                want.extend(pack(c, &st));
                states.push(st);
            }
            for level in Level::all() {
                let mut ring = Ring::new();
                ring.start(&t.dictionary);
                let mut got = vec![0; want.len()];
                // In two parts: the second goes on from the ring of the first.
                let half = records.len() / 2;
                let (a, b) = got.split_at_mut(16 * half);
                let all = records.as_flattened();
                assert_eq!(blocks(level, &all[..2 * half], 0, &mut ring, &t, a), Ok(()));
                assert_eq!(
                    blocks(level, &all[2 * half..], half, &mut ring, &t, b),
                    Ok(())
                );
                let differs = got
                    .chunks(16)
                    .zip(want.chunks(16))
                    .position(|(a, b)| a != b);
                assert_eq!(differs, None, "{level:?}");
            }
        }
    }

    #[test]
    fn the_first_block_without_a_control_is_told() {
        let t = Tables::new(dictionary(|_| Ok([0; 8])).unwrap());
        for bad in [[14, 0], [0, 32], [0xFF, 0xFF]] {
            let mut records = [[0u8; 16]; 2 * 9];
            for block in [5, 7] {
                records[2 * block][15] = bad[0];
                records[2 * block + 1][15] = bad[1];
            }
            for level in Level::all() {
                let mut out = [0; 16 * 9];
                let told = blocks(level, &records, 0, &mut Ring::new(), &t, &mut out);
                assert_eq!(told, Err(5), "{level:?}");
            }
        }
    }
}
