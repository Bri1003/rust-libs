//! BC7: lane symbols to blocks.
//!
//! Sixteen lanes, two symbols (E, O) per lane and block:
//!
//! | lane | content |
//! |---|---|
//! | 0, 1 | the two references (see [`crate::format`]) |
//! | 2-5 | subset 0 endpoint residuals R, G, B, A (E = endpoint 0, O = endpoint 1) |
//! | 6-9 | subset 1 R, G, B, A; in modes 4 and 5 lanes 6, 7, 8 are rows 0-2 of the second index set |
//! | 10 | subset 2 R; in modes 4 and 5 row 3 of the second index set |
//! | 5, 9 | in the three-subset modes (0, 2): subset 2 G and B instead of alpha |
//! | 11-14 | rows 0-3 of the first index set |
//! | 15 | the control code: mode, partition, rotation, index selection |
//!
//! **State.** A block's state is its endpoints and two sets of 16 indices, each
//! value a byte aligned to the top bit. A word of it is a channel, R, G, B or A
//! after undoing the rotation: the endpoints 0 and 1 of subset 0, then those of
//! subsets 1 and 2. Two words are an index set (see [`index_byte`]).
//!
//! **Endpoints.** A field of `p` bits is `(reference >> (8 - p)) + residual`
//! modulo `2^p`, stored back shifted. `p` is the mode's width for the channel;
//! the modes with p-bits carry the p-bit as the lowest bit of red, which is one
//! bit wider, and a rotation swaps the widths of alpha and the rotated channel.
//! A subset the reference does not have is predicted from the reference's
//! subset 0: so a state holds its subset 0 again in the place of those it
//! lacks. Channels the mode lacks are zero.
//!
//! **Indices.** See [`super::pixels`]. A set the mode lacks is zero (every mode
//! but 4 and 5 has no second set).
//!
//! The block layouts are Microsoft's public BC7 format.

#[cfg(target_arch = "x86_64")]
mod avx512;
mod wide;

use super::{Ring, layout::Field, pixels::index_byte};
use crate::simd::Level;

/// Subsets per mode.
const SUBSETS: [u8; 8] = [3, 2, 3, 2, 1, 1, 1, 2];
/// Endpoint bits of R, G, B, A per mode, without p-bits.
const CHANNEL_BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0],
    [6, 6, 6, 0],
    [5, 5, 5, 0],
    [7, 7, 7, 0],
    [5, 5, 5, 6],
    [7, 7, 7, 8],
    [7, 7, 7, 7],
    [5, 5, 5, 5],
];
/// Index bits of the first and second set per mode.
const INDEX_BITS: [[u8; 2]; 8] = [
    [3, 0],
    [3, 0],
    [2, 0],
    [2, 0],
    [3, 2],
    [2, 2],
    [4, 0],
    [2, 0],
];
/// Partition bits per mode.
const PARTITION_BITS: [u8; 8] = [4, 6, 6, 6, 0, 0, 0, 6];

/// The anchor pixel of the second subset of the two-subset partitions.
const ANCHOR_2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];
/// The anchor pixel of the second subset of the three-subset partitions.
const ANCHOR_3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
/// The anchor pixel of the third subset of the three-subset partitions.
const ANCHOR_3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// What a control code selects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Control {
    pub(crate) mode: u8,
    pub(crate) partition: u8,
    pub(crate) rotation: u8,
    pub(crate) index_selection: u8,
}

impl Control {
    fn subsets(self) -> usize {
        usize::from(SUBSETS[usize::from(self.mode)])
    }

    /// The modes whose endpoints end in a p-bit.
    fn has_pbits(self) -> bool {
        matches!(self.mode, 0 | 1 | 3 | 6 | 7)
    }

    /// Bits of the state's R, G, B, A fields: the p-bit widens red, a rotation
    /// swaps alpha's width with the rotated channel's.
    fn precision(self) -> [u8; 4] {
        let mut p = CHANNEL_BITS[usize::from(self.mode)];
        if self.rotation != 0 {
            p.swap(3, usize::from(self.rotation) - 1);
        } else if self.has_pbits() {
            p[0] += 1;
        }
        p
    }

    /// The pixels whose index has no top bit stored.
    fn anchors(self) -> u16 {
        let part = usize::from(self.partition & 63);
        match self.subsets() {
            2 => 1 | 1 << ANCHOR_2[part],
            3 => 1 | 1 << ANCHOR_3A[part] | 1 << ANCHOR_3B[part],
            _ => 1,
        }
    }

    /// The control as the table file stores it: mode in bits 0-2, rotation in
    /// 3-4, index selection in 5, the subset count in 6-7, the partition above.
    fn word(self) -> u16 {
        u16::from(self.mode)
            | u16::from(self.rotation) << 3
            | u16::from(self.index_selection) << 5
            | (self.subsets() as u16) << 6
            | u16::from(self.partition) << 8
    }

    /// The control of a table file word; `None` for a word no BC7 header has.
    pub(crate) fn from_word(w: u16) -> Option<Control> {
        let c = Control {
            mode: (w & 7) as u8,
            partition: (w >> 8) as u8,
            rotation: (w >> 3 & 3) as u8,
            index_selection: (w >> 5 & 1) as u8,
        };
        let valid = c.partition >> PARTITION_BITS[usize::from(c.mode)] == 0
            && (c.rotation == 0 || matches!(c.mode, 4 | 5))
            && (c.index_selection == 0 || c.mode == 4);
        (valid && c.word() == w).then_some(c)
    }
}

/// A dictionary entry, as the table file describes it.
#[derive(Clone, Copy, Default)]
pub(crate) struct State {
    pub(crate) subsets: u8,
    /// Per subset: R0 R1 G0 G1 B0 B1 A0 A1, top-aligned.
    pub(crate) ep: [[u8; 8]; 3],
    /// Two index sets, the indices in the top bits of 4.
    pub(crate) ix: [[u8; 16]; 2],
}

impl State {
    /// The entry as a state of the ring.
    pub(crate) fn words(&self) -> [u64; 8] {
        let mut bytes = [0u8; 64];
        for ch in 0..4 {
            for subset in 0..3 {
                let from = if subset < usize::from(self.subsets) {
                    subset
                } else {
                    0
                };
                for end in 0..2 {
                    bytes[endpoint_byte(subset, ch, end)] = self.ep[from][2 * ch + end];
                }
            }
        }
        for set in 0..2 {
            for pixel in 0..16 {
                bytes[index_byte(set, pixel)] = self.ix[set][pixel] << 4;
            }
        }
        std::array::from_fn(|w| u64::from_le_bytes(std::array::from_fn(|k| bytes[8 * w + k])))
    }
}

/// The byte of a state that holds an endpoint's channel. The last two bytes of
/// a channel's word are 0.
const fn endpoint_byte(subset: usize, ch: usize, end: usize) -> usize {
    8 * ch + 2 * subset + end
}

/// A byte of every state that is 0.
const ZERO: usize = endpoint_byte(2, 0, 1) + 1;

/// The lane, from 16 for an O symbol, of the residual of an endpoint's channel.
fn endpoint_symbol(subsets: usize, subset: usize, ch: usize, end: usize) -> Option<u8> {
    let lane = match (subset, ch) {
        (0 | 1, 3) if subsets == 3 => return None,
        (0, ch) => 2 + ch,
        (1, ch) => 6 + ch,
        (2, 0) => 10,
        (2, 1) => 5,
        (2, 2) => 9,
        _ => return None,
    };
    (subset < subsets).then_some((lane + 16 * end) as u8)
}

impl Control {
    /// The bits of an endpoint's channel that its field in the block has: all
    /// but the p-bit, which red carries.
    fn stored(self, ch: usize) -> u32 {
        let p = u32::from(self.precision()[ch]);
        p - u32::from(ch == 0 && self.has_pbits())
    }

    /// The channel each stored position holds: a rotation swaps alpha with one.
    fn channel_order(self) -> [usize; 4] {
        let mut order = [0, 1, 2, 3];
        if self.rotation != 0 {
            order.swap(3, usize::from(self.rotation) - 1);
        }
        order
    }

    /// The fields of the block, in their order.
    fn fields(self) -> Vec<Field> {
        let mode = usize::from(self.mode);
        let subsets = self.subsets();
        let mut fields = vec![
            Field::Header {
                bits: u32::from(self.mode) + 1,
                value: 1 << mode,
            },
            Field::Header {
                bits: PARTITION_BITS[mode].into(),
                value: self.partition.into(),
            },
        ];
        if matches!(mode, 4 | 5) {
            fields.push(Field::Header {
                bits: 2,
                value: self.rotation.into(),
            });
        }
        if mode == 4 {
            fields.push(Field::Header {
                bits: 1,
                value: self.index_selection.into(),
            });
        }
        let ends = || (0..subsets).flat_map(|subset| [(subset, 0), (subset, 1)]);
        for ch in self.channel_order() {
            let bits = self.stored(ch);
            fields.extend(ends().map(|(subset, end)| Field::State {
                byte: endpoint_byte(subset, ch, end),
                from: 8 - bits,
                bits,
            }));
        }
        if self.has_pbits() {
            // Mode 1 has one p-bit for the two endpoints of a subset.
            let pbits = ends().filter(|&(_, end)| mode != 1 || end == 0);
            fields.extend(pbits.map(|(subset, end)| Field::State {
                byte: endpoint_byte(subset, 0, end),
                from: 7 - self.stored(0),
                bits: 1,
            }));
        }
        let sets: &[usize] = match mode {
            4 => &[1, 0],
            5 => &[0, 1],
            _ => &[0],
        };
        for &set in sets {
            let bits = u32::from(INDEX_BITS[mode][set]);
            fields.extend((0..16).map(|pixel| Field::State {
                byte: index_byte(set, pixel),
                from: 8 - bits,
                bits: bits - u32::from(self.anchors() >> pixel & 1),
            }));
        }
        fields
    }
}

/// The constant tables of BC7.
pub(crate) struct Tables {
    wide: wide::Tables,
    #[cfg(target_arch = "x86_64")]
    avx512: avx512::Tables,
    pub(crate) dictionary: Box<[[u64; 8]; 256]>,
}

/// Control codes: 5 bits of lane 15's E, then 5 of its O. The format uses the
/// first 512 at most.
const CODES: usize = 1024;

impl Tables {
    /// The tables of the controls of the table file, `None` for a code it does
    /// not use.
    pub(crate) fn new(
        mut controls: Vec<Option<Control>>,
        dictionary: Box<[[u64; 8]; 256]>,
    ) -> Tables {
        controls.resize(CODES, None);
        Tables {
            wide: wide::Tables::new(&controls),
            #[cfg(target_arch = "x86_64")]
            avx512: avx512::Tables::new(&controls),
            dictionary,
        }
    }
}

/// The tables of the codes, and of the 18 kinds of blocks there are when the
/// partition does not count: `code` gets the index of its kind.
fn by_kind<K, C>(
    controls: &[Option<Control>],
    kind: impl Fn(Control) -> K,
    code: impl Fn(Control, u16) -> C,
    undefined: impl Fn() -> C,
) -> (Vec<K>, Box<[C; CODES]>) {
    // An undefined code names the first kind.
    let mut seen = vec![Control::default()];
    let mut kinds = vec![kind(Control::default())];
    let mut codes = Vec::with_capacity(CODES);
    for c in controls {
        codes.push(match *c {
            None => undefined(),
            Some(c) => {
                let any = Control { partition: 0, ..c };
                let at = seen.iter().position(|&k| k == any).unwrap_or_else(|| {
                    seen.push(any);
                    kinds.push(kind(any));
                    seen.len() - 1
                });
                code(c, at as u16)
            }
        });
    }
    (kinds, codes.try_into().ok().expect("every code"))
}

/// The control code of a block.
#[inline(always)]
fn control_code([e, o]: &[[u8; 16]; 2]) -> usize {
    usize::from(o[15] & 31) << 5 | usize::from(e[15] & 31)
}

/// Rebuilds the blocks of `records` (see [`super::bcn::rebuild`]), or tells
/// the first whose control the format does not define.
pub(crate) fn blocks(
    level: Level,
    records: &[[u8; 16]],
    first: usize,
    ring: &mut Ring,
    t: &Tables,
    out: &mut [u8],
) -> Result<(), usize> {
    let records = records.as_chunks().0;
    let out = &mut out.as_chunks_mut().0[..records.len()];
    let undefined = match level {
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
    };
    if undefined {
        let of = |r: &[[u8; 16]; 2]| !t.wide.defines(control_code(r));
        return Err(records
            .iter()
            .position(of)
            .expect("a block without control"));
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

    const INDEX_LANES: [[usize; 4]; 2] = [[11, 12, 13, 14], [6, 7, 8, 10]];

    /// The value `reference` plus the residual `code` in a field of `bits` bits at
    /// the top of eight.
    fn predicted(reference: u8, code: u8, bits: u32) -> u8 {
        let residual = (format::unzigzag(code) << (8 - bits)) as u8;
        (reference & !0 << (8 - bits)).wrapping_add(residual)
    }

    fn rebuild(c: Control, record: &[[u8; 16]; 2], endpoints: &State, indices: &State) -> State {
        let subsets = c.subsets();
        let mut st = State {
            subsets: subsets as u8,
            ..State::default()
        };
        for subset in 0..subsets {
            let from = if subset < endpoints.subsets.into() {
                subset
            } else {
                0
            };
            for (ch, p) in c.precision().into_iter().enumerate().filter(|f| f.1 != 0) {
                for (end, element) in record.iter().enumerate() {
                    let at = 2 * ch + end;
                    let code = match (subset, ch) {
                        (0 | 1, 3) if subsets == 3 => 0,
                        (2, ch) => element[[10, 5, 9][ch]],
                        _ => element[2 + 4 * subset + ch],
                    };
                    st.ep[subset][at] = predicted(endpoints.ep[from][at], code, p.into());
                }
            }
        }
        for (set, bits) in INDEX_BITS[usize::from(c.mode)].into_iter().enumerate() {
            for pixel in (0..16).filter(|_| bits != 0) {
                let (row, column) = (pixel / 4, pixel % 4);
                let symbol = record[column / 2][INDEX_LANES[set][row]];
                let odd = (column % 2 == 0) != (row == 3);
                let code = (0..4).fold(0, |acc, k| {
                    acc | (symbol >> (2 * k + u8::from(odd)) & 1) << k
                });
                let reference = indices.ix[set][pixel] << 4;
                st.ix[set][pixel] = predicted(reference, code, bits.into()) >> 4;
            }
        }
        st
    }

    fn pack(c: Control, st: &State) -> [u8; 16] {
        let mode = usize::from(c.mode);
        let (mut block, mut at) = (0u128, 0);
        let mut put = |value: u8, bits: u8| {
            block |= (u128::from(value) & ((1 << bits) - 1)) << at;
            at += u32::from(bits);
        };
        put(1 << mode, c.mode + 1);
        put(c.partition, PARTITION_BITS[mode]);
        if matches!(mode, 4 | 5) {
            put(c.rotation, 2);
        }
        if mode == 4 {
            put(c.index_selection, 1);
        }
        let precision = c.precision();
        let ends: Vec<(usize, usize)> = (0..c.subsets()).flat_map(|s| [(s, 0), (s, 1)]).collect();
        for ch in c.channel_order() {
            let p_bit = u8::from(ch == 0 && c.has_pbits());
            let bits = precision[ch] - p_bit;
            for &(subset, end) in ends.iter().filter(|_| bits != 0) {
                put(st.ep[subset][2 * ch + end] >> (8 - bits), bits);
            }
        }
        for &(subset, end) in ends.iter().filter(|_| c.has_pbits()) {
            // Mode 1 has one for the two ends.
            if mode != 1 || end == 0 {
                put(st.ep[subset][end] >> (8 - precision[0]), 1);
            }
        }
        let sets = if mode == 4 { [1, 0] } else { [0, 1] };
        for set in sets {
            let anchors = if set == 0 { c.anchors() } else { 1 };
            let bits = INDEX_BITS[mode][set];
            for pixel in (0..16).filter(|_| bits != 0) {
                let anchor = (anchors >> pixel & 1) as u8;
                put(st.ix[set][pixel] >> (4 - bits), bits - anchor);
            }
        }
        assert_eq!(at, 128);
        block.to_le_bytes()
    }

    /// Every control a BC7 header can hold.
    fn controls() -> Vec<Option<Control>> {
        let controls: Vec<_> = (0..=u16::MAX)
            .filter_map(Control::from_word)
            .map(Some)
            .collect();
        assert_eq!(controls.len(), 285);
        controls
    }

    fn entry(r: &mut Rng) -> State {
        State {
            subsets: 1 + r.next() as u8 % 3,
            ep: std::array::from_fn(|_| std::array::from_fn(|_| r.next() as u8)),
            ix: std::array::from_fn(|_| std::array::from_fn(|_| r.next() as u8 & 0xF)),
        }
    }

    #[test]
    fn every_level_rebuilds_what_the_fields_say() {
        let controls = controls();
        let mut r = Rng::new(7);
        for near in [false, true] {
            let entries: Vec<State> = (0..255).map(|_| entry(&mut r)).collect();
            let t = Tables::new(
                controls.clone(),
                dictionary(|k| Ok(entries[k].words())).unwrap(),
            );
            let mut records: Vec<[[u8; 16]; 2]> = (0..if cfg!(miri) { 300 } else { 5000 })
                .map(|_| [0, 1].map(|_| std::array::from_fn(|_| r.next() as u8)))
                .collect();
            for [e, o] in &mut records {
                let code = r.next() as usize % controls.len();
                (e[15], o[15]) = ((code & 31) as u8, (code >> 5) as u8);
                for lane in 0..if near { 2 } else { 0 } {
                    (e[lane], o[lane]) = (e[lane] & 3, o[lane] & 1);
                }
            }

            let mut states: Vec<State> = entries.iter().rev().copied().collect();
            let mut want = Vec::new();
            for record in &records {
                let back = |by: usize| match by {
                    0 => State {
                        subsets: 3,
                        ..State::default()
                    },
                    _ => states[states.len() - by],
                };
                let (er, xr) = format::references_of_pair(record);
                let c = controls[control_code(record)].expect("a control");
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
        let t = Tables::new(controls(), dictionary(|_| Ok([0; 8])).unwrap());
        let mut records = [[0u8; 16]; 2 * 9];
        for block in [5, 7] {
            records[2 * block + 1][15] = 31;
        }
        for level in Level::all() {
            let mut out = [0; 16 * 9];
            let told = blocks(level, &records, 0, &mut Ring::new(), &t, &mut out);
            assert_eq!(told, Err(5), "{level:?}");
        }
    }
}
