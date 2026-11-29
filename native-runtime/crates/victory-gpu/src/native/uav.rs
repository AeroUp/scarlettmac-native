//! `ClearUnorderedAccessViewUint` / `...Float`: the value every element (or texel) of the view
//! takes, as the bytes the backend repeats on the GPU.
//!
//! D3D12's clear value is four unsigned or four float components; an element of the view holds as
//! many of them as its format has, converted to that format. The backend is handed the resulting
//! bytes (at most 16: the widest element the conhost has) and a byte pattern, so it needs no
//! per-format code of its own.
//!
//! shortcut: the packed formats whose conversion D3D12 leaves to hardware rounding are rounded
//! here to the nearest value; a format the host does not know is skipped by the caller rather than
//! written wrongly.

use victory_backend::resources::Format;

/// The bytes one element of `format` takes from a clear value, and their count: `None` for a
/// format no clear writes (a depth or block-compressed one, or one the host does not know).
pub fn texel(format: Format, values: [u32; 4], float: bool) -> Option<([u8; 16], usize)> {
    let (n, kind) = components(format)?;
    let mut bytes = [0u8; 16];
    if kind == Kind::Packed {
        let word = match format {
            Format::Rgb10a2Uint => pack10a2(
                [0, 1, 2].map(|i| uint(values, i, float)),
                uint(values, 3, float),
            ),
            Format::Rgb10a2Unorm => pack10a2(
                [0, 1, 2].map(|i| unorm(value(values, i, float), 1023)),
                unorm(value(values, 3, float), 3),
            ),
            // The one packed format left: three unsigned floats of 11, 11 and 10 bits.
            _ => pack11_11_10([0, 1, 2].map(|i| value(values, i, float))),
        };
        bytes[..4].copy_from_slice(&word.to_le_bytes());
        return Some((bytes, 4));
    }
    for i in 0..n.min(4) {
        let at = i * kind.width();
        kind.write(&mut bytes[at..at + kind.width()], value(values, i, float), uint(values, i, float));
    }
    Some((bytes, n.min(4) * kind.width()))
}

/// The element of a raw or structured buffer view of `stride` bytes (`4` for a raw view): the four
/// components as 32-bit words, as many as fit, the rest of the element zero. `None` for an element
/// wider than the pattern the host writes (over 16 bytes), which it leaves as it is.
pub fn words(stride: usize, values: [u32; 4]) -> Option<([u8; 16], usize)> {
    if stride < 4 || stride > 16 || !stride.is_multiple_of(4) {
        return None;
    }
    let mut bytes = [0u8; 16];
    for (i, chunk) in bytes.chunks_exact_mut(4).take(stride / 4).enumerate() {
        chunk.copy_from_slice(&values[i].to_le_bytes());
    }
    Some((bytes, stride))
}

/// How a format's components are stored.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// 32- and 16-bit floats.
    F32,
    F16,
    /// Unsigned integers, truncated.
    U32,
    U16,
    U8,
    /// Normalized, rounded and clamped to `[0, 1]` or `[-1, 1]`.
    Unorm16,
    Unorm8,
    Snorm16,
    Snorm8,
    /// The whole element is one 32-bit word of packed components.
    Packed,
}

impl Kind {
    /// Bytes one component takes.
    fn width(self) -> usize {
        match self {
            Kind::F32 | Kind::U32 => 4,
            Kind::F16 | Kind::U16 | Kind::Unorm16 | Kind::Snorm16 => 2,
            Kind::Unorm8 | Kind::Snorm8 | Kind::U8 => 1,
            Kind::Packed => 4,
        }
    }

    fn write(self, out: &mut [u8], value: f32, uint: u32) {
        match self {
            Kind::F32 => out.copy_from_slice(&value.to_le_bytes()),
            Kind::F16 => out.copy_from_slice(&crate::half::f32_to_half(value).to_le_bytes()),
            Kind::U32 => out.copy_from_slice(&uint.to_le_bytes()),
            Kind::U16 => out.copy_from_slice(&(uint as u16).to_le_bytes()),
            Kind::U8 => out[0] = uint as u8,
            Kind::Unorm16 => out.copy_from_slice(&unorm(value, u16::MAX as u32).to_le_bytes()),
            Kind::Snorm16 => out.copy_from_slice(&snorm(value, i16::MAX as i32).to_le_bytes()),
            Kind::Unorm8 => out[0] = unorm(value, u8::MAX as u32) as u8,
            Kind::Snorm8 => out[0] = snorm(value, i8::MAX as i32) as i8 as u8,
            Kind::Packed => {}
        }
    }
}

/// Component `i` of `values` as a float: the words are floats for a float clear and unsigned
/// integers for a uint one, whichever way the format stores them.
fn value(values: [u32; 4], i: usize, float: bool) -> f32 {
    let word = values[i];
    if float {
        f32::from_bits(word)
    } else {
        word as f32
    }
}

/// Component `i` of `values` as an unsigned integer.
fn uint(values: [u32; 4], i: usize, float: bool) -> u32 {
    let word = values[i];
    if float {
        f32::from_bits(word) as u32
    } else {
        word
    }
}

/// `value` as an unsigned normalized integer of `max` steps.
fn unorm(value: f32, max: u32) -> u32 {
    (value.clamp(0.0, 1.0) * max as f32).round() as u32
}

/// `value` as a signed normalized integer of `max` steps.
fn snorm(value: f32, max: i32) -> i16 {
    (value.clamp(-1.0, 1.0) * max as f32).round() as i32 as i16
}

/// `R10G10B10A2`, unsigned.
fn pack10a2(rgb: [u32; 3], a: u32) -> u32 {
    let [r, g, b] = rgb;
    (r & 0x3ff) | (g & 0x3ff) << 10 | (b & 0x3ff) << 20 | (a & 3) << 30
}

/// `R11G11B10` of unsigned floats: `value` rounded to the nearest 6 (10-bit) or 5 (11-bit) bit
/// mantissa, negative values and NaN as zero and the largest as everything set.
fn pack11_11_10(v: [f32; 3]) -> u32 {
    unsigned_float(v[0], 6) | unsigned_float(v[1], 6) << 11 | unsigned_float(v[2], 5) << 22
}

/// `value` as an unsigned float of 5 exponent bits (`bias` 15) and `mantissa` mantissa bits.
fn unsigned_float(value: f32, mantissa: u32) -> u32 {
    let bias = 15i32;
    let bits = value.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x7f_ffff;
    // Negative, zero and subnormal values of the format's size are zero; NaN and infinity are the
    // largest value it holds.
    if value.is_nan() {
        return (31 << mantissa) | ((1 << mantissa) - 1);
    }
    if value <= 0.0 || exp == 0 {
        return 0;
    }
    let shift = 23 - mantissa;
    let mut e = exp - 127 + bias;
    let mut m = man >> shift;
    // Round to nearest, ties away from zero.
    if man & ((1 << shift) - 1) >= (1 << (shift - 1)) {
        m += 1;
        if m >> mantissa != 0 {
            m = 0;
            e += 1;
        }
    }
    if e <= 0 {
        return 0;
    }
    if e >= 31 {
        return (31 << mantissa) | ((1 << mantissa) - 1);
    }
    (e as u32) << mantissa | m
}

/// Component count and kind of a format's element, for the formats a clear writes.
fn components(format: Format) -> Option<(usize, Kind)> {
    use Format::*;
    Some(match format {
        Rgba32Float => (4, Kind::F32),
        Rg32Float => (2, Kind::F32),
        R32Float => (1, Kind::F32),
        Rgba16Float => (4, Kind::F16),
        Rg16Float => (2, Kind::F16),
        R16Float => (1, Kind::F16),
        Rgba32Uint => (4, Kind::U32),
        Rg32Uint => (2, Kind::U32),
        R32Uint => (1, Kind::U32),
        Rgba16Uint => (4, Kind::U16),
        Rg16Uint => (2, Kind::U16),
        R16Uint => (1, Kind::U16),
        Rgba8Uint => (4, Kind::U8),
        Rg8Uint => (2, Kind::U8),
        R8Uint => (1, Kind::U8),
        Rgba8Unorm | Rgba8UnormSrgb => (4, Kind::Unorm8),
        Rg8Unorm => (2, Kind::Unorm8),
        R8Unorm => (1, Kind::Unorm8),
        Rgba16Unorm => (4, Kind::Unorm16),
        Rg16Unorm => (2, Kind::Unorm16),
        R16Unorm => (1, Kind::Unorm16),
        Rgba8Snorm => (4, Kind::Snorm8),
        Rg8Snorm => (2, Kind::Snorm8),
        R8Snorm => (1, Kind::Snorm8),
        Rgba16Snorm => (4, Kind::Snorm16),
        Rg16Snorm => (2, Kind::Snorm16),
        R16Snorm => (1, Kind::Snorm16),
        Rgb10a2Unorm | Rgb10a2Uint => (4, Kind::Packed),
        Rg11b10Float => (3, Kind::Packed),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::{texel, words};
    use crate::descriptor::View;
    use crate::native::descriptors::{Res, UavClear, uav_clear};
    use std::collections::HashMap;
    use victory_backend::resources::Format;

    /// The view the title made at a handle decides what a clear writes: a buffer's bytes and
    /// element, or a texture's format, level and layers.
    #[test]
    fn a_views_description_says_what_its_clear_writes() {
        let mut resources: HashMap<usize, Res<()>> = HashMap::new();
        resources.insert(0x1234, Res::Buffer(0x10_0000, 256));
        resources.insert(0x5678, Res::Texture(()));
        let mut d = [0u32; 10];
        (d[0], d[1], d[4]) = (42, 1, 64); // R32_UINT, a buffer of 64 elements
        assert_eq!(
            uav_clear(&View::Unordered(0x1234, 0, Some(d)), [7, 0, 0, 0], false, &resources),
            Ok(UavClear::Buffer {
                addr: 0x10_0000,
                len: 256,
                texel: [7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                size: 4,
            })
        );
        let mut d = [0u32; 10];
        (d[0], d[1], d[2], d[3], d[4]) = (10, 5, 1, 2, 1); // RGBA16F, 2D array, level 1, layer 2
        assert_eq!(
            uav_clear(&View::Unordered(0x5678, 0, Some(d)), [0; 4], true, &resources),
            Ok(UavClear::Texture {
                resource: 0x5678,
                format: Some(Format::Rgba16Float),
                mip: 1,
                slices: Some((2, 1)),
            })
        );
        assert!(
            uav_clear(&View::Sampler([0; 13]), [0; 4], true, &resources).is_err(),
            "not a view of anything a clear writes"
        );
    }

    fn f(values: [f32; 4]) -> [u32; 4] {
        values.map(f32::to_bits)
    }

    /// `ClearUnorderedAccessViewFloat` on `R11G11B10_FLOAT` (the title's 11-10-10 views) writes
    /// the three components packed, the fourth dropped.
    #[test]
    fn the_packed_float_format_takes_three_components() {
        let (bytes, size) = texel(Format::Rg11b10Float, f([1.0, 2.0, 3.0, 4.0]), true).unwrap();
        assert_eq!(size, 4);
        let word = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        // 1.0: exponent 15, mantissa 0; 2.0: exponent 16; 3.0: exponent 16, mantissa 0x20000.
        assert_eq!(word & 0x7ff, 15 << 6);
        assert_eq!(word >> 11 & 0x7ff, 16 << 6);
        assert_eq!(word >> 22 & 0x3ff, (16 << 5) | (1 << 4));
        assert_eq!(texel(Format::Rg11b10Float, f([0.0; 4]), true).unwrap().0[..4], [0; 4]);
        // A negative component has no unsigned float value: zero.
        assert_eq!(texel(Format::Rg11b10Float, f([-1.0; 4]), true).unwrap().0[..4], [0; 4]);
    }

    /// A 16-bit float format takes four halves; a uint format four words.
    #[test]
    fn the_wide_and_integer_formats_take_their_own_bytes() {
        let (bytes, size) = texel(Format::Rgba16Float, f([1.0, 2.0, 3.0, 4.0]), true).unwrap();
        assert_eq!(size, 8);
        assert_eq!(bytes[..8], [0x00, 0x3c, 0x00, 0x40, 0x00, 0x42, 0x00, 0x44]);
        let (bytes, size) = texel(Format::R32Uint, [0xdead_beef, 0, 0, 0], false).unwrap();
        assert_eq!((size, bytes[..4].to_vec()), (4, vec![0xef, 0xbe, 0xad, 0xde]));
        let (bytes, size) = texel(Format::Rgba8Unorm, f([1.0, 0.5, 0.0, 1.0]), true).unwrap();
        assert_eq!((size, bytes[..4].to_vec()), (4, vec![255, 128, 0, 255]));
        // The all-zero clear of the title's colour views.
        assert_eq!(texel(Format::Rgba8Unorm, [0; 4], true).unwrap(), ([0; 16], 4));
    }

    /// A clear value a format cannot hold is refused rather than written.
    #[test]
    fn a_format_no_clear_writes_is_refused() {
        assert!(texel(Format::Bc7, [0; 4], true).is_none());
        assert!(texel(Format::D32Float, [0; 4], true).is_none());
        assert!(texel(Format::Rgb9e5Float, [0; 4], true).is_none());
    }

    /// A raw or structured buffer takes the components as words, as many as its element holds.
    #[test]
    fn a_structured_element_takes_whole_words() {
        let (bytes, size) = words(8, [1, 2, 3, 4]).unwrap();
        assert_eq!((size, bytes[..8].to_vec()), (8, vec![1, 0, 0, 0, 2, 0, 0, 0]));
        let (bytes, size) = words(4, [7, 8, 9, 10]).unwrap();
        assert_eq!((size, bytes[..4].to_vec()), (4, vec![7, 0, 0, 0]));
        assert!(words(20, [0; 4]).is_none(), "wider than the host's pattern");
        assert!(words(0, [0; 4]).is_none());
    }
}
