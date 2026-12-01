//! The title's descriptors, decoded for a native backend.
//!
//! A title writes a view with `CreateShaderResourceView` and friends; `descriptor::record` keeps the
//! description (in the host's layout, as words) and leaves `[tag, index, generation]` in the 32-byte
//! (16 for samplers) slot, so that titles that copy slots as bytes move whole descriptors. The D3D12
//! host builds its views from those records (`descriptor::host`); this module reads the same records
//! and gives the backend's `write_*` calls what they need. Placed views identify a texture by its title address
//! and resource description.

use crate::descriptor::View;
use std::collections::HashMap;
use victory_backend::resources::{Address, BorderColor, Compare, Filter, Format, SamplerDesc};

/// A registered resource: title address and size for buffers, the native texture for images.
pub(super) enum Res<T> {
    Buffer(u64, u64),
    Texture(T),
}

/// What a heap entry holds, in backend terms.
#[derive(Debug, Clone, PartialEq)]
pub enum Decoded {
    /// A raw buffer SRV, UAV or CBV: `size` bytes at title address `addr`.
    Buffer {
        addr: u64,
        size: u32,
    },
    /// A texture SRV or UAV of a registered resource: optional `(first, count)` mip and array-slice
    /// ranges and an optional format override. A count of `u32::MAX` includes every remaining mip
    /// or slice; the backend clips it to the texture. With no mip, slice, or format override, bind
    /// the original texture, including every mip and slice.
    Image {
        resource: usize,
        mips: Option<(u32, u32)>,
        slices: Option<(u32, u32)>,
        format: Option<Format>,
        /// A cube view (or an array of cubes): its slices are seen as faces, six to a cube.
        cube: bool,
    },
    Sampler {
        desc: SamplerDesc,
        lod_bias: f32,
    },
}

/// SRV and UAV `ViewDimension` of a buffer.
const BUFFER: u32 = 1;
/// SRV `ViewDimension` of `Texture2D`; UAV's numbering is the same up to 3D.
const TEXTURE_2D: u32 = 4;
const TEXTURE_2D_ARRAY: u32 = 5;
/// SRV `ViewDimension` of `TextureCube` and `TextureCubeArray`.
const TEXTURE_CUBE: u32 = 9;
const TEXTURE_CUBE_ARRAY: u32 = 10;
const FLAG_RAW: u32 = 1;

/// Bytes per element of a buffer view and the range it covers from `base`. `bound` is the
/// registered resource's size: the console lets a view run past its allocation (the GPU drops
/// the accesses out of bounds), while the native host's zero-copy view would let them write title
/// memory the resource does not own, so the view is cut at the resource, as the D3D12 host
/// refuses one that is not wholly inside its copy (`descriptor::host::in_buffer`). Placed views
/// have no resource object, so they have no bound here.
fn buffer_view(
    base: u64,
    format: u32,
    stride: u32,
    flags: u32,
    first: u64,
    count: u32,
    bound: Option<u64>,
) -> Option<(u64, u32)> {
    let element = if stride > 0 {
        u64::from(stride)
    } else if flags & FLAG_RAW != 0 {
        4
    } else {
        crate::resource::element(crate::resource::pc_format(format))?.0
    };
    let start = first.checked_mul(element)?;
    let mut size = u64::from(count).checked_mul(element)?.min(u64::from(u32::MAX));
    if let Some(bound) = bound {
        // A view wholly past the resource is empty rather than undecodable: an empty view is
        // mirrored as the null view, where `None` would leave whatever the entry showed before.
        size = size.min(bound.saturating_sub(start));
    }
    Some((base.checked_add(start)?, size as u32))
}

/// The DXGI formats of textures the native host knows.
pub fn format(dxgi: u32) -> Option<Format> {
    Some(match crate::resource::pc_format(dxgi) {
        28 | 27 => Format::Rgba8Unorm,
        39 => Format::R32Float,
        29 => Format::Rgba8UnormSrgb,
        87 => Format::Bgra8Unorm,
        91 => Format::Bgra8UnormSrgb,
        10 => Format::Rgba16Float,
        // R32_FLOAT (41), plus the depth-plane shader views R32_FLOAT_X8X24_TYPELESS (21, and
        // console 119 via `pc_format`) and R24_UNORM_X8_TYPELESS (46).
        41 | 21 | 46 => Format::R32Float,
        40 => Format::D32Float,
        // D32_FLOAT_S8X24_UINT (19, 20) and the console's variant (44, 45).
        19 | 20 | 44 | 45 => Format::D32FloatS8,
        // The stencil-plane shader views X32_TYPELESS_G8X24_UINT (22, and console 120
        // `X16_TYPELESS_G8_UINT` via `pc_format`) and X24_TYPELESS_G8_UINT (47): views of the
        // host's D32FloatS8 texture, never textures of their own (`TextureInfo::desc`).
        22 | 47 => Format::X32Stencil8,
        71 => Format::Bc1,
        74 => Format::Bc2,
        77 => Format::Bc3,
        80 => Format::Bc4,
        83 => Format::Bc5,
        95 => Format::Bc6h,
        96 => Format::Bc6hSigned,
        98 => Format::Bc7,
        61 => Format::R8Unorm,
        65 => Format::A8Unorm,
        56 => Format::R16Unorm,
        2 => Format::Rgba32Float,
        16 => Format::Rg32Float,
        24 => Format::Rgb10a2Unorm,
        26 => Format::Rg11b10Float,
        30 => Format::Rgba8Uint,
        34 => Format::Rg16Float,
        35 => Format::Rg16Unorm,
        42 => Format::R32Uint,
        62 => Format::R8Uint,
        67 => Format::Rgb9e5Float,
        99 => Format::Bc7Srgb,
        3 => Format::Rgba32Uint,
        11 => Format::Rgba16Unorm,
        13 => Format::Rgba16Snorm,
        17 => Format::Rg32Uint,
        36 => Format::Rg16Uint,
        49 => Format::Rg8Unorm,
        50 => Format::Rg8Uint,
        51 => Format::Rg8Snorm,
        54 => Format::R16Float,
        // R16_TYPELESS: a depth target when the texture is one (`TextureInfo::desc`).
        53 => Format::R16Unorm,
        57 => Format::R16Uint,
        55 => Format::D16Unorm,
        72 => Format::Bc1Srgb,
        78 => Format::Bc3Srgb,
        86 => Format::Bgr5a1Unorm,
        // B4G4R4A4: its title bytes are converted at upload (`textures::to_host`).
        115 => Format::Abgr4Unorm,
        _ => return None,
    })
}

/// The view-stride table's dword for `view` (`victory_shader::emit`, "Buffer views at computed
/// heap indices"; what `descriptor::host::view_stride` and `view_kind` give the D3D12 host): a
/// buffer view's element size in bytes (its structure stride, 4 for a raw view or a constant
/// buffer, else its format's element size; at least 1), with `VIEW_INTEGER` (and `VIEW_SIGNED`)
/// for a typed view of an integer format. 0 for anything [`decode`] makes no buffer of: a shader
/// that takes a buffer at a heap index it computes reads the null view there.
pub(super) fn stride_word<T>(view: &View, resources: &HashMap<usize, Res<T>>) -> u32 {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS};
    let buffer = |r: &usize| matches!(resources.get(r), Some(Res::Buffer(..)));
    let (format, stride, flags) = match view {
        View::Constant(..) => return 4,
        View::Shader(r, Some(d)) if d[1] == BUFFER && buffer(r) => (d[0], d[7], d[8]),
        View::Unordered(r, _, Some(d)) if d[1] == BUFFER && buffer(r) => (d[0], d[5], d[8]),
        View::Placed(true, res, d) if res[0] == BUFFER => (d[0], d[5], d[8]),
        View::Placed(false, res, d) if res[0] == BUFFER => (d[0], d[7], d[8]),
        // A whole buffer: raw.
        View::Shader(r, None) | View::Unordered(r, _, None) if buffer(r) => return 4,
        _ => return 0,
    };
    if stride > 0 {
        return stride & VIEW_STRIDE_BITS;
    }
    if flags & FLAG_RAW != 0 {
        return 4;
    }
    let format = crate::resource::pc_format(format);
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes).max(1) as u32;
    // `UINT` and `SINT` formats (the D3D12 host's `integer_format`).
    let kind = match format {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    };
    element | kind
}

/// Whether cube views are cubes on the host (on; `VICTORY_CUBE_VIEWS=0` binds their faces as the
/// 2D array, as before, for an A/B).
fn cube_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_CUBE_VIEWS").map_or(true, |v| v.trim() != "0"))
}

/// Object and placed views have the same SRV/UAV union layout.
fn texture_view(resource: usize, unordered: bool, d: &[u32]) -> Option<Decoded> {
    let (mips, layers) = if unordered {
        ((d[2], 1), (d[3], d[4]))
    } else {
        ((d[4], d[5]), (d[6], d[7]))
    };
    let format = format(d[0]);
    // A cube view: six faces from slice 0, or (an array of cubes) the six from its first face.
    // Shaders sample it by direction, so the host view must be a cube too. The translator declares
    // every cube image a `TextureCube` and leaves out a cube array's slice (`cube_direction`), so
    // an array of cubes is shown as its first cube: a cube-array view where the program declares a
    // cube is a type Metal does not promise to sample.
    let cube = !unordered && matches!(d[1], TEXTURE_CUBE | TEXTURE_CUBE_ARRAY) && cube_views();
    let slices = if d[1] == TEXTURE_2D_ARRAY || cube {
        let layers = match d[1] {
            TEXTURE_CUBE => (0, 6),
            TEXTURE_CUBE_ARRAY => (layers.0, if layers.1 == 0 { 0 } else { 6 }),
            _ => layers,
        };
        // An empty or unrepresentable array view must not fall back to the whole texture.
        if layers.1 == 0 || mips.1 == 0 || format.is_none() {
            return None;
        }
        Some(layers)
    } else {
        None
    };
    Some(Decoded::Image {
        resource,
        mips: Some(mips),
        slices,
        format,
        cube,
    })
}

pub(super) fn decode<T>(view: &View, resources: &HashMap<usize, Res<T>>) -> Option<Decoded> {
    let buffer_base = |r: &usize| match resources.get(r)? {
        Res::Buffer(addr, len) => Some((*addr, *len)),
        Res::Texture(_) => None,
    };
    match view {
        View::Constant(addr, size) => Some(Decoded::Buffer {
            addr: *addr,
            size: *size,
        }),
        // SRV words: format, dimension, mapping, pad, then the union (buffer: first element (8
        // bytes), count, stride, flags; 2D: first mip, mip count).
        View::Shader(r, Some(d)) if d[1] == BUFFER => {
            let (base, len) = buffer_base(r)?;
            let first = u64::from(d[4]) | u64::from(d[5]) << 32;
            let (addr, size) = buffer_view(base, d[0], d[7], d[8], first, d[6], Some(len))?;
            Some(Decoded::Buffer { addr, size })
        }
        // UAV words: format, dimension, then the union (buffer: first element (8 bytes), count,
        // stride, counter offset (8 bytes), flags; 2D: mip slice, plane).
        View::Unordered(r, _, Some(d)) if d[1] == BUFFER => {
            let (base, len) = buffer_base(r)?;
            let first = u64::from(d[2]) | u64::from(d[3]) << 32;
            let (addr, size) = buffer_view(base, d[0], d[5], d[8], first, d[4], Some(len))?;
            Some(Decoded::Buffer { addr, size })
        }
        View::Placed(unordered, res, d) if res[0] == BUFFER => {
            let base = u64::from(d[10]) | u64::from(d[11]) << 32;
            let w: &[u32] = &d[..10];
            if *unordered {
                let first = u64::from(w[2]) | u64::from(w[3]) << 32;
                let (addr, size) = buffer_view(base, w[0], w[5], w[8], first, w[4], None)?;
                Some(Decoded::Buffer { addr, size })
            } else {
                let first = u64::from(w[4]) | u64::from(w[5]) << 32;
                let (addr, size) = buffer_view(base, w[0], w[7], w[8], first, w[6], None)?;
                Some(Decoded::Buffer { addr, size })
            }
        }
        // A texture the title placed in its own memory: named by address and description.
        View::Placed(unordered, res, d) if res[0] > BUFFER => {
            let base = u64::from(d[10]) | u64::from(d[11]) << 32;
            texture_view(super::textures::placed_key(base, res), *unordered, d)
        }
        View::Shader(r, None) | View::Unordered(r, _, None) => match *resources.get(r)? {
            Res::Buffer(addr, size) => Some(Decoded::Buffer {
                addr,
                size: size.min(u64::from(u32::MAX)) as u32,
            }),
            Res::Texture(_) if matches!(view, View::Shader(..)) => Some(Decoded::Image {
                resource: *r,
                mips: None,
                slices: None,
                format: None,
                cube: false,
            }),
            Res::Texture(_) => None,
        },
        View::Shader(r, Some(d)) if matches!(d[1], TEXTURE_2D | TEXTURE_2D_ARRAY | TEXTURE_CUBE | TEXTURE_CUBE_ARRAY) => {
            texture_view(*r, false, d)
        }
        View::Unordered(r, _, Some(d)) if matches!(d[1], TEXTURE_2D | TEXTURE_2D_ARRAY) => {
            texture_view(*r, true, d)
        }
        View::Shader(r, Some(d)) | View::Unordered(r, _, Some(d)) => Some(Decoded::Image {
            resource: *r,
            mips: None,
            slices: None,
            format: format(d[0]),
            cube: false,
        }),
        View::ConsoleSampler(w) => Some(sampler(&crate::sampler::console_fields(w))),
        // shortcut: the plain D3D12 sampler description (13 words) is not decoded; titles on this
        // console use `CreateSamplerX`.
        View::Sampler(_) | View::Placed(..) => None,
    }
}

fn sampler(f: &crate::sampler::Fields) -> Decoded {
    // `VICTORY_TRACE_SAMPLED`: the first distinct heap samplers by the fields the host's sampler
    // does not carry (mip filter, LOD range) and those it does (anisotropy, bias).
    #[cfg(target_os = "macos")]
    if super::sampled_trace::enabled() {
        use std::sync::Mutex;
        type Key = (u32, u32, u32, u32, u32, u32);
        static SEEN: Mutex<Vec<Key>> = Mutex::new(Vec::new());
        let key: Key = (f.min, f.mag, f.mip, f.min_lod.to_bits(), f.max_lod.to_bits(), f.anisotropy);
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() < 48 && !seen.contains(&key) {
            seen.push(key);
            tracing::info!(
                filter = format!("{}/{}/{}", f.min, f.mag, f.mip),
                min_lod = f.min_lod,
                max_lod = f.max_lod,
                bias = f.bias,
                anisotropy = f.anisotropy,
                address = ?f.address,
                "sampled textures: a heap sampler the host makes (its LOD range is not applied)"
            );
        }
    }
    let linear = |v: u32| {
        if v == 1 || v == 3 {
            Filter::Linear
        } else {
            Filter::Nearest
        }
    };
    let aniso = f.mag >= 2 || f.min >= 2;
    // Metal has three fixed border colors. Keep the existing edge clamp for other colors.
    let border_color = if f.address.contains(&4) {
        match f.border {
            [0.0, 0.0, 0.0, 0.0] => Some(BorderColor::TransparentBlack),
            [0.0, 0.0, 0.0, 1.0] => Some(BorderColor::OpaqueBlack),
            [1.0, 1.0, 1.0, 1.0] => Some(BorderColor::OpaqueWhite),
            _ => None,
        }
    } else {
        None
    };
    let mode = |m: u32| match m {
        1 => Address::Wrap,
        2 => Address::Mirror,
        4 if border_color.is_some() => Address::Border,
        _ => Address::Clamp,
    };
    // The console encodes a comparison in every sampler whether the instruction uses one or not,
    // so only a real test (less ... greater-or-equal) with no min/max reduction makes the host one,
    // as `sampler::Fields::host` does for D3D12. Metal consults the function only in
    // `sample_compare`, which needs it: without one the comparison reads 0.
    let compare = if matches!(f.mode, 1 | 2) {
        Compare::Never
    } else {
        match f.compare {
            2 => Compare::Less,
            3 => Compare::Equal,
            4 => Compare::LessEqual,
            5 => Compare::Greater,
            6 => Compare::NotEqual,
            7 => Compare::GreaterEqual,
            _ => Compare::Never,
        }
    };
    if compare != Compare::Never {
        // `VICTORY_TRACE_TARGETS=1`: the first distinct comparison samplers the host makes, which
        // decide every shadow tap: the test, the address modes and the border value.
        use std::sync::Mutex;
        type Key = (u32, [u32; 3], u32, [u32; 4]);
        static SEEN: Mutex<Vec<Key>> = Mutex::new(Vec::new());
        if crate::switch::on("VICTORY_TRACE_TARGETS") {
            let key: Key = (f.compare, f.address, f.mode, f.border.map(f32::to_bits));
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 16 && !seen.contains(&key) {
                seen.push(key);
                tracing::info!(
                    comparison = ?compare,
                    address = ?f.address,
                    border = ?f.border,
                    mode = f.mode,
                    filter = format!("{:?}/{:?}/{:?}", f.min, f.mag, f.mip),
                    "a comparison sampler the host makes"
                );
            }
        }
    }
    Decoded::Sampler {
        desc: SamplerDesc {
            min: linear(f.min),
            mag: linear(f.mag),
            mip: if f.mip == 2 {
                Filter::Linear
            } else {
                Filter::Nearest
            },
            address: f.address.map(mode),
            border_color: border_color.unwrap_or(BorderColor::TransparentBlack),
            max_anisotropy: if aniso {
                f.anisotropy.clamp(1, 16) as usize
            } else {
                1
            },
            compare,
        },
        lod_bias: if f.bias.is_nan() {
            0.0
        } else {
            f.bias.clamp(-16.0, 15.99)
        },
    }
}

/// The `texture_buffer` `(format, writable, explicit)` of `view` when shaders may access it with
/// `buffer_load_format_*` / `buffer_store_format_*` (`explicit` is `true` for typed buffer views
/// with `stride == 0`, `false` for 4-, 8-, and 16-byte structured buffer views).
pub(super) fn typed_buffer<T>(
    view: &View,
    resources: &HashMap<usize, Res<T>>,
) -> Option<(Format, bool, bool)> {
    let buffer = |r: &usize| matches!(resources.get(r), Some(Res::Buffer(..)));
    let (dxgi, stride, flags, writable) = match view {
        View::Shader(r, Some(d)) if d[1] == BUFFER && buffer(r) => (d[0], d[7], d[8], false),
        View::Unordered(r, _, Some(d)) if d[1] == BUFFER && buffer(r) => (d[0], d[5], d[8], true),
        View::Placed(true, res, d) if res[0] == BUFFER => (d[0], d[5], d[8], true),
        View::Placed(false, res, d) if res[0] == BUFFER => (d[0], d[7], d[8], false),
        _ => return None,
    };
    if flags & FLAG_RAW != 0 {
        return None;
    }
    if stride > 0 {
        // Guess: on RDNA2 a structured buffer V# of 4-, 8-, or 16-byte elements carries a 1-, 2-,
        // or 4-dword 32-bit data format, so shaders may access it with `buffer_load_format_*` or
        // `buffer_store_format_*` as well as `buffer_load_dword*` / `buffer_store_dword*`.
        // Materialized lazily only when a bound shader uses DXIL `TypedBuffer` operations.
        let fmt = match stride {
            4 => Format::R32Float,
            8 => Format::Rg32Float,
            16 => Format::Rgba32Float,
            _ => return None,
        };
        return Some((fmt, writable, false));
    }
    let fmt = match crate::resource::pc_format(dxgi) {
        // `victory-shader` lowers all formatted buffer loads and stores through float-typed DXIL
        // handles (`TypedBuffer<float4>`, `bitcast i32 <-> float`), while Metal's texture hardware
        // unpacks/packs according to the `MTLTexture` view's `MTLPixelFormat`. For 32-bit `SINT`
        // (`4`, `18`, `43`) there is no sub-32-bit sign extension or clamping, so `Uint` transfers
        // all 32 two's-complement bits identically; 8- and 16-bit `SINT` stay out because `Uint`
        // would zero-extend instead of sign-extending.
        4 => Format::Rgba32Uint,
        12 => Format::Rgba16Uint,
        18 => Format::Rg32Uint,
        25 => Format::Rgb10a2Uint,
        31 => Format::Rgba8Snorm,
        37 => Format::Rg16Snorm,
        43 => Format::R32Uint,
        58 => Format::R16Snorm,
        63 => Format::R8Snorm,
        _ => format(dxgi)?,
    };
    Some((fmt, writable, true))
}

#[cfg(test)]
mod tests {
    /// The view-stride table's dwords: a structured view's stride, 4 for raw and constant
    /// views, a typed view's element size with its integer kind, and 0 for what is no buffer view
    /// (a texture view, a view of an object the host has no buffer for).
    #[test]
    fn stride_words_of_buffer_views() {
        use super::{BUFFER, FLAG_RAW, Res, TEXTURE_2D, stride_word};
        use crate::descriptor::View;
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        let resources: std::collections::HashMap<usize, Res<()>> = [(7, Res::Buffer(0x1000, 0x1000)), (9, Res::Texture(()))].into();
        let word = |view: View| stride_word(&view, &resources);
        let srv = |format: u32, dimension: u32, stride: u32, flags: u32| {
            let mut d = [0u32; 10];
            (d[0], d[1], d[6], d[7], d[8]) = (format, dimension, 16, stride, flags);
            d
        };
        let uav = |format: u32, stride: u32, flags: u32| {
            let mut d = [0u32; 10];
            (d[0], d[1], d[4], d[5], d[8]) = (format, BUFFER, 16, stride, flags);
            d
        };
        assert_eq!(word(View::Constant(0x1000, 256)), 4);
        assert_eq!(word(View::Shader(7, Some(srv(0, BUFFER, 48, 0)))), 48);
        assert_eq!(word(View::Shader(7, Some(srv(39, BUFFER, 0, FLAG_RAW)))), 4);
        assert_eq!(word(View::Shader(7, None)), 4);
        assert_eq!(word(View::Unordered(7, 0, Some(uav(42, 0, 0)))), 4 | VIEW_INTEGER, "R32_UINT");
        assert_eq!(word(View::Unordered(7, 0, Some(uav(59, 0, 0)))), 2 | VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(word(View::Unordered(7, 0, Some(uav(2, 0, 0)))), 16, "R32G32B32A32_FLOAT");
        // Not buffer views: a texture view, a whole texture, a buffer view of an object the host
        // does not know.
        assert_eq!(word(View::Shader(7, Some(srv(28, TEXTURE_2D, 0, 0)))), 0);
        assert_eq!(word(View::Shader(9, None)), 0);
        assert_eq!(word(View::Shader(8, Some(srv(0, BUFFER, 48, 0)))), 0);
        let mut resource = [0u32; 14];
        resource[0] = BUFFER;
        let mut placed = [0u32; 16];
        placed[..10].copy_from_slice(&uav(0, 12, 0));
        assert_eq!(word(View::Placed(true, resource, placed)), 12);
        resource[0] = 3;
        assert_eq!(word(View::Placed(true, resource, placed)), 0);
    }

    #[test]
    fn host_formats_have_the_title_formats_element_size() {
        for dxgi in [2, 3, 10, 11, 13, 16, 17, 24, 26, 28, 30, 34, 35, 36, 41, 42, 49, 50, 51, 53, 54, 55, 56, 57, 61, 62, 65, 67, 71, 72, 77, 78, 86, 91, 98, 99, 115] {
            let f = super::format(dxgi).expect("a host format");
            let (bytes, block) = crate::resource::element(dxgi).expect("a title format");
            assert_eq!(f.block(), (block as usize, bytes as usize), "DXGI {dxgi}");
        }
        assert!(super::format(42).unwrap().is_integer() && !super::format(26).unwrap().is_integer());
    }

    /// Both BC6H formats, apart: the unsigned one (95) and the signed one (96), 16-byte blocks of
    /// 4x4 texels as the title's.
    #[test]
    fn bc6h_keeps_its_signedness() {
        use victory_backend::resources::Format;
        assert_eq!(super::format(95), Some(Format::Bc6h));
        assert_eq!(super::format(96), Some(Format::Bc6hSigned));
        for dxgi in [95, 96] {
            let (bytes, block) = crate::resource::element(dxgi).expect("a title format");
            assert_eq!(
                super::format(dxgi).unwrap().block(),
                (block as usize, bytes as usize)
            );
        }
    }

    #[test]
    fn r8g8_formats_keep_their_numeric_kind() {
        use victory_backend::resources::Format;
        assert_eq!(super::format(49), Some(Format::Rg8Unorm));
        assert_eq!(super::format(50), Some(Format::Rg8Uint));
        assert_eq!(super::format(51), Some(Format::Rg8Snorm));
        assert!(super::format(50).unwrap().is_integer());
        assert!(!super::format(51).unwrap().is_integer());
    }

    #[test]
    fn bgra8_srgb_has_a_host_format() {
        use victory_backend::resources::Format;
        assert_eq!(super::format(91), Some(Format::Bgra8UnormSrgb));
        assert!(!super::format(91).unwrap().is_integer());
    }

    #[test]
    fn depth_stencil_shader_view_formats_decode_to_float_depth_plane() {
        use victory_backend::resources::Format;
        for dxgi in [21, 46, 119] {
            assert_eq!(super::format(dxgi), Some(Format::R32Float), "DXGI {dxgi}");
        }
        assert_eq!(super::format(44), Some(Format::D32FloatS8));
    }

    /// The stencil-plane shader views (22, 47 and the console's 120, the stencil of its
    /// `D16_UNORM_S8_UINT`) are stencil views of the host's depth and stencil texture; they gave
    /// no format before, so the view showed the depth plane and read 0 for the stencil.
    #[test]
    fn stencil_shader_view_formats_decode_to_the_stencil_plane() {
        use victory_backend::resources::Format;
        for dxgi in [22, 47, 120] {
            assert_eq!(super::format(dxgi), Some(Format::X32Stencil8), "DXGI {dxgi}");
        }
        assert!(Format::X32Stencil8.is_integer() && !Format::X32Stencil8.is_depth());
    }

    #[test]
    fn b4g4r4a4_texels_become_abgr4() {
        // DXGI: blue 1 in bits 0-3, green 2, red 3, alpha 4 in bits 12-15. Metal: alpha low, red top.
        let mut t = 0x4321u16.to_le_bytes().to_vec();
        crate::native::textures::to_host(115, &mut t);
        assert_eq!(u16::from_le_bytes([t[0], t[1]]), 0x3214);
        let mut t = 0x4321u16.to_le_bytes().to_vec();
        crate::native::textures::to_host(86, &mut t);
        assert_eq!(u16::from_le_bytes([t[0], t[1]]), 0x4321);
    }

    use super::*;

    type Resources = HashMap<usize, Res<()>>;

    #[test]
    fn texture_srvs_keep_all_remaining_mips_from_the_first_requested() {
        let mut srv = [0; 10];
        (srv[0], srv[1], srv[4], srv[5]) = (28, TEXTURE_2D, 2, u32::MAX);
        let mut placed = [0; 16];
        placed[..srv.len()].copy_from_slice(&srv);
        let mut resource = [0; 14];
        resource[0] = 3; // D3D12_RESOURCE_DIMENSION_TEXTURE2D

        for view in [View::Shader(7, Some(srv)), View::Placed(false, resource, placed)] {
            let Some(Decoded::Image { mips, .. }) = decode(&view, &Resources::new()) else {
                panic!("expected a texture view");
            };
            assert_eq!(mips, Some((2, u32::MAX)));
        }
    }

    /// A cube SRV (and an array of cubes) is a cube view of its six faces (six per cube from the
    /// first face), so the host makes a cube: a 2D array bound where a shader samples a cube reads
    /// its first face in every direction (`cube_view_tests` in `victory-metal`).
    #[test]
    fn cube_srvs_are_cube_views_of_their_faces() {
        // TextureCube: first mip 1, all mips, min LOD clamp 0.
        let cube = [28, TEXTURE_CUBE, 5768, 0, 1, u32::MAX, 0, 0, 0, 0];
        // TextureCubeArray: first mip 0, 3 mips, first face 6, 2 cubes: its first cube.
        let cubes = [28, TEXTURE_CUBE_ARRAY, 5768, 0, 0, 3, 6, 2, 0, 0];
        let mut resource = [0; 14];
        resource[0] = 3; // D3D12_RESOURCE_DIMENSION_TEXTURE2D
        let placed = |srv: [u32; 10]| {
            let mut p = [0; 16];
            p[..10].copy_from_slice(&srv);
            View::Placed(false, resource, p)
        };
        for (srv, mips, slices) in [(cube, (1, u32::MAX), (0, 6)), (cubes, (0, 3), (6, 6))] {
            for view in [View::Shader(7, Some(srv)), placed(srv)] {
                let Some(Decoded::Image { mips: m, slices: s, format, cube, .. }) = decode(&view, &Resources::new()) else {
                    panic!("expected a texture view");
                };
                assert_eq!((m, s, format, cube), (Some(mips), Some(slices), Some(Format::Rgba8Unorm), true));
            }
        }
        // A 2D array view is not a cube.
        let array = [28, TEXTURE_2D_ARRAY, 5768, 0, 0, 1, 0, 6, 0, 0];
        let Some(Decoded::Image { slices, cube, .. }) = decode(&View::Shader(7, Some(array)), &Resources::new()) else {
            panic!("expected a texture view");
        };
        assert_eq!((slices, cube), (Some((0, 6)), false));
    }

    #[test]
    fn default_srv_uses_the_whole_registered_resource() {
        let resources = Resources::from([(7, Res::Texture(())), (8, Res::Buffer(0x1000, 256))]);
        assert_eq!(
            decode(&View::Shader(7, None), &resources),
            Some(Decoded::Image { resource: 7, mips: None, slices: None, format: None, cube: false })
        );
        assert_eq!(
            decode(&View::Shader(8, None), &resources),
            Some(Decoded::Buffer { addr: 0x1000, size: 256 })
        );
        assert_eq!(decode(&View::Shader(9, None), &resources), None);
        assert_eq!(decode(&View::Unordered(7, 0, None), &resources), None);
    }

    #[test]
    fn default_texture_srv_replaces_the_texture_in_the_backend_slot() {
        use crate::native::{host::NativeHost, vertex_tests::Capture};
        use victory_backend::resources::{HeapKind, TexDim, TextureDesc};

        let host = NativeHost::new(Capture::default());
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let heap = host.heap(HeapKind::Resource, handle, 1).unwrap();
        let a = host.texture(&TextureDesc {
            dim: TexDim::D3,
            depth_or_layers: 2,
            ..TextureDesc::d2(Format::R8Unorm, 4, 4)
        }).unwrap();
        let key_a = std::rc::Rc::as_ptr(&a) as usize;
        host.register_texture(key_a, &a);

        let mut srv = [0u32; 10];
        srv[0] = 61; // R8_UNORM
        srv[1] = 8; // TEXTURE3D
        srv[2] = 5768; // default component mapping
        srv[5] = 1;
        crate::descriptor::create_srv(std::ptr::null_mut(), key_a as _, &srv, handle);
        assert!(host.mirror(handle).unwrap());
        assert_eq!(heap.heap.borrow()[0].unwrap().format, Format::R8Unorm);

        for format in [Format::Rgba8UnormSrgb, Format::D32Float] {
            let b = host.texture(&TextureDesc {
                dim: TexDim::D2Array,
                mips: 4,
                depth_or_layers: 3,
                render_target: format.is_depth(),
                ..TextureDesc::d2(format, 8, 8)
            }).unwrap();
            let key_b = std::rc::Rc::as_ptr(&b) as usize;
            host.register_texture(key_b, &b);
            crate::descriptor::create_srv(std::ptr::null_mut(), key_b as _, std::ptr::null(), handle);
            assert!(host.mirror(handle).unwrap());
            let bound = heap.heap.borrow()[0].unwrap();
            assert_eq!(bound.format, format);
            assert_eq!((bound.dim, bound.mips, bound.depth_or_layers), (TexDim::D2Array, 4, 3));
            crate::descriptor::forget(key_b);
        }
        crate::descriptor::forget(key_a);
    }

    #[test]
    fn array_texture_views_preserve_remaining_counts_and_refuse_empty_ranges() {
        let mut resource = [0; 14];
        resource[0] = 3;
        for unordered in [false, true] {
            for count in [0, 1, u32::MAX] {
                let mut words = [0; 10];
                words[..2].copy_from_slice(&[28, TEXTURE_2D_ARRAY]);
                let object = if unordered {
                    words[2..5].copy_from_slice(&[1, 2, count]);
                    View::Unordered(7, 0, Some(words))
                } else {
                    words[4..8].copy_from_slice(&[1, u32::MAX, 2, count]);
                    View::Shader(7, Some(words))
                };
                let mut placed = [0; 16];
                placed[..10].copy_from_slice(&words);
                for view in [object, View::Placed(unordered, resource, placed)] {
                    let decoded = decode(&view, &Resources::new());
                    if count == 0 {
                        assert_eq!(decoded, None);
                    } else {
                        let Some(Decoded::Image { mips, slices, .. }) = decoded else {
                            panic!("expected a texture array view");
                        };
                        assert_eq!(mips, Some((1, if unordered { 1 } else { u32::MAX })));
                        assert_eq!(slices, Some((2, count)));
                    }
                }
            }
        }
    }

    #[test]
    fn buffer_views_decode_to_raw_ranges() {
        let base = Resources::from([(7, Res::Buffer(0x1000_0000, 0x1_0000))]);
        // A raw SRV: 16 elements of 4 bytes from element 4.
        let mut srv = [0u32; 10];
        srv[1] = BUFFER;
        srv[4] = 4;
        srv[6] = 16;
        srv[8] = FLAG_RAW;
        assert_eq!(
            decode(&View::Shader(7, Some(srv)), &base),
            Some(Decoded::Buffer {
                addr: 0x1000_0010,
                size: 64
            })
        );
        // A structured UAV: 5 elements of 12 bytes.
        let mut uav = [0u32; 10];
        uav[1] = BUFFER;
        uav[4] = 5;
        uav[5] = 12;
        assert_eq!(
            decode(&View::Unordered(7, 0, Some(uav)), &base),
            Some(Decoded::Buffer {
                addr: 0x1000_0000,
                size: 60
            })
        );
        // A typed R32_FLOAT view: the format gives the element size.
        srv[0] = 41;
        srv[4] = 0;
        srv[8] = 0;
        assert_eq!(
            decode(&View::Shader(7, Some(srv)), &base),
            Some(Decoded::Buffer {
                addr: 0x1000_0000,
                size: 64
            })
        );
        assert_eq!(decode(&View::Shader(8, Some(srv)), &base), None);
        assert_eq!(
            decode(&View::Constant(0x2000, 256), &base),
            Some(Decoded::Buffer {
                addr: 0x2000,
                size: 256
            })
        );
    }

    /// A title may name a view that runs past its resource; the console drops the accesses out of
    /// bounds, but a native view of a pool would write whatever title memory follows. The view is
    /// cut at the registered resource (and a view wholly past it is empty, so its writes drop).
    #[test]
    fn buffer_views_are_cut_at_the_registered_resource() {
        let base = Resources::from([(7, Res::Buffer(0x1000_0000, 0x100))]);
        // A structured UAV of 64 elements of 8 bytes from element 8: 32 bytes in, 0xE0 bytes left.
        let mut uav = [0u32; 10];
        (uav[1], uav[2], uav[4], uav[5]) = (BUFFER, 8, 64, 8);
        assert_eq!(
            decode(&View::Unordered(7, 0, Some(uav)), &base),
            Some(Decoded::Buffer {
                addr: 0x1000_0040,
                size: 0xC0
            })
        );
        // The same for an SRV: first element 8 of 4-byte elements, 64 elements, raw.
        let mut srv = [0u32; 10];
        (srv[1], srv[4], srv[6], srv[8]) = (BUFFER, 8, 64, FLAG_RAW);
        assert_eq!(
            decode(&View::Shader(7, Some(srv)), &base),
            Some(Decoded::Buffer {
                addr: 0x1000_0020,
                size: 0xE0
            })
        );
        // Wholly past the resource: an empty view, which `NativeHost::mirror` makes the null view.
        uav[2] = 0x100;
        assert_eq!(
            decode(&View::Unordered(7, 0, Some(uav)), &base),
            Some(Decoded::Buffer {
                addr: 0x1000_0800,
                size: 0
            })
        );
        // A first element past the resource: an empty view (mirrored as the null view), not a
        // stale entry.
        uav[2] = u32::MAX;
        assert_eq!(
            decode(&View::Unordered(7, 0, Some(uav)), &base),
            Some(Decoded::Buffer {
                addr: 0x1000_0000 + u64::from(u32::MAX) * 8,
                size: 0
            })
        );
        // A first element whose byte offset cannot be represented: no view.
        uav[3] = u32::MAX;
        assert_eq!(decode(&View::Unordered(7, 0, Some(uav)), &base), None);
        // A placed view has no resource object to bound it: it keeps the title's count.
        uav[2] = 1;
        uav[3] = 0;
        let mut resource = [0u32; 14];
        resource[0] = BUFFER;
        let mut placed = [0u32; 16];
        placed[..10].copy_from_slice(&uav);
        let at = 0x2000_0000u64.to_le_bytes();
        placed[10] = u32::from_le_bytes(at[..4].try_into().unwrap());
        placed[11] = u32::from_le_bytes(at[4..].try_into().unwrap());
        assert_eq!(
            decode(&View::Placed(true, resource, placed), &Resources::new()),
            Some(Decoded::Buffer {
                addr: 0x2000_0008,
                size: 0x200
            })
        );
    }

    #[test]
    fn console_samplers_preserve_supported_border_modes_and_colors() {
        let sampler = |mode, rgba: [f32; 4]| {
            let mut words = [0; 27];
            words[6..9].copy_from_slice(&[mode, 3, 3]);
            words[17..21].copy_from_slice(&rgba.map(f32::to_bits));
            let Some(Decoded::Sampler { desc, .. }) = decode(&View::ConsoleSampler(words), &Resources::new()) else {
                panic!("expected a sampler");
            };
            desc
        };

        for (rgba, color) in [
            ([0.0; 4], BorderColor::TransparentBlack),
            ([0.0, 0.0, 0.0, 1.0], BorderColor::OpaqueBlack),
            ([1.0; 4], BorderColor::OpaqueWhite),
        ] {
            let border = sampler(4, rgba);
            let edge = sampler(3, rgba);
            assert_eq!(border.address, [Address::Border, Address::Clamp, Address::Clamp]);
            assert_eq!(border.border_color, color);
            assert_eq!(edge.address, [Address::Clamp; 3]);
            assert_eq!(edge.border_color, BorderColor::TransparentBlack);
            assert_ne!(border, edge);
        }
        let custom = [0.25, 0.5, 0.0, 1.0];
        assert_eq!(sampler(4, custom), sampler(3, custom), "unsupported color retains edge clamp");
    }

    #[test]
    fn console_samplers_preserve_minification_with_nearest_magnification() {
        let sampler = |min| {
            let mut words = [0; 27];
            words[2] = min;
            let Some(Decoded::Sampler { desc, .. }) = decode(&View::ConsoleSampler(words), &Resources::new())
            else {
                panic!("expected a sampler");
            };
            desc
        };
        let nearest = sampler(0);
        let linear = sampler(1);
        assert_eq!((nearest.min, nearest.mag), (Filter::Nearest, Filter::Nearest));
        assert_eq!((linear.min, linear.mag), (Filter::Linear, Filter::Nearest));
        assert_ne!(nearest, linear);
    }

    #[test]
    fn console_samplers_decode() {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear magnification
        w[3] = 2; // linear mips
        w[6..9].copy_from_slice(&[1, 2, 3]);
        let Some(Decoded::Sampler { desc, .. }) = decode(&View::ConsoleSampler(w), &Resources::new())
        else {
            panic!("not a sampler");
        };
        assert_eq!((desc.min, desc.mag), (Filter::Nearest, Filter::Linear));
        assert_eq!(desc.mip, Filter::Linear);
        assert_eq!(
            desc.address,
            [Address::Wrap, Address::Mirror, Address::Clamp]
        );
    }

    /// A console sampler's comparison word reaches the host: a comparison sample (the sun
    /// shadows' PCF) reads 0 from a sampler the host made plain.
    #[test]
    fn console_samplers_keep_their_comparison_function() {
        let sampler = |compare, mode| {
            let mut words = [0u32; 27];
            (words[5], words[16]) = (mode, compare);
            let Some(Decoded::Sampler { desc, .. }) = decode(&View::ConsoleSampler(words), &Resources::new())
            else {
                panic!("expected a sampler");
            };
            desc
        };
        assert_eq!(sampler(1, 0).compare, Compare::Never);
        assert_eq!(sampler(2, 0).compare, Compare::Less);
        assert_eq!(sampler(4, 0).compare, Compare::LessEqual, "the console's default test");
        assert_eq!(sampler(7, 0).compare, Compare::GreaterEqual);
        assert_eq!(sampler(8, 0).compare, Compare::Never, "always is no test here");
        assert_eq!(sampler(4, 1).compare, Compare::Never, "a min reduction compares nothing");
        assert_eq!(sampler(4, 2).compare, Compare::Never, "a max reduction compares nothing");
        assert_ne!(sampler(4, 0), sampler(1, 0), "the comparison is part of the sampler's identity");
    }

    #[test]
    fn typed_and_structured_buffer_views_carry_texture_buffer_formats() {
        let resources = Resources::from([(8, Res::Buffer(0x1000, 4096))]);
        let srv = |fmt, stride, flags| {
            let mut d = [0u32; 10];
            (d[0], d[1], d[6], d[7], d[8]) = (fmt, BUFFER, 8, stride, flags);
            View::Shader(8, Some(d))
        };
        let uav = |fmt, stride, flags| {
            let mut d = [0u32; 10];
            (d[0], d[1], d[4], d[5], d[8]) = (fmt, BUFFER, 8, stride, flags);
            View::Unordered(8, 0, Some(d))
        };
        assert_eq!(
            super::typed_buffer(&srv(0, 16, 0), &resources),
            Some((Format::Rgba32Float, false, false))
        );
        assert_eq!(
            super::typed_buffer(&uav(0, 8, 0), &resources),
            Some((Format::Rg32Float, true, false))
        );
        assert_eq!(
            super::typed_buffer(&srv(0, 4, 0), &resources),
            Some((Format::R32Float, false, false))
        );
        assert_eq!(super::typed_buffer(&uav(0, 12, 0), &resources), None);
        assert_eq!(super::typed_buffer(&uav(41, 0, FLAG_RAW), &resources), None);
        assert_eq!(super::typed_buffer(&View::Constant(0x1000, 256), &resources), None);
        // Typed-buffer-only DXGI formats decode on buffers without turning into texture formats.
        assert_eq!(super::format(12), None);
        assert_eq!(
            super::typed_buffer(&uav(12, 0, 0), &resources),
            Some((Format::Rgba16Uint, true, true))
        );
        assert_eq!(
            super::typed_buffer(&srv(4, 0, 0), &resources),
            Some((Format::Rgba32Uint, false, true))
        );
        // Sub-32-bit SINT formats stay unmapped so Uint does not zero-extend signed channels.
        for sint in [14, 32, 38, 52, 59, 64] {
            assert_eq!(super::typed_buffer(&srv(sint, 0, 0), &resources), None, "DXGI {sint}");
        }
        for dxgi in [12, 25, 31, 37, 58, 63] {
            let (fmt, _, explicit) =
                super::typed_buffer(&srv(dxgi, 0, 0), &resources).expect("typed buffer format");
            assert!(explicit, "DXGI {dxgi}");
            let (bytes, block) = crate::resource::element(dxgi).expect("title element");
            assert_eq!(fmt.block(), (block as usize, bytes as usize), "DXGI {dxgi}");
        }
    }
}
