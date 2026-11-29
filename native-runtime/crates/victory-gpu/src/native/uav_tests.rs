//! `ClearUnorderedAccessViewUint` / `...Float` on the native host, end to end: the view the title
//! made at a CPU handle cleared to its value, read back from title memory (a buffer) or from the
//! host texture (an image). `VICTORY_NO_CLEAR_UAV=1` drops the clears again, which fails these.

use super::pool_title;
use crate::native::glue;
use crate::native::list::{NativeHeap, NativeList, UavTarget};
use crate::native::title::{Title, TitleList};
use crate::native::uav;
use crate::object::This;
use std::rc::Rc;
use victory_backend::backend::ComputeBackend;
use victory_backend::resources::*;
use victory_metal::metal::Metal;

/// Run `lists` to completion on the host's backend.
fn run(t: &Title<Metal>, lists: &[&NativeList<Metal>]) {
    let q = t.host.backend.create_queue().unwrap();
    let f = t.host.backend.create_fence(0).unwrap();
    t.host.execute(&q, lists, &[], &[(&f, 1)]).unwrap();
    assert!(t.host.backend.wait(&f, 1, 5000), "the passes ran");
}

/// A buffer view of `count` elements of `format` (`stride` bytes an element: 0 for a typed view) at
/// `key`, in slot 0 of a resource heap of its own. The slots must outlive the heap.
fn uav_of(
    t: &crate::native::Host,
    key: usize,
    format: u32,
    stride: u32,
    count: u32,
) -> (u64, Rc<NativeHeap<Metal>>, Vec<u32>) {
    let mut slots = vec![0u32; 8];
    let start = slots.as_ptr() as u64;
    let heap = t.heap(HeapKind::Resource, start, 1).unwrap();
    let mut desc = [0u32; 10];
    (desc[0], desc[1], desc[4], desc[5]) = (format, 1, count, stride);
    crate::descriptor::create_uav(std::ptr::null(), key as This, std::ptr::null(), &desc, start);
    assert!(t.mirror(start).unwrap(), "the view is mirrored");
    (start, heap, slots)
}

/// The texels of a clear value in a format's own bytes, as the clear makes them.
fn texel(format: Format, values: [u32; 4], float: bool) -> ([u8; 16], usize) {
    uav::texel(format, values, float).expect("a format a clear writes")
}

/// A UAV of a buffer takes the clear value in every element: the all-zero clear (Metal's own fill),
/// a pattern (the host's kernel), typed and structured.
#[test]
fn a_buffer_clear_writes_its_value_in_every_element() {
    let Some((mut t, pool)) = pool_title(2) else { return };
    let at = 0x1000;
    let garbage = [0xEEu8; 512];
    let key = 0x9A11;
    t.host.register_buffer(key, pool.va(at), 512);
    let (uints, _heap, _slots) = uav_of(&t.host, key, 42, 0, 32); // R32_UINT, 32 elements
    let mut clear = |t: &mut Title<Metal>, handle: u64, values: [u32; 4]| {
        let mut l = TitleList::default();
        glue::clear_uav_on(t, &mut l, handle, values, false, &[]);
        run(t, &[&l.list]);
    };

    pool.write(at, &garbage);
    clear(&mut t, uints, [0; 4]);
    assert_eq!(pool.read::<u32>(at, 32), vec![0u32; 32], "the all-zero clear");

    pool.write(at, &garbage);
    clear(&mut t, uints, [7, 8, 9, 10]);
    assert_eq!(pool.read::<u32>(at, 32), vec![7u32; 32], "one word an element");

    // A structured view of 8-byte elements: the first two components, then the next element.
    let key = 0x9A12;
    t.host.register_buffer(key, pool.va(at), 512);
    let (structured, _heap, _slots) = uav_of(&t.host, key, 0, 8, 16);
    pool.write(at, &garbage);
    clear(&mut t, structured, [7, 8, 9, 10]);
    let words = pool.read::<u32>(at, 32);
    assert!(
        words.chunks_exact(2).all(|e| e == [7, 8]),
        "each structured element holds its value: {words:?}"
    );
}

/// A UAV texture the host writes: garbage in, the clear value out. Both an `RGBA16F` (DXGI 10) and
/// an `R11G11B10_FLOAT` (26) image, as the title's own are: unordered access alone, no render
/// target (so no render pass can attach them and the clear writes through a buffer of its own).
#[test]
fn a_texture_clear_leaves_finite_values() {
    let Some((t, _pool)) = pool_title(1) else { return };
    // A half NaN in every field, and NaN in all three fields of the packed format.
    for (format, garbage) in [
        (Format::Rgba16Float, vec![0x00, 0x7e].repeat(64)),
        (Format::Rg11b10Float, vec![0xff, 0xff, 0xff, 0x7f].repeat(16)),
    ] {
        let desc = TextureDesc {
            unordered_access: true,
            ..TextureDesc::d2(format, 4, 4)
        };
        let tex = t.host.texture(&desc).unwrap();
        let row = 4 * desc.format.block().1;
        t.host.backend.upload_texture(&tex, 0, 0, &garbage, row, 0);
        let mut seen = vec![0u8; row * 4];
        t.host.backend.read_texture(&tex, 0, 0, &mut seen, row, 0);
        assert_eq!(seen, garbage, "{format:?} starts as garbage");
        for values in [[0.0f32; 4], [1.0, 2.0, 3.0, 4.0]] {
            let (bytes, size) = texel(format, values.map(f32::to_bits), true);
            let mut l = NativeList::default();
            l.clear_uav(
                UavTarget::Texture {
                    texture: tex.clone(),
                    mip: 0,
                    images: 1,
                    dimensions: [4, 4],
                    volume: false,
                    rects: Rc::from(&[][..]),
                },
                bytes,
                size,
            );
            run(&t, &[&l]);
            let mut out = vec![0u8; row * 4];
            t.host.backend.read_texture(&tex, 0, 0, &mut out, row, 0);
            assert!(
                out.chunks_exact(size).all(|held| held == &bytes[..size]),
                "{format:?} cleared to {values:?}: {:x?}",
                &out[..size]
            );
        }
    }
}

/// A clear writes the view's level and layers only, and its rectangles when it has them; a 3D
/// texture's whole volume of a level.
#[test]
fn a_clear_writes_one_level_and_the_rectangles_asked_for() {
    let Some((t, _pool)) = pool_title(1) else { return };
    // Two array layers, two levels: the clear of layer 1's level 1 leaves the other three images.
    let desc = TextureDesc {
        dim: TexDim::D2Array,
        mips: 2,
        depth_or_layers: 2,
        unordered_access: true,
        ..TextureDesc::d2(Format::Rgba8Unorm, 4, 4)
    };
    let tex = t.host.texture(&desc).unwrap();
    let garbage = [0xEEu8; 4 * 4 * 4];
    for (mip, slice) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let row = (4 >> mip) * 4;
        let rows = 4 >> mip;
        t.host.backend.upload_texture(&tex, mip, slice, &garbage[..row * rows], row, 0);
    }
    // The view is of layer 1, so the clear names its layers from 0 (as the host's own does).
    let layer = Rc::new(
        t.host
            .backend
            .create_texture_view(
                &tex,
                &ViewDesc {
                    format: Format::Rgba8Unorm,
                    mips: (0, usize::MAX),
                    slices: (1, 1),
                },
            )
            .expect("a one-layer view"),
    );
    let (bytes, size) = texel(Format::Rgba8Unorm, [255u32, 128, 0, 255], true);
    let mut l = NativeList::default();
    l.clear_uav(
        UavTarget::Texture {
            texture: layer,
            mip: 1,
            images: 1,
            dimensions: [2, 2],
            volume: false,
            rects: Rc::from(&[][..]),
        },
        bytes,
        size,
    );
    run(&t, &[&l]);
    for (mip, slice) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let row = (4 >> mip) * 4;
        let mut out = vec![0u8; row * (4 >> mip)];
        t.host.backend.read_texture(&tex, mip, slice, &mut out, row, 0);
        let cleared = (mip, slice) == (1, 1);
        assert!(
            out.chunks_exact(4)
                .all(|held| held == if cleared { &bytes[..4] } else { &[0xEE; 4] }),
            "mip {mip} slice {slice} cleared: {cleared}"
        );
    }

    // Rectangles: one 2x2 corner of a 4x4 image.
    let desc = TextureDesc {
        unordered_access: true,
        ..TextureDesc::d2(Format::Rgba8Unorm, 4, 4)
    };
    let tex = t.host.texture(&desc).unwrap();
    t.host.backend.upload_texture(&tex, 0, 0, &garbage, 16, 0);
    let mut l = NativeList::default();
    l.clear_uav(
        UavTarget::Texture {
            texture: tex.clone(),
            mip: 0,
            images: 1,
            dimensions: [4, 4],
            volume: false,
            rects: Rc::from(
                &[ClearRect {
                    left: 1,
                    top: 1,
                    right: 3,
                    bottom: 3,
                }][..],
            ),
        },
        bytes,
        size,
    );
    run(&t, &[&l]);
    let mut out = vec![0u8; 64];
    t.host.backend.read_texture(&tex, 0, 0, &mut out, 16, 0);
    for y in 0..4 {
        for x in 0..4 {
            let at = (y * 4 + x) * 4;
            let inside = (1..3).contains(&x) && (1..3).contains(&y);
            let want: &[u8] = if inside { &bytes[..4] } else { &[0xEE; 4] };
            assert_eq!(&out[at..at + 4], want, "texel {x},{y}");
        }
    }

    // A 3D texture's whole volume of its level: each depth plane through the origin's depth.
    let desc = TextureDesc {
        dim: TexDim::D3,
        depth_or_layers: 2,
        unordered_access: true,
        ..TextureDesc::d2(Format::Rgba32Float, 2, 2)
    };
    let tex = t.host.texture(&desc).unwrap();
    let volume = [0xEEu8; 2 * 2 * 16 * 2];
    t.host.backend.upload_texture(&tex, 0, 0, &volume, 32, 64);
    let (bytes, size) = texel(
        Format::Rgba32Float,
        [1.0f32, 0.5, 0.25, 0.0].map(f32::to_bits),
        true,
    );
    let mut l = NativeList::default();
    l.clear_uav(
        UavTarget::Texture {
            texture: tex.clone(),
            mip: 0,
            images: 2,
            dimensions: [2, 2],
            volume: true,
            rects: Rc::from(&[][..]),
        },
        bytes,
        size,
    );
    run(&t, &[&l]);
    let mut out = vec![0u8; volume.len()];
    t.host.backend.read_texture(&tex, 0, 0, &mut out, 32, 64);
    assert!(
        out.chunks_exact(16).all(|held| held == &bytes[..16]),
        "both depth planes hold the value: {:x?}",
        &out[..16]
    );
}

/// The title's own path: a UAV descriptor made over a title texture (`CreateUnorderedAccessView`),
/// cleared through the call's decoder, writes that texture's texels. The texture is one of the
/// title's own kind: unordered access only, no render target, laid out in its tiled memory.
#[test]
fn a_title_texture_is_cleared_through_its_descriptor() {
    let Some((mut t, pool)) = pool_title(8) else { return };
    let res = crate::resource::test_texture_at(
        pool.va(0),
        (64, 64),
        1,
        10, // RGBA16F
        victory_formats::texture::Swizzle::LINEAR.0,
        4, // unordered access, no render target
    );
    let key = res as usize;
    let info = crate::resource::texture_info(res).unwrap();
    pool.write(0, &vec![0x7eu8; info.size]);
    t.texture_created(key, info.clone());
    assert!(t.realize(key), "the title texture is realized");
    t.sync_dirty();
    let tex = t.texture_of(key).unwrap();
    let (row, rows) = (64 * 8, 64);
    let mut seen = vec![0u8; row * rows];
    t.host.backend.read_texture(&tex, 0, 0, &mut seen, row, 0);
    assert_eq!(seen, vec![0x7eu8; info.size.min(row * rows)], "garbage in");

    let mut slots = vec![0u32; 8];
    let handle = slots.as_ptr() as u64;
    let _heap = t.host.heap(HeapKind::Resource, handle, 1).unwrap();
    let mut desc = [0u32; 10];
    (desc[0], desc[1]) = (10, 4); // RGBA16F, a 2D view (level 0)
    crate::descriptor::create_uav(std::ptr::null(), res, std::ptr::null(), &desc, handle);
    assert!(t.host.mirror(handle).unwrap());

    let (bytes, size) = texel(Format::Rgba16Float, [0; 4], true);
    let mut l = TitleList::default();
    glue::clear_uav_on(&mut t, &mut l, handle, [0; 4], true, &[]);
    run(&t, &[&l.list]);
    let mut out = vec![0u8; row * rows];
    t.host.backend.read_texture(&tex, 0, 0, &mut out, row, 0);
    assert!(
        out.chunks_exact(size).all(|held| held == &bytes[..size]),
        "the title's texture cleared through its view: {:x?}",
        &out[..size]
    );
}
