//! Shadow-map lookups end to end (#7): hand-assembled GFX10 programs whose comparison samples
//! (`image_sample_c_lz`, the only comparison the title's 3,500 comparison programs use) are
//! translated to `SampleCmpLevelZero`, converted and run on Metal against 16-bit depth textures
//! (DXGI 53 as a depth target, the shadow maps' format) through `R16_UNORM` views, as the
//! title reads them. Each checks both outcomes of the test, so a comparison read as always lit,
//! always shadowed or as the raw depth fails.

use super::addr_tests::{CANARY, Fixture, VA_A, halves, title};
use crate::native::list::{NativeHeap, NativeList};
use crate::native::shaders;
use crate::native::state::Graphics;
use crate::native::title::{Pipe, Title};
use crate::object::This;
use std::rc::Rc;
use victory_backend::resources::*;
use victory_formats::texture::Swizzle;
use victory_metal::metal::Metal;
use victory_shader::native::HwStage;

type Tex = Rc<<Metal as ResourceBackend>::Texture>;

const ONE: u32 = 0x3F80_0000;

/// A D16 shadow map's resource object (DXGI 53, a depth target; `uav`: compute writes it too)
/// of `layers` 8x8 slices and its host texture, registered as the title's.
fn shadow_map(t: &Title<Metal>, layers: u16, uav: bool) -> (This, Tex) {
    let memory = Box::leak(vec![0u8; 0x1_0000].into_boxed_slice()).as_ptr().addr();
    let flags = if uav { 2 | 4 } else { 2 };
    let res = crate::resource::test_texture_array_at(memory as u64, (8, 8), 1, layers, 53, Swizzle::LINEAR.0, flags);
    let desc = crate::resource::texture_info(res).unwrap().desc().unwrap();
    assert_eq!(desc.format, Format::D16Unorm);
    let tex = t.host.texture(&desc).unwrap();
    t.host.register_texture(res as usize, &tex);
    (res, tex)
}

/// Every texel of `slice` of 8x8 D16 texture `tex` set to `value` (unorm 16).
fn fill(t: &Title<Metal>, tex: &Tex, slice: usize, value: u16) {
    let texels: Vec<u8> = std::iter::repeat_n(value.to_le_bytes(), 64).flatten().collect();
    t.host.backend.upload_texture(tex, 0, slice, &texels, 16, 0);
}

/// `R16_UNORM` shader-resource view words: `Texture2D`, or `Texture2DArray` of `slices` from
/// `first`.
fn srv(array: Option<(u32, u32)>) -> [u32; 10] {
    match array {
        None => [56, 4, 5768, 0, 0, 1, 0, 0, 0, 0],
        Some((first, slices)) => [56, 5, 5768, 0, 0, 1, first, slices, 0, 0],
    }
}

/// A console sampler description (`CreateSamplerX`): point filters, clamped, comparison
/// `compare` (D3D12's numbering: 4 less-or-equal, 7 greater-or-equal).
fn sampler_words(compare: u32) -> [u32; 27] {
    let mut sw = [0u32; 27];
    (sw[6], sw[7], sw[8]) = (3, 3, 3);
    sw[10] = 1000.0f32.to_bits();
    sw[16] = compare;
    sw
}

/// A wave32 compute program of 32 lanes: table at s4 (entry 0 a raw UAV, entry 1 the shadow
/// map), sampler table at s5 (entry 0). Lane `i` compares `i / 32` with the texel at (0.5, 0.5)
/// of slice `slice` (`None`: a 2D image) and stores the result (0.0 or 1.0) at dword `i`.
fn cs_compare(slice: Option<u32>) -> Vec<u32> {
    let mut w = vec![
        0xBE8A_0304, // s_mov_b32 s10, s4
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
        0xF40C_0405, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[10:11], 0x20
        0xBE88_0305, // s_mov_b32 s8, s5
        0xBE89_0380, // s_mov_b32 s9, 0
        0xF408_0604, 0xFA00_0000, // s_load_dwordx4 s[24:27], s[8:9], 0x0
        0x7E02_0D00, // v_cvt_f32_u32 v1, v0
        0x1002_02FF, 0x3D00_0000, // v_mul_f32 v1, 1/32, v1: the reference
        0x7E04_02F0, // v_mov_b32 v2, 0.5
        0x7E06_02F0, // v_mov_b32 v3, 0.5
        0x340A_0082, // v_lshlrev_b32 v5, 2, v0
    ];
    let dim = match slice {
        // v_mov_b32 v4, slice (as a float: 0.0 or 1.0)
        Some(s) => {
            w.push(0x7E08_0200 | if s == 0 { 0x80 } else { 0xF2 });
            0x28
        }
        None => 0x08,
    };
    w.extend([
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        // image_sample_c_lz v10, v[1:3] (v[1:4] for an array), s[16:23], s[24:27] dmask:0x1
        0xF0BC_0100 | dim, 0x00C4_0A01,
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE070_1000, 0x8003_0A05, // buffer_store_dword v10, v5, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    w
}

/// The metadata records of [`cs_compare`]: a raw UAV (kind 3) at dwords 0-3 and an SRV (kind 0)
/// at dwords 8-15 of the table at user data 4 (slot 0), a sampler (kind 1) in the table at user
/// data 5 (slot 1).
fn cs_records() -> [[u8; 32]; 3] {
    let record = |kind: u8, offset: u8, dim: u8, dwords: u8, user: u8, slot: u8| {
        let mut r = [0u8; 32];
        r[0] = 0x41;
        r[4..6].copy_from_slice(&[kind, 3]);
        r[8] = offset;
        r[16] = dim;
        r[20..23].copy_from_slice(&[dwords, user, slot]);
        r
    };
    [record(3, 0, 1, 4, 4, 0), record(0, 8, 4, 8, 4, 0), record(1, 0, 0, 4, 5, 1)]
}

/// The two heaps [`cs_compare`] reads: the output UAV at `VA_A` and the shadow map's view, and
/// the comparison sampler. Their records are leaked: the host keeps every heap it was shown.
struct Heaps {
    views: Rc<NativeHeap<Metal>>,
    samplers: Rc<NativeHeap<Metal>>,
}

fn heaps(t: &Title<Metal>, map: This, view: [u32; 10], compare: u32) -> Heaps {
    let leak = |n: usize| Box::leak(vec![0u32; n].into_boxed_slice()).as_ptr() as u64;
    let (vstart, sstart) = (leak(8 * 4), leak(4 * 4));
    let views = t.host.heap(HeapKind::Resource, vstart, 4).unwrap();
    let samplers = t.host.heap(HeapKind::Sampler, sstart, 4).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut uav = [0u32; 16];
    (uav[1], uav[4], uav[8]) = (1, 64, 1);
    [uav[10], uav[11]] = halves(VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &uav, vstart);
    crate::descriptor::create_srv(std::ptr::null_mut(), map, &view, vstart + 32);
    crate::descriptor::create_sampler_x(std::ptr::null_mut(), &sampler_words(compare), sstart);
    for h in [vstart, vstart + 32, sstart] {
        assert!(t.host.mirror(h).unwrap(), "{h:#x}");
    }
    Heaps { views, samplers }
}

/// Records [`cs_compare`] (on `slice`) into `l` with `heaps` bound.
fn dispatch_compare(t: &mut Title<Metal>, l: &mut NativeList<Metal>, heaps: &Heaps, slice: Option<u32>) {
    let c = crate::pipeline::test_compute_container(&cs_compare(slice), &cs_records(), 7);
    let cs = shaders::translate(&c).unwrap();
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "shadow compare") else { panic!("{:?}", t.shaders) };
    l.set_heaps(Some(&heaps.views), Some(&heaps.samplers));
    l.set_compute_pipeline(&pso);
    l.set_compute_root_table(0, &heaps.views, 0);
    l.set_compute_root_table(1, &heaps.samplers, 0);
    l.dispatch(1, 1, 1).unwrap();
}

/// The 32 results: 1.0 where lane `i`'s reference `i / 32` passes the test against `depth`
/// (never a multiple of 1/32 here, so the 16-bit rounding of a clear decides no lane) under
/// `compare` (4 less-or-equal, 7 greater-or-equal), 0.0 elsewhere.
fn expected(depth: f32, compare: u32) -> Vec<u32> {
    (0..32)
        .map(|i| {
            let r = i as f32 / 32.0;
            let pass = if compare == 4 { r <= depth } else { r >= depth };
            if pass { ONE } else { 0 }
        })
        .collect()
}

/// (a) A depth pass clears the shadow map, then, in the same submission, a compute pass
/// comparison-samples it through its `R16_UNORM` view: by its colour twin when compute also writes
/// the map (an unordered view, as the title's shadow maps have), by the depth texture itself
/// when not. The twin starts with stale texels, as one a compute pass wrote last frame does.
/// Less-or-equal and greater-or-equal both, so a test ignored or read as the raw depth fails.
#[test]
fn a_compute_pass_compares_against_the_depth_a_pass_before_it_wrote() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    for twin in [true, false] {
        for compare in [4, 7] {
            let (map, tex) = shadow_map(&t, 1, twin);
            if twin {
                let at = Box::leak(vec![0u32; 8].into_boxed_slice()).as_ptr() as u64;
                t.host.heap(HeapKind::Resource, at, 1).unwrap();
                crate::descriptor::create_uav(std::ptr::null_mut(), map, std::ptr::null_mut(), &[56, 4, 0, 0, 0, 0, 0, 0, 0, 0], at);
                assert!(t.host.mirror(at).unwrap());
                let stale = t.host.twin_of(&tex).expect("an unordered view makes the twin");
                // Last frame's compute wrote the twin (all 0.0): it holds the newer texels.
                t.host.backend.upload_texture(&stale, 0, 0, &[0u8; 128], 16, 0);
                assert_eq!(t.host.twin_copies_for_test(true, &tex), [false]);
            }
            let h = heaps(&t, map, srv(None), compare);
            f.put(0x2_0000, &[CANARY; 32]);
            let mut l = NativeList::default();
            l.clear_depth(&tex, 0.51);
            dispatch_compare(&mut t, &mut l, &h, None);
            super::run(&t.host, &[&l]);
            assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
            assert_eq!(f.get(0x2_0000, 32), expected(0.51, compare), "twin {twin}, compare {compare}");
            crate::native::glue::resource_released(map);
        }
    }
}

/// (a) on a cascade array: two slices of distinct depths, each read through a `Texture2DArray`
/// view of the whole array (the slice in the address) and through a one-slice view (slice 0 of
/// the view), twin or not. A slice read in place of another, or the view's first slice
/// ignored, fails.
#[test]
fn a_compute_pass_compares_against_the_cascade_slice_it_names() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    // Slice 0 at 0.26, slice 1 at 0.76 (unorm 16).
    let texels = [0x428Fu16, 0xC28F];
    for twin in [true, false] {
        let (map, tex) = shadow_map(&t, 2, twin);
        if twin {
            let at = Box::leak(vec![0u32; 8].into_boxed_slice()).as_ptr() as u64;
            t.host.heap(HeapKind::Resource, at, 1).unwrap();
            crate::descriptor::create_uav(std::ptr::null_mut(), map, std::ptr::null_mut(), &[56, 5, 0, 0, 2, 0, 0, 0, 0, 0], at);
            assert!(t.host.mirror(at).unwrap());
            assert!(t.host.twin_of(&tex).is_some());
        }
        for (s, &v) in texels.iter().enumerate() {
            fill(&t, &tex, s, v);
        }
        if twin {
            // The shadow pass wrote the depth texture: its twin takes it before compute reads.
            t.host.twin_mark_depth_for_test(&tex);
        }
        // (view, slice in the address, the slice it reads)
        for (view, address, reads) in [((0, 2), 1, 1), ((0, 2), 0, 0), ((1, 1), 0, 1)] {
            let h = heaps(&t, map, srv(Some(view)), 4);
            f.put(0x2_0000, &[CANARY; 32]);
            let mut l = NativeList::default();
            dispatch_compare(&mut t, &mut l, &h, Some(address));
            super::run(&t.host, &[&l]);
            assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
            assert_eq!(
                f.get(0x2_0000, 32),
                expected(f32::from(texels[reads]) / 65535.0, 4),
                "twin {twin}: view {view:?}, slice {address} of it"
            );
        }
        crate::native::glue::resource_released(map);
    }
}

/// A vertex shader whose vertices 0-2 are the corners of a triangle covering the target.
const COVER: &[u32] = &[
    0x7E14_02F3, // v_mov_b32 v10, -1.0
    0x7E16_02FF, 0x4040_0000, // v_mov_b32 v11, 3.0
    0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
    0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
    0x7D84_0082, // v_cmp_eq_u32 vcc, 2, v0
    0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
    0x7E08_0280, // v_mov_b32 v4, 0
    0x7E0C_02F2, // v_mov_b32 v6, 1.0
    0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
    0xBF81_0000, // s_endpgm
];

/// A pixel shader that takes the image descriptor at heap entry 1 (heap base in s2) and an
/// immediate sampler (clamped, point, less-or-equal: the console's comparison word 0x3092 in
/// s12) and exports four comparisons at (0.5, 0.5) of a `Texture2DArray`:
/// (reference 0.5, slice 1), (0.75, slice 1), (0.5, slice 0), (0.0, slice 0).
const PS_COMPARE: &[u32] = &[
    0xBE83_0380, // s_mov_b32 s3, 0
    0xF40C_0101, 0xFA00_0020, // s_load_dwordx8 s[4:11], s[2:3], 0x20
    0xBE8C_03FF, 0x0000_3092, // s_mov_b32 s12, 0x3092
    0xBE8D_0380, // s_mov_b32 s13, 0
    0xBE8E_0380, // s_mov_b32 s14, 0
    0xBE8F_0380, // s_mov_b32 s15, 0
    0x7E22_02F0, // v_mov_b32 v17, 0.5
    0x7E24_02F0, // v_mov_b32 v18, 0.5
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x7E20_02F0, // v_mov_b32 v16, 0.5
    0x7E26_02F2, // v_mov_b32 v19, 1.0
    0xF0BC_0128, 0x0061_1410, // image_sample_c_lz v20, v[16:19], s[4:11], s[12:15] dmask:0x1 dim:2D_ARRAY
    0x7E20_02FF, 0x3F40_0000, // v_mov_b32 v16, 0.75
    0xF0BC_0128, 0x0061_1510, // image_sample_c_lz v21, v[16:19], ...
    0x7E20_02F0, // v_mov_b32 v16, 0.5
    0x7E26_0280, // v_mov_b32 v19, 0
    0xF0BC_0128, 0x0061_1610, // image_sample_c_lz v22, v[16:19], ...
    0x7E20_0280, // v_mov_b32 v16, 0
    0xF0BC_0128, 0x0061_1710, // image_sample_c_lz v23, v[16:19], ...
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xF800_180F, 0x1716_1514, // exp mrt0 v20, v21, v22, v23 done vm
    0xBF81_0000, // s_endpgm
];

fn translate(stage: HwStage, words: &[u32]) -> victory_shader::emit::HostShader {
    let mut meta = [0; 0x10];
    meta[12] = 0x40;
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let c = victory_shader::emit::graphics::container(stage, &bytes, &meta).unwrap();
    shaders::translate(&c).unwrap()
}

/// (b) A pixel shader comparison-samples slices of a two-slice shadow map (slice 0 at 0.125,
/// slice 1 at 0.625) through a `Texture2DArray` view, with an immediate comparison sampler:
/// (1, 0, 0, 1). Read as always lit it would be (1, 1, 1, 1); slice 1 taken for slice 0
/// (or the reverse), (1, 0, 1, 1) or (0, 0, 0, 1); the raw depth, neither.
#[test]
fn a_pixel_shader_compares_against_a_slice_of_a_cascade_array() {
    let (vs, ps) = (translate(HwStage::Vs, COVER), translate(HwStage::Ps, PS_COMPARE));
    assert!(ps.heap);
    let Some(mut t) = title() else { return };
    for twin in [false, true] {
        let (map, tex) = shadow_map(&t, 2, twin);
        let start = Box::leak(vec![0u32; 8 * 3].into_boxed_slice()).as_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, start, 3).unwrap();
        if twin {
            crate::descriptor::create_uav(std::ptr::null_mut(), map, std::ptr::null_mut(), &[56, 5, 0, 0, 2, 0, 0, 0, 0, 0], start + 64);
            assert!(t.host.mirror(start + 64).unwrap());
            assert!(t.host.twin_of(&tex).is_some());
        }
        fill(&t, &tex, 0, 0x2000);
        fill(&t, &tex, 1, 0xA000);
        if twin {
            t.host.twin_mark_depth_for_test(&tex);
        }
        crate::descriptor::create_srv(std::ptr::null_mut(), map, &srv(Some((0, 2))), start + 32);
        assert!(t.host.mirror(start + 32).unwrap());
        let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
        let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &state, "shadow compare") else {
            panic!("{:?}", t.shaders);
        };
        let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8);
        desc.render_target = true;
        let color = t.host.texture(&desc).unwrap();
        let mut l = NativeList::default();
        l.set_render_targets(std::slice::from_ref(&color), None);
        l.clear_render_target(&color, [0.5; 4]);
        l.set_heaps(Some(&heap), None);
        l.set_graphics_pipeline(&pso, Topology::Triangles);
        l.set_graphics_binding(binding);
        l.draw_instanced(3, 1, 0, 0).unwrap();
        super::run(&t.host, &[&l]);
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
        let mut p = [0u8; 8 * 8 * 4];
        t.host.backend.read_texture(&color, 0, 0, &mut p, 8 * 4, 0);
        assert!(p.chunks(4).all(|c| c == [255, 0, 0, 255]), "twin {twin}: {:?}", &p[..8]);
        crate::native::glue::resource_released(map);
    }
}

/// A view whose dimension is not its resource's, as D3D12 allows: a `Texture2D` view of a
/// two-slice map reads slice 0, and a `Texture2DArray` view of a one-slice map reads it as slice
/// 0, through the twin or not. Metal keeps the texture's own type in a view, so the shader's
/// `texture2d` meets a `texture2d_array` (and the reverse) here.
#[test]
fn a_view_of_another_dimension_reads_the_first_slice() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let mut wrong = Vec::new();
    for twin in [false, true] {
        for (layers, view, slice) in [(2u16, None, None), (1, Some((0, 1)), Some(0))] {
            let (map, tex) = shadow_map(&t, layers, twin);
            if twin {
                let at = Box::leak(vec![0u32; 8].into_boxed_slice()).as_ptr() as u64;
                t.host.heap(HeapKind::Resource, at, 1).unwrap();
                let uav = if layers == 1 { [56, 4, 0, 0, 0, 0, 0, 0, 0, 0] } else { [56, 5, 0, 0, 2, 0, 0, 0, 0, 0] };
                crate::descriptor::create_uav(std::ptr::null_mut(), map, std::ptr::null_mut(), &uav, at);
                assert!(t.host.mirror(at).unwrap());
            }
            fill(&t, &tex, 0, 0x428F);
            if layers == 2 {
                fill(&t, &tex, 1, 0xC28F);
            }
            if twin {
                t.host.twin_mark_depth_for_test(&tex);
            }
            let h = heaps(&t, map, srv(view), 4);
            f.put(0x2_0000, &[CANARY; 32]);
            let mut l = NativeList::default();
            dispatch_compare(&mut t, &mut l, &h, slice);
            super::run(&t.host, &[&l]);
            assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
            let got = f.get(0x2_0000, 32);
            if got != expected(f32::from(0x428Fu16) / 65535.0, 4) {
                wrong.push(format!("twin {twin}, {layers} layers, view {view:?}: lanes 0 and 31 read {:#x} {:#x}", got[0], got[31]));
            }
            crate::native::glue::resource_released(map);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
