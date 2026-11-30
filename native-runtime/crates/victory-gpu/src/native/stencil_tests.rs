//! The stencil plane of depth and stencil targets as programs read and write it: stencil-plane
//! shader views (DXGI 22, 47 and the console's 120) and `R8_UINT` unordered views of the stencil
//! plane, between draws that write or test the stencil. Hand-assembled GFX10 compute programs,
//! translated as the title's are (every texture a `float4`), and our own HLSL draws
//! (`victory-metal/tests/fixtures/tri_*`). Skipped without Metal.

use super::addr_tests::{CANARY, Fixture, VA_A, halves, title};
use super::fixture;
use crate::native::list::{NativeHeap, NativeList};
use crate::native::shaders;
use crate::native::title::{Pipe, Title};
use std::rc::Rc;
use victory_backend::resources::*;
use victory_formats::texture::Swizzle;
use victory_metal::metal::Metal;

const W: usize = 16;

/// A raw UAV in the resource table at user data 4: entry 0.
fn buffer_uav() -> [u8; 32] {
    let mut r = [0u8; 32];
    r[0] = 0x41;
    r[4..6].copy_from_slice(&[3, 3]);
    r[16] = 1;
    r[20..23].copy_from_slice(&[4, 4, 0]);
    r
}

/// A 2D texture view of `kind` (0 SRV, 3 UAV) in the resource table at user data 4, `entry`
/// entries (8 dwords each) from its start.
fn image(kind: u8, entry: u32, register: u32) -> [u8; 32] {
    let mut r = [0u8; 32];
    r[0] = 0x41;
    r[4..6].copy_from_slice(&[kind, 3]);
    r[8..12].copy_from_slice(&(entry * 8).to_le_bytes());
    r[12..16].copy_from_slice(&register.to_le_bytes());
    r[16] = 4;
    r[20..23].copy_from_slice(&[8, 4, 0]);
    r
}

/// A sampler in the sampler table at user data 5.
fn sampler() -> [u8; 32] {
    let mut r = [0u8; 32];
    r[0] = 0x41;
    r[4..6].copy_from_slice(&[1, 3]);
    r[20..23].copy_from_slice(&[4, 5, 1]);
    r
}

/// Reads the stencil through the view at resource-table entry 1 and the depth through entry 2,
/// as the RT lighting's tile classifier does (`image_gather4_lz` of the green channel), and
/// stores what it read through the raw UAV at entry 0, in dwords:
/// 0-3 `image_load` of texel (4, 4); 4-7 of texel (12, 4); 8-11 a gather of component 1 at
/// (0.25, 0.25), texels 3 and 4 in each direction; 12-15 at (0.75, 0.25), texels 11 and 12;
/// 16 the depth view's red at texel (4, 4).
const CS_READ: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xBE80_0305, // s_mov_b32 s0, s5
    0xBE81_0380, // s_mov_b32 s1, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xF40C_0405, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[10:11], 0x20
    0xF40C_0605, 0xFA00_0040, // s_load_dwordx8 s[24:31], s[10:11], 0x40
    0xF408_0800, 0xFA00_0000, // s_load_dwordx4 s[32:35], s[0:1], 0x0
    0x7E02_0284, // v_mov_b32 v1, 4
    0x7E04_0284, // v_mov_b32 v2, 4
    0x7E06_028C, // v_mov_b32 v3, 12
    0x7E08_0284, // v_mov_b32 v4, 4
    0x7E0A_02FF, 0x3E80_0000, // v_mov_b32 v5, 0.25
    0x7E0C_02FF, 0x3E80_0000, // v_mov_b32 v6, 0.25
    0x7E0E_02FF, 0x3F40_0000, // v_mov_b32 v7, 0.75
    0x7E10_02FF, 0x3E80_0000, // v_mov_b32 v8, 0.25
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF000_1F08, 0x0004_0A01, // image_load v[10:13], v[1:2], s[16:23] dmask:0xf dim:2D unorm
    0xF000_1F08, 0x0004_0E03, // image_load v[14:17], v[3:4], s[16:23] dmask:0xf dim:2D unorm
    0xF11C_0208, 0x0104_1205, // image_gather4_lz v[18:21], v[5:6], s[16:23], s[32:35] dmask:0x2 dim:2D
    0xF11C_0208, 0x0104_1607, // image_gather4_lz v[22:25], v[7:8], s[16:23], s[32:35] dmask:0x2 dim:2D
    0xF000_1108, 0x0006_1A01, // image_load v26, v[1:2], s[24:31] dmask:0x1 dim:2D unorm
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE078_0000, 0x8003_0A00, // buffer_store_dwordx4 v[10:13], off, s[12:15], 0
    0xE078_0010, 0x8003_0E00, // buffer_store_dwordx4 v[14:17], off, s[12:15], 0 offset:16
    0xE078_0020, 0x8003_1200, // buffer_store_dwordx4 v[18:21], off, s[12:15], 0 offset:32
    0xE078_0030, 0x8003_1600, // buffer_store_dwordx4 v[22:25], off, s[12:15], 0 offset:48
    0xE070_0040, 0x8003_1A00, // buffer_store_dword v26, off, s[12:15], 0 offset:64
    0xBF81_0000, // s_endpgm
];

/// Writes the stencil of a 16x16 texture through the `R8_UINT` view at resource-table entry 0,
/// as the material depth's writers do (`image_store`): 0x5A where x >= 8, 0x11 left of it. Lane i
/// of the wave of 32 writes column i & 15, rows i >> 4, + 2, ... + 14.
const CS_WRITE: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF40C_0405, 0xFA00_0000, // s_load_dwordx8 s[16:23], s[10:11], 0x0
    0x3602_008F, // v_and_b32 v1, 15, v0
    0x2C04_0084, // v_lshrrev_b32 v2, 4, v0
    0x7E08_02FF, 0x0000_005A, // v_mov_b32 v4, 0x5a
    0x7D86_0288, // v_cmp_le_u32 vcc, 8, v1
    0x0206_0891, // v_cndmask_b32 v3, 17, v4, vcc
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF020_1108, 0x0004_0301, // image_store v3, v[1:2], s[16:23] dmask:0x1 dim:2D unorm
    0x4A04_0482, // v_add_nc_u32 v2, 2, v2
    0xF020_1108, 0x0004_0301, // image_store v3, v[1:2], s[16:23] dmask:0x1 dim:2D unorm
    0x4A04_0482, // v_add_nc_u32 v2, 2, v2
    0xF020_1108, 0x0004_0301, // image_store v3, v[1:2], s[16:23] dmask:0x1 dim:2D unorm
    0x4A04_0482, // v_add_nc_u32 v2, 2, v2
    0xF020_1108, 0x0004_0301, // image_store v3, v[1:2], s[16:23] dmask:0x1 dim:2D unorm
    0x4A04_0482, // v_add_nc_u32 v2, 2, v2
    0xF020_1108, 0x0004_0301, // image_store v3, v[1:2], s[16:23] dmask:0x1 dim:2D unorm
    0x4A04_0482, // v_add_nc_u32 v2, 2, v2
    0xF020_1108, 0x0004_0301, // image_store v3, v[1:2], s[16:23] dmask:0x1 dim:2D unorm
    0x4A04_0482, // v_add_nc_u32 v2, 2, v2
    0xF020_1108, 0x0004_0301, // image_store v3, v[1:2], s[16:23] dmask:0x1 dim:2D unorm
    0x4A04_0482, // v_add_nc_u32 v2, 2, v2
    0xF020_1108, 0x0004_0301, // image_store v3, v[1:2], s[16:23] dmask:0x1 dim:2D unorm
    0xBF81_0000, // s_endpgm
];

type Tex = Rc<<Metal as ResourceBackend>::Texture>;

/// A title with a 16x16 depth and stencil target of title format `format` (the host keeps it as
/// `D32FloatS8`), a colour target, and heaps of the views the programs and draws read:
/// resource entries 0 a raw buffer UAV of 64 dwords at `VA_A`, 1 the stencil view (`stencil`), 2
/// the depth view (`depth_view`), 3 a white texture for the draws, 4 an `R8_UINT` UAV of the
/// target; sampler entry 0.
struct Rig {
    t: Title<Metal>,
    f: Fixture,
    depth: Tex,
    color: Tex,
    rheap: Rc<NativeHeap<Metal>>,
    sheap: Rc<NativeHeap<Metal>>,
    records: Vec<u32>,
}

impl Rig {
    fn new(format: u32, stencil: u32, depth_view: u32) -> Option<Rig> {
        let t = title()?;
        let f = Fixture::new(&t);
        // Flags 2 | 4: a depth target compute also writes.
        let res = crate::resource::test_texture_at(VA_A + 0x4_0000, (W as u64, W as u32), 1, format, Swizzle::LINEAR.0, 2 | 4);
        let desc = crate::resource::texture_info(res).unwrap().desc().unwrap();
        assert_eq!(desc.format, Format::D32FloatS8, "DXGI {format}");
        let depth = t.host.texture(&desc).unwrap();
        t.host.register_texture(res as usize, &depth);
        let mut rt = TextureDesc::d2(Format::Rgba8Unorm, W, W);
        rt.render_target = true;
        let color = t.host.texture(&rt).unwrap();
        let white = t.host.texture(&TextureDesc::d2(Format::Rgba8Unorm, 1, 1)).unwrap();
        t.host.backend.upload_texture(&white, 0, 0, &[255; 4], 4, 0);
        let white_key = super::heap_tests::texture_object((1, 1), 0);
        t.host.register_texture(white_key, &white);

        let records = vec![0u32; 8 * 6];
        let start = records.as_ptr() as u64;
        let rheap = t.host.heap(HeapKind::Resource, start, 5).unwrap();
        let sheap = t.host.heap(HeapKind::Sampler, start + 5 * 32, 1).unwrap();
        let mut resource = [0u32; 14];
        resource[0] = 1;
        let mut view = [0u32; 16];
        (view[1], view[4], view[8]) = (1, 64, 1);
        [view[10], view[11]] = halves(VA_A);
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, start);
        // Texture2D views of one mip, the default component mapping.
        for (n, fmt) in [(1, stencil), (2, depth_view)] {
            crate::descriptor::create_srv(std::ptr::null(), res, &[fmt, 4, 5768, 0, 0, 1, 0, 0, 0, 0], start + 32 * n);
        }
        crate::descriptor::create_srv(std::ptr::null(), white_key as _, &[28, 4, 5768, 0, 0, 1, 0, 0, 0, 0], start + 96);
        let mut sw = [0u32; 27];
        (sw[1], sw[2], sw[6], sw[7], sw[8]) = (1, 1, 3, 3, 3);
        crate::descriptor::create_sampler_x(std::ptr::null(), &sw, start + 5 * 32);
        for n in 0..4 {
            assert!(t.host.mirror(start + 32 * n).unwrap(), "entry {n}");
        }
        assert!(t.host.mirror(start + 5 * 32).unwrap());
        // R8_UINT, TEXTURE2D, mip 0: the stencil plane's unordered view.
        crate::descriptor::create_uav(std::ptr::null(), res, std::ptr::null(), &[62u32, 4, 0, 0, 0, 0, 0, 0, 0, 0], start + 128);
        assert!(t.host.mirror(start + 128).unwrap());
        f.put(0x2_0000, &[CANARY; 64]);
        Some(Rig { t, f, depth, color, rheap, sheap, records })
    }

    fn compute(&mut self, words: &[u32], records: &[[u8; 32]], name: &str) -> Rc<crate::native::list::ComputePso<Metal>> {
        let cs = shaders::translate(&crate::pipeline::test_compute_container(words, records, 7)).unwrap();
        let Pipe::Compute(pso) = self.t.compute_pipe(&cs, name) else { panic!("{:?}", self.t.shaders) };
        assert_eq!(self.t.shaders.refusals(), 0, "{:?}", self.t.shaders.refused);
        pso
    }

    /// A list with the targets bound, the colour cleared to blue and the depth and stencil to
    /// 1.0 and `stencil`.
    fn list(&self, stencil: u8) -> NativeList<Metal> {
        let mut l = NativeList::default();
        l.set_render_targets(std::slice::from_ref(&self.color), Some(&self.depth));
        l.clear_render_target(&self.color, [0.0, 0.0, 1.0, 1.0]);
        l.clear_depth_stencil(&self.depth, Some(1.0), Some(stencil));
        l.set_heaps(Some(&self.rheap), Some(&self.sheap));
        l
    }

    /// A draw of a triangle over the whole target at depth `z` in `colour`, with `pso`.
    fn draw(&self, l: &mut NativeList<Metal>, pso: &Rc<<Metal as GraphicsBackend>::RenderPipeline>, at: usize, z: f32, colour: [f32; 4]) {
        let v = |x: f32, y: f32| [x, y, 0.5, 0.5, colour[0], colour[1], colour[2], colour[3]];
        self.f.put(0x2_0000 + at, &[v(-1.0, -1.0), v(3.0, -1.0), v(-1.0, 3.0)]);
        l.set_graphics_pipeline(pso, Topology::Triangles);
        l.set_graphics_root_constants(0, &[z.to_bits(), 0, 0, 0]);
        l.set_graphics_root_table(1, &self.rheap, 3);
        l.set_graphics_root_table(2, &self.sheap, 0);
        l.set_vertex_buffer(0, VA_A + at as u64);
        l.draw_instanced(3, 1, 0, 0).unwrap();
    }

    /// The draws' pipeline with `stencil` (both faces) and `depth_test`.
    fn pipeline(&self, stencil: (Compare, StencilOp), depth_test: Option<(bool, Compare)>) -> Rc<<Metal as GraphicsBackend>::RenderPipeline> {
        let face = StencilFace { fail: StencilOp::Keep, depth_fail: StencilOp::Keep, pass: stencil.1, compare: stencil.0 };
        let attr = |format, offset| VertexAttr { format, slot: 0, offset };
        self.t
            .host
            .render_pipeline(&RenderPipelineDesc {
                vs: &fixture("tri_vs"),
                ps: Some(&fixture("tri_ps")),
                vs_layout: None,
                ps_layout: None,
                attributes: &[attr(VertexFormat::Float2, 0), attr(VertexFormat::Float2, 8), attr(VertexFormat::Float4, 16)],
                streams: &[VertexStream { slot: 0, stride: 32, per_instance: false }],
                color: &[Format::Rgba8Unorm],
                depth: Some(Format::D32FloatS8),
                depth_test,
                stencil: Some(StencilState { read_mask: 0xff, write_mask: 0xff, front: face, back: face }),
                cull: Cull::None,
                ..Default::default()
            })
            .unwrap()
    }

    /// Records [`CS_READ`] into `l`.
    fn read(&mut self, l: &mut NativeList<Metal>) {
        let pso = self.compute(CS_READ, &[buffer_uav(), image(0, 1, 0), image(0, 2, 1), sampler()], "stencil read");
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &self.rheap, 0);
        l.set_compute_root_table(1, &self.sheap, 0);
        l.dispatch(1, 1, 1).unwrap();
    }

    fn colour(&self, x: usize, y: usize) -> [u8; 4] {
        let mut out = vec![0u8; W * W * 4];
        self.t.host.backend.read_texture(&self.color, 0, 0, &mut out, W * 4, 0);
        out[(y * W + x) * 4..][..4].try_into().unwrap()
    }
}

/// What [`CS_READ`] stored: the stencil `left` of x = 8 and `right` of it, read through a
/// stencil view, in green, by `image_load` and by a gather of component 1; and the depth.
fn expect_read(f: &Fixture, left: u32, right: u32, depth: f32, what: &str) {
    let got = f.get(0x2_0000, 17);
    // Guess (see `victory_metal::gfx::stencil_view`): (0, stencil, 0, 1), as D3D12 reads it.
    assert_eq!(got[0..4], [0, left, 0, 1], "{what}: load left of x = 8; all: {got:x?}");
    assert_eq!(got[4..8], [0, right, 0, 1], "{what}: load right of x = 8; all: {got:x?}");
    assert_eq!(got[8..12], [left; 4], "{what}: gather of green left of x = 8; all: {got:x?}");
    assert_eq!(got[12..16], [right; 4], "{what}: gather of green right of x = 8; all: {got:x?}");
    assert_eq!(f32::from_bits(got[16]), depth, "{what}: the depth view; all: {got:x?}");
}

/// A draw writes the stencil (REPLACE, reference 0x5A) left of x = 8 over a stencil cleared to
/// 0x11, and its depth 0.25 everywhere; a compute program then reads it through a stencil-plane
/// view of title format `stencil` (load, and gather of component 1) and gets 0x5A and 0x11, and
/// the depth through the depth-plane view `depth_view`, unchanged.
fn a_draws_stencil_reads_through_a_stencil_view(format: u32, stencil: u32, depth_view: u32) {
    let Some(mut r) = Rig::new(format, stencil, depth_view) else { return };
    let replace = r.pipeline((Compare::Always, StencilOp::Replace), Some((true, Compare::Always)));
    let mut l = r.list(0x11);
    l.set_stencil_ref(0x5A);
    l.set_scissor(Some([0, 0, 8, W as i32]));
    r.draw(&mut l, &replace, 0x1000, 0.25, [1.0, 0.0, 0.0, 1.0]);
    l.set_scissor(Some([8, 0, W as i32, W as i32]));
    l.set_stencil_ref(0x11);
    r.draw(&mut l, &replace, 0x1100, 0.25, [1.0, 0.0, 0.0, 1.0]);
    r.read(&mut l);
    super::run(&r.t.host, &[&l]);
    expect_read(&r.f, 0x5A, 0x11, 0.25, &format!("DXGI {format}, stencil view {stencil}"));
    assert_eq!(r.colour(4, 4), [255, 0, 0, 255]);
    drop(r.records);
}

/// (a) `D32_FLOAT_S8X24_UINT` (19) and an `X32_TYPELESS_G8X24_UINT` (22) view; the depth through
/// `R32_FLOAT_X8X24_TYPELESS` (21).
#[test]
fn a_draws_stencil_reads_through_an_x32_g8x24_view() {
    a_draws_stencil_reads_through_a_stencil_view(19, 22, 21);
}

/// (b) The console's `D16_UNORM_S8_UINT` (118, the RT lighting's material depth) and its
/// `X16_TYPELESS_G8_UINT` (120) view; the depth through its `R16_UNORM_X8_TYPELESS` (119).
#[test]
fn a_draws_stencil_reads_through_the_consoles_x16_g8_view() {
    a_draws_stencil_reads_through_a_stencil_view(118, 120, 119);
}

/// (d) Compute writes the stencil through an `R8_UINT` unordered view of a depth and stencil
/// target (0x5A where x >= 8, 0x11 left of it); a draw then tests EQUAL 0x5A and paints green
/// right of x = 8 alone. A second draw replaces the stencil of rows 0 to 7 with 0x33 and a compute
/// read of the stencil view sees that. Metal cannot write a depth and stencil texture from a
/// shader: before, the unordered view was the depth texture itself, the writes reached nothing
/// the test saw, and the stencil stayed 0.
#[test]
fn compute_writes_the_stencil_a_draw_tests_and_a_view_reads() {
    let Some(mut r) = Rig::new(118, 120, 119) else { return };
    assert!(
        r.t.host.plane_twin_of(&r.depth, crate::native::host::Plane::Stencil).is_some(),
        "the R8_UINT unordered view made a stencil twin"
    );
    assert!(r.t.host.twin_of(&r.depth).is_none(), "and no depth twin");
    let write = r.compute(CS_WRITE, &[image(3, 0, 0)], "stencil write");
    let test = r.pipeline((Compare::Equal, StencilOp::Keep), None);
    let replace = r.pipeline((Compare::Always, StencilOp::Replace), None);
    let mut l = r.list(0);
    l.set_compute_pipeline(&write);
    l.set_compute_root_table(0, &r.rheap, 4);
    l.dispatch(1, 1, 1).unwrap();
    l.set_stencil_ref(0x5A);
    r.draw(&mut l, &test, 0x1000, 0.5, [0.0, 1.0, 0.0, 1.0]);
    l.set_stencil_ref(0x33);
    l.set_scissor(Some([0, 0, W as i32, 8]));
    r.draw(&mut l, &replace, 0x1100, 0.5, [1.0, 0.0, 0.0, 1.0]);
    r.read(&mut l);
    super::run(&r.t.host, &[&l]);
    assert_eq!(r.colour(4, 12), [0, 0, 255, 255], "stencil 0x11 left of x = 8: not drawn");
    assert_eq!(r.colour(12, 12), [0, 255, 0, 255], "stencil 0x5A right of it: drawn");
    assert_eq!(r.colour(4, 4), [255, 0, 0, 255], "the second draw");
    expect_read(&r.f, 0x33, 0x33, 1.0, "after the second draw");
    drop(r.records);
}
