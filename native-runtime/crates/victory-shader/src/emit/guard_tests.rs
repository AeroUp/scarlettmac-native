//! Lane guards and lane conditions as written (#20): synthetic wave32 GFX10 sequences (encoded
//! by hand, opcodes from `gfx10/opcodes.rs`), each followed by stores of the VGPRs it writes, and
//! the selects the translation writes for them. What the values are on the GPU is checked in
//! `victory-gpu` (`native/guard_tests.rs`).

use super::lower::{self, Lowered, Parts};
use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use crate::{io, ir, resource, structure};

/// `v_mov_b32 v1, 0; v_mov_b32 v2, 0; v_mov_b32 v5, 0; v_mov_b32 v8, 0; v_mov_b32 v9, 0`.
const PRELUDE: &[u32] = &[
    0x7E02_0280,
    0x7E04_0280,
    0x7E0A_0280,
    0x7E10_0280,
    0x7E12_0280,
];
/// `global_store_dword v[8:9], v1, off` (and v2, v5), `s_endpgm`.
const EPILOGUE: &[u32] = &[
    0xDC70_8000,
    0x007D_0108,
    0xDC70_8000,
    0x007D_0208,
    0xDC70_8000,
    0x007D_0508,
    0xBF81_0000,
];

/// `v_cmp_gt_u32 vcc, 5, v0; s_and_saveexec_b32 s4, vcc_lo`: lanes 0 to 4 run on.
const LANES_BELOW_5: [u32; 2] = [0x7D88_0085, 0xBE84_3C6A];
/// `v_cmp_gt_u32 vcc, 10, v0; s_and_saveexec_b32 s4, vcc_lo`: lanes 0 to 9.
const LANES_BELOW_10: [u32; 2] = [0x7D88_008A, 0xBE84_3C6A];
/// `s_or_b32 exec_lo, exec_lo, s4`: the lanes back.
const RESTORE: u32 = 0x887E_047E;
/// `v_add_nc_u32 v1, 1, v1`.
const V1_PLUS_1: u32 = 0x4A02_0281;
/// `v_xor_b32 v2, 7, v1`.
const V2_IS_V1_XOR_7: u32 = 0x3A04_0287;
/// `v_readlane_b32 s6, v1, 7`.
const S6_IS_LANE_7_OF_V1: [u32; 2] = [0xD760_0006, 0x0001_0F01];
/// `v_mov_b32 v5, s6`.
const V5_IS_S6: u32 = 0x7E0A_0206;
/// `s_mov_b32 s6, 0`.
const S6_IS_0: u32 = 0xBE86_0380;

/// Lowers PRELUDE, `body` and EPILOGUE as a 32-lane compute program of 32 threads.
fn lowered(body: &[u32]) -> Lowered {
    let words: Vec<u32> = [PRELUDE, body, EPILOGUE].concat();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [32, 1, 1],
            float_mode: None,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower::lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        atomic_locks: false,
        bias_as_gradients: false,
        narrow_waves: false,
        wave32_host: false,
        zero_copy_memory: false,
        rect_list: false,
        copy_params: [0; 32],
        refuse_unknown_kept_lanes: false,
        pair_spin_probe: None,
        view_marks: false,
    })
    .unwrap()
}

fn run(body: &[u32]) -> Vec<u32> {
    [&LANES_BELOW_5[..], body, &[RESTORE]].concat()
}

/// The selects the translation writes for `body` beyond those of an empty run (the stores'
/// own).
fn selects(body: &[u32]) -> usize {
    lowered(body).selects - lowered(&run(&[])).selects
}

#[test]
fn a_run_under_one_guard_selects_each_register_once() {
    // Four writes of v1 and two of v2 under one guard: one select each, where the run ends (a
    // select per write made six).
    let body = run(&[
        V1_PLUS_1,
        V2_IS_V1_XOR_7,
        V1_PLUS_1,
        V1_PLUS_1,
        V2_IS_V1_XOR_7,
        V1_PLUS_1,
    ]);
    assert_eq!(selects(&body), 2);
}

#[test]
fn a_lane_read_in_a_run_reads_the_value_its_lane_kept() {
    // `v_readlane` of lane 7, outside the guard, reads the value lane 7 kept: the select of the
    // run's first write is made for it, and the run's other writes still select once.
    let with = run(&[
        V1_PLUS_1,
        S6_IS_LANE_7_OF_V1[0],
        S6_IS_LANE_7_OF_V1[1],
        V1_PLUS_1,
        V5_IS_S6,
    ]);
    let without = run(&[S6_IS_0, V1_PLUS_1, V1_PLUS_1, V5_IS_S6]);
    assert_eq!(selects(&without), 2);
    assert_eq!(selects(&with), 3);
}

#[test]
fn a_read_under_another_guard_reads_the_select() {
    // v1 written for lanes 0 to 4, then for lanes 0 to 9: lanes 5 to 9 read what they kept, so
    // the first select stays.
    let body = [
        &LANES_BELOW_5[..],
        &[V1_PLUS_1, RESTORE],
        &LANES_BELOW_10[..],
        &[V1_PLUS_1, RESTORE],
    ]
    .concat();
    assert_eq!(selects(&body), 2);
    // The same two writes under one guard: one.
    assert_eq!(selects(&run(&[V1_PLUS_1, V1_PLUS_1])), 1);
}

/// `v_mul_f32 v1, 1.0, v1`, `v_mul_f32 v1, -1.0, v1` and `v_mul_f32 v1, v1, v1`.
const V1_TIMES_ONE: u32 = 0x1002_02F2;
const V1_TIMES_MINUS_ONE: u32 = 0x1002_02F3;
const V1_SQUARED: u32 = 0x1002_0301;

/// The hardware's multiply reads a denormal as zero, also when the other factor is 1.0 or -1.0
/// (the compiler's way to canonicalise or negate a float). A host compiler folds a multiply by
/// one away and the denormal would pass, so that product is written as the flush itself: one
/// select on the bits, where a multiply of two registers writes none.
#[test]
fn a_multiply_by_one_flushes_a_denormal_itself() {
    assert_eq!(selects(&[V1_SQUARED]), 0);
    assert_eq!(selects(&[V1_TIMES_ONE]), 1);
    assert_eq!(selects(&[V1_TIMES_MINUS_ONE]), 1);
}
