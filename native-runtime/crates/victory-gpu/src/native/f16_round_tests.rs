//! f16 results round as the program's initial `FLOAT_MODE` says (`COMPUTE_PGM_RSRC1` bits 3:2):
//! the upscaler's compute programs start in 0xCC, f16 toward zero, so `v_fma_mixlo_f16` of
//! 70000.0 is 65504 (0x7bff) there and infinity under 0xC0 (nearest even). Skipped without the
//! Metal Shader Converter.

use super::addr_tests::{Fixture, VA_A, dispatch, halves, title, try_translate_native};
use crate::native::shaders;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

/// Pool offset of `dst`, at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;

/// Three `v_fma_mixlo_f16 vN, x, 1.0, 0` (the high half 0), each stored to its own 64-dword row
/// of `dst`: of 70000.0, -70000.0, and 1 + 3 * 2^-12 (three quarters of an f16 step above 1.0).
const WORDS: [u32; 23] = [
    0x7E04_02FF, 0x4788_B800, // v_mov_b32 v2, 70000.0
    0x7E06_02FF, 0xC788_B800, // v_mov_b32 v3, -70000.0
    0x7E08_02FF, 0x3F80_1800, // v_mov_b32 v4, 1 + 3 * 2^-12
    0x7E0A_0280, // v_mov_b32 v5, 0
    0x7E0C_0280, // v_mov_b32 v6, 0
    0x7E0E_0280, // v_mov_b32 v7, 0
    0xCC21_0005, 0x0201_E502, // v_fma_mixlo_f16 v5, v2, 1.0, 0
    0xCC21_0006, 0x0201_E503, // v_fma_mixlo_f16 v6, v3, 1.0, 0
    0xCC21_0007, 0x0201_E504, // v_fma_mixlo_f16 v7, v4, 1.0, 0
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0xDC70_8000, 0x0002_0501, // global_store_dword v1, v5, s[2:3]
    0xDC70_8100, 0x0002_0601, // global_store_dword v1, v6, s[2:3] offset:256
    0xDC70_8200, 0x0002_0701, // global_store_dword v1, v7, s[2:3] offset:512
    0xBF81_0000, // s_endpgm
];

fn mixes_in(float_mode: u8) -> Option<Vec<u32>> {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 5,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [64, 1, 1],
            float_mode: Some(float_mode),
        }),
        code: WORDS.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut t = title()?;
    let f = Fixture::new(&t);
    let cs = try_translate_native(&native, shaders::options()).expect("emit");
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    Some(f.get(DST, 3 * 64))
}

#[test]
fn f16_results_round_as_the_initial_float_mode_says() {
    let Some(toward_zero) = mixes_in(0xCC) else { return };
    assert_eq!(toward_zero[..64], [0x7BFF; 64], "0xCC: 70000 to 65504");
    assert_eq!(toward_zero[64..128], [0xFBFF; 64], "0xCC: -70000 to -65504");
    assert_eq!(toward_zero[128..], [0x3C00; 64], "0xCC: the last bit toward zero");
    let Some(nearest) = mixes_in(0xC0) else { return };
    assert_eq!(nearest[..64], [0x7C00; 64], "0xC0: 70000 to infinity");
    assert_eq!(nearest[64..128], [0xFC00; 64], "0xC0: -70000 to -infinity");
    assert_eq!(nearest[128..], [0x3C01; 64], "0xC0: the last bit to nearest");
}
