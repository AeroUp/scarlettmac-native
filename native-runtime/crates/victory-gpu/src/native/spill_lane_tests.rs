//! An SGPR spilled to a VGPR lane, restored after an if that `s_cbranch_execz` skips when no lane
//! is on, and read only ANDed (here NANDed) with EXEC: on the skip's edge EXEC is empty, so the
//! lane's content there (a dword with no host value, as a sampler descriptor's is) changes no bit
//! the program uses (`victory_shader`'s `Lower::spill_read_past_empty_exec`). GFX10 programs of
//! our own, run on Metal and checked lane by lane against what the console computes. Skipped
//! without the Metal Shader Converter.

use super::addr_tests::{CANARY, Fixture, VA_A, dispatch, halves, title, try_translate_wave};
use crate::native::shaders;

/// Pool offset of `dst` (`s[2:3]`), at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;
const WORDS: usize = 512 / 4;

/// `v_add_nc_u32 v8, offset, v7; global_store_dword v8, v, s[2:3]` (`v7` the lane's byte
/// offset).
fn store(w: &mut Vec<u32>, offset: u32, v: u32) {
    w.extend([0x25 << 25 | 8 << 17 | 7 << 9 | 255, offset]);
    w.extend([0xDC00_8000 | 0x1C << 18, 8 | v << 8 | 2 << 16]);
}

/// Lane 0 of `v3` holds `s_cselect_b32 s20, 1, 0` (SCC on entry: no number); an if over the lanes
/// below `arm` (`s_and_saveexec_b32 s18`, skipped by `s_cbranch_execz`) sets `v1` and spills
/// `inner` (the lanes below 8 as a number) to that lane, the skip's own block writes lane 1; at
/// the join the lane is restored to `s20`, `s_nand_b32 s20, s20, exec_lo`, EXEC restored from
/// `s18` and ANDed with `s20`, and the lanes left set `v2`. `v1` is stored at 0, `v2` at 256.
fn program(arm: u32) -> Vec<u32> {
    let mut w = vec![
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x8514_8081, // s_cselect_b32 s20, 1, 0
        0xD761_0003,
        0x0001_0014, // v_writelane_b32 v3, s20, 0
        0x7D88_0000 | (128 + arm), // v_cmp_gt_u32 vcc_lo, arm, v0
        0xBE92_3C6A, // s_and_saveexec_b32 s18, vcc_lo
        0xBF88_0006, // s_cbranch_execz SKIP
        0xBE93_03FF,
        0xFF,        // s_mov_b32 s19, 0xff
        0xD761_0003,
        0x0001_0013, // v_writelane_b32 v3, s19, 0
        0x7E02_0281, // v_mov_b32 v1, 1
        0xBF82_0002, // s_branch JOIN
        0xD761_0003,
        0x0001_0280, // SKIP: v_writelane_b32 v3, 0, 1
        0xD760_0014,
        0x0001_0103, // JOIN: v_readlane_b32 s20, v3, 0
        0x8C14_7E14, // s_nand_b32 s20, s20, exec_lo
        0xBEFE_0312, // s_mov_b32 exec_lo, s18
        0x877E_7E14, // s_and_b32 exec_lo, s20, exec_lo
        0xBF88_0001, // s_cbranch_execz END
        0x7E04_0281, // v_mov_b32 v2, 1
        0xBEFE_0312, // END: s_mov_b32 exec_lo, s18
    ];
    store(&mut w, 0, 1);
    store(&mut w, 256, 2);
    w.push(0xBF81_0000); // s_endpgm
    w
}

/// Every lane runs the arm or skips it: a lane in the arm restores the lanes below 8 and keeps
/// EXEC's lanes outside them; with no lane in the arm the wave takes the skip, EXEC is empty at
/// the NAND and every lane is kept.
#[test]
fn a_spill_lane_read_only_with_an_empty_exec_needs_nothing_from_the_skip() {
    let Some(t) = title() else { return };
    let mut t = t;
    let f = Fixture::new(&t);
    for arm in [0u32, 5, 20, 32] {
        let cs = try_translate_wave(&program(arm), 5, 0, 32, false, shaders::options())
            .unwrap_or_else(|e| panic!("arm {arm}: {e}"));
        f.put(DST, &[CANARY; WORDS]);
        let [c, d] = halves(VA_A + 0x4_0000);
        dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
        let got = f.get(DST, WORDS);
        // The console: the arm's lanes are those below `arm`; after it EXEC keeps the lanes not
        // in `0xff & arm's lanes`, or every lane where no lane ran the arm.
        let kept_from = if arm == 0 { 0 } else { arm.min(8) };
        for l in 0..32 {
            assert_eq!(got[l as usize], u32::from(l < arm), "arm {arm}: v1 of lane {l}");
            assert_eq!(got[64 + l as usize], u32::from(l >= kept_from), "arm {arm}: v2 of lane {l}");
        }
    }
}
