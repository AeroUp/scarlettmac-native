# ScarlettMac Native

Native Xbox Series S runtime for Apple Silicon Macs. No Wine, CrossOver or D3DMetal: it runs the title's x86-64 code through Rosetta, implements Xbox and Windows services in Rust, and sends graphics work directly to Metal.

> [!IMPORTANT]
> **The native runtime reaches the Series S opening. Gameplay is still unavailable.** Models can stretch or break, lighting is incomplete, and world frame times are still too high for play.

[Build the native runtime](#build-the-native-runtime) · [Apple Silicon specs and FPS estimates](docs/apple-silicon.md) · [Native run details](docs/native-series-s.md)

## Native Series S progress

![Estimated progress, four of ten milestones demonstrated](assets/native-progress.svg)

The bar counts ten equally weighted milestones. It tracks verified outcomes and gives no release date.

| Demonstrated · 4 | Open · 6 |
| --- | --- |
| Native boot, menus and input, loading the opening, presenting world frames | Correct models, correct lighting and shadows, roughly 8 GiB footprint, sustained 5 FPS in the opening, stable world runs across repeats, verified gameplay controls |

In the latest windowed run on the **18 GiB M3 Pro** (build 85459998, November 28), the opening ran for **21 minutes**, the longest so far, before the game's watchdog. **0.8% of draws** were dropped by refused shaders, compute that used to be lost while its pipeline compiled now waits for it, and swap no longer grew during the run. The models' spikes and shards are gone. The world below the sky is still unlit, and the footprint is still about 12 GiB. See the [run details](docs/native-series-s.md) and the [open issues](https://github.com/AeroUp/scarlettmac-native/issues) for what's being worked on.

## Build the native runtime

Use an Apple Silicon Mac with macOS 15 or later, Rosetta, Xcode command-line tools, rustup, and Apple's Metal Shader Converter 3.0 or later. Supply your own legally obtained game files and keep them outside the checkout. [Metal Shader Converter](https://developer.apple.com/metal/shader-converter/)

```sh
git clone https://github.com/AeroUp/scarlettmac-native.git
cd scarlettmac-native/native-runtime
tools/macos/native-setup.sh
tools/macos/run-native.sh --console series-s /path/to/your/game/folder
```


## Native status

<p align="center">
  <img src="https://img.shields.io/badge/runtime-native%20Metal-0091FF" alt="Native Metal runtime">
  <img src="https://img.shields.io/badge/console-Series%20S%20(720p%20→%20MetalFX)-107C10" alt="Series S profile">
  <img src="https://img.shields.io/badge/tested-M3%20Pro%2018%20GB-5832A8" alt="Tested on M3 Pro 18 GB">
  <img src="https://img.shields.io/badge/playable-no-D1242F" alt="Not playable">
</p>

| Area | Status on the 18 GB M3 Pro |
| --- | --- |
| Boot, menus, input | ✅ Works |
| Loading the opening | ✅ Works |
| Presenting world frames | ✅ Works, in a window, 720p internal with MetalFX upscale |
| Frame rate | 🟥 0.2–0.8 FPS in the world on 18 GB (memory-bound: the game pages to swap); 36 GB Macs report about 4–5 FPS. Target 5 FPS |
| Memory | 🟥 12–13 GB footprint, mostly the title's own 7.4 GB plus ~1–3 GB of texture copies. Swap no longer grows during a run. Target about 9 GB |
| Models | 🟨 Spikes and shards fixed (buffer views over title memory with holes now read real pages, zeros only in the holes). Needs confirmation in a lit scene |
| Lighting | 🟨 Sky, clouds and character detail render. The ground is still unlit: the lighting and GI compute was being dropped while its pipelines compiled, and that's fixed now and being verified |
| Shadows | 🟥 Not confirmed on screen yet |
| Dropped draws | ✅ 0.8% dropped by refused shaders (target under 1%). Compute that used to be dropped while its pipeline compiled now waits for it |
| Stability | 🟨 Longest run 21 minutes (Nov 28, build 85459998). Runs still end on the game's watchdog; target 30 minutes |
| Gameplay | 🟥 Not reached |

## Screenshots from native runs

All captured on an M3 Pro (18 GB) running the Series S profile in a window, November 27–28, 2026. The overlay in the top left is the run HUD (F3).

<p align="center"><a href="assets/native/jersey-sunset.jpg"><img src="assets/native/jersey-sunset.jpg" width="860" alt="Character in a number 15 jersey against a cloudy sunset sky"></a><br><strong>21-minute run (November 28, build 85459998)</strong><br>Clean character model and sky. The ground is still unlit.</p>

<table>
  <tr>
    <td width="50%" align="center"><a href="assets/native/models-before.jpg"><img src="assets/native/models-before.jpg" width="420" alt="Opening credits scene covered in black shards"></a><br><strong>Before: shards and spikes</strong><br>Model vertex buffers with holes were read as all zeros.</td>
    <td width="50%" align="center"><a href="assets/native/models-after.jpg"><img src="assets/native/models-after.jpg" width="420" alt="The same credits scene with clean geometry"></a><br><strong>After: the same moment</strong><br>Real pages are read, with zeros only in the holes.</td>
  </tr>
</table>

<p align="center"><a href="assets/native/lit-world.jpg"><img src="assets/native/lit-world.jpg" width="860" alt="Lit character, cloudy sky and lit props in the Series S opening"></a><br><strong>First lit world (November 28, build 1edbd4db)</strong><br>The descriptor fix let Metal build the lighting shaders.</p>

<table>
  <tr>
    <td width="50%" align="center"><a href="assets/native/sunset-silhouette.jpg"><img src="assets/native/sunset-silhouette.jpg" width="420" alt="Sunset sky over dark geometry with a character silhouette"></a><br><strong>Opening at 10 minutes</strong><br>Sky renders; the ground and character are still unlit.</td>
    <td width="50%" align="center"><a href="assets/native/credits-horizon.jpg"><img src="assets/native/credits-horizon.jpg" width="420" alt="Dusk horizon with a character silhouette and pink credits"></a><br><strong>Opening credits over the horizon</strong><br>12.5 minutes in, no crash.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/native/industrial-dusk.jpg"><img src="assets/native/industrial-dusk.jpg" width="420" alt="Industrial structures silhouetted at dusk with credits"></a><br><strong>Industrial skyline</strong><br>Geometry draws, but lighting is missing.</td>
    <td align="center"><a href="assets/native/night-town.jpg"><img src="assets/native/night-town.jpg" width="420" alt="Night town with lit windows and a dark foreground"></a><br><strong>Night town</strong><br>Lit windows show; the foreground stays black.</td>
  </tr>
  <tr>
    <td colspan="2" align="center"><a href="assets/native/black-world.jpg"><img src="assets/native/black-world.jpg" width="420" alt="Black world behind credits"></a><br><strong>The black-world bug</strong><br>Before the light-list shader fix, the world behind the credits was black.</td>
  </tr>
</table>

## Credits and license

This is a fork of [paveledits/ScarlettMac](https://github.com/paveledits/ScarlettMac). Its CrossOver/XCL builds and their captures live upstream; the `patches/` and `runtime-preview/` folders are kept from it. The native runtime builds on [VIctory-macOS](https://github.com/pragyaangaur/VIctory-macOS), XCL by [ivall](https://github.com/ivall/xcl) and macOS work by [utkarshxdev](https://github.com/utkarshxdev/xcl-mac).

The XCL-derived patches use [GPL-2.0-only](LICENSE). The runtime preview and native runtime use [GPL-3.0-or-later](runtime-preview/LICENSE). See [source notices](SOURCE-NOTICES.md).
