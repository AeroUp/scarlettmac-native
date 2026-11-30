# Native Metal backend

Design notes for running `victory-gpu` on Metal with no Wine, and the results of the first
prototype (`crates/victory-metal`). Measured on an Apple M5 Pro, macOS 27.2, 48 GB, 16 KiB pages.
Nothing here changes the D3D12 path.

## Why

Under Wine and D3DMetal most of a frame goes to the layering, not the GPU work:

- the host GPU cannot read title memory, so `shadow.rs` keeps host copies of title buffers, `watch.rs`
  write-guards title pages (64 KiB blocks, vectored fault handler) to know what changed, `memory.rs`
  and `texture.rs` refresh copies before each submission, and shader writes are copied back
  (`Shadow::copy_back_page`, the page bitmaps of `victory_shader::emit` "Title memory");
- `host.rs` waits for every submission (`shortcut: every submission is waited for`), 17-35 per
  frame, at about 5-8 ms each.

Apple Silicon and the console both have one memory the CPU and GPU share, which is what the title
already assumes ("a resource's GPU address is its CPU address"). On Metal that can be literally true.

## 1. D3D12 concepts onto Metal

| victory-gpu (D3D12.X on host D3D12) | Metal |
|---|---|
| `host.rs`: one device, one direct queue | one `MTLDevice`, one or more `MTLCommandQueue` |
| `queue.rs`, `hold.rs`: queues, Signals, memory-value waits across queues | `MTLCommandQueue`s; Signal/Wait on `MTLSharedEvent`, or `MTLEvent` within one device. Waits on memory values (`Wait32BitValueX`, a graphics list writes the word) stay a host-side hold (`hold.rs` logic) or become shared-event signals when both lists are known |
| `list.rs`: command allocator + list, recorded as the title calls methods | `MTLCommandBuffer` per submission segment; draws and dispatches go into one `MTLRenderCommandEncoder` / `MTLComputeCommandEncoder` per pass. Allocators disappear (command buffers are transient). A list cut at a wait (`hold.rs`) is two command buffers |
| `ExecuteCommandLists` + wait | `commit()` with no wait; completion by `addCompletedHandler` or a shared-event value |
| `fence.rs`: 64-bit value, events | `MTLSharedEvent`: `encodeSignalEvent`, `encodeWaitForEvent`, CPU `waitUntilSignaledValue`, or `notifyListener` instead of a wait |
| root signature (`root.rs`, `pipeline/host.rs`: per-stage root constants, root views, static samplers, directly indexed heaps) | the converter's top-level argument buffer, bound at buffer slot 2: root constants inline, root SRV/UAV/CBV as 64-bit GPU addresses, descriptor tables as GPU addresses of table memory. Static samplers are baked into the pipeline |
| descriptor heaps (`descriptor.rs`, host heap, `descriptor::host`) | a descriptor heap is an `MTLBuffer` of fixed-size entries (GPU address, texture resource ID, metadata, written with the converter runtime's `IRDescriptorTableSet*` helpers), bound at slot 0; samplers likewise at slot 1 (argument-buffer sampler IDs). `ResourceDescriptorHeap[i]` in the DXIL is then an index into that buffer. Heap-wide residency by `useResource` / `MTLResidencySet` |
| committed/placed resources, buffers (`resource.rs`) | buffers: `MTLBuffer` over title memory (below). Textures: `MTLTexture` from `MTLHeap` (replaces `placement.rs`) |
| title GPU address = CPU address | a constant or table offset from title address to GPU address (below) |
| pipeline states (`pipeline.rs`, `pipeline/*`): made at first draw, ~60,000 created, dozens drawn | same laziness. Compute: `MTLComputePipelineState` from the converted function. Graphics: `MTLRenderPipelineState`, with the stage-in function, blending and render-target formats the converter needs at link time; mesh shaders (`ms_6_6`) map to Metal mesh pipelines |
| `shader_cache.rs` (translated DXIL by content hash) | cache the converted `.metallib` next to it; conversion averages 84 ms (compute), 32 ms (pixel) over the corpus below |
| `twin.rs` (depth also written by UAV: colour twin) | Metal textures allow `shaderWrite` on depth-format views only through a pixel-format view; likely still needs the twin until checked on real shaders |
| `query.rs` | `MTLCounterSampleBuffer` / visibility result buffer |
| `signature.rs` (ExecuteIndirect) | Metal indirect draws and dispatches that read the records in title memory; with a count buffer, a one-thread gate kernel per record first copies the record or zeros (`gfx.rs`, `GATE`) |
| present | `CAMetalLayer` |

What is not a mapping but a gain: the per-draw "dynamic slots" of the host heap, the per-submission
refresh, and the wait after every submission exist to feed a GPU that cannot see title memory. They
go (next section).

Submission cost, measured with the probe (below): commit + wait of an empty command buffer is
about 14 us; with a shared-event wait, 14 us; a tiny dispatch end to end about 140 us, but the same
dispatches pipelined (35 command buffers, one wait at the end) cost 10 us each. The ~5-8 ms per
submission under Wine does not exist here; what remains is that the **dependency structure** (one
wait per submission) should still go, because a 140 us round trip times 35 is 5 ms.

## 2. Title memory as GPU memory, with no copy

`newBufferWithBytesNoCopy(pointer:length:options:deallocator:)` makes an `MTLBuffer` whose storage
is the caller's memory. With `StorageModeShared` the buffer's `contents()` is the pointer given, the
GPU reads and writes the same pages, and there is no copy and no synchronisation call
(`didModifyRange` is for managed buffers on discrete GPUs; not needed).

### What the prototype shows (`[1]`-`[4b]` of `cargo run --release -p victory-metal`)

- `buffer.contents()` equals the host pointer, byte for byte.
- A CPU write made after the buffer was created is seen by the next dispatch, with no call in between;
  a GPU write is seen through the host pointer after completion. Checked on 64 K words, twice.
- The same through raw GPU addresses (`buffer.gpuAddress()` passed in a constant struct, `useResource`
  for residency): the shape bindless access takes.
- **One set of physical pages, two virtual addresses**: memory allocated with `mach_vm_allocate` and
  aliased with `mach_vm_remap` (shared, not copied), buffer wrapped over the alias; a GPU write is seen
  at the other address. So the title's addresses and the Metal-facing mapping can be different
  mappings of the same physical pages.
- Several buffers over one range, and sub-range buffers inside a bigger one, are accepted.
- `maxBufferLength` is 28 753 MiB here (of 48 GB); a 16 GiB untouched reservation wraps in 0.5 ms,
  32 GiB is rejected. The console's 16 GB fits in one buffer.

### Constraints

- **Alignment.** Apple documents that the pointer must be page-aligned (16 KiB on Apple Silicon) and the
  length a multiple of it. This macOS/M5 build accepted an unaligned pointer and any length and the
  memory was still shared (CPU wrote 100, GPU added one, CPU read 101). Do not rely on that; page-align
  both. Consequence for the host: **every mapping the GPU may touch is 16 KiB granular**, finer than the
  console's 4 KiB small pages only if the title asks for them; 64 KiB large pages are fine.
- **Lifetime.** With no deallocator the memory must stay mapped until the buffer and every command
  buffer that used it have finished. Unmapping title memory the GPU still reads is the title's bug on
  the console, and a GPU fault here.
- **Size.** One buffer is at most `maxBufferLength` (28.7 GiB here, device dependent); larger memory
  takes several buffers (the shader then needs a table, below).
- **Residency / first use.** Metal wires the pages when a command buffer first uses the buffer, once:
  a dispatch binding a fresh 4 GiB touched buffer took 34 ms the first time and 0.2 ms after; 8 GiB took
  68 ms; 16 GiB untouched 281 ms. About 8-17 ms per GiB, once. So wrap the title's pools **once at
  start-up** and prime them with a dummy dispatch; never create buffers per frame. A
  `MTLResidencySet` on the queue keeps them resident without a `useResource` per encoder.
- **Same address for CPU and GPU: no.** The GPU address (`gpuAddress`) is chosen by Metal
  (`0x10000080000` against a host pointer `0x1135a0000`). The title's address is the CPU address, so
  each region needs `gpu = title + delta`, with one delta per buffer. `useResource` / argument buffers
  take the GPU address; the table that does this is smaller than what exists now.
- Not yet tested: memory from `mach_vm_map` of a memory entry (what the host will create), executable
  or guard-page regions inside a wrapped range (a guard page inside the range must be mapped, or the GPU
  faults if a draw reaches it), GPU access while the CPU holds the same cache line through the aliased
  mapping (the same physical memory, so coherent, but unmeasured under contention).

### What it removes from victory-gpu

| Today | With zero-copy |
|---|---|
| `shadow.rs` (1 828 lines): a persistent host buffer per title buffer a draw uses, ranges refreshed per submission | gone: the title buffer is the GPU buffer, vertex/index/constant data are read in place (`setVertexBuffer` at `title_addr - base`) |
| `watch.rs` (1 677 lines): read-only guards, vectored fault handler, "pages the title wrote since taken", alias tracking, `title_memory_remapped` | gone: nothing needs to know what the title wrote. (The Wine build already runs "nothing tracked" under Rosetta, `fault_tracking`.) The host still tells us about map/unmap, below |
| copy-back: `Shadow::copy_back_page`, the `memory_writes` page bitmap (256 KiB per list), `view_marks`, `VIEW_WRITES` bitmaps, atomic locks for 64-bit image atomics via buffer | gone from the shader contract: shader writes land in title memory. 64-bit image atomics still need a Metal-side answer (atomic on a 2xR32 view is not a Metal image op) |
| `memory.rs` "Title memory at raw addresses": page table of heap indices of raw SRV/UAV pairs of copies, rewritten when copies come and go | simpler: the table entry is an offset into one big raw buffer (or `{buffer, delta}`), or with one contiguous arena, `addr - base` and no table |
| `hold.rs`/`host.rs` wait after every submission to make writes visible | not needed: writes are visible when the command buffer completes; queue dependencies use events, many submissions in flight |
| `texture.rs` detile into staging, then copy to the host texture, per changed page | still needs detiling (the console's tiled layout is not Apple's), but as a **compute detile reading title memory directly** and writing the `MTLTexture`; the CPU staging buffer and compare-per-submission go |
| `placement.rs` heaps | `MTLHeap` |

### Interface needed from the native host agent

The host reserves title memory; the GPU layer needs, for each **physical-page pool** (one mach VM
object per pool, as agreed):

1. `base: *mut u8` and `len`, **page-aligned to 16 KiB**, the pool's mapping in the host process, plus the
   title VA it is the primary mapping of. If the title maps a pool's pages at several addresses (it does:
   "physical pages may be mapped at several addresses"), one mapping per pool that is **permanent for the
   process lifetime** is what we wrap; the other addresses are `mach_vm_remap` aliases (or the same
   memory entry mapped again) and need no GPU buffer.
2. The mach memory entry port, if the pool was made with `mach_make_memory_entry_64`, so we can map our own
   GPU-facing alias without asking for a remap (or the permission to `mach_vm_remap` from the pool address).
3. Map/unmap events, as `title_memory_remapped` is today: `map(title_va, len, pool, pool_offset)` and
   `unmap(title_va, len)`, called before the title can use the address. The GPU layer keeps the
   `title page -> (pool buffer, offset)` table from these; no write tracking.
4. A guarantee that **a pool's address range is never unmapped or `mprotect`ed to no-access while the
   process runs**, and that placeholders (reserved, nothing mapped) are not inside a pool.
5. Ideally one contiguous range for all GPU-visible pools (an arena of up to ~28 GiB): then the shader
   address is `title_va - arena_base` for a single raw buffer view and the page table in
   `victory_shader::emit` becomes one subtraction. If the title VA layout is sparse, make the arena a
   second, contiguous `mach_vm_remap` alias of the pools and keep a per-64 KiB-page offset table.

## 3. Shader path

`victory-shader` already ends at DXIL (an `SM 6.6` container: heap-indexed resources, wave ops, mesh
shaders), and `victory-gpu` hands that to D3D12. Two ways to reach Metal:

**A. Metal Shader Converter (MSC) on the DXIL we already emit.** Apple's `metal-shaderconverter` /
`libmetalirconverter`: DXIL container in, `.metallib` out. Supports SM 6.0-6.6 (wave intrinsics, 64-bit
ints, ray tracing, mesh and amplification shaders, dynamic resources), version 4.0 beta is current. It
is what D3DMetal is built on, so it is the path that handles D3D12 semantics (root signatures,
descriptor heaps, resource binding model) on Metal.

**B. Emit MSL or AIR from victory-shader.** A second back end next to `emit/`: no external dependency, full
control (title memory loads as real 64-bit pointers, 64-bit image atomics, no page table). But all the
D3D12 semantics MSC already implements (binding model, descriptor heaps, UAV barriers, wave semantics, mesh
pipelines) must be re-done, MSL needs the `metal` compiler at run time (or AIR emitted by hand, an
undocumented LLVM dialect), and every shader path would be tested again.

**Recommendation: A first, B later and narrowly.** The DXIL emitter is the product of a long effort and
is tested; MSC takes it as it is. Prototype results:

- The whole cached GTA VI corpus converts except the compute shaders that ask for wave64 (next section:
  "Shader corpus"). Every converted library loads in Metal and builds its pipeline state.
- An end-to-end shader (HLSL compiled to DXIL by dxc, `cs_6_0`, root signature `RootConstants(2),
  SRV(t0), UAV(u0)`) converted and ran over a `bytesNoCopy` buffer: root SRV and UAV are 64-bit GPU
  addresses in the top-level argument buffer, root constants inline. 4096 of 4096 outputs correct
  (`victory-metal --demo`). That is the no-copy path for shaders: a root view *is* a title address plus a
  delta.
- Later, B can replace MSC for the hot or unsupported pieces (page table loads, 64-bit atomics) without
  changing the host side.
- MSC does not validate its input. A function with a phi lacking an incoming value for one of its
  block's predecessors makes it segfault in `SimplifyCFGOpt::run`, killing the process (the game,
  when it converts at pipeline creation), instead of returning an error. The lowering could leave
  such a phi (a lane mask join's number, cached before an edge failed; docs/native-host.md), so
  `Lower::unfilled_phis` (`Module::phi_without_its_edges`) now refuses any function that writes
  one. On the kept store of 28 November (31,597 compute containers, main `49a1559`) it refuses 6
  programs main translated, nothing else changes: `4791a0a64d9e325d`, `9a95132bed6c6513`,
  `b916af43ceba0a29` and `dec5136b141ac4b2` segfault `metal-shaderconverter` from main's DXIL;
  `4e2be81db49aece1` and `c22779675a2f025d` convert, but from a phi with no value on an edge.
  Test: `store_tests::a_join_whose_incoming_values_were_not_all_made_is_refused`.
- The f16 round mode a compute program starts in is its own: `COMPUTE_PGM_RSRC1`'s `FLOAT_MODE`
  (bits 19:12; bits 3:2 round f16 and f64, 0 nearest even, 3 toward zero), which an `FSPX`
  packet carries (`ComputeIo::float_mode`). The translator used to start every program at nearest
  even and follow only the program's own MODE writes (`s_round_mode`, `s_setreg`). Of the kept
  store's 2,700 `FSPX` programs, 83 start in 0xCC (f16 toward zero, the rest 0xC0); all use
  `v_fma_mixlo_f16`/`v_fma_mixhi_f16`, which now round toward zero there (70000.0 gives 65504,
  not infinity; the last bit too). `v_cvt_pkrtz_f16_f32` was already right. Against main
  `66f1ad0` the outputs of exactly the 81 of them that translate change (the other 2 are refused
  before and after, for a lane-mask join), and all 81 convert with `metal-shaderconverter`. No program has f32
  rounding other than nearest even (bits 1:0 are 0 in every one). `FSSM` records and the guessed
  graphics programs (`FSPG`) give no decoded `RSRC1`: they still start at nearest even (the word
  at an `FSSM` record's +0x44 reads 0xC0 in all 77 of the store and may be it; not decoded).
  Tests: `lower::tests::the_initial_float_mode_rounds_f16_results`,
  `native::tests::reads_the_fspx_float_mode`, and on Metal
  `f16_round_tests::f16_results_round_as_the_initial_float_mode_says`.

### Obtaining MSC

Not on PATH; it is a separate Apple download, not part of Xcode or the Metal toolchain
(`xcrun --find metal` finds the compiler, not `metal-shaderconverter`).
Download "Metal shader converter" (4.0 beta at the time of writing, macOS and Windows, with a PDF
reference) from `developer.apple.com/metal/shader-converter/` (links to
`developer.apple.com/download/all/?q=metal%20shader%20converter`, an Apple ID is needed). It installs
`metal-shaderconverter`, `libmetalirconverter.dylib` and the headers `metal_irconverter.h` and
`metal_irconverter_runtime.h`. Requires macOS 13 and Xcode 15 or later; the output requires argument
buffers tier 2 (every Apple Silicon Mac).

Installed here by Apple's package: `/usr/local/lib/libmetalirconverter.dylib` (a universal binary,
arm64 and x86_64), `/usr/local/bin/metal-shaderconverter`, headers in `/usr/local/include/metal_irconverter*`.
`victory-metal` loads `/usr/local/lib/libmetalirconverter.dylib` natively by `dlopen`; `VICTORY_MSC_DYLIB` overrides the
path. (The copy inside D3DMetal.framework is x86_64 only and was what the first prototype ran under Rosetta;
no longer needed. `--demo` still needs the x86_64 `libdxcompiler` of that bundle to make its HLSL
shader, so it is the one thing that runs under Rosetta; the test shader is now committed as a fixture.)
The library's licence is Apple's: nothing of it, nor its headers, is vendored. Conversion could also run
offline in `victory translate --cache`, caching `.metallib`s.

Facts read from the installed headers (`metal_irconverter.h`, `metal_irconverter_runtime.h`):

- `IRErrorCode`: 0 NoError, 1 ShaderRequiresRootSignature, 2 UnrecognizedRootSignatureDescriptor,
  3 UnrecognizedParameterTypeInRootSignature, 4 ResourceNotReferencedByRootSignature,
  5 ShaderIncompatibleWithDualSourceBlending, **6 UnsupportedWaveSize**, 7 UnsupportedInstruction, 8 CompilationError,
  9 FailedToSynthesizeStageInFunction, 10 ...StreamOutFunction, 11 ...IndirectIntersectionFunction,
  12 UnableToVerifyModule, 13 UnableToLinkModule, 14 UnrecognizedDXILHeader, 15 InvalidRaytracingAttribute,
  16 NullHullShaderInputOutputMismatch, 17 InvalidRaytracingUserAttributeSize, 18 IncorrectHitgroupType, 19 FP64Usage.
  `IRErrorGetPayload` is documented only as "cast to the payload struct for the code"; in practice for these
  codes it points at the message text, which is what `msc.rs` reads.
- `IRShaderStage`: 1 Vertex, 2 Fragment, 3 Hull, 4 Domain, 5 Mesh, 6 Amplification, 7 Geometry, **8 Compute**, ...
- Binding layout, `kIR*BindPoint`: **0 resource descriptor heap, 1 sampler heap, 2 top-level argument buffer**,
  3 hull/domain argument buffer, 4 draw arguments, 5 uniforms, 6 vertex buffer. A descriptor table entry is
  `IRDescriptorTableEntry { u64 gpuVA; u64 textureViewID; u64 metadata; }`, 24 bytes. This matches the
  table in section 1 and what `backend` binds (slot 2 only so far; heaps are step 5 below).
- `IRStageInCodeGenerationMode`: 0 UseMetalVertexFetch (default, a `MTLVertexDescriptor` at pipeline creation),
  1 UseSeparateStageInFunction.

## Prototype: `crates/victory-metal`

macOS-only (target-gated dependencies and modules; builds as an empty binary on the Windows targets, so
the D3D12 workspace and its clippy gate are untouched). `objc2-metal` 0.3, `libc`.

```
cargo run --release -p victory-metal                       # memory + latency probe
cargo run --release -p victory-metal -- shader.dxil...     # convert, load, build a compute PSO
cargo run --release -p victory-metal -- --corpus <cache>/shaders [--threads 8] [--fails out.txt]
cargo test -p victory-metal                                # compute, heap/texture and render tests (skip if MSC is not installed)
```

Submit-to-complete latency (3000 iterations, release, native arm64; Wine/D3D12 today ~5000-8000 us):

| | min | p50 | p99 |
|---|---|---|---|
| empty command buffer, commit + `waitUntilCompleted` | 9.7 us | 14.2 us | 20.4 us |
| tiny compute dispatch (64 threads), same | 66.6 us | 137.5 us | 243.4 us |
| empty command buffer + `MTLSharedEvent` signal, CPU `waitUntilSignaledValue` | 6.0 us | 13.9 us | 19.4 us |
| per dispatch command buffer, 17 in flight, one event wait | 9.9 us | 14.8 us | 25.2 us |
| per dispatch command buffer, 35 in flight, one event wait | 8.6 us | 9.9 us | 12.5 us |
| per dispatch command buffer, 256 in flight, one event wait | 8.0 us | 8.7 us | 9.7 us |

GPU time of the tiny dispatch is 2 us, so the 140 us is wake-up and completion latency, which
pipelining removes: a frame of 35 submissions with one wait is about 0.35 ms of submission overhead, not
175-280 ms.

## Shader corpus

`victory-metal --corpus <cache dir>` walks a victory shader cache (`<build>/<xx>/<hash>`; each file is
`VSH1 stage dxil...` or `VSHE reason`, `victory-gpu/src/shader_cache.rs`), counts each container once (the
DXBC digest and length, across the cache's builds), converts it and builds the pipeline state its stage
allows. It prints counts only, writes nothing but stats (optionally a list of failing hashes with `--fails`)
and keeps no shader or converted output. Run on the cache of the Wine prefix
(`target/wineprefix-play/.../victory/cache/shaders`, written by earlier runs and warm-ups: 29 614 entries
from 12 translator builds; GTA VI was not launched). That is every shader the title has asked for so far,
not necessarily the whole game. Entries are the Wine-flavoured translation (view marks, atomic locks,
narrow waves where those options were on), which is what the host would be given today.

Measured on the M5 Pro, native arm64 converter, 8 threads, 522 s for the lot.

| Stage | unique DXIL | DXIL MB | converted | failed in converter | pipeline state built | failed building |
|---|---|---|---|---|---|---|
| Compute (`cs`) | 3 549 | 678 | 3 021 | 528 (IRError 6) | 3 021 | 0 |
| Pixel (`ps`) | 2 635 | 256 | 2 635 | 0 | 2 635 | 0 |
| Vertex (`vs`) | 367 | 4.1 | 367 | 0 | 367 | 0 |
| Mesh (`ms`) | 721 | 28 | 721 | 0 | 693 | 28 (mesh too large) |
| **Total** | **7 272** | **966** | **6 744 (92.7 %)** | **528** | **6 716** | **28** |

Besides those, the translator itself refused 216 cache entries (9 distinct reasons, all GFX10 constructs:
lane masks read as data 90, descriptors read only as data or neither loaded nor built 59, `v_cvt_f32_f64` 19,
barycentrics read directly 17, a lane-mask join of an untracked mask 11, a descriptor chosen by control flow 11, `v_permlanex16_b32` 9); they never
produce DXIL, so they are not in the table. No hull, domain, geometry or ray stages occur in the cache.
(Since 28 November barycentrics read directly are `SV_Barycentrics` for the centre pairs; the converter
refuses that input with a centroid or sample mode, IRError 8, so those pairs stay refused in the
translator, and its perspective ones need an `SV_Position` input: docs/native-host.md, "Barycentrics
read as data".)

Failures:

- **IRError 6, `IRErrorCodeUnsupportedWaveSize`** (header: `metal_irconverter.h`, enum value 6; message
  "Wave size is not supported. Must be 32."): 528 compute shaders, 14.9 % of compute. The emitter writes
  `WaveSize(64)` into a compute shader whose console wave is 64 lanes and that uses wave operations or LDS
  that is not synchronised (`emit/lower.rs`: `s.wave_size = Some(64)`; `narrow_waves` avoids it only where
  the program fits 32 lanes). Apple GPUs run 32-lane SIMD groups, and the converter accepts only wave size
  32 (the same limit D3DMetal reports, hence `narrow_waves` under Wine; there those shaders simply do not
  run, "nothing written"). Not a converter bug: a translator output to change for a Metal host. Options: emit
  wave32 code for these (two waves per group, lane-mask ops split, group barriers where LDS is shared;
  `narrow_waves` already does part of it), or run the 64 lanes as two simdgroups with explicit exchange.
  This is the largest open item of the shader path.
- Mesh pipeline, 28 shaders: Metal rejects "Total mesh size exceeds the maximum mesh size allowed (32768)"
  at 34 816 to 38 400 bytes (vertex plus primitive output memory of the shader's declared maxima).
  Needs the translator to declare tighter output maxima, or a split.
- Nothing else failed: no `UnsupportedInstruction`, `CompilationError`, root-signature or link errors.

How pipelines were built (a harness, not the real render path, so the pixel and vertex numbers say "Metal
accepts the converted function", not "the right pipeline"): compute: `MTLComputePipelineState`; vertex:
render pipeline with no fragment function and a `MTLVertexDescriptor` made from the function's vertex
attributes; pixel: a generated pass-through vertex function that writes the user varyings the fragment
function reads (their names and types are found from Metal's own mismatch errors), colour targets
of float, uint or sint and a depth target; mesh: a mesh pipeline with rasterisation off.
Conversion costs 84 ms average for compute 32 ms pixel, 13 ms mesh, 3 ms vertex;
Metal pipeline creation under 8 threads averages 0.58 s compute, 0.76 s pixel (device compilation, the cost
the pipeline cache must hide); the converter prints "Shader might rely on forward progress/persistent
thread" for some compute shaders (a warning, not an error).

One harness pitfall worth keeping: **`newLibraryWithURL` caches by URL**. Writing different metallibs to
one temp file name returned stale libraries (wrong functions, "unlowered function call air.read..."). Use
a fresh name per library, or `newLibraryWithData`.

## Compute backend, first slice (`backend.rs`, `metal.rs`)

`victory_metal::backend::ComputeBackend` is the seam: a platform-neutral trait (no Metal types) with
`create_queue`, `create_fence`, `wrap_title_memory`, `gpu_address`, `create_compute_pipeline(dxil)`,
`submit(queue, Submission)`, `signal`, `completed`, `wait`. A `Submission` is what one
`ExecuteCommandLists` is: fence waits, dispatches (pipeline, root arguments, resident buffers, group counts),
fence signals. `submit` never waits for the GPU. `metal::Metal` implements it:

| Trait | Metal |
|---|---|
| queue | `MTLCommandQueue` (any number) |
| fence | `MTLSharedEvent`; GPU `encodeWaitForEvent` / `encodeSignalEvent` in the command buffer, CPU `setSignaledValue`, `signaledValue`, `waitUntilSignaledValue` |
| `wrap_title_memory` | `newBufferWithBytesNoCopy`, shared; `gpu_address` = buffer GPU address + offset of the title address in the range |
| `create_compute_pipeline` | `IRCompilerAllocCompileAndLink` -> metallib -> `MTLComputePipelineState` |
| `submit` | one command buffer: waits, one compute encoder with every dispatch in order, signals, `commit` |
| dispatch | `RootArgs` (inline root constants, root SRV/UAV/CBV as 64-bit GPU addresses, in root-parameter order) set with `setBytes` at slot 2; `useResource` for the wrapped buffers |

Tests (`cargo test -p victory-metal`, `src/metal.rs`; the shader is `tests/affine.dxil`, 3.4 KB made by dxc
from the HLSL of `--demo`, our own, not a title shader; skipped when the converter is not installed):

- `queue_b_waits_for_queue_a_over_the_same_buffer`: the D3D12 pattern. Queue B is submitted first, waits for
  fence value 7 and dispatches `c = b * 3`; the test checks B has not run (`wait` times out after 50 ms), then
  queue A dispatches `b = a * 2 + 1` and signals 7; the CPU waits on B's own fence; `c[i] == (a[i]*2+1)*3`
  for all 4096, over one zero-copy buffer holding a, b and c.
- `cpu_signal_releases_a_waiting_queue`: the title's CPU `Signal` (`hold.rs`) releases a queue held at a
  `Wait`; result checked.
- `many_submissions_in_flight_one_wait`: 64 dispatch submissions over 4 queues, chained by fence values
  `k -> k+1`, all submitted before any is waited for, one CPU wait; each adds 1 over ping-pong arrays,
  64 on every element (about 20 ms in all including first use; a queue runs its command buffers in order,
  so submission is in order and only the fence orders across queues).

### Where victory-gpu calls it

`host.rs` today owns one D3D12 device and direct queue and waits after every submission; `queue.rs` holds
Signals and memory-value waits (`hold.rs`); `fence.rs` keeps the 64-bit value and the waiting events. The
title-facing COM objects stay; what they call changes:

| victory-gpu | calls on the backend |
|---|---|
| `host.rs` device and queues; `queue::create` (`ID3D12CommandQueue`, a per-type queue: direct, compute, copy) | `create_queue` per title queue (GTA VI's four compute queues become four Metal queues) |
| `fence::create`; `Fence` value | `create_fence(initial)` next to the `Fence` struct; the title may still read the value from memory, so the struct keeps its own atomic and the shared event is the GPU-visible twin |
| `fence::signal` (CPU), `fence::set` | `signal`; waiters (`SetEventOnCompletion`) become `completed` plus a `notifyListener`, or `wait` on a helper thread, instead of the event list polled by `pump_held` |
| `ExecuteCommandLists` in `queue.rs`, and `hold.rs` for a wait the GPU cannot express (`Wait32BitValueX` on memory) | `submit`: GPU fence waits and signals go into the `Submission`; only memory-value waits remain host-side holds |
| `list.rs` recorded commands | recorded into `Dispatch` (compute) and, later, render passes; the `Submission` is built at `ExecuteCommandLists` |
| `shader_cache.rs` `HostShader` | `create_compute_pipeline(dxil)` (cache the metallib beside it) |
| `shadow.rs`/`watch.rs`/`memory.rs` | `wrap_title_memory` and `gpu_address` for each pool, from the native host's map events |

The trait would move to a small crate both backends depend on, once victory-gpu uses it; for now it lives
beside the Metal implementation and victory-gpu is untouched.

Not in this slice (the next section adds heaps, textures and render passes): static samplers,
`MTLResidencySet` for the title pools, command-buffer error and timeout handling (a GPU fault is only
seen as a missing signal here), thread-safety of the types (they are not `Send`).

## Heaps, textures, render passes (second slice: `resources.rs`, `gfx.rs`)

`resources.rs` is the platform-neutral half (no Metal types): `ResourceBackend: ComputeBackend` (heaps,
descriptor writes, textures, views, samplers) and `GraphicsBackend: ResourceBackend` (render pipelines,
`submit_passes`). `gfx.rs` implements both for `Metal`; compute `submit` is now a thin wrapper over
`submit_passes` with one compute pass. Tests are integration tests (`tests/resources.rs`,
`tests/render.rs`, helpers in `tests/common`), native arm64, skipped without the converter.

### Fixtures

`tests/fixtures/*.hlsl` are our own shaders; the `.dxil` beside each is what dxc made of it and is
committed (3-4 KB each; `.gitignore` has a `!crates/victory-metal/tests/**/*.dxil` exception: the
`affine.dxil` of the first slice had been ignored and never committed). Regenerate with the x86_64 build
under Rosetta, which can `dlopen` the x86_64 `libdxcompiler` of the D3DMetal bundle:

```
cargo build --target x86_64-apple-darwin -p victory-metal      # toolchain 1.98.1 has the x86_64 std
VICTORY_DXC_DYLIB=<D3DMetal.framework>/Versions/A/Resources/libdxcompiler.dylib \
  target/x86_64-apple-darwin/debug/victory-metal --dxc in.hlsl out.dxil cs_6_0
```

No title shader or title code is used anywhere.

### Descriptor heaps

A heap is an `MTLBuffer` of 24-byte `IRDescriptorTableEntry { gpuVA, textureViewID, metadata }`, written
with the layout of `IRDescriptorTableSetBuffer/Texture/Sampler` (`metal_irconverter_runtime.h`),
re-implemented in a few lines (`Metal::write_buffer/write_texture/write_sampler`), so Apple's header is
not needed to build:

| Entry | gpuVA | textureViewID | metadata |
|---|---|---|---|
| raw buffer SRV/UAV | buffer GPU address (title address + delta) | 0 | size in bytes (low 32 bits) |
| typed / 4–16 B structured buffer SRV/UAV | buffer GPU address (title address + delta) | `MTLTextureTypeTextureBuffer` `gpuResourceID` | size in bytes (low 32 bits) |
| texture SRV/UAV | 0 | `MTLTexture.gpuResourceID` | `f32` bits of min LOD clamp (low 32 bits) |
| sampler | `MTLSamplerState.gpuResourceID` | 0 | `f32` bits of LOD bias |

A root descriptor table is the **GPU address of its first entry** in the top-level argument buffer
(`heap_address(heap, i)` pushed with `RootArgs::address`, like a root view); `DescriptorTable(SRV(t0),
UAV(u0))` is two adjacent entries and a second `DescriptorTable(Sampler(s0))` points into the sampler
heap. The heaps are also bound at slots 0 and 1 for shaders that index `ResourceDescriptorHeap[i]`, for
every stage (`victory-gpu`'s `native::heap_tests` draw with vertex, mesh and pixel shaders that do). Typed buffer views and 4-, 8-, and 16-byte structured buffer views (`Metal::write_typed_buffer`) lazily populate `textureViewID` (`MTLTextureTypeTextureBuffer` over the pool `MTLBuffer`) alongside `gpuVA` only when a bound shader uses DXIL `TypedBuffer` operations, while keeping only the pool `MTLBuffer` in `alloc_counts` / `MTLResidencySet`.

Proven by `srv_and_uav_through_a_descriptor_table` (a compute shader reads an SRV and writes a UAV, both
zero-copy buffers, through a table at heap entry 5; then entry 5 is rewritten to point elsewhere and the
next dispatch follows it) and by every sampling test below.

### Residency (what a heap needs)

Resources reached only through a heap entry are **not** resident unless named. Measured: with neither a
residency set nor `useResource`, every heap test returns wrong data (Apple Silicon does not make an
unnamed resource work by luck).

On machine with `MTLResidencySet` (macOS 15 and later), a heap carries its own: the heap buffer and
each allocation its entries name. Both sets (the heaps' and the pools', below) are the default when
the device's `recommendedMaxWorkingSetSize` covers the console's declared title memory plus 1 GiB and
the Mac has 16 GiB or more -- 12 to 13.6 GiB of working set at 16 to 18 GB of RAM, so every Mac the
title runs on; a smaller Mac keeps the per-encoder naming (`Metal::residency_mode`,
`Metal::new_for_title`). `VICTORY_METAL_RESIDENCY_SETS=heap` asks for the heaps' sets alone. An allocation is added when an entry first names it and removed (and the set committed) before
the last entry naming it is overwritten or the heap is dropped; the set does not retain what it holds,
the heap does. The set is committed when entries changed and given to each command buffer that uses
the heap (`useResidencySet`), so what the heap names is resident while that command buffer runs:
residency follows the frame, and nothing is rebuilt per command buffer. `clear_entry` empties an
entry (zero bytes, nothing kept): the host clears the entries of a texture the title released, so
what the heap keeps alive and wired does not grow with play time.

`VICTORY_METAL_RESIDENCY_SETS=0` names every allocation a heap names to every encoder with
`useResource` instead, which is what a Mac too small for the sets does too. The old 32 GiB line was a
guess, not a measurement: the world's heap set holds 17 to 18 GB (`heap_set_mb` on the frame line),
more than all the memory of a 16 or 18 GB Mac, and no such Mac had run it. It is the default there
now, on the argument that a set holds what the host already commits, but it is still unmeasured on
16 or 18 GB, and a command buffer the GPU fails with a page fault or out of memory turns the sets off
for the rest of the run (`RESIDENCY_FAULTED`, one warning) and names resources per encoder again,
so the worst case is the old slow path. The choice is logged once at start-up (`metal: residency of
what descriptor heaps name`, with the mode, the Mac's memory and the switch). In GTA VI's world the heap names about 37,000
allocations (130,000 entries), and the kernel took about 155 ms to take that list for each render pass
that draws (10 ms for a compute pass), whatever the pass's shaders, with the GPU idle. Measured with
each pass in its own command buffer: 164 drawing passes, 0.153 s each between the kernel taking the
command buffer and the GPU starting it; with the sets, 0. The 35 drawing passes of a world frame's
main submission were 5.4 s. With the same build and only the switch changed, world frames went from
0.07 fps (15 frames in 218 s) to 0.47 fps (101 frames in 213 s; 0.6 once the world's pipelines are
made) on an M5 Pro with 48 GB, and the process's footprint at the first world frame was 16 GB either
way.

The title's pool buffers go in one set of their own, on every queue (`make_resident`: one
`addResidencySet` per queue, a wrapped range leaving the set when the pool drops it), and with sets
on the encoders name no pool buffer at all. That is the other half of the 4 s a frame the per-encoder
naming cost on an M3 Pro (`docs/native-host.md`, "Where a world frame's time goes"). It was
`VICTORY_METAL_RESIDENCY_SETS=1` only until 28 November because it keeps all of title memory (about
6.7 GB on a Series S profile) resident for the process, and on an M3 Pro with 18 GB that alone
preceded `kIOGPUCommandBufferCallbackErrorTimeout` after the world load, and `...OutOfMemory` with
the host's texture copies. The default now includes it (see above) with the fault fallback, and the
frame line's `add_commit`/`pool_commit` and `heap_set_mb` measure what it pins.

With a heap's set, Metal's hazard tracking no longer sees what a pass reaches through the heap, so the
host orders the queue's work itself (the queue event and the fence under **Residency** below).
The heap tests run in all three modes (`common::backends()`).

`VICTORY_METAL_REQUEST_RESIDENCY=1` (off by default) makes each heap's set ask to stay resident
(`requestResidency` when it is made and after each commit; `endResidency` when the heap goes), so
the system does not make it non-resident between the command buffers that use it and resident
again for the next. In a 330 s run on a 48 GB Mac the wired memory fell from about 22 GB to 6 GB
and came back within 10 s twice in the world, and command buffers later timed out (#79); whether
that churn is the stall is a guess this switch tests. The frame line counts nothing for it; the
start-up residency line logs `request_residency`.

Not known: how the default does on a Mac with 16 or 18 GB; it was run with 48 GB. The frame line
(`native draws so far`, every 64 frames) logs `heap_set_mb`, the most bytes one heap's set held
(pool buffers its entries name count whole), `heap_allocations`, and, to see where the memory is
when command buffers stall (#79), `metal_mb` (the device's `currentAllocatedSize`) and
`footprint_mb` (the process's physical footprint). Not done: an entry that names a
texture the title has released keeps it, alive and in the set, until the title overwrites the entry,
as naming per encoder did; `useHeap` for `MTLHeap`-placed textures.

### What Metal's memory holds, by kind

`metal_mb` on "native draws so far" is `MTLDevice.currentAllocatedSize()`: how much the device
holds, never what, so a full Mac cannot say which kind to cut. `victory_metal::alloc` counts live
bytes and allocations for four kinds (process-wide), and one `native memory by kind` line
follows the frame line with them:
`texture` (host copies of title textures and the host's own targets), `pool` (no-copy buffers over
title memory: the title's own pages, wrapped by address, not the host's extra), `buffer` (host
uploads, staging, indirect records) and `heap` (descriptor heaps' own buffers).

A `Counted { kind, bytes }` guard is a field of `Texture`, `Buffer` and `Heap` (its
`MTLResource::allocatedSize` at creation) and its `Drop` takes the bytes back, so the count follows
the resource to its last reference, not the call site; a texture view and a buffer-backed texture
over a pool count nothing. `other_mb` is `metal_mb` less those four: pipelines, libraries, command
buffers, Metal's own.

### Textures and samplers

`create_texture` takes `TextureDesc`: 2D, 2D array, 3D; formats RGBA8 (unorm, sRGB), BGRA8, RGBA16F,
R32F, D32F, BC1-BC7; mips; render-target and UAV flags (usage always includes `PixelFormatView`). Shared
storage everywhere (Apple Silicon allows it for render targets and depth too). `upload_texture` /
`read_texture` are `replaceRegion` / `getBytes` of a whole mip, BC in blocks (`Format::row_bytes`).
Findings:

- All seven BC formats create and upload; a BC1 texture samples correctly (four colour blocks). RGBA8,
  RGBA16F, R32F, 2D array (per-slice values) and 3D (per-voxel values) sample exactly at texel centres.
- Views (`newTextureView...levels:slices:`): a mip-1-only view and an sRGB reinterpretation of an RGBA8
  texture sample as expected. **Metal does not allow `Depth32Float` to be viewed as `R32Float`**
  (an assertion abort, not an error return: "not castable"); a depth texture is written to the heap
  itself and the shader samples it as `Texture2D<float4>` (depth in `.x`), which works. So `twin.rs`'s
  colour twin is still the way to a UAV on depth, to be checked on real shaders. `create_texture_view`
  refuses a format Metal cannot cast the texture to (`castable`: uncompressed formats of one texel
  size, or a BC format and its sRGB or signed twin; checked: R32Uint, RGB10A2 and BGRA8 views of an
  RGBA8 texture are made, R8, RGBA16F, BC1 and depth ones are errors).
- Samplers: `MTLSamplerDescriptor` with `supportArgumentBuffers = true` (without it there is no resource
  ID). Linear blends and nearest does not, through a sampler heap.
- **Textures over zero-copy memory**: `newTextureWithDescriptor:offset:bytesPerRow:` on the wrapped title
  buffer. 2D, one mip, one slice only (Metal's rule for buffer-backed textures); offset and row pitch must
  be multiples of `minimumLinearTextureAlignmentForPixelFormat` (`linear_alignment`). A CPU write into
  title memory after the texture exists is seen by the next dispatch. Mips, arrays, 3D, BC and the
  console's tiled layouts are not linear, so those still need the compute detile into an `MTLTexture`.

**Dropping the top mip for memory (`VICTORY_TEXTURE_DROP_TOP_MIP=1`, off by default).** For hosts whose
unified memory cannot hold the title's full texture set (an iPad keeps about 9 GiB before it swaps), a
sampled-only 2D or array texture whose larger side is at least 1024 texels and that has a level below
its top is made without that top level (half the width and height, one level fewer: about 75% of the
texture's memory saved). `detile` (with `skip`) turns title level `m` into host level `m - 1` and never
detiles level 0; `host_mip_range` maps a view's title levels onto the host's. Render targets, UAV and
3D textures are never touched. Shortcut, not console behaviour: implicit-LOD sampling simply uses the
next level (a little blurrier up close), explicit-LOD samples come out one level blurrier, and integer
texel loads and `GetDimensions` see the smaller texture. Code: `native/textures.rs`; tests
`drop_top_mip_tests` and `a_texture_made_without_its_top_level_gets_the_lower_levels`.

### Render passes

`RenderPipelineDesc` (VS and optional PS DXIL, input elements and streams, target and depth formats,
depth test, cull) -> `MTLRenderPipelineState` + `MTLDepthStencilState`. `Pass::Render(RenderPass)` has
colour and depth targets (clear or load) and `Draw`s: pipeline, topology, root arguments, heaps, vertex
buffers, index buffer, `DrawCall::Arrays | Indexed`. A submission interleaves compute and render passes
in order in one command buffer.

Vertex fetch uses the converter's default **Metal vertex fetch**
(`IRStageInCodeGenerationModeUseMetalVertexFetch`): the vertex function has `[[stage_in]]`, so the host
supplies an `MTLVertexDescriptor`. Observed, and what `gfx.rs` relies on: input element *k* of the VS
input signature is attribute `kIRStageInAttributeStartIndex + k` = 11 + k, and vertex buffer slot *s* is
Metal buffer index `kIRVertexBufferBindPoint + s` = 6 + s (indices 0-5 are the converter's: heaps 0/1, root
arguments 2, hull/domain 3, draw arguments 4, uniforms 5). Vertex pulling (a table of
`IRRuntimeVertexBuffer { addr, length, stride }` at slot 6, no descriptor) is the alternative when the
title's input layout is dynamic; not built. A draw must set what `IRRuntimeDrawPrimitives` /
`IRRuntimeDrawIndexedPrimitives` set, which is reimplemented: a 5-word `IRRuntimeDrawParams` (count,
instances, start, base vertex/instance) with `setVertexBytes` at slot 4 and the index type (0 =
non-indexed, 1 = u16, 2 = u32) at slot 5. The root arguments go to both stages (`setVertexBytes` and
`setFragmentBytes` at slot 2), heaps likewise.

`tests/render.rs`: `triangle_offscreen` (clear to blue, one non-indexed triangle in a 16x16 RGBA8 target:
inside red, corners blue, orientation checked); `indexed_draw_with_depth_test_and_depth_sampling` (a
u16-indexed quad at z 0.25 and a later full-screen triangle at z 0.75 on a D32F attachment with a less
test: quad pixels green, triangle only where it is alone; then, in the same command buffer, a compute pass
samples the depth attachment: 0.25 and 0.75 exactly); `depth_test_rejects_a_draw_behind`. The pixel
shader multiplies the vertex colour by a texture sampled through a descriptor table and a sampler heap, so
heaps are exercised by a draw too.

Not covered: blending and colour write masks, stencil, multiple render targets (the code takes several,
untested), MSAA, viewport/scissor from the list (full target only), instancing with a per-instance stream,
topologies beyond triangle lists, primitive restart, amplification pipelines,
hull/domain/geometry emulation, stream-out, indirect draws, UAV writes from pixel shaders,
`ExecuteIndirect`, queries, pipeline caching.

**Mesh pipelines.** When the converter makes a mesh function of the "vertex" DXIL (`IRShaderStageMesh`,
5: the translator's `ms_6_6` output for mesh-style console programs), `create_render_pipeline` makes an
`MTLMeshRenderPipelineDescriptor` with that function and the pixel shader's, the same colour and depth
formats, blend and write masks, and no vertex descriptor. Its thread-group size is the converter's
reflection of the mesh shader (`IRShaderReflectionCopyMeshInfo`, `Msc::mesh_threads`, cached on disk
as conversions are), kept on the pipeline (`RenderPipeline::mesh_threads`) for the draw.
Test: `victory-gpu` `native::tests::mesh_tests::a_mesh_style_vertex_program_makes_a_mesh_pipeline`.
A mesh pipeline draws with `DrawCall::Mesh { groups }` (`NativeList::dispatch_mesh`):
`drawMeshThreadgroups` with that thread-group size and no object stage, or, for an `ExecuteIndirect`
record (three group counts, Metal's `MTLDispatchThreadgroupsIndirectArguments` word for word),
`drawMeshThreadgroupsWithIndirectBuffer`; a counted record goes through the same gate as counted draws
(three words). A mesh call of a vertex pipeline, or the reverse, is dropped. Test:
`mesh_tests::a_mesh_draw_colours_the_target`. The mesh stage is bound as the vertex stage is: root
arguments with `setMeshBytes` at slot 2, the heaps with `setMeshBuffer` at 0 and 1, and every resource
and static-sampler table used for the mesh stage (`mesh_tests::a_mesh_shader_reads_its_root_constants`).

### Mapping into victory-gpu (not done; victory-gpu is untouched)

| victory-gpu today | calls on `ResourceBackend` / `GraphicsBackend` |
|---|---|
| `descriptor.rs` / host heap (`CreateDescriptorHeap`, `HostHeap` writes of RDNA descriptors) | `create_heap(kind, count)`; each title descriptor write becomes `write_buffer` / `write_texture` / `write_sampler` at the heap index. The title writes 32-byte RDNA descriptors itself, so the host decodes them (base, size, format, tiling) into one of the three calls, as `HostHeap` already does for D3D12 |
| `root.rs` / `pipeline/host.rs` root parameters | `RootArgs`: constants inline, views as addresses, tables as `heap_address(heap, first)` |
| `resource.rs` committed/placed textures, `texture.rs` | `create_texture`, `create_texture_view` (SRV/UAV/RTV/DSV formats); the detile compute writes the texture, or `create_texture_over_memory` where the layout is linear |
| `placement.rs` heaps | not yet: textures are individual allocations here; an `MTLHeap` variant of `create_texture` plus `useHeap` residency |
| `pipeline.rs` graphics pipelines made at first draw | `create_render_pipeline` (the shader cache's DXIL, input layout, formats, depth); blend state is the missing field |
| `list.rs` draws, clears, barriers | `RenderPass` (clears are load actions; a mid-pass clear splits the pass), `Draw`; barriers are implicit between passes and encoders |
| `queue.rs` `ExecuteCommandLists` | `submit_passes` |

## Next steps

1. Wave64 compute shaders: decide how the translator serves a wave32 host (528 of 3 549 compute shaders,
   IRError 6). Mesh output sizes (28 shaders).
2. Real render pipelines: pass vertex and fragment functions of one pipeline together (the harness used a
   synthetic partner), stage-in layout, blend and target formats, then mesh and amplification pipelines.
3. Add the host interface above to the native-host agent's work, then wrap real pools and re-run the
   probe on them (memory entry mappings, guard pages, 64 KiB mapping granularity on 16 KiB pages).
4. Implement the seam in victory-gpu behind a feature: D3D12 and Metal implementations of `ComputeBackend`,
   `queue.rs`/`fence.rs` calling it, with `hold.rs` keeping only memory-value waits.
5. Descriptor heaps are in the backend (second slice); remaining: decode the title's 32-byte RDNA
   descriptors into the three `write_*` calls, typed buffer views, `MTLHeap` placement.
6. Replace the page-table "Title memory" contract in `victory_shader::emit` by the arena/offset one,
   and delete copy-back, view marks and the shadow (`shadow.rs`, `watch.rs`) behind a feature once the
   Metal path runs.
7. Compute detile of the console texture layouts reading title memory; present on `CAMetalLayer`.

## The seam in victory-gpu (branch `native/gpu-seam`)

What landed, and what did not. The D3D12 path is unchanged: the only edits to existing victory-gpu
files are in `sampler.rs` (the console sampler fields, now platform neutral; `host()`, `console()` and
the tests stay `cfg(windows)`), `descriptor.rs` (`record` and `increment` are `pub(crate)`) and
`lib.rs` (`mod sampler` always built, `pub mod native`).

- **`crates/victory-backend`**: the traits (`ComputeBackend`, `ResourceBackend`, `GraphicsBackend`) moved
  out of `victory-metal`, which re-exports them as `victory_metal::{backend, resources}`. victory-gpu
  depends on it on every target and on `victory-metal` on macOS only. New: `Pass::Blit(Vec<BlitOp>)`
  (`CopyBufferRegion` and byte fills on title memory, `MTLBlitCommandEncoder`, ordered with the
  passes around it).
- **`victory-gpu/src/native`**, generic over `GraphicsBackend`, so it is built and linted on the
  Windows target as well; `native::Host` is `NativeHost<Metal>` on macOS. Module selection is by
  `cfg`: `host.rs` and everything that touches `shadow`/`watch` is Windows only and cannot be
  reached from `native`.
  - `memory`: `PoolTable`, the title page to `(pool, offset)` table. `PoolInfo` / `PoolObserver` have
    exactly the shape of `victory_hle::modules::xmem_physical` (`pool_created`, `pool_released`,
    `mapped`, `unmapped`; `native/xmem-rest` has them), so the host wires them with a forwarding
    `impl` (victory-gpu does not depend on victory-hle). Pools are wrapped lazily, one buffer per pool,
    and dropped on `pool_released`. **Bypass of shadow copies, copy-back and write guards**: there is
    no code path from `native` to them; a buffer is the pool's own mapping, the title's address is an
    alias of it, and `PoolTable::resolve` is the only thing between a title address and a GPU
    address. Nothing is tracked, refreshed or copied. Not wired yet: the call sites in `xmem` that
    would register the observer (a `Host::memory()` handle is what to pass).
  - `descriptors`: `descriptor::View` records (what `CreateShaderResourceView` and friends leave in
    the 32-byte slot as `[tag, index, generation]`) decoded into `Decoded::{Buffer, Image,
    Sampler}`: raw/typed/structured buffer SRV and UAV ranges (the element size rules of
    `descriptor/host.rs`), constant buffers, placed buffer views, Texture2D mip ranges, and the
    console sampler (the same `sampler::Fields` the D3D12 host builds its description from).
    `NativeHost::mirror(handle)` is the `descriptor::mirror` analogue: decode and `write_buffer` /
    `write_texture` / `write_sampler`.
  - `list`: `NativeList`, the recorded calls (pipelines, root constants/views/tables, heaps,
    dispatch, copy, fill, render targets, clears, vertex/index buffers, draws) with title
    addresses kept as addresses.
  - `host`: queues, fences, pipelines, heaps, textures; `execute(queue, lists, waits, signals)`
    resolves every address, groups commands into compute / blit / render passes and calls
    `submit_passes`. It never waits; completion is a fence value.
- **Tests** (`cargo test -p victory-gpu`, macOS arm64, skipped without the Metal Shader Converter): a
  list recorded as a title would record it, title memory shown at an alias address of the pool, run
  through `NativeHost`, results read back through the title's alias:
  `compute_dispatch_writes_title_memory` (GPU copy, GPU fill, root constants and views, a dispatch
  that writes title memory), `descriptor_table_buffers_decode_into_metal_heap` (descriptors written by
  the `create_placed_*` device calls, decoded, reached through a root table; a second submission
  on the same queue waits on the first's fence value), `clear_and_draw_into_render_target` (clear,
  draw with a texture and sampler through descriptor tables, pixels read back),
  `a_command_at_unmapped_title_memory_is_dropped_alone`; plus unit tests of the pool table and the decoders.

### The title-facing objects on the native host (branch `native/gpu-wire`)

On macOS `queue.rs`, `fence.rs`, `list.rs`, `descriptor.rs` and `resource.rs` call
`crates/victory-gpu/src/native/glue.rs` where they call `crate::host` on Windows (the D3D12 path is
unchanged). `glue` holds the one `Title<Metal>` (`native/title.rs`, generic over the backend) behind a lock:
the backend's objects and the `Rc`s in recorded lists are not thread safe, so every call that touches them
takes it (before a list's own lock), lists are dropped under it, and a timer thread (1 ms) moves held work
and raises fence values.

- **Lists** record into a `TitleList` (`NativeList` + the segments cut off it): root constants (also at an
  offset), root views, tables (the heap is made when a list first names it, from what the title wrote by
  then), `SetDescriptorHeaps`, pipelines, dispatch, copies, topology, viewport, scissor, stencil reference,
  blend factor, vertex and index buffers, draws, render targets and clears, bottom-of-pipe value writes
  (byte fills, GPU ordered). A `Wait32/64BitValueX` after commands cuts the list; the segments of a title
  `ExecuteCommandLists` go through `hold.rs` (unchanged) per title queue: a segment whose waits hold goes to
  `NativeHost::execute` at once, the others stay on the CPU until the memory value is there (read with
  `mach_vm_read_overwrite` where it is not in a pool).
- **Queues and fences**: one backend queue per title queue; `Signal` and `Wait` are `MTLSharedEvent`
  signal and wait in the queue (behind held work they are held, in order); the title's fence keeps its own
  atomic (titles read it from memory) which the timer and every poll raise to the event's value; `Signal`
  from the CPU signals the event; `SetEventOnCompletion` with no event blocks while pumping held work, with
  an event it calls the hook set with `native::set_event_hook`.
- **Pool observer**: `victory_gpu::native::pool_observer()` returns an `Arc<dyn PoolObserver>` over the pool
  table; `victory-hle`'s observer forwards `pool_created`, `pool_released`, `mapped`, `unmapped` to it.
- **Shaders** (`native/shaders.rs`, `native/state.rs`): a title pipeline's containers are translated with
  `Options { wave32_host: true, .. }` on first use, DXIL goes to the converter through the backend (one
  library file name per library, pipelines cached by the BLAKE3 of their DXIL), graphics state is read from
  the pipeline-state stream (blend and write masks per target, depth, stencil, rasterizer, input layout in
  the vertex shader's `ISG1` order, target formats) into `RenderPipelineDesc` (backend: blend, stencil,
  winding, fill, depth bias, depth clip; per draw: viewport, scissor, stencil reference, blend factor).
  A shader the host cannot run is refused with a reason, counted (`glue::shader_stats()`) and its work
  dropped; the submission and its fences go on. Refused today: title memory read at computed addresses in
  a graphics pipeline (compute shaders have it, below), heap indexing by a compute shader (graphics
  shaders may), root views as heap
  views, write marks and view addresses, a pixel stage with arguments of its own (one argument block
  serves a pipeline), multisampling, vertex inputs missing from the layout.
- **Refusals, counted by reason** (`victory translate --cache` prints them, most costly first; the
  store is the containers runs kept, 21,609 for series-s). A refused shader is a draw the run drops, so
  the counts order the work. On 28 November the base was 1,621 refused; the first two fixes below leave
  1,518, and within the store:

  | reason | before | after |
  |---|---|---|
  | a buffer's dword 1 (address high bits, stride, swizzle) | 103 | 0 |
  | a buffer's base address (dword 0) | 45 | 0 |
  | a buffer's dword 3 (format and type) | 37 | 0 |
  | `v_cvt_pk_u16_u32` | 11 | 0 |
  | a constant buffer's descriptor read as data | 19 | 24 |
  | a lane mask holding lanes elsewhere, not written by a scalar ALU instruction | 67 | 97 |
  | a register joining a lane mask and data | 6 | 42 |

  A program can change reason as the one before it is fixed, so some counts rise. A buffer's dwords 0,
  1 and 3 now come from the view addresses' table (`lower::view_address_dword`), as `view_addresses`
  already served a descriptor read only as data, and `v_cvt_pk_u16_u32`/`v_cvt_pk_i16_i32` clamp and
  pack 16 bits (ISA 9.3.4). An image's dword 0 is its title address in 256-byte units, which the host
  now fills (`descriptor::image_words` from the bound texture's memory, or a placed view's own words
  10-11): the 361 image-address refusals went to 0, 10 programs translate and the other 351 show the
  next reason in their chain — the lane-mask classes below (97 -> 275 and 42 -> 199), i.e. a mask the
  console compiler spills to a VGPR lane and reads back, which the structure cannot join per lane.
- **The largest class is not a descriptor** (an image's base address read as data: 350 of the store,
  361 after the fixes above, and 99 of a 27 November world run's 225 dropped pipelines). Of those 99,
  all are 113-120 KB compute programs, and the dword 0 they "read" is only *spilled*: for
  `bf865cf731f6c8ff` the load at 0x8150 is read as data, its dword 0 (s12) is written to VGPR lane 12
  (`v_writelane_b32 v141, s12, 12`), and the refusal surfaces at an `s_cbranch_execz` whose EXEC comes
  from a `v_readlane` of lane 0. Serving it a value moves 98 of them to a buffer's dword 1 (fixed
  above) and 88 then to the lane-mask family: the per-lane spill phi has an edge with no write ("a VGPR
  lane no SGPR spill fills"). The fix is the spill model, not the descriptor: a `v_writelane` whose
  scalar the host cannot make poisons its whole VGPR value, so a `v_readlane` of a *different* lane,
  whose value is known, refuses too. Per-lane values through the register's phis would let the
  descriptor dword be spilt and never read.
- **A register joining a lane mask and data at an EXEC skip** (29 November; issues #5 and #11). The
  199 kept programs refused as "a register joining a lane mask and data, read as data" were all
  32-lane compute programs whose SGPR (often one of an 8-dword descriptor load's) holds a lane mask on
  one edge of a join and data on the other, where the join follows an `s_cbranch_execz` over an arm:
  the mask is a `v_cmp` (or an `s_andn2`/`s_or` of compares, or a mask join) copied into the register
  by `s_mov_b32` in the arm or before the branch, the data an `s_load`/`s_buffer_load`, an `s_mul` of
  loaded values, a constant or a `v_readlane`; the joined value is spilled (`v_writelane_b32`),
  copied, swapped (`s_xor`), compared (`s_cmp_lg_i32`) or carried into later joins. On the console
  the register is the wave's: the wave runs the arm whenever one of its lanes enters it, so after the
  join every lane, the skipping ones too, holds what the arm left; only when no lane enters does it
  hold what the skip brings. The per-lane join gave a skipping lane the skip's number, which a
  `v_writelane` then spilled to the restoring lane. Now (`Lower::skip_join_edge`,
  `Lower::wave_join_number`) such a join is the console's: a lane of the skip edge reads, at the top
  of the join, the number of the first lane that came from the arm (a ballot of "came from the arm",
  then `waveReadLaneAt`; through the exchange across the halves of a wave64 on a 32-lane host), or
  its own where none did. It applies where the skip is `s_cbranch_execz`/`execnz` (the wave enters
  the region exactly when a lane does), the region has no other way in and no end, and its only ways
  out lead to the join: its fallthrough or branches on a value the same in every lane (the wave and
  its lanes leave by the same edge; 9 of the programs have such an early exit). Elsewhere it stays
  refused, with the reason saying which: "...: at a per-lane join that is not an EXEC skip's" (a
  per-lane loop, a skip on VCC) or "...: without the console's lanes" (pixel and vertex programs).
  A failed numbering leaves nothing a later read takes (its phis get zeros and the numbers cached on
  the way are dropped), so a program that never needed the value is refused no more than before.
  Sweep of the 31,597 kept containers: 38 newly translated (`424cd8ae96f3d6e5` among them), 0
  regressions, and no program left with this reason: 81 move to "a lane mask holding lanes elsewhere
  read as data: not written by a scalar ALU instruction" (`15120460b1c6f21f`), 33 to "a descriptor
  read only as data" (`a45ddc5bf29fa1ed`), 29 to "a constant buffer's descriptor read as data", 14 to
  "an image dimension (cube or MSAA)" (`34b2260aea58dc1f`), 7 to "a lane mask read as data" and 2 to
  "a join whose incoming values were not all made" (behind which is the not-a-scalar-ALU class).
  112 programs that translated change output: each read the join with a vector instruction (mostly a
  `v_writelane_b32` spill) whose result was given up on and never needed, and now gets the number
  (and the lane read that makes it). Tests: `mask_tests::a_mask_joined_with_data_at_an_exec_skip_*`
  and `..._past_a_vcc_skip_stays_refused`, and on the GPU `victory-gpu` `mask_join_tests` (the wave
  model of `guard_tests.rs` from #28, copied and given the register): 10,000 random programs in 32-
  and 64-lane waves (`VICTORY_TEST_MASK_JOIN_PROGRAMS=5000`) match the console, 2,607 of which main
  refuses. Seen there and not changed: a vector instruction whose value is given up on under a guard,
  then written again under another guard, left the lanes outside both guards 0 instead of refusing
  (the next item: the earlier value where there is one, a known gap where there is none); and the translation takes a join of two data values per lane, which the
  console compiler never needs (it keeps such a value in a VGPR), so the random programs avoid that.
- **Lanes a guarded write keeps: the register's earlier value where there is one; a known gap where
  there is none** (29 November; issue #5, on top of the item above). A VGPR write under a lane guard
  is `select(guard, new, old)`, and where `old` had no DXIL form (`Val::Missing`: an instruction given
  up on, a first interpolation half, a lane mask read as data) `Lower::write_placed` took 0 for it, so
  the lanes outside the guard read 0 where the console keeps what the register held. Each guarded
  VGPR write, and each VGPR an instruction given up on writes under a guard, now records what it keeps
  (`Lower::keeps`: the old value and the guard). The lanes outside are made from the earlier value
  through writes given up on, whose own outside lanes kept it (`Lower::kept_value`): a value given up
  on in some lanes and written again in the same or more lanes leaves the others what they held, not
  0. A read of such a write also reads the joins its outside lanes kept (`Lower::get`,
  `Lower::kept_lanes`, `Lower::live_edges`), so their edges are made (a mask's number, a loaded
  input) instead of left 0; an edge only such a read needs that cannot be made stays 0.
  - **Known gap: lanes with no earlier value still read 0.** Where the lanes a read reaches (the
    reader's guard when it reads each lane's own value, else every lane, followed back through the
    guards with the structurisation's lane booleans) include lanes given up on or a value with no
    form, the translation goes on with the 0, as before. Refusing those reads instead
    (`Options::refuse_unknown_kept_lanes`, set by the native host under
    `VICTORY_REFUSE_UNKNOWN_KEPT_LANES=1`, off by default) refuses 1,248 programs of the kept store
    that translate (27 bound in the runs on this machine): 1,040 "the first half of an
    interpolation" (a `v_interp_p1` half kept through a join outside a later guarded write and read
    by unguarded arithmetic), 138 "a lane mask holding lanes elsewhere read as data: not written by
    a scalar ALU instruction", 26 "...: the EXEC a saveexec keeps, or a mask written with EXEC", 26
    "a hardware SGPR input", 6 "an opaque lane mask", 4 "...: shifted on the host's lanes", 4 "a lane
    mask read as data", 2 "a carry-in from an untracked mask", 1 "a lane-mask join of an untracked
    mask: data whose high dword is not known", 1 "a constant lane mask"; 21 refused programs also
    stop earlier, at "the first half of an interpolation". Most read lanes the console compiler left
    undefined (arithmetic hoisted out of a branch, its result in those lanes unused), where any value
    is right, but the translation cannot tell those from lanes a program uses, and two compares whose
    lanes nest (below 16, below 20) are not known to. So dropping those draws was judged worse than
    the 0; the switch is there to measure them in a run.
  - Sweep of the 31,597 kept containers (#40's branch against this one, default options): 0 newly
    translated, 0 regressions, 6 programs change output (none bound in the runs on this machine; with
    the switch they are refused, "an opaque lane mask"); the Metal Shader Converter takes all 6 (one
    process each, 0 crashes).
  - Tests: `lower::tests::lanes_a_guarded_write_keeps_from_a_value_given_up_on_are_not_zero`; on the
    GPU `mask_join_tests::lanes_outside_a_guarded_write_keep_what_they_held_before_a_value_given_up_on`
    (an instruction the translation gives up on, `v_lerp_u8`, as `Node::GiveUp`; 5 shapes, which read
    0 on #40's branch) and `...::a_lane_given_up_on_and_read_is_refused_with_the_switch`. The random
    programs give values up in half of them and read the register into data VGPRs that later guarded
    writes keep; a program with a value given up on and not written over at once runs with the
    switch, where reading a lane given up on must be refused: 5,000 programs, 0 mismatches.
- **Title memory at computed addresses: the pool-offset contract** (`native/addr.rs`, compute shaders). A
  shader that reads or writes through a pointer it computes (`global_*`, `s_load` from a loaded address,
  atomics, BVH nodes) finds the memory through the translator's page table (`emit` "Title memory"): per
  64 KiB title page, the resource-heap index of a raw buffer view and the title address it starts at
  (`offset = address low dword - start`). DXIL cannot dereference a 64-bit address, and the converter's raw
  buffers are `{GPU address, size}` descriptors read from the heap, so this is the construct Metal accepts;
  the translator is unchanged and only the host's side differs from D3D12's (views of host copies):
  - the host's views are of the pools themselves, one SRV/UAV pair of descriptors per `(pool, 2 GiB
    chunk)` (a chunk and a page long: a view's size is 32 bits), at the heap indices just past the title's
    own entries: a resource heap is made `addr::RESERVED` (512) entries longer than the title asks, and a
    shader that runs where the title bound no heap gets a heap of the host's own. Pair 0 is the null view:
    size 0, so with the converter's bounds check (`RootLayout::bounds_checked`) a page no pool shows reads
    0 and its writes are dropped. Each heap has a table of its own, since the table holds its view indices
    (heaps must have room below the translator's clamp of heap indices, 2^21 entries);
  - the table is built from `PoolTable::mappings()` into a buffer of its own whenever the pool table's
    generation changed (never rewritten in place: the GPU may be reading the old one, which is a buffer of
    the backend's own that the submissions made with it keep until they have run; the host used to free a
    table 8 rebuilds after it was replaced, and work a queue held meanwhile then wrote through freed memory)
    and bound as the last root parameter. shortcut: rebuilt whole, not incrementally (8 bytes a page: 2 MiB
    for 16 GiB of mappings); a 64 KiB title page not wholly inside one mapping of one pool is a null page;
    at most 255 view pairs;
  - `Options::zero_copy_memory` (on for the host, off for D3D12): the shader marks no pages, so there is
    no bitmap, no `u0` and no atomics per store: shadow copies are gone, nothing needs to know what was
    written. Misses are not recorded;
  - translated shaders carry no root signature, so `victory_backend::RootLayout` tells the converter
    (`IRCompilerSetGlobalRootSignature`, heaps directly indexed) the layout `NativeHost::translated_args`
    fills: the user-data constants, root CBVs, SRVs and UAVs, then the table.
  A global load and store (SGPR base and VGPR-pair address), a scalar load through a pointer loaded from
  memory, and an atomic add run on the GPU at title addresses no CPU pointer is at, with remaps, a title
  heap and the host's own, and misses (`native/addr_tests.rs`).
- **Textures** (`native/textures.rs`): a title texture object gets a host texture when a view, render target
  or clear first names it; its tiled memory (`victory_formats::texture`, the addressable modes: linear, the S
  and D modes, and the XOR modes `_X` and `_T`, below) is detiled on the CPU, mip by mip, when a hash of the memory changed at a
  submission; block-compressed formats as blocks; textures named by address and description
  (`CreateShaderResourceViewPlaced`) are made by the view; layouts the host cannot address are counted.
- **Present**: `native::set_layer(CAMetalLayer*)` (the app's, or `native::create_layer` for one without a
  window) and `PresentX` draws the first resource of the largest plane over the next drawable with a
  full-screen triangle, after the queue's earlier work (`PresentBackend`).
- **Residency**: with `VICTORY_METAL_RESIDENCY_SETS=1`, pool buffers join one `MTLResidencySet` when first
  used by a submission, the set is added to each queue once, and encoders skip `useResource` for them; a
  buffer leaves the set when dropped. By default they are named by the encoders (see "Residency (what a
  heap needs)"). `useResource` also told Metal's hazard tracking which buffers an encoder touches by GPU
  address; without it nothing orders a copy before the dispatch that reads its result (the one flaky test
  that showed it), so on a queue whose work uses sets (the heaps' own by default, the pool's too with the
  switch) every command buffer waits for the previous one through a queue `MTLEvent` and every encoder
  for the one before through an `MTLFence`: work on a queue is serial. D3D12 barriers
  (`ResourceBarrier`) are still not translated; a title's UAV barriers are covered by that serialisation.

### What is left

1. **The translated-shader contract on Metal.** Compute shaders now run end to end, with title memory at
   computed addresses (above), user data in root constants and root views. Not done: graphics pipelines
   with translator output (the page table, immediate samplers as static samplers of the converter's root
   signature, per-stage argument blocks: the D3D12 host's visibility has no equivalent in one argument
   buffer), heap indexing by a compute shader, view addresses and write marks. The table is rebuilt whole when a
   mapping changes (incremental update is the next step), and the null view relies on the converter's
   bounds check, which was verified for loads and stores of a 64-lane compute shader only.
2. Textures: the XOR modes are addressed by addrlib's RB+ equations (`victory_formats::texture`, tables
   generated by `tools/swizzle/gen_xor_tables.py`, checked against the modes without XOR and against a
   reference evaluated from the header's text by `tools/swizzle/xor_reference.py`), so a texture in
   `_X` or `_T` that the title writes with the CPU or a copy is no longer empty. They depend on the GPU's
   pipe configuration (`PipeConfig::DEFAULT`, eight pipes on four packers, an assumption) and on the
   surface's pipe-bank XOR (`Layout::with_pipe_bank_xor`, 0 until the host reads it from the descriptor's
   address): until both are checked against a captured console texture the pipe and bank bits of a mode
   (bits 8 and up of the block offset) can be wrong, the micro-tile bits are not. `SW_4KB_R_X` and
   multisampled layouts have no equations. Render targets are still the host's, not detiled.
   The detile is CPU and hashes the memory of every sampled texture per submission (a compute
   detile over the pool buffer and a per-page change test are the next step); render targets and depth
   targets are not read back to title memory (`CopyTextureRegion` to a buffer, the title's CPU reads);
   clears ignore their rectangles; array and 3D views are not decoded (`Decoded::Image` has no slices);
   resolves, texture copies and uploads from buffers are ignored.
3. `ExecuteIndirect`, mesh shaders, queries, 64-bit image atomics, a mid-pass clear splitting the pass,
   stencil-only formats and the console's 24-bit depth (shown as 32-bit float with stencil).
4. Plain D3D12 sampler descriptions (13 words, `View::Sampler`) are not decoded.
5. Buffer views across two adjacent mappings of one pool are refused (`PoolTable::resolve`).
6. Present is not held behind work the queue still holds back (as on the D3D12 host), takes one plane, no
   overlay composite, no HDR or colour space, no frame pacing, and `NSWindow` creation is the app's.
7. The Windows build was only checked with clippy (`--target x86_64-pc-windows-gnullvm`, `-D warnings`)
   and the existing tests, which this change cannot affect (no Wine run).

## Wave64 compute on 32-lane Apple GPUs (`Options::wave32_host`)

The translator can now emit wave64 compute shaders without `WaveSize(64)` (off by default; D3D12 unchanged).
Choice: keep one thread per console lane and run a console wave as two host waves (flat ids `64n..64n+31`,
`64n+32..64n+63`); the console lane is the group index modulo 64. What stays inside 32 lanes is native (DPP
rows, quads, `ds_swizzle`, `ds_bpermute`, `v_mbcnt`, `v_writelane`, lane-bit tests of masks held as numbers,
`v_readfirstlane` per half). What crosses the halves (ballots read as data, `v_readlane`, the
reductions and prefix sums of whole-wave sections) goes through a `xchg` group-shared array (one dword per
thread) between two group barriers. This was preferred to two lanes per thread because the emitter lowers one
lane per value. Cost: two barriers and a shared-memory round trip per such operation, 4 bytes per thread of
group-shared memory, `WaveSize(32)`.

Group barriers need every thread, so these operations are lowered only where every thread of the group runs
the block together, the same number of times (`lower::in_step`): outside the region of every branch whose
condition may differ between the waves (`halves::branch_regions`) — a per-lane branch, or one on a scalar not
computed alike in every wave — so once, or in a loop on a count every wave computes alike (from the group's
inputs, constants and scalar loads through scalar code). In a group of one console wave, blocks reached by
uniform scalar branches alone count too (`wave_blocks`). In EXEC-divergent code or per-lane loops the value is
left unknown and the program is refused if anything uses it; LDS shared without a
barrier in divergent code is refused too. The barriers that sync such LDS (`split_wave_barriers`) still go only
in blocks each thread runs once, or (the group being one console wave) reached by uniform scalar
branches alone outside loops. A scalar branch on an SCC computed from a `v_readfirstlane` does not count as uniform
here: each host wave reads its own first lane, so the halves can take different ways and never meet at the
barrier (`split_scc`); code behind one is treated as divergent. A program refused for either is translated again with each `s_cbranch_execz`
to a bare `s_endpgm` dropped (`ir::keep_lanes_to_end`): the usual `if (id < n) { whole shader }` early exit.
Its lanes then run on to the end with EXEC off, as on the console while their wave has a lane left, and reach
every barrier. Only a wave with no lane left runs that code too, which changes nothing but scalar memory
writes (a program with one is not changed). Of 30 dumped story-load shaders refused for these two reasons,
9 translate with this and the barriers behind uniform branches (27 November). 16-bit wave reductions across the halves are refused. A read
across the halves in a per-lane branch runs in lockstep, if-converted per console wave (`lockstep.rs`; for
groups of several console waves, see the next section).

Verified: unit tests with synthetic programs (`emit/wave32_tests.rs`); the lowered containers pass
`metal-shaderconverter` (no IRError 6). Not measured: the 528 corpus shaders (the cache holds translated DXIL,
not console shaders; re-translate with the option to count). Not run on the GPU: the compute backend has no
descriptor heaps or root signatures for translator output yet.

### Cross-lane operations in divergent code, groups of several console waves (29 November)

The refusal "a cross-lane operation between host waves in divergent code" was left only for groups of
several console waves: lockstep (`emit/lockstep.rs`, `docs/native-host.md`) took groups of one. In the
kept corpus (31,597 containers) it refused 31 programs, 14 of them bound in the world run, among them
`898d9c1a5605ad81` (a writer of the ray-traced lighting pass's inputs, #11) and `ab95b63f73b77253` (#8).
All 31 are wave64 compute, in groups of 2 (9 programs), 4 (11) and 16 (11) console waves. Their first
cross-lane operation inside divergent code, by the lowering that refused:

| Operation | Programs |
|---|---|
| a lane mask read as a scalar: the ballot's number (`s_bcnt1`, `s_ff1`, a mask moved to data) | 12 |
| a wave vote as data: SCC of a mask operation read by `s_cselect`, `s_mov`, `s_add` | 10 |
| `ds_append` (one atomic per console wave, its value shared by both halves) | 4 |
| `v_readlane_b32` | 3 |
| a whole-wave reduction (DPP section) | 2 |

What made the code divergent there (the branches whose region holds the operation and whose condition
can differ between host waves; a program often has several): an EXEC skip (`s_cbranch_execz`, or SCC of
an EXEC write) in 24; a branch on a scalar from a `v_readfirstlane_b32` (each host wave reads its own first
lane, and each console wave its own) in 9, `898d9c1a5605ad81` among them; a loop whose trips can differ between host waves or console waves in 11; a wave vote
deciding a branch in 4 (`s_cbranch_vccz` in 2, `s_cmp_lg` of a ballot's count in 2). No program was wave32.

Why not each half alone (option b): every one of these values is the console wave's, read by both halves
(a count of the whole wave's lanes, the vote, a lane of the other half), and the divergence is real across
the halves (lanes of one half on, of the other off), so the exchange is needed. If-conversion of the whole
group (one program counter for every console wave, a design note in `docs/native-host.md`) would need a
group-wide scalar to branch on, which W console waves do not have.

What is done: lockstep, per console wave. Lockstep already if-converts a console wave exactly: every
branch on a mask becomes a test of the whole mask's number, the same in both host waves, so both run
every block the same number of times, EXEC guards each vector instruction, and the exchanges are allowed
everywhere. What kept it to groups of one console wave was the exchange's group barrier: console waves of
one group take different branches, so not every thread of the group reaches it. With several console
waves (`Lower::pair_sync`) the exchanges' barriers, and lockstep's barriers around LDS writes, are
barriers between the two host waves of one console wave alone (`Lower::pair_barrier`):

- The exchange slots are the console wave's own 64 (`pair_slots`: a host wave's ballot or reduction sits
  at its first lane's slot), so console waves exchanging at different times never share a slot.
- Each console wave has a barrier count in group-shared memory, cleared in the entry block (the one group
  barrier the program adds). At a barrier every thread adds 1 and waits until the count reaches the next
  multiple of its console wave's threads (64, or what a short last wave has; 32 or fewer means one host
  wave, which waits for nobody). Since no thread passes a barrier before all of its console wave's threads
  have come, the n-th barrier a thread meets returns a count in `[(n - 1) * threads, n * threads)`, so the
  target needs no state of its own. A shared-memory fence comes before the add and after the wait.
- Exact because both host waves of a console wave run the same blocks the same number of times
  (lockstep), so they meet the same sequence of these barriers, in any order the lowering places them in
  (a mask's ballot goes in the block that writes the mask, which `Module::split_before_end` splits: what
  the block held moves to a new block, the block keeps its terminator and runs after the wait). The title's
  own `s_barrier` stays a group barrier: each console wave reaches it as on the console.
- No deadlock: a pair barrier waits only for the other half, which runs the same sequence. It needs the
  host waves of a threadgroup to make progress while one spins: Metal does not promise that, Apple GPUs do
  it (all the tests below pass, none hangs). The wait is bounded (`PAIR_SPINS`, 2^20 tries): past it a
  thread goes on, so a broken promise gives wrong values, not a hung GPU.
- One lane waits for its host wave: the first lane of each host wave adds and polls, and the wave's other
  lanes branch past the spin and meet that lane again after it. That needs the lanes of one host wave to
  rejoin before the code after the barrier, with the spinning lane's memory order carried to them. Metal
  promises no ordering between those threads either; Apple GPUs run a simdgroup's lanes together, so they
  do (the crosslane tests check the values). A second unpromised behaviour, next to forward progress.

Where it runs: after the fast path refuses a program of several console waves for this reason alone, as
lockstep runs after any refusal for groups of one (so nothing that translates changes). Refused
precisely: dispatches of thread counts (`Options::thread_counts`, off in the host: a short last group
could lack threads a count waits for; the refusal stays this one), groups over 1,024 threads, and what
lockstep refuses already (a branch it cannot make uniform, a branch on a per-lane scalar).

Measured (kept corpus, `-j 3`, `origin/main` against the branch): 31 newly translated (14 bound in the
world run), `898d9c1a5605ad81` and `ab95b63f73b77253` among them; 0 changed outputs, 0 regressions, no
other reason changed. All 31 pass `metal-shaderconverter` (one process each, 0 crashes). Their metallibs:
8.8 to 265 KB, median 46 KB; 1.83 times (median; 1.31 to 3.86, 1.99 in total) the size of the fast path's
own translation of the same programs with the exchanges allowed where they are (a reference only: that
translation is wrong where the halves part), and 1.26 times (median; 1.10 to 1.75) lockstep with group
barriers (also a reference only). For the targets: `898d9c1a5605ad81` 43 KB (1.68, 1.31),
`ab95b63f73b77253` 115 KB (1.89, 1.19). The cost is mostly lockstep's: both arms of every branch run, each
vector instruction under a guard.

Tests: `victory-gpu` on Metal, `crosslane_tests`: a model of the console's waves (one PC and EXEC each, a
group of several) against the GPU, lane by lane: a lane read and a ballot in one console wave of two or
four, console waves going round a loop with lane reads different numbers of times, a wave vote as a
branch, short last waves (96 and 160 threads), and random programs (EXEC skips, else arms, per-lane loops,
votes as branches, ballots and EXEC counts as data, lane and first-lane reads, stores, atomics; groups of
64 to 256 threads): 4,000 run, 0 mismatches, 0 refused (`VICTORY_TEST_CROSSLANE_PROGRAMS`, 60 by
default). All of these are refused before. `victory-shader`: `wave32_tests::lockstep_in_a_group_of_several_waves_syncs_each_waves_halves_alone`
(one group barrier, fences around the pairs' counts), `lockstep_syncs_a_group_of_one_console_wave_whole`
(groups of one unchanged), `gfx_refusal_tests::divergent_readlane_in_groups_of_several_waves_runs_in_lockstep`
and `divergent_readlane_in_a_two_wave_group_of_thread_counts_is_refused`.

**Not in loops (29 November, after game runs).** In windowed Series S runs on an M4 Max this branch
had command buffers of 9 to 10 s (14 in one run, 11 in another) and, in a quiet A/B against `main` (0
slow buffers), one of 10.4 s followed by GPU timeouts. Three programs it newly translates did real work
in the slow buffers of all three runs: `fa229615e5c05580` (indirect, 900 to 2,700 groups of 8x16),
`e2a55bc9fd02a4ef` (indirect, 400 to 1,200 groups of 8x16) and `eee76bf6265f33bb` (80x45 groups of 16x16).
Structurally (opcode names and counts only): all three are groups of whole console waves (128 or 256
threads), with one `s_endpgm` and no early exit. `eee76bf6265f33bb` has 36 blocks, no loop, LDS writes and
one `s_barrier` outside divergent code, 48 pair barriers in all. `e2a55bc9fd02a4ef` has 343 blocks, no loop,
no LDS, 1,376 pair barriers. `fa229615e5c05580` has 401 blocks and six back edges: two nests of a scalar
loop over a mask's set bits (`s_ff1_i32_b32`) around a loop its lanes leave on their own (SCC of
`s_andn2_b64`, bounded by `s_min_u32` of a `v_readlane_b32` field), and two counted loops, with 20 to 30
pair barriers on each trip of the inner loops (a ballot for each EXEC skip and mask test).

What a missed partner would look like was looked for and not found. `Options::pair_spin_probe` (tests
only) has each pair barrier add, at a title address, the threads that gave up waiting, the threads
through it and the most tries a wait took. Over the targeted tests, 1,000 random programs (including
branches on SCC of a mask operation and on a first-lane read's bit, `v_cmpx`, loops left on SCC and
whole-wave reads), groups of 8x16 and 16x16 threads, a host wave held up by 15,000 guarded instructions
of its own, and the six programs of the timed-out buffer run with zero inputs, no thread gave up. A
legitimate wait took up to about 17,000 tries (scalar loops of exchanges, 2,700 groups, other work on the
GPU), so the bound stays 2^20 (`PAIR_SPINS`; 2^14 would cut such waits short).

Guess (the game's trip counts are not known here): the time is the barriers' own. Lockstep runs a
console wave's loop until its last lane leaves, and each pair barrier is two fences, an atomic add and
a poll by every thread of the console wave. A synthetic scalar loop of 32 x 64 trips with about two pair
barriers a trip took some 300 ms for 2,700 groups of 128 threads (M4 Max); `fa229615e5c05580`'s 20 to
30 a trip, in two such nests, comes to seconds per dispatch for trip counts of that order. Outside loops
a thread passes each pair barrier at most once, so `e2a55bc9fd02a4ef` and `eee76bf6265f33bb` are bounded
by their length (a chain of 800 pair barriers took 15 ms for 2,700 groups).

So lockstep keeps groups of several console waves out of loops: an exchange (or a barrier around an LDS
write) in an IR block on a cycle refuses the program, "a cross-lane operation between host waves in a
loop of a group of several console waves" (`PAIR_LOOP`, checked in `exchange_site` and
`split_barrier`). Groups of one console wave keep their group barriers in loops. Corpus (21,570
containers, `-j 4`): against `origin/main`, 15 newly translated (`e2a55bc9fd02a4ef`, `eee76bf6265f33bb`,
`898d9c1a5605ad81` among them; this branch before the change: 30) and 15 refused for the new reason
(`fa229615e5c05580` and `ab95b63f73b77253` among them), 0 changed outputs, 0 regressions. Against this
branch before the change: those 15 refused, 14 of the other 15 with the same output, and
`61a6c35cf9a06a5a` with less: 19 instructions of its loop blocks (VALU results whose guard or operand
needs an exchange there, `s_cselect_b32` of a mask operation's SCC) are no longer made, as for any
refused value that no store, export or branch reads (one that is read refuses the program); its DXIL goes
from 99,188 to 95,008 bytes. All 15 pass `metal-shaderconverter` (one process each). Tests: `victory-gpu` `crosslane_tests`:
`console_waves_of_a_group_going_round_a_loop_with_lane_reads_are_refused`,
`a_scalar_loop_of_exchanges_in_a_group_of_waves_is_refused_not_run_for_seconds`,
`pair_barriers_never_give_up_waiting_over_many_groups` (1,000 groups each, 0 threads giving up, the pair
barriers counted), and the random programs, which now check the probe too and accept only this refusal,
of a program with a loop in a group of several waves; `victory-shader`:
`gfx_refusal_tests::a_lane_read_in_a_loop_of_a_group_of_several_waves_is_refused`.

**A cheaper wait and a budget (29 November, second A/B).** With loops refused the game still had slow
command buffers (8 of 5 to 8 s with GPU timeouts in one 480 s run, 6 of 3.4 s in another; `main` 0 in
three), holding `e2a55bc9fd02a4ef`, `6b9a7a8c152de2d7` and `eee76bf6265f33bb`, which have no loop.
Measured: loop-free lane reads in an arm every thread takes (`ReadLane` chains, two pair barriers each),
2,000 groups of 256 threads, M4 Max, best of three:

| Pair barriers | Every thread adds and polls | First lane of each host wave | One console wave a group (group barriers) | 256 threads, no divergence (group barriers) |
|---|---|---|---|---|
| 16 | 2.6 to 2.9 ms | 0.8 to 0.9 ms | 0.3 to 0.6 ms | 0.3 to 0.6 ms |
| 64 | 3.5 to 7.4 ms | 1.2 ms | 0.3 to 0.6 ms | 0.3 to 0.6 ms |
| 256 | 10.4 to 14.8 ms | 1.5 to 3.2 ms | 0.3 to 0.7 ms | 0.4 to 0.9 ms |
| 1,024 | 27.4 ms | 4.5 to 4.8 ms | 0.8 to 0.9 ms | 1.5 to 1.6 ms |

A wait took 1.0 to 1.3 polls on average (with the probe's fourth dword, the sum of tries), the longest
up to 25,000. So the cost was the atomics themselves, 64 adds and 64 polls on one address per barrier,
not a starved partner. The wait is now the host wave's first lane's alone (`pair_barrier`): it adds the
wave's thread count (a ballot's bit count) and polls; the other lanes wait for it where the branch ends;
the count's arithmetic is unchanged. That is a sixth of the cost at 1,024 barriers. Correct over the
same tests: the random programs (1,000 of each kind) match the console's waves and no wait gave up.

These measurements do not account for seconds: `e2a55bc9fd02a4ef` has 344 pair barriers, `eee76bf6265f33bb`
48 (the earlier count of 1,376 counted every pass of the lowering's retries). Guess: something of the
real programs (their size, long memory waits between barriers, other work on the GPU) multiplies it, and
the barrier count is what they share. So a program of several console waves in lockstep may have at most
32 pair barriers (`PAIR_BUDGET`; past it "... more than lockstep's budget of pair barriers",
`PAIR_MANY`): 2,000 groups cost about 1 ms there with the cheaper wait. The 15 programs that translated
had 42 to 354 (`bda8690d6d3c62fd` 42, `22bac47e3a8446f9` and `eee76bf6265f33bb` 48, `00fc302d8e70d1b6`
and `67a13ba4cde171c6` 74, `61a6c35cf9a06a5a` 84, `3eb987c47ade66bb` 98, `7675b795738af176` and
`898d9c1a5605ad81` 105, `60d3de294bbb476a` and `6b9a7a8c152de2d7` 132, `08b62ac5ce40cceb` 148,
`46130467a01e0600` 166, `e2a55bc9fd02a4ef` 344, `facae4e1cc3c251f` 354), so none does now. Corpus (21,570, `-j 4`) against `origin/main`:
0 newly translated, 0 changed outputs, 0 regressions; the 30 programs of the old refusal are refused for
cost (15 `PAIR_MANY`, 15 `PAIR_LOOP`).
Test: `crosslane_tests::a_program_past_the_pair_barrier_budget_is_refused` (8 lane reads run and match
over 2,000 groups with every pair barrier counted, 24 are refused, one console wave runs both).

Found on the way (not changed): the fast path takes `s_cbranch_vccz`/`vccnz` as each lane's own VCC bit
(`structure.rs`: compiled code only skips work the lanes outside the mask would not change). A wave vote
as a branch whose body changes lanes outside the vote (`if (WaveActiveAnyTrue(c)) x += 1`) is then wrong in
the lanes whose own bit is clear, where nothing else sends the program to lockstep: a synthetic program of
64 and of 128 threads, `v_cmp_gt_u32 vcc, 20, v0; s_cbranch_vccz; v_add_nc_u32 v1, 1, v1`, adds 1 in
lanes 0 to 19 only on Metal, where the console adds it in every lane. How many translated programs have
that shape is not known (13,910 translated containers have a `vccz` or `vccnz` branch, most on uniform
conditions). A fix would send a vote branch whose region writes lanes outside its mask to lockstep.

### Wave votes as branches (29 November)

`s_cbranch_vccz`/`vccnz` test the whole of VCC (64 or 32 bits), and `s_cbranch_scc0/1` after a mask
operation test SCC, "some bit of the result is set" (`s_cmp_eq` of masks: "every lane's bits are equal").
The console's wave takes such a branch whole. The fast path (`structure.rs`) took every one as the lane's own
bit, which is the console's only where the lanes on agree: `if (WaveActiveAnyTrue(c)) x += 1` added 1 only
in the lanes where `c` holds (reproduced on Metal at 64 and 128 threads by the cross-lane work). A silent
miscompile: wrong values, no refusal. `s_cbranch_execz/execnz` and SCC of an EXEC write (`s_and_saveexec`)
stay per lane: lanes outside EXEC change nothing. `s_cbranch_cdbg*` and the special operands `vccz`/`execz`
are refused already (`ir.rs`, `lower.rs`).

Now (`Lanes::votes`): a branch on a lane mask's bit stays per lane where every lane on that reaches it has the
same bit, decided over the per-lane booleans with the atoms that are the same in all lanes kept: SCCs, and
compares of values no lane has its own of (`Divergence`, the console compiler's own divergence analysis:
lane ids, attributes, DPP, `v_mbcnt`, permutes, atomics' returns, joins of vector values where lanes part,
values from loops lanes leave at different trips; a value an instruction wrote with EXEC off in some of those
lanes is no longer theirs). That is how the compiler branches on a uniform floating-point condition, with
VCC (GFX10 has no scalar float compare). It stays per lane too where the lanes sent the other way would
change nothing on the console's side (`Lanes::idle_skip`: the skip of an if-converted region, each lane taking
its old value back by `v_cndmask_b32` on the vote, or of a region that narrows EXEC first; nothing stored for
those lanes; the other side is the join). Every other such branch tests an atom of its own (`Vote`): the
ballot, at the branch, of each lane's own bit, through the exchange of both host waves for a wave64 console
wave (`wide_ballot`), the same in every lane. Guess: a lane that does not reach the branch (EXEC off) has no
bit set in the mask, as the console's compares leave lanes outside EXEC. Pixel and vertex programs ballot
the host's wave, as for their other mask uses.

Kept per lane, as before (counted): a program whose whole votes leave it refused for another reason
(`translate_with` retries with `structure::per_lane`): mesh programs (no ballot of the console's wave), and
joins, descriptors or masks the lowering does not take behind a uniform branch yet, or a vote read in a
block its branch does not dominate. A wave64 vote that needs the exchange in divergent code is refused
(`DIVERGENT_EXCHANGE`) or runs in lockstep (groups of one console wave; the cross-lane work's lockstep for
groups of several takes these too). When lockstep then refuses it for a reason of its own (a pair barrier in
a loop or past the budget), the votes go per lane by default, as on `main`: per lane they need no exchange, so
the program translates, wrong where a vote's lanes disagree (a known gap; 18 programs of the kept store, 14
bound in the world runs). `VICTORY_REFUSE_SPLIT_VOTES=1` (`Options::refuse_split_votes`) refuses them instead
(`emit::per_lane_after`, `emit_with_exchange`). Found by the random programs: a group of several console waves
with a loop and a `vccnz` vote ran the vote's body in lanes the console skips
(`vote_tests::a_vote_lockstep_refuses_in_a_group_of_waves_is_not_taken_per_lane`, with the switch;
`a_vote_lockstep_refuses_keeps_its_votes_per_lane_by_default`).

Decision (with #71's loops whose lanes leave together, "A lane read after a loop ..." below): both test a
mask branch over the whole wave, and the branch both apply to is a converged loop's exit or back edge. That
one is #71's: it tests `Atom::Any` (`Lanes::leave_together`) and is never also a vote. Votes apply to every
other branch. A branch that was a vote still counts as a per-lane exit when `converged_loops` picks the
loops, so votes do not change which loops converge, and `per_lane` (the fallback with no votes) keeps the
converged loops as `main` does. `Divergence::left_loop` counts a converged loop's values as each lane's
own: the wave leaves at one trip, but each lane's EXEC bit goes off at its own trip, so the lane holds that
trip's value. That keeps more branches as votes, the conservative side. A gap this leaves as on `main`: in a
wave64 group of several console waves, where the halves cannot meet, each half's `Atom::Any` asks its own
lanes, so a half can leave a vote loop (EXEC unchanged) before the console wave does. Tests:
`structure::tests::a_vote_at_a_converged_loops_exit_is_the_loops_test_of_the_wave` (fails without the
`converged_loops` change) and on Metal `vote_tests::a_converged_loops_vote_exit_goes_round_while_some_lane_does`
(a `vccnz` and an `s_and` SCC back edge with a ballot after it, plain and behind an EXEC skip, against the
console model).

Measured (kept corpus, 31,597 containers, `-j 3`, `origin/main` against the branch; bound = among the 3,188
hashes the world runs' logs bind):

| | programs | bound |
|---|---|---|
| with a branch the analysis takes as a vote | 8,552 | 980 |
| output changed (votes now tested whole): pixel 5,676, compute 503, vertex 23 | 6,202 | 610 |
| votes kept per lane (mesh 432, pixel 882, compute 77) | 1,391 | 105 |
| newly refused: wave64 compute, a vote's exchange in divergent code (groups of several waves) | 22 | 17 |
| other regressions | 0 | 0 |

Two programs refused before are refused for another reason (a lane-mask join of an untracked mask). The
changed programs branched the lane's own way where a vote's lanes disagree; whether a value changed then
depends on what the outvoted lanes compute on each side (a fast/slow pair of paths that agree gives the same
value), so not every one was visibly wrong. All 6,202 changed programs pass `metal-shaderconverter` (one process
each, 0 crashes, 0 errors).

After the merge with #71 (`origin/main` 43b5cf0 against the merge, default options, `-j 4`): 6,245 outputs
changed, 0 newly translated, 2 refused for another reason (the lane-mask join above), and the same 2
regressions as before the merge (wave64 compute, past lockstep's budget of pair barriers). All 6,245 changed
programs pass `metal-shaderconverter` (one process each, 0 crashes, 0 errors).

Tests: `structure::tests` (a VCC vote, SCC votes of `s_and` and `s_cmp_eq`, a uniform compare of SGPRs, SCC of
a saveexec, an if-converted skip; each vote test fails without the change), `wave32_tests::a_vcc_vote_ballots_the_whole_console_wave`
(the exchange's two barriers), and on Metal `victory-gpu` `vote_tests`: a console wave model (one PC and
EXEC per 32- or 64-lane wave) against the GPU lane by lane, for the `WaveActiveAnyTrue` program above at 32
to 128 threads, each kind of vote (`vccz`, `vccnz`, `s_and` SCC, `s_cmp_eq` SCC) with some, all or no lane in
the vote behind an EXEC skip and with short last waves, uniform VCC branches, and random programs (EXEC skips,
else arms, per-lane loops, votes after compares, uniform branches, ballots, counts, selects, stores,
atomics; wave32 at 32 to 96 threads, wave64 at 64 to 128): of 3,000, 2,282 ran with 0 mismatches and 718
(all wave64 in groups of two waves) were refused for the exchange in divergent code (`VICTORY_TEST_VOTE_PROGRAMS`,
60 by default).

## Lane conditions and guarded runs: smaller pipelines (#20, 29 November)

Metal's pipeline compile time tracks the metallib's size (#20). In the large wave32 compute family
(`9155c0be0cbc67fd` and its siblings) 40% of the DXIL instructions were `select`s. Counted by the code that
makes them, about 42,000 of 9155c0be's 48,945 came from writing lane conditions (`Lower::boolean`, a select
for each decision-diagram node whose two branches are both non-constant), and about 500 from guarded VGPR writes. Of the
lane conditions, 22,000 were the masks a join's phi takes on each edge (`fill_phis`), 7,500 branch conditions, 6,000 masks
balloted as data, and the rest instruction guards and the masks `v_cndmask` and carry-ins read. Each was
written as the whole function of every atom it tested.

What changed, all in `victory-shader`:

- **Lane conditions are written only as large as the lanes that compute them need** (`Bools::within`,
  Coudert and Madre's restrict). A value made in a block is only computed by the lanes that run that block,
  and every one of those meets `Structured::reach` there, the same fact that already drops guards. So a
  guard, a branch condition, a mask a `v_cndmask` or carry-in reads, or a mask balloted in its defining
  block is written as the smallest function that agrees with it wherever `reach` holds (`Lower::lane_bool`,
  `Lower::form`). A join's phi takes on each edge the mask as simple as the lanes taking that edge allow
  (`Structured::joined`: `reach` of the predecessor and the branch towards the join). The result tests only
  atoms the original tests, so it is defined wherever the original was. It is used only if it has fewer
  nodes, and only after a walk of both diagrams with the care set (`Bools::agree`) proves they agree there.
  Only functions written with a select are restricted. Not in lockstep, where every lane runs every block.
- **Guarded runs** (`Guarded` in `emit/lower.rs`, where the invariant is written down): a lane-local VALU
  instruction under the same guard as a VGPR write reads the written value, not its select, and a write
  over a guarded value under the same guard keeps that value's old value for the lanes outside. Anything else
  (a store, an atomic, a load, a phi, a cross-lane operation, another guard) reads the select, and the bitcode
  writer drops the selects left unread.

| | metallib KB | DXIL insts | selects | cold compile ms, alone | 6 at once |
|---|---|---|---|---|---|
| 9155c0be0cbc67fd | 820 to 461 | 120,999 to 71,407 | 48,945 to 7,311 | 3,370 to 1,500 | 4,830 to 1,730 |
| 828f77a3a9ad0bb8 | 833 to 390 | 125,541 to 65,348 | 59,053 to 6,806 | 2,910 to 1,060 | 4,530 to 1,330 |
| 6962fe252045c29a | 1,170 to 1,122 | 43,761 to 36,417 | 7,181 to 424 | 9,140 to 8,760 | 9,920 to 9,260 |

(09d594eb, 699291be, 17a4df8a track 9155c0be. Cold: the metallib's `HASH` tag changed so the OS cache
misses; medians of three on an M4 Max with other work running.) The int8 dot-product kernels such as
6962fe25 stay slow: their time is the one huge block (#20). Translating takes 5-7% longer (two corpus samples
timed against `main`), the converter less (0.7 to 0.2 s for 9155c0be); both are cached on disk.

**How it was checked.** A corpus sweep of 31,597 containers against `main`: no regression, 19,065 outputs
changed, and 8 more translate (an atom the simplified condition no longer tests had no form). Every
changed program converts with `metal-shaderconverter`, one process each, with no crash (two fail as on
`main`). Unit tests: `Bools::within` against every assignment of random functions
(`structure::tests::within_*`), and selects per guarded run (`emit/guard_tests.rs`). On the GPU
(`victory-gpu`, `native/guard_tests.rs`): programs of our own with part of the wave off, checked lane by lane
against a model of the console's wave (one PC, EXEC): what lanes outside a run keep after it, `v_readlane` of
an off lane in a run, stores and atomics in a run, and random programs of guarded runs, branches that skip on
EXEC, else arms, loops whose lanes leave at different iterations, compares with `v_cndmask`, lane reads,
stores and atomics, in 32- and 64-lane waves (`VICTORY_TEST_GUARD_PROGRAMS`, 40 of each by default). 4,000 of
them matched the model with this change and on `main`; most translate differently with it.

**Gaps the random programs found, older than this change**: `v_readfirstlane_b32` under a guard with no
branch, the upper half of a 64-lane wave's `v_readfirstlane_b32`, a lane read after a loop whose lanes leave at
different iterations, and VCC read after such a loop. See the next section (all four fixed).

## Lane reads in divergent code (29 November)

The random programs of #20 (`victory-gpu`, `native/guard_tests.rs`) found four gaps older than that change.

**`v_readfirstlane_b32` under a guard with no branch** (fixed). The result is a scalar, so the instruction has
no guard of its own, and the host's `WaveReadLaneFirst` reads the first thread that runs. Where EXEC was
narrowed by a branch, that is EXEC's first lane. Where it was narrowed without a branch, every thread runs the
read, so it read the host wave's first thread. Now such a read (`Lower::first_lane`) takes the lowest bit of
the ballot of its guard and reads that lane with `WaveReadLaneAt`; with no bit set it reads lane 0, as the
console does with EXEC empty. A read with no guard, or with a guard that has no form, is unchanged, and so are
lockstep and a waterfall loop's reads. Corpus (31,597 kept containers, against #28's branch): 284 outputs
changed, every one a program with such a guarded read (214 mesh programs, 70 compute, 33 of those only
once `ir::keep_lanes_to_end` keeps their lanes past an early exit), and no regression.

**The upper half of a 64-lane wave's `v_readfirstlane_b32`** (fixed where both halves arrive together). On
32-lane host waves each half read its own first lane, so the upper half read lane 32 (or its first lane on)
even with lanes of the lower half on. Now, in a block every thread of the group runs together
(`exchange_site`), the read goes through the exchange (`Lower::wide_first_lane`): each half reads its own
first lane on; console lane 0 posts the lower half's value, lane 1 whether the lower half has a lane on, and
lane 32 the upper half's value; every thread then takes the lower half's value if it has a lane on, else the
upper half's. One round trip and two barriers. Such a read now turns on `halves` for a wave64 compute program
of more than 32 lanes on a 32-lane host; a waterfall loop's reads do not. Where the halves do not arrive
together (behind a per-lane branch, in a per-lane loop) each still reads its own half's first lane: the halves
never meet there, so no exchange is possible, and the program is not refused for it. Where `halves` is on only
for these reads (`exchange_optional`), another operation reaching across the halves where they do not arrive
together (`wide_ballot`, `wide_read_lane`) keeps its host wave's result as before (`Lower::host_fallback`) instead of
refusing the program; two programs of the corpus need that. A scalar branch on a first-lane read's result is
still not taken as uniform across the halves (`split_scc`), though at an exchange site it now is; trusting
those would let more programs place barriers (not done). Corpus: 234 outputs changed, all wave64 compute
programs of more than 32 lanes with such a read (400 translate), and no regression.

**A lane read after a loop whose lanes leave at different iterations, and VCC read after one** (fixed:
loops whose lanes leave together). The fast path made the loop's `s_cbranch_execnz` a branch on the lane's own
bit, so each lane left the loop on its own, and code after the loop relied on the host compiler running the
lanes that left early together with those that left last. HLSL and DXIL do not promise that, and Apple's
compiler does not always do it. The smallest program found by the random generator, in a 32-lane wave: a loop
that lane `l` leaves after `1 + l % 4` iterations, `v_readlane_b32` of lane 30, a second loop with the same
counts. The lanes that left the first loop last (3, 7, ...) read 0: they ran the lane read apart from lane 30.
Probes of that shape on the GPU: it depends on what the compiler can see (six of seven pairs of loop counts
fail as the generator writes them, three when each limit adds a user SGPR); a store between the read and the
second loop, or no second loop, hides it; declaring `waveReadLaneAt` `noduplicate` or `convergent` (attribute
kind 43) changes nothing. VCC (bug 4) has the same cause: on the console a compare in a later iteration writes
0 for a lane that has left (it is off), so after the loop only the lanes of the last iteration hold its
compare; here a lane that left early held its own last compare, 1.

What changed (`structure.rs`, `emit/lower.rs`):

- **Which loops** (`structure::converged_loops`). The program is structured once as before. A natural loop
  with a per-lane exit or back edge then has its lanes leave together where the blocks run after it (an outer
  loop's included, its own not) read other lanes (`crosses_lanes`: `v_readlane` but not of a spilled scalar,
  `v_readfirstlane` but not a waterfall loop's, DPP, `ds_swizzle`, permutes, `ds_append`/`ds_consume`, a
  whole-wave section, a lane mask read as a number, such as `v_mbcnt` of EXEC), or read a lane mask the loop
  wrote (`reads_loop_masks`: VCC from its compares, and what scalar code after it computes from such a mask,
  read by a select, a carry-in, a branch, or an EXEC write). The masks EXEC is computed from in the loop (the
  lanes done, the exit compare) rebuilding EXEC after it are no such read. A mask spilled to a VGPR lane
  (`v_writelane_b32`) is each lane's own on the host. A waterfall loop (one block reading the first lane)
  is left alone: its reads are each lane's own, so every lane leaves it after one pass. Every other loop
  keeps per-lane exits, which need no guards in its body.
- **How** (`Lanes::leave_together`). The program is structured again with each such branch (an EXEC, VCC or
  mask-SCC test leaving the loop or going back to its header, so every exit of a loop with several) on a new
  atom, `Atom::Any(mask, block)`: some lane of the console wave has the mask's bit, the same in every lane.
  The edges also say that a lane with the bit goes the way of "some lane". Lanes whose EXEC bit is off then go
  round with the others, as on the console, and the path-sensitive pass does the rest: the EXEC join at the
  header no longer resolves to the lanes that entered, so the body's instructions are guarded by it (stores,
  atomics and VGPR writes of lanes that left do nothing, and a lane that left keeps what it held), and a
  compare's mask is ANDed with that EXEC, which gives VCC its console value after the loop. An
  `s_cbranch_execz` skip inside the body stays per-lane: skipping is right for a lane that is off. If the
  second structuring fails (conditions too large), the program keeps the first.
- **Facts at the header** (`Lanes::loop_facts`). LLVM's loops gather the lanes done in a mask and restore EXEC
  from it after the loop (`s_or_b64 exec, exec, done`). The diagrams cannot see that a lane that left stays
  in `done`, so everything after the loop would be guarded by `exec | done`, which always holds. The header
  assumes `!entry_exec | exec | y` for each mask `y` it joins, and keeps the facts every back edge keeps
  (`Lanes::broken_facts`; dropped ones are not assumed again, Houdini-style), so what remains is an inductive
  invariant. Code after such a loop is then unguarded as before.
- **Lowering** (`Lower::any_lane`). `Atom::Any` is the OR of the ballot of the mask's lane condition, made in
  the branch's block, where every lane of the console wave still in the loop arrives. Where a host wave is
  the console wave (wave32) that is exact. A 64-lane wave on 32-lane hosts (`halves`) asks both halves
  through the exchange (`wide_ballot`, two group barriers per iteration) where the loop's block is an
  exchange site: in a group of one console wave, `in_step` now takes a branch on `Atom::Any` as alike in both
  halves, so a loop entered in step stays in step, and `halves` is turned on for a one-wave wave64 group with
  such a loop. Elsewhere (a group of several console waves, whose waves leave at different iterations and
  cannot share group barriers; a loop inside a per-lane branch) each half asks its own lanes: reads within a
  half after the loop are right, and a cross-half read there goes through the exchange as before, but VCC
  after the loop can still be wrong in lanes of the half that left first (left as before: no case seen). In
  pixel, vertex and mesh programs the host's wave is not the console's either: each host wave goes round
  while one of its own lanes is on, which keeps the lanes DPP, quad and lane reads within it need. The loop's
  iteration limit is unchanged.
- **Barriers.** A title's `s_barrier` in such a loop is now reached by every lane of the console wave in every
  iteration where the test is the console wave's (wave32, or both halves together), as on the console;
  before, lanes that had left missed it. Where each half asks alone the halves can still differ, as before.
- **Seeding.** The second structuring starts with the joins the first found wrong and the converged headers'
  mask joins taken as atoms, which saves the rounds that would find them so one by one.
- **A mask the loop gathers, read after a uniform exit** (`Lower::data_made`). Lanes that left go round with
  EXEC off and leave with the rest, so a mask they gathered in the loop (`s_or_b64 s[8:9], s[8:9], exec`)
  reaches the code after a uniform (SCC) exit through the header's join, where before they left by the back
  edge's own exit. With console lanes a lane-mask join took such a join's data as the register's number, but
  that read did not make the data live, so it was filled as unread: 0 on the back edge, and every lane read 0
  (`split_wave_tests::a_mask_of_the_lanes_leaving_a_loop_by_a_uniform_exit_holds_them`, upper 32 lanes). Data
  that is not made in every lane is no longer taken as the number where the structure gives the join a form
  of its own whose edges each bring a tracked mask or a value (`Lower::join_has_form`; here the header's
  join as `Atom::Phi`): the join's other cases come first. Elsewhere the number is read as before (a known
  gap): refusing there, or making such data live, refused 39 programs of the kept store that translate.
- Not done: reads inside a loop's own body of lanes that left it early (a `v_readlane` of such a lane in a
  later iteration), and VCC read after an else arm a branch skips (lanes of the first arm skip it one by one
  and keep their own compare; the console writes 0 for them: a probe on the GPU, lanes under 5 with a
  compare in each arm, reads it wrong). The random generator avoids both; neither is new.

**How it was checked.** The two reproducers pass and fail without the change
(`a_lane_read_after_two_divergent_loops_waits_for_every_lane`,
`vcc_after_a_loop_holds_only_the_lanes_of_its_last_iteration`, which now also has a 64-lane wave whose halves
would leave at different iterations, and fails with each half asking alone). The random generator now puts lane
reads and first-lane reads after loops, and `v_cndmask_b32` reads VCC wherever each lane that runs it holds the
console's (after a compare, a loop, an if; not past a skipped else arm that writes VCC); its model skips an arm
a branch skips with no lane on. 8,000 random programs (4,000 of each wave size; 3,537 read lanes or VCC after a
loop) match the model, and without the change the first programs of that shape fail. Unit tests:
`structure::tests::lanes_leave_a_loop_*`. Corpus (31,597 kept containers, against #29's branch): 3,709 outputs
changed, no regression, none newly translated, no other refusal. Each changed program has such a loop (4,517
of the corpus do, by `ir::build`; of the rest, 707 are refused either way and 101 wave64 compute programs keep
their output): 2,880 pixel programs (2,114 of them wave64), 589 compute (80 wave64), 233 mesh, 7 vertex. What
follows their loops (programs, any of their loops): DPP 1,866 (quad and row steps, derivatives), a mask the
loop wrote 1,092, `v_readfirstlane` 660, a whole-wave section 421, a mask read as a number about 300,
`v_readlane` 15. (A mask spilled to a VGPR lane counted at first, thousands of loops; it is each lane's own.)
The masks may be over-counted: LLVM merges a boolean a loop defines and code after it reads into a mask that
keeps each lane's bit from its last iteration, which is right per lane; telling those apart is not done.
All 3,709 convert with `metal-shaderconverter`, one process each, on both branches, with no crash. Cost: metallib +1.1% in all (335.5 to 339.1 MB; median +0.6%, 99th
percentile +11%, most +55%, a 49 KB library; the largest libraries +0 to 4%), the converter's time +0.5%
(180.3 to 181.3 s); pipeline compile time, which follows metallib size (#20), was not measured. Translating the
corpus takes 29% more CPU (734 to 949 s), all in programs with such loops (the structuring runs twice there,
about 1.3 times as long the second time); others +2%.

## Where the host's lock goes (`VICTORY_TRACE_LOCK=1`, 29 November)

Every title call that touches the native host's `Rc`s and Metal objects runs under one lock
(`glue::with_title`). The frame line (`VICTORY_TRACE_FRAME=1`, `docs/native-host.md`, "Where a world
frame's time goes") gives one figure for it, `lock_hold_ms`. A windowed Series S run of 29 November
(texture hashing on xxh3, 36 GB Mac, the 512 MiB default texture budget) averaged these over its 291
world frames (`gap_ms` > 200):

| field | ms a world frame |
|---|---|
| `gap_ms` | 814 |
| `lock_hold_ms` (38,900 `lock_calls`) | 703 |
| `lock_wait_ms` (summed over the title's threads) | 3,226 |
| `submit_ms` = `prepare_ms` (off the lock) + `apply_ms` + `encode_ms` | 563 = 51 + 278 + 234 |
| of `apply_ms`: waiting / uploads (`tex_upload_ms`) / probes | 22 / 52 / 4.5 |
| of `encode_ms`: waiting / Metal encoding (`cb_encode_ms`) | 2 / 47 |

The existing fields therefore put about 200 ms of `apply_ms` in taking the lists, reading their tables for
the texture budget (`keep_named`) and the budget's bookkeeping before the reads (`sync_jobs`); about 185 ms of
`encode_ms` in preparing commands rather than encoding them; and about 215 ms outside `ExecuteCommandLists`
altogether (38,000 recording calls, the 1 ms timer, queue and fence calls, descriptor writes). They cannot
split it further, so `VICTORY_TRACE_LOCK=1` (with `VICTORY_TRACE_FRAME=1`) logs a `lock time frame=N ...` line
after each frame line (`native/locktime.rs`):

- `hold_<site>_ms` and `<site>_calls`, where the lock was taken: `record` (a list's recording calls), `take`,
  `textures`, `upload` and `encode` (the submission's phases), `timer`, `queue` (queue and fence calls),
  `resource` (heaps, descriptor writes, resources), `present`, `other`. These add up to `lock_hold_ms`.
- `<part>_ms` and `<part>_n`, what ran under it, wherever it was taken: `pump`, `execute` (one piece
  prepared and encoded) and its `follow`, `prep` (per command; contains `remirror`, `typed` and `args`),
  `mirror` (one record decoded and written, from any caller), `page_table` (a page table built again),
  `resident`, `twins` and `metal` (`submit_passes`); on the texture side `names` (`keep_named`), `heap_shown`
  (its trace-only figures, below), `jobs` (`sync_jobs`, which contains `budget`); and the timer's `stuck`
  check. Parts nest, so they do not add up.
- `records_checked`, `records_changed` (table remirrors) and `typed_views` (Metal texture-buffer views made;
  the run above made about 3,600 a world frame by the `typed_views` total of `native draws so far`).

Off, each timer is one read of a cached switch.

**What changed with it.** Over the texture budget every submission reads its tables (`Title::keep_named`).
Each one also walked every copy the heaps that a heap-indexing shader binds show (9,300 to 10,200 in the run
above, `texture budget: ... copies only heap entries a shader indexes show`) to work out figures only the
budget's trace prints, once a second (`HEAP_ONLY`). They are now worked out only at the submission that trace
logs at. `VICTORY_HEAP_ONLY_EVERY_SUBMISSION=1` restores the walk at every submission, to compare runs
(`heap_shown_ms` in the lock line). Test: `texture_tests::the_heap_only_figures_are_not_worked_out_at_every_submission`.

**What a mirror cost (29 November).** In world frames the lock line put `mirror` (one heap entry decoded
and written) at 213-238 ms over 86,000-92,000 calls, about 2.5 µs each: some 63,500 of them the table
remirrors' changed records (`records_changed`), the rest the title's descriptor writes
(`hold_resource_ms`). A 40 s `sample` of a world (macOS's sampler works on the translated process) put
half of `mirror`'s samples in `descriptor::texture_words`, the view-address words of a texture view: it
called `resource::texture_info`, which lays the whole texture out (`texture_layout`, `Texture::new_for`)
only to learn that its layout is known and where its memory starts. That is now worked out once per
resource object (`Resource::layout_known`; a description never changes), by
`resource::texture_words_source`. Another tenth was the second read of the entry's record (`safe_read`, a
Mach call) to mark it mirrored. `mirror` now reads the record once (`descriptor::record_and_view`) and
marks the record it decoded, so a record the title stores between two reads is no longer marked as
mirrored while the entry shows the one before it. Same build pair, windowed Series S runs of 420 s,
alternated (world frames: `gpu_cb` >= 20 after 120 s, the first 30 of each stretch left out; medians):

| field | before (2 runs) | after (2 runs) |
|---|---|---|
| `mirror_ms` / `mirror_n` | 213 / 86,100; 238 / 91,900 | 78 / 89,900; 62 / 83,500 |
| `remirror_ms` (`records_changed`) | 185 (64,500); 182 (63,500) | 96 (63,400); 96 (63,500) |
| `hold_encode_ms` | 198; 287 | 143; 137 |
| `hold_resource_ms` | 82; 90 | 31; 29 |
| `lock_hold_ms` / `lock_wait_ms` | 614 / 3,372; 628 / 3,302 | 474 / 2,536; 419 / 2,351 |
| `submit_ms` | 539; 643 | 502; 449 |
| `gap_ms` | 753; 764 | 609; 553 |

Tests: `descriptor::tests::a_texture_views_words_lay_its_texture_out_once` (one layout for 200 calls) and
`native::host::tests::a_mirror_reads_its_record_once` (no `safe_read` in a mirror, one per table span in
a remirror).

**Next, by what the run suggests (each to be confirmed by the lock line).**

- The texture budget churns. At 512 MiB against about 1 GiB of copies a world uses, 150 to 1,079 copies a
  second are given up and made again (`made again` in `host texture copies`), which is most of `tex_first`
  (383 a world frame) and of the `textures` site. The Mac's suggested budget was 13,789 MiB. A run with
  `VICTORY_METAL_TEXTURE_BUDGET_MB=3072` measures it without a code change: `hold_textures_ms`, `names_ms`,
  `jobs_ms`, `budget_ms`, `tex_first`.
- Typed buffer views. `materialize_typed_buffers` makes a new `MTLTexture` over a buffer for each record a
  typed-buffer shader binds that changed, about 3,600 a world frame, though the title probably copies
  the same views into its heaps each frame (not measured). A view kept per (buffer, offset, width, format, usage) in the backend, with
  a bound, would make each once (`typed_ms`, `typed_views`). The bound matters: a view keeps its buffer, and
  a title-page wrap kept alive by it is what raised Metal's count by gigabytes before (`forget_released`).
- Encoding on several threads (#461) comes after the preparation: the Metal encoding is about 47 ms of the
  232 ms held for `encode`, and the preparation reads and writes the host's `Rc`/`RefCell` state, so it
  cannot leave the lock as it is.
- Recording calls that set plain list state (topology, viewports, scissors, blend factor, stencil
  reference, vertex and index buffer views, the pipeline) appear to clone or drop no `Rc` (not audited),
  and could then take only the list's own lock. That shortens the title threads' waits more than the hold (`hold_record_ms`,
  `record_calls`).

## GPU time by shader (`VICTORY_TRACE_GPU_TIME=1`, 29 November)

Apple GPUs cannot time an encoder (`sampleCountersInBuffer` asserts; `docs/native-host.md`), only a
whole command buffer (`GPUEndTime - GPUStartTime`). Split the submissions with
`VICTORY_PASSES_PER_BUFFER=<n>` (1 is exact per pass) and set `VICTORY_TRACE_GPU_TIME=1`: each
completed command buffer's time is shared over the pipelines it encoded (`victory-metal`,
`gputime.rs`), and every 64 presents one line is logged:

```
gpu time frames=64 buffers=<n> per_buffer=<n> busy_ms=<ms> unattributed_ms=<ms> (<p>%) shaders=<n> top: <ms>ms x<count> <kind> <name> | ...
```

- `top`: the 15 pipelines with the most GPU time since the last line, longest first. `kind` is
  `compute` (`name` is the shader hash; `count` its dispatches), `draw` (`name` the vertex and pixel
  hashes; `count` its draws), `blit` (`count` its ops) or `other` (a render pass with no draws).
- Weighting: a command buffer's time is split evenly over its encoders, then within an encoder by
  thread groups (`x*y*z`, compute) or draws (render). An encoder with an indirect dispatch, whose
  group count the CPU does not know, weighs each dispatch 1. With `per_buffer=0` (no split) a whole
  submission's time is shared by passes, which is only a rough guide.
- Overlap: pieces may overlap on the GPU (a piece's `GPUStartTime` can precede the previous piece's
  end; its wait counts as GPU time), and so may other queues' buffers. Each buffer counts only
  `end - max(start, prev_end)` (never below 0), `prev_end` being the latest end seen in completion
  order, so `busy_ms` is the time the GPU was busy, not the sum of overlapping buffers.
- `unattributed_ms`: buffers that encoded no pass (waits and signals only). The present's own
  command buffers are not counted.
- Off, nothing is recorded (one flag check per encoder).

## Ray tracing: findings and plan (29 November)

Goal item [AeroUp/scarlettmac-native#11](https://github.com/AeroUp/scarlettmac-native/issues/11). What the
title does today, what the host already runs, and where Metal's own ray tracing could replace a cost.

### Findings

**The title's ray tracing is its own; no D3D12 or Metal acceleration structure exists in it.** No
`BuildRaytracingAccelerationStructure`, `CreateStateObject` or DXR-style raygen/hit/miss program reaches
the host: grep `Raytracing|AccelerationStructure` over `crates/` finds only a Metal error-name string.
`XboxBvhBuilder.dll`'s 52 compute programs build **BVH4 nodes into the title's own GPU memory** (the static
part comes from the packs under `G:\pack\*_bvh4`), dispatched with `DispatchX` thread counts (flag 0x20:
counts are threads, not groups). The ray-tracing passes are ordinary compute programs that walk those
nodes with `image_bvh_intersect_ray` / `image_bvh64_intersect_ray`; the host runs the builder
(`native/builder.rs` prewarms it, `native/rt.rs` counts builds, ray dispatches, dropped ray work and the
indirect records' group counts under `VICTORY_TRACE_RT`). Nothing is stubbed and nothing is dropped for
being an acceleration-structure call: there is no such call to drop.

**Which shaders use the instruction.** Eleven of the kept containers, 64 instruction sites in all, found
by disassembling every container that contains it (`victory-shader`'s `disasm` example over
`cache/native-shaders/containers`; the corpus is a run's own dump, kept outside the repo):

| container | sites | form |
|---|---|---|
| `67662685792cf604` | 10 | 32-bit pointer |
| `0af6bb55602abf70` | 8 | 32-bit pointer |
| `4a0ab5a36d09c0e1` | 8 | 64-bit pointer |
| `9fd60ccbf38a23f2` | 8 | 64-bit pointer |
| `867fcbb1884c521b` | 7 | 64-bit pointer |
| `caa50df725bcb2cb` | 6 | 32-bit pointer |
| `7da4ad2843656c6b` | 5 | 64-bit pointer |
| `52f01bcb9deb1536` | 4 | 32-bit pointer |
| `0afd56cb7938173d` | 4 | 64-bit pointer |
| `34e89762256a6138` | 2 | 64-bit pointer |
| `8de3ecc61130ed44` | 2 | 32-bit pointer |

None uses the `a16` packed-f16 form (the disassembly's `a16` hits are addresses), and none is a mesh or
hit-group program. All eleven translate today; `867fcbb1884c521b` (the ray-traced lighting) produces
333,608 bytes of DXIL.

**How the instruction is lowered.** `victory-shader`'s `emit::lower::bvh` implements the RDNA2 instruction
as a software test of **one node**, in the hardware's return encoding, so the title's own traversal loop runs
unchanged: a box node's four boxes are intersected and sorted by distance, a triangle node is tested
watertight (Woop/Benthin/Wald as RADV) and returns `(t, denominator, barycentrics)` with the triangle id's
bits picking the vertices. No `MTLAccelerationStructure` and no Metal intersector is involved. Tests:
`emit::bvh_tests` (the node reference against mantissa-exact expectations, and the lowered instruction run
on a GPU comparison host over random nodes, 32- and 64-bit pointers, page-table nodes).

**What the emulation does not do** (`emit::lower::bvh`'s notes): the `a16` packed-f16 ray form is refused;
instance (type 6) and procedural (type 7) nodes return four `0xffffffff`; the descriptor's box-growth,
node-count-bound and non-barycentric triangle modes are refused unless the program uses the plain form.
None of the title's eleven programs hits any of these today.

### Design

Three layers, cheapest first.

**Stage 0 — keep the software node test (done).** It is exact (the ISA's encodings), it needs no geometry
extraction, and the title's per-frame rebuilds (25,000 to 64,000 node threads a frame) cost the GPU what
they cost on the console. The instruction's cost shows where it hurts: the screen probes' trace took 41 ms
a frame at a 4,096-loop limit on an RTX 4070 Ti in the D3D12 port (`docs/native-host.md`,
`VICTORY_SHADER_TRACE_LOOP_LIMIT`), i.e. this layer is the profile's hot spot in the ray-traced passes.

**Stage 1 — close the instruction's gaps, each with a probe** in `bvh_tests`' style: `a16` (widen the two
packed f16 directions to f32, everything else unchanged); instance nodes (an instance node names a child
structure's root; the ISA's descriptor has the instance's index and mask); the descriptor's box growth
(inflate each box by `growth` ULPs before the slab test) and node-count bound. Value: more programs
translate and the emulation is complete, not faster.

**Stage 2 — Metal's intersector for a whole structure, not for a node.** Metal 3's ray tracing is
available on this host: `victory-metal`'s `ray_tracing_tests::a_one_triangle_acceleration_structure_is_intersected`
builds a one-triangle `MTLAccelerationStructure` (`MTLAccelerationStructureTriangleGeometryDescriptor` →
`MTLPrimitiveAccelerationStructureDescriptor` → `accelerationStructureSizesWithDescriptor` →
`buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:`) and intersects a ray in MSL
(`primitive_acceleration_structure`, `metal::raytracing::{ray, intersector, intersection_type}`), asserting
the hit's distance and primitive id. The API sequence works from Rust with `objc2-metal` 0.3's default
features.

A node-level replacement is impossible: `image_bvh_intersect_ray` tests **one node** and the program drives
the walk, while Metal's `intersector.intersect(ray, structure)` searches a whole structure and returns the
closest hit. Using it therefore means replacing the **traversal loop**, not the instruction:

- *Geometry.* The title's BVH4 stores triangles **inline in triangle nodes** (three vertices plus the
  neighbours' vertices at bytes 0..59), not as a vertex/index buffer. Building an `MTLAccelerationStructure`
  needs a triangle list: either extract triangles from the nodes (a GPU pass over the node buffer, which
  already exists in the builder's outputs) or hook the title's geometry at draw/build time. The builder
  rebuilds dynamic structures every frame, so the structure needs a per-frame build or a refit; Metal's
  refit (`refitAccelerationStructure:...`) is the cheap path when only vertex positions move.
- *Identity.* The result must be mapped back to the title's own ids: the node's triangle id (bits 8t.. of
  the node's id field pick the vertices and barycentrics), the instance index, and the same ties the
  instruction resolves (equal distances in the sorting network's order, misses last). A different hit than
  the console's is a light leak or an acne, so the mapping is the risky part.
- *Recognition.* The pattern to replace is the title's per-program traversal: load node, box test, pick
  child, triangle test, compare `t`. Recognising it per program (a shape in the IR, like the wave64 and
  mask recognisers) and emitting one intersector call is the work; a program that does anything else keeps
  the software path.

**Stage 3 — measure.** The staged comparison: the probes' ray pass with Stage 0's emulation against one
with the intersector substitution, frame time and light difference, on this host. Only then does a decision
about the extra build cost per frame make sense.

**Not planned:** building acceleration structures for the *presentation* path, or a DXR compatibility
layer. The title has no D3D12 AS objects, so there is nothing to translate one-to-one.

A view is the same `MTLTexture` whichever entry shows it: an entry holds its own reference, so another entry's
rewrite does not free it. With the change, under Rosetta, the benchmark's calls took 241 ns (buffer view), 423 ns
(texture view), 83 ns (sampler) and 342 ns (typed buffer view). `VICTORY_MIRROR_REUSE=0` restores the old path
(second read, a new view for each write) for a same-build comparison: compare `mirror_ms` over `mirror_n`,
`hold_resource_ms`, `remirror_ms`, `typed_ms` and `resident_ms` (residency commits), with `view_misses` and
`typed_misses` counting the views made either way. Tests: `native::host::mirror_reuse_tests` and
`victory-metal`'s `gfx::view_reuse_tests`.

**The first game comparison (29 November, 300 s each, same build).** With reuse on, a world frame's
`mirror` calls went from 3.39 to 1.97 µs each (`mirror_ms` 270 to 152), with 6,232 texture views and 7,601 typed
views reused against 382 and 581 made. That run also lost 2.5 GB more to Metal (`metal_own_mib` 1,773 to 4,260),
and `names_ms`, `hold_textures_ms`, `hold_timer_ms` and `gpu_ms` all rose. All of it came after the one
`kIOGPUCommandBufferCallbackErrorPageFault` of that run. Before the fault `metal_own_mib` tracked the other run
(941 to 1,149 MiB at 2.3 minutes); after it, it grew by ~450 MiB every 20 s. A residency fault turns the
heaps' sets off for the rest of the run (`residency_faulted`). From then on, an allocation an entry stopped
showing was still queued for a set commit that never came (`Heap::removed`), so every replaced texture, view
and buffer stayed alive. Encoders also named every allocation again, which explains the other rises. The kept
views were not the cause: a texture or buffer with kept views is freed once the host and the heap entries let
go of it (`gfx::release_tests::a_texture_or_buffer_with_kept_views_is_freed_when_released`). Once sets are
off, a replaced allocation now goes at once, as on a Mac without sets, and what was queued goes at the next
encoder (`a_replaced_allocation_is_freed_once_sets_are_off`).

The fault itself is not attributed to reuse. A reused view is the object the old path would have made again,
from the same parent texture or `Buffer`. The host hands out a `Buffer` (pool, wrap of title pages, page range
over holes) only while it holds it as current, so every heap entry names the same memory as on the old path.
The kept views only lengthen the life of view objects, inside their parent. World runs fault on `main` too.
