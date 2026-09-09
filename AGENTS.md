# MIRenderer - AI Agent Guide

## Project Overview

MIRenderer (米渲染器) is a research-oriented real-time global illumination (RTGI) renderer and rendering framework written in modern C++26. It is designed for real-time lighting research and implements various advanced rendering techniques including hardware ray tracing, volumetric rendering, and Gaussian radiance fields.

The project uses Chinese & English as primary documentation languages. All comments within essential directories (mi) should be written in English. Other documentation should be written in Chinese where appropriate.

## Technology Stack

- **Language**: C++26 (requires GCC 14+ or MSVC)
- **Build System**: CMake 3.27+
- **External Dependency**: vcpkg(major) + submodules(assist) 
- **Graphics API**: Vulkan 1.4.300+
- **Shader Language**: HLSL (compiled to SPIR-V via DXC)
- **GPU Requirements**: NVIDIA RTX cards only
- **License**: The Unlicense (public domain)

## Project Structure

```
MIRendererDev/
├── mi/                          # Core renderer libraries
│   ├── core/                    # Core library: types, task system, memory management
│   ├── rhi/                     # Rendering Hardware Interface (Vulkan backend)
│   ├── rdg/                     # Render Graph framework
│   ├── renderer/                # Renderer implementation
│   └── util/                    # Utilities: model loaders, texture loaders
├── infra_impl/                  # Infrastructure abstraction implementation
├── applications/                # Executable applications
│   ├── 3d_viewer/              # Main 3D viewer application
│   ├── micromc/                # Minecraft chunk renderer toy
│   └── min_capture_test/       # Minimal capture test
├── tests/                       # Unit tests (Google Test)
├── external/                    # Git submodules
│   └── VulkanMemoryAllocator-Hpp/
├── cmake/                       # CMake modules
└── cmake-build-*/              # Build directories (Debug, Release, etc.)
```

## Module Descriptions

### 1. Core (`mi/core`)

Foundation layer providing:
- Basic types and platform abstractions (`types.h`, `platform.h`)
- Reference counting system (`refcounted.h`, `TRef<>`)
- Task system for multi-threading (`task.h`, `task.cpp`)
- Lock-free queues and allocators (`util/queue.h`, `util/slot_allocator.h`)
- Debug profiling utilities (`util/debug_prof.h`)

Key classes:
- `RefCounted<>`: Base class for reference-counted objects
- `NonCopyable` / `NonMovable`: Base classes for restricting copy/move semantics
- `TRef<T>`: Smart pointer for reference-counted objects

### 2. RHI (`mi/rhi`) - Rendering Hardware Interface

Abstracts graphics API interactions:
- **Currently only Vulkan backend is supported**
- Thread-safe resource creation
- Command buffer recording and submission
- Bindless resource management
- Hardware ray tracing support (acceleration structures, ray tracing pipelines)

Key concepts:
- **RHI Thread**: Single dedicated thread for all graphics API calls
- **Render Thread**: Single thread that records rendering commands and interacts with RHI
- **Frame Index**: Monotonically increasing counter for frame-based resource management

Implicit regulations:
- RHIResource are refcounted by TRef, and are destructed in a delayed destruction queue once they are no longer referenced.
  - This arrangement makes it safe to free any RHIResource when the GPU is still using them in the current / last frame.
- RHI implementation rarely / never hold a TRef to any RHIResource for clear layered lifetime control.
- It is suggested to insert necessary debug build validation in the RHI layer but not the underlying implementation layer.
- RHI layer has only vulkan implementation for now.
- Among RHI resource types, UAV maps to storage images (usually RWTexture2D or Texture2D accessed with .Load()). SRV maps to shader sampled images (usually Texture2D accessed with samplers). StorageBuffer maps to (RW)StructuredBuffer.

Key classes:
- `RHI`: Singleton graphics API interface
- `RHITexture` / `RHIBuffer`: GPU resource abstractions
- `RHIRootSignature`: A root signature identifying a shared layout (parameter sets) of a set of pipelines.
- `RHIShader` / `RHIGraphicsPipeline` / `RHIComputePipeline` / `RHIRayTracingPipeline`: Pipeline objects
- `RHICommandQueueGraphics`: Graphics command submission

### 3. RDG (`mi/rdg`) - Render Dependency Graph

High-level rendering pass organization:
- Automatic resource lifetime management
- Pass dependency tracking and scheduling
- Uniform buffer management
- Profiling timestamp queries

Implicit regulations:
- An allocation of a parameter struct identifies a unchangable set of shader parameters.
  - The assigned parameters in the struct are assumed to be the same among all dispatches across a frame.

Key classes:
- `RenderGraph`: Encapsulates a frame's rendering passes
- `RenderGraphBuilder`: Builder pattern for constructing render graphs
- `RDGPass`: Base class for render passes
- `RDGTexture` / `RDGBuffer`: Graph-managed resource handles

Notes:
- The complete process of RDGShader compilation is a follows:
  - RDGShader create/reuse a root signature from the RDGRootSignatureCache, mapping parameter struct members to bindings within the root signature.
  - RDGShader compile pipeline shaders into SPIR-V bytecode, relocate the bytecode to pair shader descriptor binding numbers with the root signature bindings.
  - 

### 4. Renderer (`mi/renderer`)

The actual rendering implementation featuring:
- Deferred shading for static meshes
- Hardware ray traced shadows, reflections, GI
- Volumetric lighting (volume primitives and OpenVDB grids)
- Gaussian radiance field (3D Gaussian Splatting) rendering
- Temporal anti-aliasing (TAA)
- Various denoising techniques

Key classes:
- `Renderer`: Main renderer singleton
- `RendererView`: Per-view rendering state (camera, viewport)
- `Scene`: Scene management
- `StaticMesh` / `Material` / `Renderable`: Scene objects
- `DeviceBindlessResourceAllocator`: GPU resource allocation

### 5. Util (`mi/util`)

Asset loading utilities:
- `GLTFLoader`: glTF 2.0 model loading
- `TextureLoader`: Various image formats
- `OpenVDBLoader`: Volumetric data loading
- `GaussianRadianceFieldLoader`: 3D Gaussian Splatting data loading

### 6. Infra Impl (`infra_impl`)

Platform abstraction implementation:
- File I/O (dedicated FIO thread for async operations)
- HLSL shader compilation (using DXC)
- Resource path resolution
- Logging and profiling hooks

## Build Instructions

### Prerequisites

1. Install Vulkan SDK 1.4.300+ (https://vulkan.lunarg.com/)
2. Install vcpkg and integrate with CMake
3. Install dependencies via vcpkg:
```bash
vcpkg install glm imgui[glfw-binding] stb gtest cpptrace xxhash cgltf happly nlohmann-json glfw3 openvdb tinyexr vulkan-memory-allocator directx-dxc argparse cppzmq
```

### Build Commands

```bash
# Configure (Debug)
cmake -B cmake-build-debug -S . -DCMAKE_BUILD_TYPE=Debug

# Configure (Release)
cmake -B cmake-build-release -S . -DCMAKE_BUILD_TYPE=Release

# Configure (RelWithDebInfo - recommended for development)
cmake -B cmake-build-relwithdebinfo -S . -DCMAKE_BUILD_TYPE=RelWithDebInfo

# Build
cmake --build cmake-build-relwithdebinfo --target 3d_viewer

# Run tests
ctest --test-dir cmake-build-relwithdebinfo
```

### CMake Options

- `MI_USE_VCPKG_VMA_HPP`: Use VMA-HPP from vcpkg instead of submodule (default: OFF)
- `MI_VOLUME_PRIMITIVES_ENABLE_FOURIER_DEFAULT`: Enable Fourier primitives by default (default: OFF)
- `MI_ENABLE_TIMESTAMP`: Enable GPU timestamp queries (default: ON)
- `MI_ENABLE_SHADER_DEBUGGING`: Enable shader debugging features (default: ON)
- `MI_ENABLE_RHI_OBJECT_NAMING`: Enable human-readable RHI object names (default: ON)
- `MI_ENABLE_COMPLIER_ADDRESS_SANITIZER`: Enable address sanitizer (default: OFF)
- `MI_BYPASS_RHI_THREAD`: Merge RHI and render threads for debugging (default: OFF)

## Code Style Guidelines

### Naming Conventions

- **Classes**: `PascalCase` (e.g., `RenderGraph`, `RHIResource`)
- **Methods**: `PascalCase` (e.g., `CreateBuffer`, `AdvanceFrame`)
- **Variables**: `snake_case` (e.g., `frame_index`, `swapchain_size`)
- **Member variables**: Trailing underscore (e.g., `frame_index_`, `bindless_manager_`)
- **Macros**: `SCREAMING_SNAKE_CASE` with `MI_` prefix (e.g., `MI_NAMESPACE_BEGIN`)
- **Template parameters**: `PascalCase` with prefix `T` (e.g., `TRef`, `TLockFreeQueue`)

### Namespaces

All code must be within the `mi` namespace:

```cpp
#include "core/common.h"
MI_NAMESPACE_BEGIN

// Your code here

MI_NAMESPACE_END
```

### Reference Counting

Use `TRef<T>` for reference-counted pointers:

```cpp
TRef<RHITexture> my_texture;
TRef<RDGBuffer> my_buffer;
```

### Flags

Use the `MAKE_FLAGS` macro to create type-safe flag enums:

```cpp
enum class MyFlagBits : unsigned {
    eOptionA = 1 << 0,
    eOptionB = 1 << 1,
};
MAKE_FLAGS(MyFlag);

// Usage
MyFlags flags = MyFlagBits::eOptionA | MyFlagBits::eOptionB;
```

### File Headers

All source files must include this header comment:

```cpp
/*
 * Created: YYYY/MM/DD
 * Author:  hineven
 * See LICENSE for licensing.
 */
```

### Force Inline

Use `FORCEINLINE` macro for performance-critical inline functions (works across MSVC and GCC).

## Threading Model

The renderer uses a multi-threaded architecture with strict thread roles:

### Thread Categories

1. **RHI Thread** (1 thread): 
   - **ONLY** thread allowed to call graphics APIs
   - Processes command queues submitted by render thread

2. **Render Thread** (1 thread):
   - **ONLY** thread allowed to interact with RHI layer
   - Records rendering commands
   - Manages scene traversal and culling
   - Builds render graphs

3. **FIO Thread** (1 thread):
   - Dedicated for file I/O operations
   - Processes async read/write requests

4. **Worker Threads** (multiple):
   - Host-side computation only
   - **MUST NOT** access RHI resources directly
   - **MUST NOT** call device update methods

5. **Main Thread**:
   - Application logic
   - Window message handling

### Important Rules

- Never access RHI resources from worker/main threads
- Use `TRef<>` to extend resource lifetime when needed
- For debugging, enable `MI_BYPASS_RHI_THREAD` to merge RHI and render threads

## Resource Management

### Resource Hierarchy

1. **RHI Resources**: Direct GPU resources (`RHITexture`, `RHIBuffer`)
   - Managed by RHI layer
   - Automatic delayed release (1+ frames)

2. **Host Resources - RHI SubAllocation**: Share part of an RHI resource
   - Examples: `DeviceUberBufferAllocation`, various `SlotKeeper` classes
   - Released via `DeviceBindlessResourceAllocator`

3. **Host Resources - Pure Host**: CPU-side resources
   - Examples: `Material`, `DeviceGeometry`
   - Can be released immediately

### Ownership

- Use `TRef<>` to keep resources alive
- Unreferenced resources are automatically released at appropriate times
- RHI resources use reference counting with automatic delayed destruction

## Reusable Allocation Patterns & Helpers

The codebase has recurring allocation/lifetime patterns. Before hand-rolling a free-list, slab, or delayed-release mechanism, check whether an existing helper already covers it — these were abstracted precisely because the patterns recur, and using them avoids the class of bugs that bespoke implementations introduced in the past.

### Index / Slot Allocation (`core/util/slot_allocator.h`)

For "hand out integer indices, recycle on free" patterns (bindless slots, chunk-header indices, renderable slots, etc.):

- **`SlotAllocator(capacity)`** — fixed-capacity. Constructor seeds the free-list with all `0..capacity-1` indices; `AllocateSlot()` returns `UINT32_MAX` when exhausted. Use when capacity is a known compile/runtime constant (e.g. `kMaxNumMaterials`).
- **`ExtendableSlotAllocator`** — grows on demand. `AllocateSlot()` reuses freed indices first, else issues the next monotonic index (`next_slot_index_++`). Use when the live set grows unpredictably.

**Critical lesson**: the slot allocator is the **sole authority on slot numbering**. Do NOT conflate slot indices with `cpu_vector.size()` or any other container's size. A previous bespoke chunk-header allocator used `cpu_chunk_headers_.size()` as the "next index" while the constructor pre-resized the vector to 4096 — so the first real chunk landed at index 4096, past a 12-bit encoding ceiling, and silently broke RT custom-index packing. Prefer the dedicated allocator; if you must keep a CPU mirror, resize it *in response to* issued slots, never use its size to drive numbering.

### Size-Class / Slab Allocation (`core/util/size_class_allocator.h`, backed by `segment_allocator.h`)

For "many small objects of similar size, high-frequency alloc/free" (e.g. GigaVoxel chunk geometry: bounded vertex/index counts, streamed in/out constantly):

- **`SizeClassAllocator`** routes requests into N size classes; each class is a LIFO free-list of fixed-size slots. Alloc/Free on a class are O(1). Oversized requests fall back to `SimpleSegmentAllocator` (first-fit).
- This is a **pure index allocator** — it returns offsets into a logical range and owns no data. The caller mirrors offsets onto its own CPU vector and GPU buffer, so CPU and GPU stay aligned by construction (no offset translation table). See `GigaVoxelGeometryHeap` for the canonical usage.
- Provides `Compact()` for defragmentation and `ExpandTo()`/`GetHighWatermark()` for capacity management.

- **`SimpleSegmentAllocator`** — plain first-fit segment allocator over a fixed index range, used standalone for simpler sub-allocation or as the fallback inside `SizeClassAllocator`.

### One-Time Linear Allocation (`core/util/alloc.h`)

- **`TOneTimeLinearAllocator<BlockSize, Alignment>`** — bump allocator over 512KB (default) blocks. Use for transient per-frame or per-pass host allocations that are freed all-at-once.

### Centralized GPU Heap Management (`DeviceBindlessResourceAllocator`)

`mi/renderer/include/renderer/mi_resource_allocator.h` — **one allocator per renderer**, the central owner of nearly all GPU heaps used by common bindless rendering. When adding GPU data that needs to participate in bindless rendering, route it through here rather than creating an ad-hoc `RHIBuffer`.

What it owns / the contract it provides:
- **Typed bindless slots** via `SlotKind` enum (`Material`, `Geometry`, `StaticMesh`, `VolumeGrid`, `GigaVoxel`). Acquire through `AllocateSlotKeeper(kind)` (returns a `TRef<SlotKeeper>`); the slot recycles automatically a few frames after the last reference drops. Each kind has a `kMaxNum*` capacity constant.
- **Uber buffers** (`GetVertexUberBuffer`, `GetStaticMeshDescriptionUberBuffer`, the mesh-light hierarchy buffers, etc.) and custom heaps (`RegisterCustomBufferHeap` / `RegisterCustomUberBuffer` for custom renderable classes).
- **Per-kind header buffers** (`GetMaterialHeaderBuffer`, `GetGeometryHeaderBuffer`, ...) that mirror the slot-indexed CPU structs to the GPU as SRVs.
- **Expansion timing**: all GPU backing buffers grow under the allocator's control (per-frame `AdvanceFrame()`); do not resize them from outside. New heap-backed features should either extend `DeviceBindlessResourceAllocator` (if bindless) or go through a dedicated heap like `GigaVoxelGeometryHeap` (if a size-class pattern fits).
- **Ownership for shutdown ordering**: process-global resources that must outlive RHI usage but die *before* the RHI singleton (e.g. `GigaVoxelGeometryHeap`, the GigaVoxel atlas) are owned here precisely to fix static-destruction-order hazards. Don't reintroduce class-statics for such resources.

### Delayed Destruction (`renderer/include/renderer/mi_delayed_destruction.h`)

For renderer-side (non-`RHIResource`) objects that still must not be destroyed while the GPU may reference them:

- **`DelayedDestructionResource`** — `TRef`-compatible base (intrusive refcount, like `RHIResource`). On refcount→0 it calls `QueueForDestruction()` (routed to an owner) instead of `delete this`.
- **`TDelayedReleaseKeeper<OwnerT>`** — a handle (slot/index/...) whose release must be delayed. Refcount-driven: when external refs drop to 0 it enqueues itself; the owner-managed queue deletes it N frames later, and its destructor performs the actual release (e.g. `FreeSlot`). This is what `DeviceBindlessResourceAllocator`'s `SlotKeeper` and the Scene's renderable-index keepers are built on.
- **`TDelayedDestructionQueue<T>`** — render-thread ring buffer that deletes objects after `delay_frames` (default 2) `Tick()`s. `Tick()` must be called once per frame at a point where frame N-1 has finished on GPU.

When NOT to use: plain `RHIResource`-derived objects already get RHI-layer deferred deletion (1+ frames) — don't double-wrap them. Use this layer only for resources outside the RHI lifetime system (sub-allocations, slot mirrors into persistent device buffers, etc.).

### Set Hashing (`core/util/unordered_hashing.h`)

- **`ZobristSetHashing`** — XOR-based set hash for cache/dedup keys (e.g. hashing a set of chunk contents).

## Shader Development

### Shader Location

Shaders are in `mi/*/shaders/` directories:
- `mi/renderer/shaders/`: Main renderer shaders
- `mi/rdg/shaders/`: Render graph utilities
- `mi/util/shaders/`: Utility shaders

### Hot Reload (no C++ rebuild needed)

HLSL shaders are compiled to SPIR-V by DXC at runtime. In Debug / RelWithDebInfo builds, `3d_viewer` loads `.hlsl` files **directly from their source location** (no copy step, no resource packaging): edit the `.hlsl`, then `pymi reload_shaders`, and the change is live. Do not run `cmake --build` to "apply" a shader edit — that only triggers the resource-copy step and wastes a pass. The iteration loop is: edit `.hlsl` → `reload_shaders` → `step_frames` / `export` → inspect.

### Shader Language

- Write shaders in **HLSL**
- Shaders are compiled to SPIR-V at runtime using DXC
- Include shared headers from `shared/` directories

### Debugging Shaders

1. Enable `MI_ENABLE_SHADER_DEBUGGING` CMake option
2. Use `printf()` in shaders for debug output
3. Enable Vulkan Validation Layer with "Debug Printf" option
4. Use NSight Graphics for frame capture and inspection

## Testing

Tests are located in `tests/` using Google Test:

```bash
# Build and run all tests
cmake --build cmake-build-relwithdebinfo --target RUN_TESTS

# Run specific test
./cmake-build-relwithdebinfo/tests/core_task_test
```

Test categories:
- `tests/core/`: Core functionality tests
- `tests/rhi/`: RHI tests (include bindless and ray tracing)
- `tests/rdg/`: Render graph tests
- `tests/util/`: Utility tests
- `tests/infra/`: Infrastructure tests

## Debugging Tips

### Recommended Debug Configuration

Use `RelWithDebInfo` build type for daily debugging - it has optimizations enabled but with debug symbols.

### Troubleshooting

1. **Validation Errors**: Use Vulkan Configurator to enable Validation Layers
2. **Hard Crashes**: 
   - Enable `MI_BYPASS_RHI_THREAD` for single-thread debugging
   - Use "Break on Validation Error" in Vulkan Configurator
3. **Memory Issues**: 
   - Use `heob` on Windows for memory leak detection
   - Or use Visual Studio's built-in memory tools
4. **Performance Analysis**:
   - Use `debug_prof.h` macros for CPU profiling
   - Enable `MI_ENABLE_TIMESTAMP` for GPU profiling
   - Use NSight Graphics for GPU profiling

## Key Targets

- `3d_viewer`: Main 3D model viewer application
- `core`: Core library
- `rhi`: RHI abstraction layer
- `rdg`: Render graph framework
- `renderer`: Renderer implementation
- `util`: Utility library
- `micromc`: Minecraft chunk renderer toy

## External Resources

- Resources are automatically copied to build directory via `add_resources()` CMake function
- Runtime resource path resolution is handled by Infra layer
- In Debug/RelWithDebInfo builds, `MI_PROJECT_ROOT` macro points to source directory

## Agent Collaboration Notes

These notes are intentionally brief and supplementary. They should not override the architectural guidance above.

### Prefer Reading Real Implementations

- Do not rely on this document alone when modifying the renderer. Read the relevant `.cpp` / `.hlsl` implementation files first.
- Treat comments and high-level descriptions as guidance, but use the current code as the source of truth.

### High-Risk Areas

- Changes under `mi/rhi/`, `mi/rdg/`, `mi/renderer/renderer/`, and `mi/renderer/shaders/resources/` are high risk.
- Before editing these areas, inspect the related headers, call sites, and resource bindings instead of making isolated local changes.
- Prefer small, surgical changes over broad refactors in these areas unless explicitly requested.

### Shader Change Checklist

- When modifying shaders, also check shared structs, optional macros, resource declarations, and CPU-side parameter filling code.
- For renderer shaders, verify the corresponding `RDGShader` parameter structs and render pass setup code.
- If a shader uses history buffers, bindless resources, or packed encodings, preserve layout compatibility unless the user explicitly wants a format change.

### Renderer Feature Integration

- New rendering features usually require coordinated updates across `Renderer::Render()`, `RendererView` persistent state, RDG pass setup, shader parameters, and debug / console exposure.
- Prefer tracing the full feature path before editing only one stage.

### Naming And Historical Inconsistencies

- Some names and spellings may reflect historical usage already referenced across the codebase.
- Do not perform unrelated renames, spelling cleanups, or path reshuffles unless explicitly requested.

### Testing Priorities

- For algorithmic or data-structure changes, prefer adding or updating focused tests under `tests/renderer/` or `tests/core/` when possible.
- For RHI / RDG changes, validate with the smallest relevant target first before assuming `3d_viewer` coverage is sufficient.

### Remote Control & Automation (pymi)

`3d_viewer` hosts a ZMQ RPC server (default `tcp://127.0.0.1:25957`). `pymi` (a separate git repo at `applications/3d_viewer/pymi`) is the Python client library plus an agent-oriented CLI — prefer it over ad-hoc socket scripts.

- CLI: `PYTHONPATH=applications/3d_viewer python -m pymi <cmd> ...` — stdout is always a single JSON document, exit codes are meaningful (0 ok / 2 usage / 3 connect / 4 remote / 5 client). See `applications/3d_viewer/pymi/README.md`.
- Recommended agent loop: `suspend` once, then drive frames explicitly with `step_frames` / `batch` / `export --pre-frames N`.
- `list_commands` is the discovery entry point (RPC help + console commands); `call <rpc> '<json>'` is the raw escape hatch; `console <line...>` runs renderer console commands.
- `export --types a,b,c --dir <d>` saves channels client-side (uint8→PNG, float→NPY, `--format png|exr` to override). Always check `skipped_channels` in the reply — a channel listed there was NOT saved. Each file also carries `stats` (min/max/mean/nan_count) — check them before trusting the data; an all-black or NaN frame passes naive "export succeeded" checks.
- Arbitrary named RDG resources are exportable in the same call: `export --types "rdg:<ExactName>"` (textures incl. depth → normal channel files; buffers → raw `.bin`, decode element layout from the renderer code yourself). Discover names with `list_rdg_resources [filter]` (previous frame's graph; exact case-sensitive match; duplicate names all export with `#2` suffixes). Internally: `RenderGraphBuilder::EnumerateNamedResources()` → `SetExport()` + `RDGTexture::EnsureUsage(kTransferSrc)` pre-`Compile()`, TRef-held readback after `WaitForIdle`. Imported/persistent textures with fixed usage may still land in `skipped_channels`.
- Lighting is remote-controllable: `get_directional_light` / `set_directional_light --direction x y z --intensity v --enabled true|false` (direction = light TRAVEL direction, renderer semantics; applies next frame, sky re-integrates every frame). Console equivalents: `sun`, `sun_dir`, `sun_intensity`, `sun_color`, `sun_enabled`.
- Shaders hot-reload at runtime: edit the `.hlsl`, then `pymi reload_shaders`, no C++ rebuild. The iteration loop is: edit → reload_shaders → step_frames/export → inspect.
- On shader compile failure `reload_shaders` replies ok:false with err_code `shader_compilation_failed` and an `errors` array ({shader, message, file, line}); failed shaders stay invalid (their dispatches are skipped, logged as warnings) and are retried on the next reload, so the loop is: edit → reload → check reply → fix → reload. For agent sessions launch the viewer with `--no-shader-popup` (or set cvar `r.shader.error_popup` false) — otherwise a compile error pops a modal dialog that wedges the render loop and the ZMQ server. Startup compile errors abort the process (FATAL log) instead of retrying.
- Exporting a channel whose producing feature is disabled (e.g. `cloud_radiance` with `r.cloud.enable 0`) no longer hangs: the reply lists it in `skipped_channels`.
- The viewer window stays interactive while remote-controlled: local UI actions (e.g. the persistent-camera "Apply" button) can silently change state under you. Re-read `status` instead of assuming your last RPC state still holds.
- Write debug/automation scripts under `tmp/` (scratch space), never in the repo root.

### Hard-Won Platform Facts (Read Before Debugging)

- `rhi.GetFrameIndex()` counts main-loop iterations, NOT scene renders; when suspended, the loop still ticks at display rate. Do not use it to count rendered frames — use `step_frames` replies.
- The depth buffer is reversed-Z: 0 = far / no geometry, larger values = closer.
- Default `3d_viewer` scene: GigaVoxel terrain (15x15 chunks) around the origin. The startup camera sits inside the terrain and sees nothing (backface culling). A proven debug viewpoint is bird's-eye `(0, 105, 0)` looking down (e.g. euler pitch -25°). The default far plane is 100 m — a badly placed camera renders zero geometry (depth all-zero), which looks like a renderer bug but is not.
- A classic GPU NaN source in this codebase: `exp(-h / H)` in shaders overflows to +Inf for negative `h` (float32 exp overflows beyond ~88.7), then `exp(-Inf) * Inf` = `0 * Inf` = NaN. Blur/filter passes afterwards smear NaN into neighborhoods, growing the contaminated region. When hunting NaN, find the producing pass (export channels / Aftermath), not the pass where NaN is merely visible.
- Textures intended for CPU readback (frame export, diagnostics) must be created with `RHITextureUsageFlagBits::kTransfer`; otherwise readback fails and the channel lands in `skipped_channels`. When advertising a new export channel, verify its usage flags first.
- `mi_assert` compiles to nothing under NDEBUG; use `mi_check` for validation that must fire in RelWithDebInfo/Release builds.
- GPU memory allocation failures (VMA) surface as thrown `vk::Error` exceptions, not silent nulls; the RDG pool catches them and aborts with a FATAL log. Do not assume silent OOM when analyzing GPU crashes.
- Aftermath crash dumps name the faulting shader only by hash. In Debug/RelWithDebInfo builds, every shader module's hash→name mapping is logged and its SPIR-V is dumped to `shader_binaries/<HEXHASH>.spv` next to the exe — match the hash to identify the shader.

### Renderer Debug Facilities & Hard-Won Lessons

These were learned the hard way while debugging GI artifacts remotely. Read before touching the diffuse-indirect debug path.

- **Evaluation datasets must PIN every cvar they depend on** (cloud eval lesson, 08-17): shader-side CVar *defaults* drift between sessions as the pipeline is recalibrated, silently invalidating saved probe sweeps / PT references — march alpha moved 0.01→0.26 on sky pixels and the PT refs moved 16% with no script change. `tmp/eval_cloud/build_dataset.py:apply_standard_state` pins the full cloud state; re-verify dataset freshness (re-render one probe / one ref and diff) before fitting against mixed-era data.
- **Cloud lighting-condition generalization** (user requirement, 08-17): the cloud lighting LUT E(cos, τ, density) is a property of the MEDIUM — sun spectrum/elevation ride on the runtime atmosphere-coupled `Cloud.SunIrradiance`, which the march and the reference PT's NEE share, so one fitted table generalizes across sun directions *by construction*. The sky-dome ambient must be integrated from the dynamic sky cubemap at runtime (`SkyDomeAmbient` in Cloud.hlsl, `r.cloud.march.ambient_use_env`) — never a hard-fitted tint or a per-condition scalar; a constant fitted on one sun condition cannot generalize to other elevations or atmosphere (humidity/turbidity) parameters. Validate with a leave-one-condition-out fit (fit highsun, test lowsun) and the per-condition ambient-scale ratio (target ≈ 1). HUMIDITY: `r.atmosphere.aerosol_scale` (Mie ×N) flows through sky cube + transmittance LUTs + SunIrradiance automatically — a humid condition (×3) validated at highsun-level L1 with NO refit and NO new probes (08-17); never bake anything that depends on it.
- **Cloud probe-basis fitting chain (08-17 lessons)**: (1) the probe bake writes `(bump,0,0)` — R-channel only; compare R-path to R-path (`probe.r/SunIrr.r` vs `pt_sun.r/SunIrr.r`) or the luma weighting leaves chroma systematics. (2) The full-res `cloud_radiance` export passes the BILATERAL upscale (homogeneous but NOT additive) — probe superposition fails there; probe/fit at the half-res temporal output (`rdg:CloudHistoryRadianceA`). (3) Rapid sequential cvar RPCs COALESCE at frame boundaries — a dirty-triggered re-bake fired mid-sequence sees the wrong final value; always `step(2)` after a toggle before accumulating. (4) The `(pt−ptS)−T·(bg−bgS)` sun-target decomposition carries a `(TPT−T)·(bg−bgS)` corruption on thin/far pixels (worst at warm-horizon low sun) — mask by |T·(bg−bgS)| and fit with an L1 loss (energy-weighted LS chased corrupted hot pixels and over-predicted the bulk 2–6×).

- **DOUBLE VERIFICATION is mandatory when investigating any bug or numeric gap** (user directive, 2026-08): (1) read the code AND run a minimal isolating experiment that confirms or refutes the causal hypothesis BEFORE changing anything; (2) complement with visual judgment — export frames, build side-by-side/zoomed crops, and ask the vision model (`tmp/vqa.py`, Doubao) to describe what it sees; numeric segment means can hide spatial artifacts (a severe flickering black-edge bug survived a full L1 calibration campaign because per-segment averages looked fine). Every fix must be validated by BOTH the isolating measurement AND a visual check, plus a regression check for side effects (e.g., motion ghosting after changing temporal accumulation).
- **Temporal accumulation must never hard-classify boundary pixels.** CloudTemporal's old "history is sky → reseed" early-out kept 18% of cloud-rim and >50% of thin-band pixels pinned at count<5, rendering per-frame jitter raw as flickering black edge specks. On-screen pixels must ALWAYS blend (the Monte-Carlo mean of the bimodal cloud/sky distribution); the 1e9 sentinel depth stays excluded via explicit guards, and the alpha clamp must be skipped for all-sky neighborhoods (aMean=0 would crush thin-cloud history into "opaque cloud" → black specks).

- **Per-band cloud phase model (2026-08-26)**: the medium's angular scattering is a per-band dual-lobe HG, shared verbatim between the march (`EvaluateCloudPhase`) and the reference PT (NEE eval + mixture direction sampling) — it lives in `headers/CloudAppearance.hlsl` because it is a MEDIUM property, not a lighting model. Water (low band): `lerp(HG(r.cloud.march.phase_g), HG(phase_g_back=-0.2), phase_back_weight=0.25)`; ice (high band): `lerp(HG(phase_g_ice=0.85), HG(phase_g_ice_back=0.2), phase_ice_back_weight=0.5)`. Degenerate cvars (`phase_back_weight=0`, `phase_g_ice=phase_g`, `phase_ice_back_weight=0`) reproduce the legacy single-lobe model BIT-EXACTLY (`lerp(a,b,0)=a`, same formula) — use this for A/B transparency gates. The multi-scatter LUT / fitted tau corrections were fitted at the legacy g=0.6 and are NOT re-keyed on phase cvars (stale by a few %; refit campaign pending).
- **Cloud march step budget is PER-BAND-SEGMENT.** It was shared across band segments, so a shallow ray's low-band crossing (up to the 20 km march cap) could eat all 42 steps and the cirrus band above was never sampled — the PT walks both bands exactly, so mid-elevation sky read ~2x dark once cirrus was enabled. Invisible while cirrus defaulted off; exposed the moment eval ran with cirrus on.
- **PT reference accumulation reset**: the PT film resets (overwrite instead of running-mean) ONLY on camera-dirty / `max_num_bounces` / `debug_mode` / PT-aerial cvar dirty. Toggling `r.pathtracing.enable_accumulation` or changing the SUN does NOT reset it — PT renders after a state change without a dirty trigger silently blend hundreds of stale frames into the "reference". The reset dance is `max_num_bounces 2 → step 1 → max_num_bounces 12 → step 1` (see `tmp/eval_cloud/eval2.py:render_pt_ref`).
- **Cloud eval harness (fast iteration, 2026-08-26)**: `tmp/eval_cloud/eval2.py` — 2 views (fwd_hi forward-scatter / back_mid backscatter, from views_new.json) × highsun+lowsun, cirrus pinned 0.3 (exercises the ice band), pt5 refs, 8-frame accumulation, acceptance mean L1_full < 0.005. `refs` re-renders PT references (mandatory after ANY medium/phase/lighting-model change — old refs go stale silently); `ambient_fit.py` solves per-condition ambient from two anchor renders exploiting the march's exact linearity in `r.cloud.march.ambient` (zero extra renders per candidate). `MI_EVAL_CVARS` (JSON env) applies last for experiment overrides.
- **Cloud-type morphing (layer 3, 2026-08-28)**: the coverage map's G channel is cloud type (0 = stratus flat deck, 0.5 = cumulus = legacy shape, 1 = Cb tower). The procedural bake derives it from the patch/drift instability (`patch - 0.5*drift` + per-cell hash jitter, in `EvaluateCoverageField`); an authored weather map owns it outright. `EvaluateCloudDensity` morphs four things by `type_m = (type-0.5)*2*r.cloud.type.strength`: top_frac (stratus 0.3x-thinner / Cb +75% taller), the coverage height-contraction floor (0.35→0.65 for Cb, dense cores aloft), detail erosion (±50%), and a Cb anvil (horizontal shape frequency -55% toward the top). Density-only: the reference PT shares the function, so ground truth tracks automatically and eval risk is low. `r.cloud.type.strength 0` = BIT-EXACT legacy field (every morph multiplies/divides by exactly 1; verified: eval2 reproduces the pre-morph report to 1e-5). Two eval lessons: (1) when a shape change ADDS cloud mass, L1_full inflates via the segment MIX (more edge/core pixels), not per-pixel fidelity — compare per-segment ratios before concluding a lighting regression; (2) with a max-based acceptance gate, pick per-condition ambient by MINIMAX over views, not pooled mean — and scan from saved anchor exports, no re-renders needed. Known residual floor: fwd_hi highsun sits at ~0.0055 at ANY ambient (thin-fringe forward-scatter over-brightness, ratio ~1.09, unchanged since the phase work — the LUT/probe refit campaign is the documented path to close it).
- **Slab-MC table (MsMode 2) entry geometry (2026-08-28)**: `kSlabMS` models a half-infinite slab — light enters ONLY through the horizontal top, so grazing sun starves it (exp(-tau/sun_y)). Real broken cumulus at low sun are lit through their vertical WALLS and the gaps between masses; MC isolation (`tmp/slab_bake/slab_side_experiment.py`) measured the side-entry geometry carrying 2.9-4.2x more MS energy at veil tau 1-5 (sun_y 0.38). The deploy blends a second vertical-wall table `kSlabMSSide` at bake time by the convex-body sun-facing projected area `w_side = cz/(sy+cz) * r.cloud.light.ms_side_weight` (default 1; 0 = legacy top-only, bit-exact gate). Effect at the low-sun user view: core ratio 0.52→0.88, L1 2.4x better, and the ambient argmin collapses from 1.4 (absurd) to 0.55 (the eval-fitted range) — i.e. the missing energy was diffuse-shaped and had been silently loaded onto the ambient channel. With the blend, eval2's L1-optimal ambient is ~0 and ms_mode 2 matches the fitted-LUT mode (mean 0.0047) with NO fitted crutch. Ambient argmin far from the eval-fitted band is a diagnostic that another channel is mis-carrying energy. Camera-branch caveat: both tables assume the camera-above-sample view branch; camera-below (ground looking up) uses the same table (side_below measured ~0.75x of side_above — accepted approximation).
- **Slab-MC tables must be baked with the renderer's ACTUAL phase function (2026-08-28, second low-sun view)**: the first kSlabMS/kSlabMSSide bake used single-lobe HG(0.6), but the medium everywhere below HighBandFloor (9 km — all eval clouds) is the water dual-lobe blend 0.75*HG(0.6)+0.25*HG(-0.2) (PT NEE/sampling AND the march's direct term share `EvaluateCloudPhase`; the ms_mode-2 LUT is the only phase-frozen channel, locked at the shipped phase-cvar defaults). Single-lobe tables underfill BACKSCATTER viewing (sun behind camera, dot(view,travel)>0.7) by 1.3-1.45x at cos<-0.6 for the top table and ~1.15-1.2x at shallow tau for the side table — the back lobe is ~8x brighter than HG(0.6) at backscatter angles, and it re-enters through every NEE vertex. Rebake path: `tmp/slab_bake/slab_bake_duallobe.py` (480 texels, ~6 min) + `emit_slab.py dl` + `reload_shaders` (no C++ build — tables live in Cloud.hlsl). Measured at the second user view (sun_y 0.29, sun behind camera): w=1.0→1.1 default with the dual-lobe tables took L1 0.018→0.0115 with ALL segments within ±11% (was: core_bot 0.75), and cross-checked at the first view (0.0136→0.0117, ambient argmin 0.55→0.20). eval2 (ms2, ambient {0,0}): mean 0.00496/max 0.00537 at w=1.0, 0.00502/0.00592 at w=1.1 — a wash vs the single-lobe tables; the user-view accuracy drove the default. Sign-convention trap that cost an hour: `dot(view_dir, sun_travel) > 0` means the sun is BEHIND the camera (sunlit faces, BACKSCATTER cos_theta<0 in the march's convention) — verify the sign with arithmetic before reasoning about "forward glare".
- **Neighborhood clips are INSTANTANEOUS and bypass the blend weight.** An unconditional variance-dilated clip + alpha clamp yanked CONVERGED histories (count 150+, w≈0.007) by ±0.3 alpha in single frames wherever the current 3×3 stats are themselves per-frame noisy (far/grazing pixels: raw march dither) — visible as ~3×3 warm flicker patches where thin cloud overlays warm terrain (the terrain shows through the oscillating transmittance). Gate hard clips to the accumulation phase only (count≤64); converged pixels track stale content via the outlier boost / hop-confidence weight instead.
- **ms_mode 2's multi-scatter angular dependence was INVERTED (2026-09-09).** Sweeping the sun azimuth at fixed elevation (so the table's elevation row and the cloud content stay fixed, only cos_theta moves) and comparing against 512spp PT: PT's multi-scatter term correlates **+0.95** with cos_theta, the march's **−0.68** — same ~25% span, opposite sign. The slab table IS forward-peaked, but forward configurations also sit at higher `light_tau` where the table falls steeply, so the product comes out backscatter-peaked (backscatter clouds up to 24% dark, forward up to 16% bright in thick bins). Fix: `e_sun *= 1 + r.cloud.light.ms_phase_g * cos_theta` **scoped to MsMode 2** (default 0.15). Use a LINEAR weight, not an HG lobe — the measured PT swing is ~25% of the mean while HG(0.3) swings 3x and overcorrects hard (eval2 0.00503→0.00763). Scoping matters: the fitted LUT (mode 0) already bakes the angular dependence and re-weighting it regresses (0.00465→0.00481). Result: eval2 ms2 0.00503/0.00592 → 0.00480/0.00523, gain concentrated in the worst (backscatter) view.
- **The cloud phase needs a NARROW forward spike for the silver lining (2026-09-09).** Our water band was 0.75*HG(0.6)+0.25*HG(-0.2), which has no narrow forward peak: at the user's back-lit view (cos_theta = 0.9875, 9.1 deg off the sun) we were **4.3x dimmer** than Photon (0.533 vs 2.232), and cloud rims never lit up. Photon's recipe (shaders/include/sky/clouds/common.glsl) is `0.8*max(KleinNishina(2600), HG(0.8)) + 0.2*HG(-0.2)` — max() hands over from the broad lobe to a narrow spike near the sun. We use a NORMALIZED HG MIXTURE `w*HG(g_sl) + (1-w)*HG(g_fwd)` instead, because max() integrates to ~1.8 (not a valid phase function) and is NOT sampleable by the PT's HG mixture sampler — an unmatched sampler biases the reference. HG(0.9) tracks KleinNishina(2600) within a few percent out to ~25 deg. Defaults `r.cloud.march.silver_lining_g 0.95` / `..._weight 0.8` (0 = bit-exact legacy). Measured at the user view: edge +16%, body +40%, peak radiance 3.4 -> 11.9. **When changing the phase, the PT must change in lockstep** (`EvaluateCloudPhase` AND `SampleCloudPhaseDirection`), and any PT reference rendered under the old phase goes stale silently — re-render refs before comparing.
- **Ground truth can be missing the feature you are chasing.** The PT reference shares `EvaluateCloudPhase` with the march, so it also lacked the silver lining. Any calibration that targets the PT cannot invent a feature the medium's phase does not have — check the reference's own physics before treating a PT/RT gap as a march bug.
- **The march's DIRECT (single-scatter) channel is accurate — don't chase it.** mode-302 (zero LUT) + `r.cloud.march.ambient 0` vs a PT 1-bounce reference agrees within ±5% across views/conditions (highsun 0.94-1.07, lowsun 0.97-1.12). Two measurement traps nearly sent me chasing a phantom 1.5x direct error: (1) **mode 302 zeroes the LUT but NOT the sky-ambient term** (the march adds `scatter = sun_scatter + sky_ambient`), so a "direct-only" render silently includes ambient — always pin `r.cloud.march.ambient 0` too; (2) the PT film overwrites only on bounce/debug/aerial/camera dirty, so a sun-off render blends stale sun-lit history (a sun-off "sky" pass measured LARGER than the full pass) — use the `max_num_bounces 2 → step 1 → target → step 1` dance after ANY sun change.
- **The light march's 3 km reach (24×125 m) is sufficient — extending it hurts.** A sample at 2 km altitude needs (3000−2000)/sun_y metres to leave the cloud (4 km at sun_y 0.25), which looked like a low-sun under-integration. Directly tested: reach 3 km → 6 km (24×250) changes the direct ratio by <0.01; 9.6 km (24×400) makes it 0.67-0.73 (over-dark, because the coarse steps overshoot). Keep the calibrated 24×125.
- **Neighborhood statistics that gate/clamp must cover the FULL neighborhood, not the cloud-only subset.** The temporal alpha clamp used a cloud-only `aMean` (taps with a<0.9999 only), systematically underestimating mixed haze/sky neighborhoods — under motion (when the clamp activates) it crushed correct sky transmittance by ~10% in one frame: the background sky attenuated → "sky instantly turns blue on camera move". Sky taps must be included in clip statistics (aMean/YCoCg box/variance); only the SEED color stays cloud-only (a revealed pixel should seed cloud, not sky).
- **Deep accumulation needs a motion escape hatch — and the escape must cover SLOW pans.** `r.cloud.temporal.alpha` at 0.0008 gives a ~1250-frame tracking tail; gating the clip to count≤64 alone then produced full-screen ghosting on slow pans (hop<0.75 → no hop boost; relative sigma floors keep m<1 → no outlier boost; clip gated → nothing fast remains). Working setup (2026-08): clip active when `count≤64 || hop≥0.75`, alpha floor 0.02 (~50-frame bound on ALL ghost tails), plus a stale-depth drain (sky-current pixels with converged alpha>0.999 lerp their stored depth toward the 1e9 sentinel — otherwise the composite's aerial perspective keeps tinting revealed sky as if the cloud were still there, which reads as "atmosphere ghosting" — pure atmosphere itself is analytic per-frame and cannot ghost).
- **CloudUB layout discipline (2026-09-08 dead-cvar cleanup).** The RDG layer validates only the cbuffer's TOTAL SIZE against DXC reflection — NOT member offsets — so a field added/removed/reordered in `CloudUB` (r_cloud.h) silently shifts every following member in HLSL while the size guard still passes; the render then degrades with garbage values instead of erroring. Always mirror the edit in `CloudParameters` (CloudAppearance.hlsl) in the SAME position and re-check `static_assert(sizeof(CloudUB) == N)`. Removal hazard: a `vec3` must not straddle a 16-byte boundary, so deleting a scalar can push `WindVelocityWorld`/`SunIrradianceHigh` onto a straddling offset where DXC pads but C++ does not. After this cleanup (removed `r.cloud.density.tile_size_y`, `density.per_cloud_top`, `light.multi_scatter`, `march.cone_mip_max` plus the `UsePerCloudTop`/`RenderScale`/`TemporalEnable`/`MultiScatter`/`PowderFactor`/`ConeMipMax` UB fields) the struct is 308 bytes with all four vec3 at non-straddling offsets. `Powder`/`ConeMipScale` are KEPT deliberately: they are the Wrenninge 2nd-order experiment's hijacked fields (default 0 = off), and their descriptions now say so — the old "cone/mip density sampling scale" text was a lie (the shader never reads them for cone mips; `ComputeDensityConeMip` caps at 4 internally and the light march uses `r.cloud.light.mip_clamp`).
- **Proving a cbuffer-only change is a no-op**: mode-3 density slices are deterministic per (camera, slice height), but their channel sums can coincide through float16 saturation while pixels differ. Compare against the same-binary noise floor (render the same slice twice on one build; the frame-index dither sets the floor) and require the before/after difference to sit within it; then functionally probe the struct TAIL (toggle `r.cloud.light.ms_side_weight`, the last member, and confirm the render responds) — a packing error shows up as an unresponsive tail field, not as a crash.

- **GI probe ray dump (the main weapon)**: `pymi dump_probe_rays --tile X Y` sets `r.diffuse_indirect_lighting.debug.probe_tile` + `...output_probe_update_rays`, steps frames until the tile's probe spawns, and decodes the 64 update rays into JSON (dir / t / hit / hit_pos / hit_normal / radiance, plus hit/miss means). Tiles are 8x8 px; the probe pixel = tile*8 + Halton jitter, so a tile whose pixels are mostly flat top faces can have its probe land on a **wall** — always check the probe normal in the dump before interpreting results.
- **Debug buffers must be persistent, not transient.** Transient per-frame RDG buffers are recycled by the pool every frame, so any dump/readback mechanism that writes into them and reads them after `WaitForIdle` silently returns pool garbage (this cost a day of false leads). The traced-ray debug buffers are persistent since 2026-07 (`RendererView::DebugBuffers::*_rhi_`, imported per frame); if you add debug buffers, follow that pattern.
- **Validate dumps, don't trust them.** The dump block writes a magic tag (`Debug_TracedRayDirections[251]`) when it runs; `pymi dump_probe_rays` additionally requires count==64 and `probe.pixel//8 == tile`. A dump with garbage values (count like 1058262330, directions like (1000,0,0)) means the tile was in the spawn list but its rays were never set up that frame — retry, or hold `r.diffuse_indirect_lighting.reset` to force full clean spawns (this wipes GI history).
- **`r.diffuse_indirect_lighting.screen_probes_ray_freeze_seed` also freezes tile spawn parity.** `TileProbeSpawnSeed` becomes 0, so `ShouldSpawnProbe` gets stuck on one parity and half the tiles never spawn. The name suggests it only freezes ray directions.
- **Suspend+step drives spawn parity, not wall-clock.** Tile spawning alternates by `(tileX+tileY)%2 == TileProbeSpawnSeed%2` per rendered frame. If your tile never spawns, check parity or use GI reset (reset frames spawn everything).
- **Ray dump slots are direction-keyed, collisions overwrite.** The 64 rays are scattered into 64 octahedral-hemisphere texels; ~1/3 of slots stay empty on any given dump. Empty slots read as zero, not as data.
- **The 4-byte count buffer.** `Debug_TracedRaysCount` is a single uint32; writing magic tags at `[1]`/`[2]` is out of bounds and silently lands nowhere useful. Put stamps in the float3 directions buffer instead.
- **There is a renderer debug cursor**: `r.debug.cursor_screen_coords_x/y` (INT_MIN = unset). Older dump code keyed off `Debug.CursorScreenCoords`.
- **Worldgen ground truth is replicable**: `SimpleTerrainWorldgen(seed=1337)` is deterministic (16-block chunks, `terrain_height = int(64 + octaves(x*0.01, z*0.01, 4)*32)`, top face at height+1, columns solid `[0..h]`). `tmp/heightmap.py` is a bit-exact Python replica — validate it against depth-reconstructed world positions from an exported frame (agreement is ~5 mm), then use it to check whether any reported ray hit lies on real geometry.
- **The dynamic-sky cubemap uses the "light travel direction" convention**: texel at direction D holds radiance of light *traveling* D. With the sun overhead, the sky lives around `-Y` (light falls down), so `EvaluateEnvironmentMap(-rayDir)` on an up-going ray correctly samples it, and `+Y` is black. Do not "fix" the sign without checking both consumers.
- **Same shader file, different kernels = different pipelines.** Kernels sharing one params struct can still get different root signatures (e.g. when `DEBUG_OUTPUT_TRACED_RAY` adds bindings to only one variant). If a resource samples correctly in one kernel but reads black in another from the same params block, suspect per-variant binding/relocation, not the resource content.
- Float-vector cvars parse as comma-separated (`"81,105"`), not space-separated and not JSON arrays.


### Windows Shell / Build Notes

- `cmake --build` (Ninja) requires the MSVC environment (`vcvars64.bat`); without it, cl cannot find even STL headers. CLion's cmake lives at `C:\Program Files\JetBrains\CLion 2026.1\bin\cmake\win\x64\bin\cmake.exe`.
- Under Git Bash: use forward slashes in paths passed to cmake (backslashes get eaten); `.bat` files must be CRLF (write them with the file tools or fix with `sed -i 's/\r*$/\r/'`), and note that `>nul` inside shell command strings may be rewritten to `>/dev/null` — prefer generating batch files from files, not heredocs.
- Hand-rolled single-file `cl` syntax-check harnesses can produce spurious include errors in this repo; treat the real Ninja build (`--target 3d_viewer`) as the only compilation source of truth. Note: the command-line Ninja build can also fail on HLSL `#include` directives embedded in headers (e.g. `mi_renderable.h` includes `SharedRenderable.hlsl` via a relative path that resolves correctly inside CLion but not from a raw `cmake --build` invocation). For C++ changes, prefer building from CLion.
- **Terminate `3d_viewer.exe` before building** (`--target 3d_viewer`): the linker cannot overwrite `3d_viewer.exe` while it is running (the file is locked). Kill the process first, then build, then relaunch. Shader-only changes do NOT need this — they hot-reload via `pymi reload_shaders`.
- Launch `3d_viewer.exe` from its own output directory (`cmake-build-relwithdebinfo/applications/3d_viewer/`) — resource paths are relative to it.
