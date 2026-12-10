# MIRenderer - AI Agent Guide

## How This Document Is Maintained

This guide describes the project's ideal state: stable architecture, conventions, and engineering principles. It is written for agents: concise, highly abstract, scannable, and organized from general principles down to specific details.

Frequently changing engineering state (current work, known bugs, debt, per-feature status) belongs in [IMMEDIATE.md](applications/macromc/tasks/IMMEDIATE.md) and the relevant planning/task docs.

Historical debugging experiences go into [`HISTORICAL_LESSONS.md`](HISTORICAL_LESSONS.md). It is usually an append-only archive of historical lessons. Add new entries when you have some hard-learned experience and leave existing entries in place. It can possibly provide useful leads when investigating severe or difficult bugs. It contains plenty of outdated information, so verify anything you use against the current code and architecture docs. It's for reference only.

## Project Overview

MIRenderer (米渲染器) is a research-oriented real-time global illumination (RTGI) renderer and rendering framework written in modern C++26. It is designed for real-time lighting research and implements various advanced rendering techniques including hardware ray tracing, volumetric rendering, and Gaussian radiance fields.

The project uses Chinese & English as primary documentation languages. All comments within essential directories (mi) should be written in English. Other documentation should be written in Chinese where appropriate.

## Technology Stack

- **Language**: C++26 (requires GCC 14+ or MSVC)
- **Build System**: CMake 3.27+
- **External Dependency**: vcpkg(major) + submodules(assist) 
- **Graphics API**: Vulkan 1.4.350+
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
├── cmake/                       # CMake modules and the double precision Jolt overlay port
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
- **Only Vulkan backend is supported**
- Thread-safe resource creation (see Threading Model for the ownership caveat)
- Command buffer recording and submission
- Bindless resource management
- Hardware ray tracing support (acceleration structures, ray tracing pipelines)

Implicit regulations:
- RHIResources are refcounted via TRef and destroyed in a delayed destruction queue once they are no longer referenced.
  - This arrangement makes it safe to free any RHIResource when the GPU is still using them in the current / last frame.
- The RHI implementation rarely or never holds a TRef to an RHIResource, for clear layered lifetime control.
- It is suggested to insert necessary debug build validation in the RHI layer but not the underlying implementation layer.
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
- An allocation of a parameter struct identifies an unchangeable set of shader parameters.
  - The assigned parameters in the struct are assumed to be the same among all dispatches across a frame.

Key classes:
- `RenderGraph`: Encapsulates a frame's rendering passes
- `RenderGraphBuilder`: Builder pattern for constructing render graphs
- `RDGPass`: Base class for render passes
- `RDGTexture` / `RDGBuffer`: Graph-managed resource handles

Notes:
- The complete process of RDGShader compilation is as follows:
  - RDGShader creates or reuses a root signature from the RDGRootSignatureCache, mapping parameter struct members to bindings within the root signature.
  - RDGShader compiles pipeline shaders into SPIR-V bytecode and relocates the bytecode to pair shader descriptor binding numbers with the root signature bindings.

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

Utilities, contains asset loading utilities, etc.

### 6. Infra Impl (`infra_impl`)

Platform abstraction implementation:
- File I/O (dedicated FIO thread for async operations)
- HLSL shader compilation (using DXC)
- Resource path resolution
- Logging and profiling hooks

## Build Instructions

### Prerequisites

1. Install Vulkan SDK 1.4.350+ (https://vulkan.lunarg.com/)
2. Install vcpkg and integrate with CMake
3. Install dependencies via vcpkg:
```bash
vcpkg install glm imgui[glfw-binding] stb gtest cpptrace xxhash sqlite3 cgltf happly nlohmann-json glfw3 openvdb tinyexr vulkan-memory-allocator directx-dxc argparse cppzmq
```
4. Jolt is not on that list: macromc needs it built with `JPH_DOUBLE_PRECISION`, and the stock port is single precision. From the vcpkg root:
```bash
vcpkg remove joltphysics:x64-windows
vcpkg install joltphysics:x64-windows --overlay-ports=<repo>/cmake/vcpkg-overlay/joltphysics
```
This project uses vcpkg in classic mode, so CMake does not run installs, and a stock `vcpkg install joltphysics` silently puts the single precision library back. The configure step stops with these commands when it finds that library.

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

## Coding Guidelines

### Naming Conventions

- **Classes**: `PascalCase` (e.g., `RenderGraph`, `RHIResource`)
- **Methods**: `PascalCase` (e.g., `CreateBuffer`, `AdvanceFrame`)
- **Variables**: `snake_case` (e.g., `frame_index`, `swapchain_size`)
- **Member variables**: Trailing underscore (e.g., `frame_index_`, `bindless_manager_`)
- **Macros**: `SCREAMING_SNAKE_CASE` with `MI_` prefix (e.g., `MI_NAMESPACE_BEGIN`)
- **Template parameters**: `PascalCase` with prefix `T` (e.g., `TRef`, `TLockFreeQueue`)

### Threading Model

The renderer uses a multi-threaded architecture with strict thread roles:

1. **RHI Thread** (1 thread): 
   - Owned by the RHI layer
   - **ONLY** thread allowed to call graphics APIs
   - Processes command queues submitted by render thread

2. **Render Thread** (1 thread):
   - Owned by the renderer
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
   - In macromc, **MUST NOT** read a resident chunk: chunks belong to the gameplay thread, which edits them in place. Work on a copy from `ChunkReadStage`, which the gameplay thread publishes once per tick.

5. **Main Thread**:
   - Application logic
   - Window message handling

RHI resource creation is thread-safe, so other threads can create resources when necessary. This is an exception to the normal ownership model: it is dangerous and should stay rare; prefer creating resources on the render thread and claim ownership explicitly when a special case is justified.

### Resource Management Conventions

1. **RHI Resources**: Direct GPU resources (`RHITexture`, `RHIBuffer`)
   - Managed by RHI layer, refer to the implicit regulations of RHI layer description.

2. **Host Resources - RHI SubAllocation**: Share part of an RHI resource
   - Examples: `DeviceUberBufferAllocation`, various `SlotKeeper` classes
   - Released via `DeviceBindlessResourceAllocator`(delayed release required)

3. **Host Resources - Pure Host**: CPU-side resources
   - Examples: `Material`, `DeviceGeometry`
   - Can be released immediately

Notes:

- Use `TRef<>` to represent ownership or simply keep resources alive.
- Unreferenced resources are automatically released at appropriate times
- RHI resources use reference counting with automatic delayed destruction

### Reuse Common Abstractions

The codebase has many properly designed abstractions (such as recurring allocation and lifetime patterns).

When implementing new features, prefer the closest existing abstraction over a parallel mechanism: research current existing abstractions carefully before implementation and reuse them when possible (unless you have a good reason for a separate mechanism or abstraction).

Parallel mechanisms may be poorly considered and may fail under streaming, growth, or multi-frame use. If a new mechanism or parallel implementation is justified, state why and extract shared abstractions when necessary.

There are relevant headers documenting each abstraction's usage, contract, and constraints. Read them for detailed information.

### Shader Development

#### Shader Location

Shaders are in `mi/*/shaders/` directories:
- `mi/renderer/shaders/`: Main renderer shaders
- `mi/rdg/shaders/`: Render graph utilities
- `mi/util/shaders/`: Utility shaders

Applications keep their own shaders in `applications/<app>/shaders/`. They include the shared headers of the renderer the same way its own shaders do (`#include "shared/SharedView.hlsl"`), and the same header gives the C++ side the matching parameter structs.

#### Hot Reload

HLSL shaders are compiled to SPIR-V by DXC at runtime. In Debug / RelWithDebInfo builds, the renderer loads `.hlsl` files **directly from their source location**: edit the `.hlsl`, then use `pymi` for hot reload and frame capture (see the Tooling section). The change is live. A `cmake --build` does not apply shader edits; it only triggers the resource-copy step.

The ideal iteration loop is: edit `.hlsl`, `reload_shaders`, `step_frames` / `export`, inspect.

#### Shader Language

- Write shaders in **HLSL**
- Shaders are compiled to SPIR-V at runtime using DXC
- Include shared headers from `shared/` directories

### Misc Notes

- Namespaces: All code contributing to the renderer should be within the `mi` namespace. Use `MI_NAMESPACE_BEGIN`, `MI_NAMESPACE_END` to wrap around your code.
- Reference Counting: `TRef<T>` should be widely used for reference-counted pointers.
- Bit Flags: Use the `MAKE_FLAGS` macro to create type-safe flag enums.
- File Headers: All long-living source files must include a header comment. See the code for details.
- FORCEINLINE: Use `FORCEINLINE` macro for performance-critical inline functions (works across MSVC and GCC).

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
- `tests/renderer/`: Renderer data-structure tests
- `tests/macromc/`: Meshing, streaming, worldgen, input and gameplay tests
- `tests/util/`: Utility tests
- `tests/infra/`: Infrastructure tests

For actively developing modules and features, do not write long-persisting tests (maintaining them while fast forwarding the codebase will be a heavy burden). Smoke testing is enough.

## Tooling

- [`pymi`](applications/3d_viewer/pymi/README.md) — Python client and agent-oriented CLI for remote-controlling `3d_viewer` over ZMQ (camera, cvars, lighting, frame stepping, shader reload, channel/RDG export). Prefer it over ad-hoc socket scripts.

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

### Shader Debugging
Suggestions:

- Enable the `MI_ENABLE_SHADER_DEBUGGING` CMake option for a better debugging experience.
- Hot reload shaders are preferred when you are doing A/B tests or frequently changing shader-only logic.
- You can use `printf()` in shaders for debug output when Vulkan Validation Layer has "Debug Printf" option enabled.
- When debugging with `3d_viewer`, you can directly export arbitrary RDG resource binaries with `pymi` CLI commands.
- You can use NSight Graphics for frame capture and inspection, if necessary.

## Key Targets

- `macromc`: An actively developing Minecraft alike high-performance game based on MiRenderer.
- `3d_viewer`: 3D model viewer application for lighting development & debugging and inspection.
- `core`: Core library
- `rhi`: RHI abstraction layer
- `rdg`: Render graph framework
- `renderer`: Renderer implementation
- `util`: Utility library

## Non-code Resources

- Resources are automatically copied to build directory via `add_resources()` CMake function
- Runtime resource path resolution is handled by Infra layer
- In Debug/RelWithDebInfo builds, `MI_PROJECT_ROOT` macro points to source directory

## Agent Collaboration Notes

These notes are intentionally brief and supplementary. They should not override the architectural guidance above.

### Prefer Reading Real Implementations

- Relying on this document alone when modifying the renderer is not suggested. Read the relevant `.cpp` / `.hlsl` implementation files first.
- Treat comments and high-level descriptions as guidance, but use the current code as the source of truth.

### High-Risk Areas

- Changes under `mi/rhi/`, `mi/rdg/`, `mi/renderer/renderer/`, and `mi/renderer/shaders/resources/` are high risk.
- Before editing these areas, inspect the related headers, call sites, and resource bindings instead of making isolated local changes.
- Prefer small, surgical changes over broad refactors in these areas unless explicitly requested.

### Shader Change Checklist

- Modifying shaders requires careful inspection. RDG and Vulkan validation can spot and intercept common failures such as missing resource bindings (these usually do not trigger serious consequences). However, GPU-side memory overflow, invalid VRAM access and corruption, undefined behavior, corrupted acceleration-structure and ray-tracing inputs, and GPU-side use-after-free are usually outside validation scope. Such mistakes can cause serious problems such as blue screens and kernel panics that are impossible to recover without physical human intervention. Be very careful before running code after major shader changes.
- For renderer shaders, verify the corresponding `RDGShader` parameter structs and render pass setup code.
- If a shader uses history buffers, bindless resources, or packed encodings, preserve layout compatibility unless the user explicitly wants a format change.

### Renderer Feature Integration

- New rendering features usually require coordinated updates across `Renderer::Render()`, `RendererView` persistent state, RDG pass setup, shader parameters, and debug / console exposure.
- Prefer tracing the full feature path before editing only one stage.
- An effect that belongs to one application (a selection outline, a game effect) is implemented in that application: its shader and its passes live under the application. The renderer provides stages and resources through interfaces, never a function per effect. `RendererView::AddForwardPass` registers an application pass; the renderer runs these passes in the forward stage, after the scene is resolved, and hands them the overlay color and the scene depth. Extend the renderer when an application needs a stage or a resource that this interface does not give.

### Acceptance and Debugging Priorities

These principles decide what to check while a feature is developed and accepted, and where to look first when it misbehaves.

- For a feature or a change to shared logic, derive the checks from the change itself: what it has to achieve, which existing paths it modifies, and which modules depend on them. A new kind of content meets rules that were written for the old kind; those rules belong on the list.
- Order the checks by the chance of a mistake and by the damage it would do. Mistakes tend to gather in rules that tell cases apart, where one missed case can drop or corrupt whole structures. A constant that sets an appearance does little damage when it is wrong; a constant that enters a size, a stride, or a format belongs with the rules.
- Prefer the cheapest check that can reveal each risk: reading the code or a unit test on the data for logic, a look at the rendered result for visible faults, smoke testing for regressions. Reserve precise measurement for quantities that are themselves requirements or that tell competing explanations apart.
- A check with an explicit criterion or a numerical threshold can be easy to implement and easy to report as done. It is often not the best check for the risk and at times means nothing at all. Do not be misled by how definite its criterion looks.
- Take corner cases from the rule and list the inputs that a new rule has to tell apart. The arrangements that come to mind first are usually the ordinary ones, and a visual check shows the cases that were arranged for it.
- A fault usually lies in what the change touched or in an assumption it broke. Start there when debugging; what the change did not touch comes later.
- When most of the effort has gone to the least likely failure or into making one check more accurate, go back to the list and re-order it. A check that stays hard to make reliable is usually at the wrong level: what it measures can often be read from the data directly.

### Build and Debug

- Build with the MSVC environment (`vcvars64.bat`); CLion's bundled CMake works without a separate shell setup.
- Use the real Ninja build (`--target <target_name>`) as the compilation source of truth. Hand-rolled single-file `cl` checks can report spurious include errors, and raw command-line builds can fail on HLSL `#include` directives embedded in headers; prefer building from CLion.
- Under Git Bash, pass forward-slash paths to CMake and keep `.bat` files CRLF. Generate batch files from files rather than heredocs.
- Kill a running program before linking. Shader-only changes hot-reload and do not need a rebuild.
- Launch each program from its output directory (for example, `cmake-build-relwithdebinfo/applications/3d_viewer/`); resource paths are relative to it.

## Performance and Visual Experience Preferences

- 性能评估必须覆盖帧时间分布，至少关注 1% low、p99 和最慢帧。平均值、总吞吐量和摊薄成本不能用来掩盖周期性慢帧；涉及调度、流送和 acceleration-structure 更新时，需要单独测量集中更新造成的卡顿。
- 优先稳定且有界的每帧工作量，以及完成即可生效的增量发布。能够独立更新的资源和阴影层级应在完成后立即使用，不等待整批内容全部就绪；避免周期性 O(N) 更新和为摊薄平均成本而制造慢帧。
- 理论一致性与实际体验冲突时，优先用户看到的视觉连续性和响应速度。经过验收的局部延迟、混合版本和近似可以用于避免帧率抖动与光照停顿；持续或明显的视觉伪影仍需处理，内存和 GPU 安全不属于这类取舍。
- 推荐优化方案时，同时说明它对最慢帧和视觉表现的影响，不只报告平均性能。
