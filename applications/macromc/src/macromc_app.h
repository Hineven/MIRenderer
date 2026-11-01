/*
 * Created: 2026/06/17
 * Author:  hineven
 * See LICENSE for licensing.
 */

#pragma once

#include <atomic>
#include <memory>
#include <future>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "infra_impl/infra.h"
#include "renderer/mi_renderer.h"
#include "rdg/rdg.h"
#include "core/task.h"

#include "world/chunk_registry.h"
#include "world/event_bus.h"
#include "world/world_data.h"
#include "meshing/chunk_meshing_context.h"
#include "meshing/chunk_streamer.h"
#include "meshing/types.h"
#include "registry/block_registry.h"
#include "profiler/profiler.h"
#include "worldgen/simple_terrain_worldgen.h"
#include "worldgen/empty_worldgen.h"
#include "render_command.h"
#include "render_thread_context.h"
#include "gigavoxel_shell_handle.h"
#include "input/input_adapter.h"
#include "input/gameplay_action.h"
#include "gameplay/player_entity.h"
#include "ui/ui_host.h"

struct GLFWwindow;

MACROMC_NAMESPACE_BEGIN

// Start configuration for the MacroMC main loop.
struct MacroMCStartConfig {
    std::string window_name = "MacroMC";
    uint32_t window_width = 1280;
    uint32_t window_height = 720;
    // Executed once after startup; set from MACROMC_STARTUP_COMMAND.
    std::string startup_command;
};

// =============================================================================
// MacroMCApp — the tick-pacing-driven voxel application host.
//
// Mirrors the ViewerApp lifecycle (Initialize -> Run -> Destroy) but the Run()
// loop is split into the TICK_PACING stages (S0 Registry, S1 Simulation,
// S2 Derivation, S3 Upload, boundary, S4 LoosePhysics) driven by a fixed-timestep
// accumulator. This is the spine that wires ChunkRegistry / EventBus /
// ChunkMeshingContext to the renderer.
// =============================================================================
class MacroMCApp {
public:
    MacroMCApp() = default;
    ~MacroMCApp() = default;

    MacroMCApp(const MacroMCApp&) = delete;
    MacroMCApp& operator=(const MacroMCApp&) = delete;

    // Lifecycle (mirrors ViewerApp).
    void Initialize(std::unique_ptr<mi::MIInfraInterface> infra, const MacroMCStartConfig& cfg);
    void Destroy();
    void Run();

    // Read-only accessors for console command registration (see
    // macromc_app_commands.cpp). The profiler is owned by the app; commands
    // capture the raw pointer, safe because commands live no longer than the app.
    Profiler* GetProfiler() const { return profiler_.Raw(); }

    bool HasUi() const { return ui_ != nullptr; }
    bool IsConsoleVisible() const;
    void SetConsoleVisible(bool visible);

    // --- Fly-camera player (bypass mode; see gameplay/player_entity.h) ---
    gameplay::PlayerEntity* GetPlayer() const { return player_.get(); }
    // Push the player's position/orientation into the render camera. Called
    // after every player update and after console commands that move it.
    void SyncCameraFromPlayer();
    bool IsMouseCaptured() const;
    void SetMouseCaptured(bool captured);

private:
    // --- Window / RHI setup helpers (extracted from ViewerApp) ---
    void StartWindow(const MacroMCStartConfig& cfg);
    void InitRHI();
    void InitTaskSystem();
    void InitRenderer();
    void InitWorldSubsystems();

    // --- Tick stages (TICK_PACING contract). ---
    // TickGameplay runs the simulation stages on the gameplay thread (or main,
    // in bypass mode): S0→S1→S2→boundary→S4. S3 (render upload) is NOT here —
    // it's driven by the render thread via RenderThreadContext.
    void TickGameplay();

    // S0: chunk load/unload, registry Advance, active-set update. Single-thread.
    void StageS0_Registry();
    // S1: gameplay tick (checkerboard). Stub.
    void StageS1_Simulation();
    // S2: mesh rebuild + collision derivation. Parallel, drains dirty set.
    void StageS2_Derivation();
    // boundary: gameplay→render command dispatch.
    void StageBoundary();
    // S4: loose physics, crosses into N+1. Stub.
    void StageS4_LoosePhysics();

    // --- S3 (render thread side) ---
    // Polls in-flight meshes, moves completed ones to pending_uploads_. Runs
    // on the render thread (called from TickRender via the render callback).
    void StageS3_Upload();

    // --- Rendering (consume S3 output) ---
    void RenderFrame();

    // --- Thread entry points ---
    void RunSingleThreaded();   // bypass: glfw + TickGameplay + render TickRender, serial
    void RunMultiThreaded();    // main only does glfw+input; gameplay+render are separate threads
    void GameplayThreadLoop();  // the gameplay thread body

    // Build a UpdateCameraCmd from the current view_->camera_ (gameplay side).
    UpdateCameraCmd MakeCameraCommand() const;

    // --- UI (bypass mode only) ---
    ui::UiStatus MakeUiStatus() const;

    // --- Members: window / RHI / renderer (mirrors ViewerApp) ---
    GLFWwindow* window_ = nullptr;
    mi::TRef<mi::RDGResourcePool> pool_;
    mi::TRef<mi::DeviceBindlessResourceAllocator> resource_allocator_;
    std::unique_ptr<mi::Scene> scene_;
    std::unique_ptr<mi::RendererView> view_;

    // --- Thread model (see THREAD_MODEL.md) ---
    // The render-thread side: owns the command queue, frame-overlap sync, and
    // (when not bypassing) the render thread itself.
    std::unique_ptr<RenderThreadContext> render_ctx_;
    // The gameplay thread (non-bypass). Runs the fixed-TPS simulation loop.
    std::thread gameplay_thread_;
    // Stop flag shared by main/gameplay/render for orderly shutdown.
    std::atomic<bool> stop_requested_{false};
    // From MACROMC_BYPASS_RENDER_THREAD: true = single-threaded (debug),
    // false = real three-thread split. Set once at Initialize.
    bool bypass_render_thread_ = true;

    // Declarative UI host (bypass mode only).
    std::unique_ptr<ui::UiHost> ui_;
    float ui_fps_ = 0.0f;
    float ui_frame_ms_ = 0.0f;
    uint64_t tick_index_ = 0;

    // Unified input adapter (main thread collects; gameplay thread consumes).
    // Look input is consumed per rendered frame by the camera controller, not
    // here, so it is not part of the gameplay tick.
    std::unique_ptr<input::InputAdapter> input_;
    // Gameplay input drained at the start of S1. Player/physics reads this.
    input::GameplayInput last_gameplay_input_;
    // Rebinding table + its per-tick evaluation. Gameplay reads actions, never
    // physical keys; a rebinding UI edits action_map_ directly.
    input::ActionMap action_map_ = input::ActionMap::CreateDefault();
    input::ActionState action_state_;

    // Fly-camera player. Frame-rate driven on the main thread in bypass mode;
    // a future simulated player will move this state into the tick.
    std::unique_ptr<gameplay::PlayerEntity> player_;

    // --- MacroMC world subsystems ---
    // WorldData is the sole owner of ChunkData (each shell holds owning
    // TRef<ChunkData>). ChunkRegistry only tracks chunk state (presence/sim)
    // and holds non-owning ChunkData* pointers; the install/remove sinks below
    // bridge the two. The primary terrain shell is where the streaming envelope
    // deposits generated chunks.
    mi::TRef<WorldData> world_data_;
    ShellId primary_terrain_shell_ = kInvalidShellId;
    mi::TRef<ChunkRegistry> chunk_registry_;
    mi::TRef<EventBus> event_bus_;
    mi::TRef<ChunkMeshingContext> meshing_context_;
    // The streaming driver: envelope maintenance, graceful unload, worldgen
    // harvest, dirty-set production. Extracted out so it can be driven headless
    // (tests) or from a console command without depending on the renderer.
    mi::TRef<ChunkStreamer> streamer_;
    // CPU profiler (timers + counters + gauges). Installed as the global
    // profiler at init so worker threads (worldgen/mesh) can reach it via
    // Profiler::GetGlobal() / MI_PROF_* macros without holding a ref.
    mi::TRef<Profiler> profiler_;

    // --- S2→S3 mesh result pipeline ---
    // S2 dispatches mesh tasks for dirty chunks and records their coords here;
    // S3 polls GetResult on them. Completed meshes are flattened (VoxelVertex →
    // GigaVoxelVertex) and uploaded into the GigaVoxel asset directly through
    // the render-side shell registry (S3 runs on the render thread, so it
    // bypasses the SPSC command queue — that queue is for game→render only).
    std::unordered_set<ChunkCoord, ChunkCoordHash> meshes_in_flight_;
    std::unordered_map<ChunkCoord, std::shared_ptr<VoxelMeshJobResult>,
                       ChunkCoordHash> pending_uploads_;

    // The block registry is a global singleton; we hold a convenience pointer.
    BlockRegistry* block_registry_ = nullptr;

    // --- GigaVoxel shell handles (game-thread side, per shell) ---
    // One handle per shell that has a render projection. The handle is pure
    // logical state — it pushes RenderCommands; the render-side
    // GigaVoxelShellRegistry (inside RenderThreadContext) owns the real assets.
    std::unordered_map<ShellId, GigaVoxelShellHandle> shell_handles_;

    // --- Worldgen wiring ---
    // The registry holds non-owning ChunkGeneratorFn* pointers keyed by shell
    // category, so the fn objects themselves must live at stable addresses for
    // the app's lifetime. They are stored here as direct members (not in a
    // container, which could reallocate and move them). Each fn adapts the
    // 3-arg Worldgen::GenerateChunk(shell, coord, data) down to the 2-arg
    // ChunkGeneratorFn(coord, data) signature the registry expects — the shell
    // arg is passed as nullptr (current worldgens ignore it; it exists for
    // future structure-placement generators that need shell context).
    macromc::SimpleTerrainWorldgen terrain_worldgen_{12345};  // fixed seed for now
    macromc::EmptyWorldgen empty_worldgen_;
    ChunkGeneratorFn terrain_gen_fn_;
    ChunkGeneratorFn empty_gen_fn_;

    // Fixed-rate gameplay tick. ONE rate for everything for now (entities,
    // physics, block updates). Split into per-system rates later if the main
    // simulation or the wire budget demands it (see TICK_PACING.md §3).
    static constexpr int kGameplayTicksPerSecond = 60;
    static constexpr double kFixedTickDt = 1.0 / static_cast<double>(kGameplayTicksPerSecond);
    // Upper bound on catch-up ticks after a stall. Beyond this the world runs
    // slower for a moment instead of spiraling.
    static constexpr int kMaxCatchUpTicks = 5;

    // Fixed-timestep accumulator (bypass loop only; the gameplay thread paces
    // against wall-clock deadlines).
    double tick_accumulator_ = 0.0;

    uint64_t render_frame_count_ = 0;
};

// Register MacroMC console commands into the global mi::CommandRegistry.
// Call once after the profiler is created.
void RegisterMacroMCCommands(MacroMCApp& app);

// Entry point used by main().
void RunMacroMC(std::unique_ptr<mi::MIInfraInterface> infra, const MacroMCStartConfig& cfg);

MACROMC_NAMESPACE_END
