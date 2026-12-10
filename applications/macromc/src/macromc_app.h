/*
 * Created: 2026/06/17
 * Author:  hineven
 * See LICENSE for licensing.
 */

#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <future>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "infra_impl/infra.h"
#include "renderer/mi_renderer.h"
#include "rdg/rdg.h"
#include "core/task.h"
#include "core/util/queue.h"

#include "world/chunk_read_stage.h"
#include "world/chunk_registry.h"
#include "world/event_bus.h"
#include "world/world_data.h"
#include "meshing/chunk_meshing_context.h"
#include "meshing/chunk_streamer.h"
#include "meshing/types.h"
#include "physics/voxel_physics_world.h"
#include "registry/block_registry.h"
#include "profiler/profiler.h"
#include "worldgen/macro_terrain_worldgen.h"
#include "worldgen/empty_worldgen.h"
#include "render_command.h"
#include "render_thread_context.h"
#include "macromc_zmq.h"
#include "gigavoxel_shell_handle.h"
#include "lfc_generation_service.h"
#include "input/input_adapter.h"
#include "input/gameplay_action.h"
#include "gameplay/player_entity.h"
#include "gameplay/player_intent.h"
#include "gameplay/hand_selector.h"
#include "gameplay/day_night_cycle.h"
#include "macromc/fixed_step_accumulator.h"
#include "macromc/stream_work_queue.h"
#include "macromc/thread_command_queue.h"
#include "ui/debug_ui.h"
#include "macromc_config.h"

struct GLFWwindow;

MACROMC_NAMESPACE_BEGIN

// Start configuration for the MacroMC main loop.
struct MacroMCStartConfig {
    std::string window_name = "MacroMC";
    uint32_t window_width = 1920;
    uint32_t window_height = 1080;
    float window_scale = 1.0f;
    float ui_scale = 1.5f;
    float view_distance_m = 64000.0f + 64000.0f;
    uint32_t lfc_root_level = 11;
    // Executed once after startup; set from MACROMC_STARTUP_COMMAND.
    std::string startup_command;
    // Local pymi-compatible endpoint. Set MACROMC_ZMQ_ENDPOINT to override.
    std::string zmq_endpoint = "tcp://127.0.0.1:25958";
    bool zmq_enable = true;
};

// What the crosshair points at, as of the last gameplay tick.
struct PlayerPickSnapshot {
    // A block that blocks movement is within reach.
    bool has_hit = false;
    // Valid when has_hit.
    VoxelPickHit hit {};
    // The block at hit.block, read from the chunk data.
    BlockId block_id = kAirBlockId;
    // Collision geometry the pick ray was cast against.
    uint32_t physics_chunks = 0;
    uint32_t physics_bodies = 0;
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
    friend class MacroMCZmqServer;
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
    // Null when the debug UI is not built or failed to start.
    ui::DebugUi* GetDebugUi() const { return ui_.get(); }
    // The macro terrain that was loaded or generated, once there is one. Safe
    // from any thread; its planes do not change.
    std::shared_ptr<const macromc::MacroTerrainData> GetMacroTerrain() const;

    bool HasUi() const { return ui_ != nullptr; }
    bool IsConsoleVisible() const;
    void SetConsoleVisible(bool visible);
    bool IsDebugVisible() const;
    // Shows the debug window, or hides it. Showing it with a closed menu takes
    // the overlay; hiding it turns the overlay off.
    void ShowDebugWindow(bool visible);
    // The overlay keeps the debug window up, without taking input, while the
    // menu is closed. It comes with the window.
    bool IsDebugOverlay() const;
    void SetDebugOverlay(bool enabled);
    // Selects a tab of the debug window and shows the window. False when the
    // name is not a tab.
    bool ShowDebugTab(const std::string& name);

    bool SaveCameraBookmark(std::string name);
    bool ApplyCameraBookmark(size_t index);
    bool ApplyCameraBookmark(const std::string& name);
    bool UpdateCameraBookmark(size_t index);
    bool UpdateCameraBookmark(const std::string& name);
    bool DeleteCameraBookmark(size_t index);
    bool DeleteCameraBookmark(const std::string& name);
    std::vector<std::string> GetCameraBookmarkNames() const;
    std::vector<glm::dvec3> GetCameraBookmarkPositions() const;

    // Moves the player on the frame thread and publishes the new view. A
    // nullopt angle keeps the current one.
    void TeleportPlayer(const glm::dvec3& position, std::optional<float> yaw_rad,
                        std::optional<float> pitch_rad);

    // --- Fly-camera player (see gameplay/player_entity.h) ---
    gameplay::PlayerEntity* GetPlayer() const { return player_.get(); }
    // Publish the player's pose to the render thread (latest-wins view snapshot)
    // and to the streaming position read by S0/S2. Safe from the frame thread.
    void PublishPlayerView();
    // The block the crosshair points at. Safe from any thread.
    PlayerPickSnapshot GetPickSnapshot() const;
    // --- Block edits. Gameplay thread only; the console commands reach them
    // through the gameplay command queue. ---
    // Changes one block of a resident chunk in place: the gameplay thread owns
    // the chunk, and the readers that leave it work on copies (ChunkReadStage).
    // A chunk edited in a tick is saved and its LOD contacts are examined once
    // per tick, however many of its blocks changed. `reason` says why an edit
    // was refused; placing with require_air refuses a target that is not air.
    bool EditBlock(const glm::ivec3& block, BlockId new_id, bool require_air, std::string& reason);
    // Tells the LFC service and the archive about this tick's edited chunks.
    // Runs at the end of S1.
    void CommitBlockEdits();
    // --- Block in hand. Gameplay thread only; the console command reaches it
    // through the gameplay command queue. ---
    // The block a placement puts, chosen from a fixed list with the wheel.
    BlockId HeldBlock() const { return hand_.Current(); }
    // Moves the hand through its list, as a wheel notch does. Wraps around.
    void StepHand(int steps) { hand_.Step(steps); }
    // Holds the block of `name`. False when the hand does not carry it.
    bool SelectHand(const std::string& name);
    // Authoritative world time. Commands are routed to the gameplay thread;
    // cross-thread observers read GameplayDebugSnapshot instead.
    gameplay::DayNightCycle& GetDayNightCycle() { return day_night_cycle_; }
    // Schedule diagnostics on the threads that own the streamed and render data.
    // A positive delay counts down on gameplay ticks before scheduling both dumps.
    void RequestDebugDump(uint32_t delay_ticks = 0);
    void RequestStop() { stop_requested_.store(true, std::memory_order_release); }
    void SetRenderSuspended(bool value) { render_suspended_.store(value, std::memory_order_release); }
    bool IsRenderSuspended() const { return render_suspended_.load(std::memory_order_acquire); }
    void RequestDebugFrames(uint32_t count) { debug_step_frames_remaining_.fetch_add(count); }
    void RequestShaderReload() { debug_shader_reload_requested_.store(true, std::memory_order_release); }

    // --- Menu placeholder (Esc toggles) ---
    bool IsMenuOpen() const { return menu_open_; }
    // Open: cursor released, player input disconnected. Closed: mouse
    // captured, player input connected.
    void SetMenuOpen(bool open);
    void ToggleMenu();

    // Cross-thread commands (see ThreadCommandQueue). Use these for discrete
    // actions, not per-frame state; camera/input snapshots stay latest-wins.
    // Returns false when the target queue is full.
    bool PostToGameplayThread(ThreadCommandQueue::Command command);
    bool PostToMainThread(ThreadCommandQueue::Command command);
    mi::CommandExecuteResult ExecuteConsoleCommand(const mi::CommandMatchResult& match);

private:
    // --- Window / RHI setup helpers (extracted from ViewerApp) ---
    void StartWindow(const MacroMCStartConfig& cfg);
    void InitRHI();
    void InitTaskSystem();
    void InitRenderer();
    void InitWorldSubsystems();

    // --- Tick stages (TICK_PACING contract). ---
    // TickGameplay runs the simulation stages on the gameplay thread (or main,
    // in bypass mode): S0→S1→S1b→S2→boundary→S4. The boundary transfers
    // completed mesh commands to RenderThreadContext, whose command drain
    // performs S3.
    // physics_dt: physics step for this tick, clamped to [T, 2T] (or [T, T]
    // with r.physics.strict_tick). Game logic always advances exactly T.
    void TickGameplay(float physics_dt);

    // S0: chunk load/unload, registry Advance, active-set update. Single-thread.
    void StageS0_Registry();
    // S1: gameplay tick (checkerboard), with the block edits at its start.
    void StageS1_Simulation();
    // Publishes the single active light and the independent celestial sky.
    void PublishDayNightEnvironment();
    // S1b: the chunk read stage. Queues this tick's mesh requests, registers
    // the chunks the next mesh dispatches read, and has ChunkReadStage copy
    // them. Runs after the edits, so a mesh of an edited chunk reads the
    // edited blocks.
    void StageS1b_ChunkReads();
    // S2: mesh rebuild + collision derivation. Parallel, drains dirty set.
    void StageS2_Derivation();
    // boundary: transfer completed mesh commands to the render thread.
    void StageBoundary();
    // S4: builds the collision shapes queued by S2 within a time budget and
    // casts the crosshair ray.
    void StageS4_LoosePhysics();

    // S1b: moves the streamer's dirty set into the mesh queue and re-keys the
    // queues once the camera moved by a chunk.
    void QueueMeshRequests();
    // S1b: walks the mesh queue nearest first and registers the chunk reads of
    // the meshes that can be dispatched, until `budget` chunks wait for a copy.
    void PlanMeshReads(size_t budget);
    // The resident chunk of `coord` in the primary terrain shell, if any. The
    // gameplay thread owns it: this is the object block edits change in place.
    mi::TRef<ChunkData> ResidentChunk(const ChunkCoord& coord) const;

    // --- Rendering ---
    // Records one frame. Returns whether the scene was rendered; suspended
    // frames only redisplay the last scene color.
    bool RenderFrame();

    // Frame-rate player input controller: consumes input, applies look, and
    // publishes action events for the gameplay thread. Movement is integrated
    // separately by TickLocalPlayer at the fixed tick rate.
    void UpdatePlayerInput();

    // Fixed-rate client tick for the local player. The frame thread is
    // authoritative for the local player's movement (look stays frame-rate).
    void TickLocalPlayer();

    // Gameplay-thread side: merge the action events received since the last
    // tick. The local player's pose is never simulated here.
    void DrainPlayerActions();
    // S1: the use button places grass in front of the block the crosshair
    // points at, the attack button breaks that block.
    void ApplyPlayerBlockEdits();

    // Latest player position for chunk streaming (S0/S2). Written by the frame
    // thread, read by the gameplay thread when the split model is active.
    glm::dvec3 GetStreamPosition() const;
    void DumpGameplayDebugInfo();

    // Physics step for a tick that started `elapsed_seconds` after the
    // previous one: clamped to [T, 2T], or [T, T] when r.physics.strict_tick.
    float ComputePhysicsDeltaTime(double elapsed_seconds) const;

    // --- Thread entry points ---
    void RunSingleThreaded();   // bypass: glfw + TickGameplay + render TickRender, serial
    void RunMultiThreaded();    // main only does glfw+input; gameplay+render are separate threads
    void GameplayThreadLoop();  // the gameplay thread body

    // --- UI ---
    ui::DebugSnapshot MakeDebugSnapshot();
    MacroMCCameraBookmark CaptureCameraBookmark(std::string name) const;
    void PersistConfig();
    void TickUi(float frame_dt);
    void ToggleConsole();
    // Applies the menu state and the saved choices to the debug window.
    void UpdateDebugVisibility();

    // The GPU sections of the last snapshot, and the render-side list they
    // were converted from. Frame thread only.
    std::shared_ptr<const std::vector<RenderGpuSection>> debug_gpu_sections_source_;
    std::shared_ptr<const std::vector<ui::DebugGpuSection>> debug_gpu_sections_;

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
    std::thread::id main_thread_id_ {};
    // Stop flag shared by main/gameplay/render for orderly shutdown.
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> debug_dump_requested_{false};
    std::atomic<uint32_t> debug_dump_delay_ticks_{0};
    // From MACROMC_BYPASS_RENDER_THREAD: true = single-threaded (debug),
    // false = real three-thread split. Set once at Initialize.
    bool bypass_render_thread_ = true;

    // The debug UI: console, status bar and the debug window. All of it runs
    // on the frame thread.
    std::unique_ptr<ui::DebugUi> ui_;
    MacroMCConfig config_ {};
    std::filesystem::path config_path_ {};
    uint64_t tick_index_ = 0;
    struct GameplayDebugSnapshot {
        uint64_t tick_index = 0;
        double time_absolute_days = 0.0;
        double time_hours = 8.0;
        double time_scale = 1.0;
        double effective_time_scale = 1.0;
        double day_length_seconds = 5400.0;
        double sun_elevation_degrees = 0.0;
        double moon_elevation_degrees = 0.0;
        double moon_illumination = 1.0;
        double direct_light_intensity = 0.0;
        double shadow_strength = 0.0;
        bool time_paused = false;
        bool time_auto = true;
        bool moon_active = false;
        uint64_t registry_entries = 0;
        uint64_t envelope = 0;
        uint64_t pending_unloads = 0;
        uint64_t dirty = 0;
        uint64_t mesh_requests = 0;
        uint64_t meshes_in_flight = 0;
        uint64_t pending_uploads = 0;
        uint64_t pending_removals = 0;
        uint64_t chunks_ready_total = 0;
        // Wall-clock milliseconds since the macro terrain was published and the
        // first streaming tick ran. UINT64_MAX while the world is not enterable.
        uint64_t stream_age_ms = UINT64_MAX;
        uint64_t lfc_cached = 0;
        uint64_t lfc_jobs = 0;
        uint64_t lfc_queue = 0;
        uint64_t lfc_deferred = 0;
        uint64_t lfc_chunks_generated = 0;
        uint64_t lfc_pending_commands = 0;
        uint64_t lfc_exact_hits = 0;
        uint64_t lfc_exact_misses = 0;
        uint64_t lfc_lod_hits = 0;
        uint64_t lfc_generated_nodes = 0;
        uint64_t physics_chunks = 0;
        uint64_t physics_bodies = 0;
        uint64_t physics_pending = 0;
        uint64_t physics_unoptimized = 0;
        uint64_t physics_slowest_chunk_us = 0;
        uint64_t physics_slowest_shape_us = 0;
        // Block edits since startup (EditBlock) and the last applied and the
        // last refused one. A commit is one edited chunk handed to the LFC
        // service and the archive by CommitBlockEdits; the edits of one tick on
        // one chunk share it.
        uint64_t block_edits_applied = 0;
        uint64_t block_edits_rejected = 0;
        uint64_t block_edit_commits = 0;
        uint64_t last_block_edit_tick = 0;
        std::string last_block_edit;
        std::string last_block_edit_reject;
        // The name of the block in hand.
        std::string held_block;
        // Chunk copies: made in the last chunk read stage, waiting to be made,
        // and made since startup.
        uint64_t chunk_snapshots_published = 0;
        uint64_t chunk_snapshots_pending = 0;
        uint64_t chunk_snapshots_total = 0;
    };
    mutable std::mutex gameplay_debug_mutex_;
    GameplayDebugSnapshot gameplay_debug_snapshot_ {};
    // Published under gameplay_debug_mutex_ for the debug UI. The metric list
    // is replaced at intervals: copying the pointer is cheap.
    std::shared_ptr<const std::vector<ui::DebugMetric>> debug_metrics_;
    std::shared_ptr<const macromc::MacroTerrainData> debug_macro_terrain_;

    // Unified input adapter. The frame thread consumes view deltas and player
    // input; gameplay receives PlayerIntent.
    std::unique_ptr<input::InputAdapter> input_;
    // Player input controller state (frame thread).
    input::GameplayInput player_input_;
    input::ActionMap action_map_ = input::ActionMap::CreateDefault();
    input::ActionState player_action_state_;

    // Frame -> gameplay action stream (typed SPSC). Carries action events only;
    // the local player's held state and pose never cross this queue.
    using PlayerActionQueue = mi::TLockFreeQueue<
        gameplay::PlayerActionEvents,
        mi::LockFreeQueueUserType::kOne,
        mi::LockFreeQueueUserType::kOne,
        256>;
    PlayerActionQueue player_actions_;
    // Action events not yet accepted by the queue. Kept (not dropped) so a
    // transient full queue cannot lose a press or accumulated scroll.
    gameplay::PlayerActionEvents unsent_actions_;
    // Gameplay-thread view of this tick's action events. No player pose.
    gameplay::PlayerActionEvents tick_player_actions_;
    bool intent_queue_full_warned_ = false;

    // Latest frame-sampled intent, applied to the local player by TickLocalPlayer.
    gameplay::PlayerIntent client_player_intent_;
    // Frame-thread client tick. Catches up a bounded number of steps so movement
    // keeps wall-clock speed when the render rate drops below 60 Hz.
    FixedStepAccumulator client_tick_accumulator_ {kFixedTickDt};

    // Menu placeholder state. Starts open (cursor free); Esc toggles.
    bool menu_open_ = false;

    // Fly-camera player. Frame thread only: view + movement are both owned and
    // integrated here; gameplay and render threads only read published snapshots.
    std::unique_ptr<gameplay::PlayerEntity> player_;
    float view_fov_y_rad_ = glm::radians(kDefaultViewFovYDegrees);
    float view_near_plane_ = 0.1f;
    float view_far_plane_ = 64000.0f;
    uint8_t lfc_root_level_ = 11;
    mutable std::mutex stream_position_mutex_;
    glm::dvec3 stream_position_ {};
    // The player's view direction, published with the position.
    glm::vec3 stream_view_forward_ {0.0f, 0.0f, -1.0f};
    // The crosshair pick of the last gameplay tick. Written by the gameplay
    // thread and read by commands from any thread.
    mutable std::mutex pick_mutex_;
    PlayerPickSnapshot pick_snapshot_ {};

    // Cross-thread command channels. main_to_gameplay is drained at the start
    // of every TickGameplay (gameplay thread, or main in bypass);
    // gameplay_to_main is drained once per main-loop frame.
    ThreadCommandQueue main_to_gameplay_;
    ThreadCommandQueue gameplay_to_main_;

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
    // Copies resident chunks for the workers that read them (mesh tasks, LFC
    // units). Gameplay thread only; see StageS1b_ChunkReads.
    mi::TRef<ChunkReadStage> chunk_reads_;
    mi::TRef<ChunkMeshingContext> meshing_context_;
    // The streaming driver: envelope maintenance, graceful unload, worldgen
    // harvest, dirty-set production. Extracted out so it can be driven headless
    // (tests) or from a console command without depending on the renderer.
    mi::TRef<ChunkStreamer> streamer_;
    // World save: owns macro terrain + exact/LOD chunk persistence for this
    // world. Opened at init; the terrain worldgen and LFC service borrow it.
    ChunkArchive archive_;
    std::unique_ptr<LFCGenerationService> lfc_service_;
    // CPU profiler (timers + counters + gauges). Installed as the global
    // profiler at init so worker threads (worldgen/mesh) can reach it via
    // Profiler::GetGlobal() / MI_PROF_* macros without holding a ref.
    mi::TRef<Profiler> profiler_;

    // --- Gameplay-owned mesh result pipeline ---
    // Dirty requests stay here until a worker task is actually dispatched, in
    // mesh_queue_ order (nearest to the camera first); mesh_requests_ is the
    // membership set that keeps a chunk in the queue at most once. Completed
    // results are flattened into self-contained commands and leave through
    // RenderCommandQueue, nearest first (upload_queue_). The render thread
    // never reads these containers or ChunkMeshingContext.
    std::unordered_set<ChunkCoord, ChunkCoordHash> mesh_requests_;
    macromc::StreamWorkQueue<ChunkCoord> mesh_queue_;
    std::unordered_set<ChunkCoord, ChunkCoordHash> meshes_in_flight_;
    std::unordered_map<ChunkCoord, RenderCommand, ChunkCoordHash> pending_uploads_;
    macromc::StreamWorkQueue<ChunkCoord> upload_queue_;
    // Camera of the last mesh-priority refresh (kStreamRefreshDistance cadence).
    glm::vec3 mesh_key_camera_ {0.0f};
    bool has_mesh_key_camera_ = false;
    // Chunk copies the last chunk read stage made.
    uint64_t chunk_snapshots_last_ = 0;
    // Chunk and position the current tick streams around. Written once per
    // tick by TickGameplay so S0 and S2 agree.
    ChunkCoord stream_chunk_ {};
    glm::vec3 stream_camera_ {0.0f};
    // Chunks whose grace unload happened (S0, from the streamer): their stale
    // gameplay-side results are dropped and a DestroyChunkMeshCmd is flushed at
    // the boundary to remove the renderer-side host record. Device residency
    // stays owned by the renderer; this only retires the host record.
    std::unordered_set<ChunkCoord, ChunkCoordHash> pending_removals_;

    // --- Block collision geometry ---
    // Static bodies built from the mesh results, for CPU ray queries (see
    // physics/voxel_physics_world.h). Gameplay thread only. A mesh result
    // harvested by S2 waits in pending_collision_ until S4 builds its shapes
    // within the tick's budget; collision_queue_ orders the chunks near-first.
    mi::TRef<VoxelPhysicsWorld> physics_;
    std::unordered_map<ChunkCoord, std::shared_ptr<const VoxelMeshJobResult>, ChunkCoordHash> pending_collision_;
    macromc::StreamWorkQueue<ChunkCoord> collision_queue_;

    // --- Block edits ---
    // The chunks edited in the current tick. Filled by EditBlock, emptied by
    // CommitBlockEdits at the end of S1. Gameplay thread only.
    std::unordered_set<ChunkCoord, ChunkCoordHash> tick_edited_chunks_;
    uint64_t block_edits_applied_ = 0;
    uint64_t block_edits_rejected_ = 0;
    uint64_t block_edit_commits_ = 0;
    uint64_t last_block_edit_tick_ = 0;
    std::string last_block_edit_;
    std::string last_block_edit_reject_;
    // The block the player places. The wheel steps through its list in S1.
    // Gameplay thread only.
    gameplay::HandSelector hand_;
    gameplay::DayNightCycle day_night_cycle_;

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
    macromc::MacroTerrainWorldgen terrain_worldgen_;  // initialized in InitWorldSubsystems
    bool terrain_spawn_resolved_ = false;             // one-shot spawn placement in S0
    // Set once the spawn pose is applied and the published stream position
    // reflects it. Streaming and stream_age_ms start on the first tick after.
    std::atomic<bool> spawn_applied_{false};
    bool stream_started_ = false;                     // gameplay thread
    std::chrono::steady_clock::time_point stream_start_time_ {};  // gameplay thread
    macromc::EmptyWorldgen empty_worldgen_;
    ChunkGeneratorFn terrain_gen_fn_;
    ProvisionalChunkGeneratorFn provisional_lod_gen_fn_;
    ChunkGeneratorFn empty_gen_fn_;

    // Game logic advances by exactly kFixedTickDt per tick. Physics uses
    // ComputePhysicsDeltaTime (up to two ticks). Split rates later if needed.
    static constexpr int kGameplayTicksPerSecond = 60;
    static constexpr double kFixedTickDt = 1.0 / static_cast<double>(kGameplayTicksPerSecond);
    // Upper bound on client ticks per rendered frame. Beyond this the surplus is
    // dropped and the local player slows, matching the world-tick policy.
    static constexpr int kMaxClientTicksPerFrame = 10;
    // Physics step for the current tick (set by TickGameplay).
    float physics_delta_time_ = static_cast<float>(kFixedTickDt);

    // World-tick accumulator (bypass loop only; the gameplay thread paces
    // against wall-clock deadlines).
    FixedStepAccumulator world_tick_accumulator_ {kFixedTickDt};

    std::atomic<uint64_t> render_frame_count_{0};

    // Render-thread remote debugging. Suspension skips scene rendering while
    // command polling and RHI frame advancement continue.
    std::unique_ptr<MacroMCZmqServer> zmq_server_;
    bool zmq_initialized_ = false;
    std::atomic<bool> render_suspended_{false};
    std::atomic<bool> one_frame_rendering_requested_{false};
    std::atomic<bool> debug_shader_reload_requested_{false};
    std::atomic<uint32_t> debug_step_frames_remaining_{0};
    ui::LogBuffer remote_logs_;
    std::vector<mi::AppZmqRDGNamedResourceMeta> rdg_named_resource_cache_;
    std::vector<mi::AppZmqExportedRenderResult> exported_render_results_;
    struct PendingRDGExportKeeper {
        std::string out_name;
        mi::TRef<mi::RDGResource> resource;
        bool is_buffer = false;
    };
    std::vector<PendingRDGExportKeeper> pending_rdg_export_keepers_;
    mi::TRef<mi::RDGTexture> tonemapped_color_export_;
    mi::TRef<mi::RDGTexture> suspended_scene_color_;
};

// Register MacroMC console commands into the global mi::CommandRegistry.
// Call once after the profiler is created.
void RegisterMacroMCCommands(MacroMCApp& app);

// Entry point used by main().
void RunMacroMC(std::unique_ptr<mi::MIInfraInterface> infra, const MacroMCStartConfig& cfg);

MACROMC_NAMESPACE_END
