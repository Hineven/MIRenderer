/*
 * Created: 2026/06/17
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "macromc_app.h"
#include "macromc/frame_pacer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <utility>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "core/thr.h"
#include "core/task.h"
#include "core/util/command_line.h"
#include "renderer/mi_renderer.h"
#include "renderer/mi_resource_allocator.h"
#include "renderer/mi_scene.h"
#include "renderer/mi_renderer_view.h"
#include "renderer/mi_renderer_export.h"
#include "renderer/mi_cvar.h"
#include "rdg/rdg_pool.h"
#include "rdg/rdg_shader.h"
#include "rhi/rhi.h"
#include "rhi/vk/vk_export.h"

#include "world/chunk_coord.h"
#include "world/shell_data.h"

#include "gigavoxel_bridge/gigavoxel_bridge.h"

#include "ui/console_panel.h"
#include "ui/status_panel.h"

#include <renderer/mi_giga_voxel.h>
#include <renderer/mi_texture.h>
#include <core/pixel_format.h>

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>
#include <vulkan/vulkan.h>

MACROMC_NAMESPACE_BEGIN

// The app layer lives on top of the `mi` renderer/RHI/RDG stack; pull those
// names in directly (mirrors ViewerApp, which compiles inside MI_NAMESPACE).
using namespace mi;

namespace {

// Physics step policy: false = up to 2x tick time, true = strictly 1x.
CVar<bool> CVar_PhysicsStrictTick(
    "r.physics.strict_tick",
    "Clamp the physics step to one game tick (default: up to two)",
    false);

// Target rate for the frame loops: the window monitor's refresh rate.
// FramePacer itself is platform-agnostic. Falls back to 60 Hz.
int ResolveFrameRateHz(GLFWwindow* window) {
    GLFWmonitor* monitor = window ? glfwGetWindowMonitor(window) : nullptr;
    if (!monitor) monitor = glfwGetPrimaryMonitor();
    if (const GLFWvidmode* mode = monitor ? glfwGetVideoMode(monitor) : nullptr) {
        if (mode->refreshRate > 0) return mode->refreshRate;
    }
    return 60;
}

// Spawn pose for the bring-up player: above sea level (500m) so the fly camera
// never starts underwater while the macro terrain is still generating. The
// terrain-aware spawn replaces it in S0 once the macro data is published.
constexpr glm::dvec3 kInitialPlayerPosition {0.0, 600.0, 0.0};

// ActionState -> PlayerIntent. This is the single translation point; gameplay
// libraries receive action events, never physical input or held state.
gameplay::PlayerIntent PlayerIntentFromActions(const input::ActionState& actions) {
    gameplay::PlayerIntent intent;
    intent.held.move = actions.GetAxis(input::GameplayAction::kMove);
    intent.held.vertical =
        (actions.IsDown(input::GameplayAction::kJump) ? 1.0f : 0.0f) -
        (actions.IsDown(input::GameplayAction::kSneak) ? 1.0f : 0.0f);
    intent.held.sprint = actions.IsDown(input::GameplayAction::kSprint);
    intent.actions.jump_pressed = actions.WasPressed(input::GameplayAction::kJump);
    intent.actions.jump_released = actions.WasReleased(input::GameplayAction::kJump);
    intent.actions.attack_pressed = actions.WasPressed(input::GameplayAction::kAttack);
    intent.actions.attack_released = actions.WasReleased(input::GameplayAction::kAttack);
    intent.actions.use_pressed = actions.WasPressed(input::GameplayAction::kUse);
    intent.actions.use_released = actions.WasReleased(input::GameplayAction::kUse);
    return intent;
}

// ---- GigaVoxel bridge helpers ----------------------------------------------
// VoxelVertex -> GigaVoxelVertex flattening and the placeholder atlas live in
// macromc_gigavoxel_bridge (shared with 3d_viewer).

} // namespace

// =============================================================================
// Lifecycle entry point.
// =============================================================================
void RunMacroMC(std::unique_ptr<MIInfraInterface> infra, const MacroMCStartConfig& cfg) {
    MacroMCApp app;
    app.Initialize(std::move(infra), cfg);
    app.Run();
    RHI::Get().WaitForIdle();
    app.Destroy();
}

// =============================================================================
// Helpers — RHI / window / task system / renderer init.
// These are a trimmed mirror of ViewerApp::Initialize, with ImGui/ZMQ/NGX/DLSS
// stripped out. The macromc app is about the tick structure, not the renderer.
// =============================================================================
void MacroMCApp::StartWindow(const MacroMCStartConfig& cfg) {
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);
    window_ = glfwCreateWindow(
        static_cast<int>(cfg.window_width),
        static_cast<int>(cfg.window_height),
        cfg.window_name.c_str(), nullptr, nullptr);
    if (!window_) {
        throw std::runtime_error("MacroMC: failed to create GLFW window");
    }
}

void MacroMCApp::InitRHI() {
    std::vector<const char*> inst_extensions;
    uint32_t ext_count = 0;
    auto glfw_exts = glfwGetRequiredInstanceExtensions(&ext_count);
    for (uint32_t i = 0; i < ext_count; ++i) inst_extensions.push_back(glfw_exts[i]);

    VulkanRHICreateInfo info {};
    info.extra_instance_extension_count = static_cast<uint32_t>(inst_extensions.size());
    info.extra_instance_extensions = inst_extensions.data();
    info.extra_device_extension_count = 0;
    info.extra_device_extensions = nullptr;
    RHI::InitializeSingleton(RHIType::kVulkan, &info);
    RHI::Get().ResetPipelineCache(4 * 1024 * 1024);
}

void MacroMCApp::InitTaskSystem() {
    auto limits = GetInfra().GetResourceLimits();
    int hpt = std::max(limits.max_high_performance_thread_count - 2, 0);
    if (hpt < 1) hpt = 1;
    TaskGraph::InitializeSingleton(0, hpt);
}

void MacroMCApp::InitRenderer() {
    pool_ = RDGResourcePool::Create();
    resource_allocator_ = Create<DeviceBindlessResourceAllocator>();
    scene_ = std::make_unique<Scene>();
    view_ = std::make_unique<RendererView>();
    view_->scene_ = scene_.get();
    Renderer::Get().Init(resource_allocator_.Raw(), pool_.Raw());
}

void MacroMCApp::InitWorldSubsystems() {
    // Block registry (global singleton).
    block_registry_ = &GetGlobalBlockRegistry();
    block_registry_->RegisterBuiltinBlocks();

    // Macro terrain: async generation (or binary cache load) on the TaskGraph.
    // Chunk workers block on the readiness gate until the data is published;
    // S0 resolves the terrain-aware spawn once it lands.
    {
        macromc::MacroTerrainConfig terrain_config;
        terrain_config.seed = 12345;
        terrain_worldgen_.Initialize(terrain_config, "cache/macro_terrain_12345.bin");
    }

    // WorldData owns the chunk data; ChunkRegistry only tracks state. Create the
    // primary terrain shell now — generated chunks land in it via the install
    // sink wired below.
    world_data_ = Create<WorldData>();
    {
        auto terrain_shell = world_data_->CreateShell(ShellCategory::kTerrain);
        primary_terrain_shell_ = terrain_shell ? terrain_shell->GetId() : kInvalidShellId;
    }

    chunk_registry_ = Create<ChunkRegistry>();
    event_bus_ = Create<EventBus>();
    meshing_context_ = ChunkMeshingContext::Create(*block_registry_);

    // Profiler: owned here as a TRef, but installed as the process-wide global
    // so worker threads (worldgen/mesh, which can't hold a ref) reach it via
    // Profiler::GetGlobal() / MI_PROF_* macros.
    profiler_ = Profiler::Create();
    Profiler::SetGlobal(profiler_.Raw());

    // Wire the streaming driver. It owns envelope/grace/dirty-set state and
    // drives the registry + meshing context from S0; the app feeds it the
    // camera chunk each tick (see StageS0/StageS2).
    streamer_ = ChunkStreamer::Create();
    streamer_->SetRegistry(chunk_registry_.Raw());
    streamer_->SetMeshingContext(meshing_context_.Raw());

    // Wire worldgens into the registry. Each ChunkGeneratorFn adapts the
    // Worldgen::GenerateChunk(shell, coord, data) virtual down to the 2-arg
    // (coord, data) signature the registry's worker calls. The shell arg is
    // nullptr: current generators (macro terrain, empty) ignore it. It exists
    // for future structure-placement generators that need shell context.
    // The fn objects are stored as app members (stable addresses); the registry
    // only holds non-owning pointers to them.
    macromc::WorldShellData* null_shell = nullptr;
    terrain_gen_fn_ = [gen = &terrain_worldgen_, null_shell](
                          const ChunkCoord& coord, ChunkData* out_data) {
        gen->GenerateChunk(null_shell, coord, out_data);
    };
    empty_gen_fn_ = [gen = &empty_worldgen_, null_shell](
                        const ChunkCoord& coord, ChunkData* out_data) {
        gen->GenerateChunk(null_shell, coord, out_data);
    };
    chunk_registry_->RegisterGenerator(ShellCategory::kTerrain, &terrain_gen_fn_);
    chunk_registry_->RegisterGenerator(ShellCategory::kEmpty, &empty_gen_fn_);

    // Wire the ownership sinks. The registry does not own chunk data — it hands
    // the freshly generated owning TRef to the install sink (which stores it in
    // the terrain shell) and keeps the returned non-owning pointer for state
    // queries. The remove sink drops the owning TRef on unload. All generated
    // chunks go to the primary terrain shell for now; structure/empty shells
    // will get their own routing later.
    chunk_registry_->SetChunkInstallSink(
        [this](const ChunkCoord& coord, ShellCategory /*category*/, mi::TRef<ChunkData> chunk) -> ChunkData* {
            if (primary_terrain_shell_ == kInvalidShellId || !world_data_) return nullptr;
            auto shell = world_data_->GetShell(primary_terrain_shell_);
            if (!shell) return nullptr;
            ChunkData* raw = chunk.Raw();
            shell->SetChunk(coord, std::move(chunk));
            return raw;
        });
    chunk_registry_->SetChunkRemoveSink(
        [this](const ChunkCoord& coord) {
            if (primary_terrain_shell_ == kInvalidShellId || !world_data_) return;
            auto shell = world_data_->GetShell(primary_terrain_shell_);
            if (shell) shell->RemoveChunk(coord);
        });

    // Set the global block atlas (shared by all GigaVoxel assets). Placeholder
    // for now; real atlas baking lands later.
    GigaVoxel::SetGlobalAtlas(BuildPlaceholderAtlas());

    // Create the game-side shell handle for the terrain shell and request its
    // render-side asset. The handle pushes commands into the render queue.
    if (primary_terrain_shell_ != kInvalidShellId && render_ctx_) {
        shell_handles_.emplace(
            std::piecewise_construct,
            std::forward_as_tuple(primary_terrain_shell_),
            std::forward_as_tuple(primary_terrain_shell_, &render_ctx_->Queue()));
        auto it = shell_handles_.find(primary_terrain_shell_);
        if (it != shell_handles_.end()) {
            it->second.Create(ShellCategory::kTerrain);
        }
    }
}

// =============================================================================
// Initialize
// =============================================================================
void MacroMCApp::Initialize(std::unique_ptr<MIInfraInterface> infra, const MacroMCStartConfig& cfg) {
    TransferInfra(std::move(infra));
    GetInfra().Init();

    SetCurrentThreadType(ThreadType::kRenderThread);
    InitializePlatformMainThreadContext();

    glfwInit();
    InitRHI();
    InitTaskSystem();

    RDGShaderLibrary::Get().Init();

    StartWindow(cfg);

    // Unified input. Installed before the UI backend (ImGui chains onto our
    // GLFW callbacks); the adapter itself also chains whatever was installed
    // before it, so either init order is safe.
    input_ = std::make_unique<input::InputAdapter>();
    if (!input_->Initialize(window_)) {
        MI_WARN("MacroMC: failed to initialize the input adapter; continuing without input.");
        input_.reset();
    }

    // Swapchain.
    VkSurfaceKHR surface {};
    auto& rhi = RHI::Get();
    auto handles = static_cast<const VulkanRHIHandles*>(rhi.GetUnderlyingGraphicsAPIHandles());
    if (glfwCreateWindowSurface(handles->instance, window_, nullptr, &surface) != VK_SUCCESS) {
        throw std::runtime_error("MacroMC: failed to create window surface");
    }
    rhi.InitializeSwapChain(&surface, cfg.window_width, cfg.window_height);

    InitRenderer();

    view_->film_width_ = cfg.window_width;
    view_->film_height_ = cfg.window_height;
    view_->camera_.fov_Y = view_fov_y_rad_;
    view_->camera_.near_plane = 0.1f;
    view_->camera_.far_plane = 1000.0f;

    // Fly-camera player. The initial orientation matches the old fixed camera
    // (looking down -Z at ~26.6 degrees). The camera itself is published after
    // the render context exists.
    player_ = std::make_unique<gameplay::PlayerEntity>(1);
    player_->SnapTo(kInitialPlayerPosition);
    player_->SetViewAngles(0.0f, glm::radians(-26.565f));
    scene_->CreateOnDevice();
    scene_->directional_light_.enabled = true;
    scene_->directional_light_.direction = glm::normalize(glm::vec3(-6.5f, -3.7f, 7.5f));
    scene_->directional_light_.color = glm::vec3(1.0f, 0.95f, 0.9f);
    scene_->directional_light_.intensity = 1.0f;

    // Wire the render-thread context. The render callback is bound to this app
    // and calls RenderFrame. bypass_render_thread_ comes from the
    // the MACROMC_BYPASS_RENDER_THREAD CMake define.
#ifdef MACROMC_BYPASS_RENDER_THREAD
    bypass_render_thread_ = true;
#else
    bypass_render_thread_ = false;
#endif
    render_ctx_ = std::make_unique<RenderThreadContext>();
    render_ctx_->Initialize(rhi, scene_.get(), [this] {
        RenderFrame();
    }, bypass_render_thread_);

    // Publish the initial view for the render thread and the streaming position
    // before any thread starts.
    PublishPlayerView();

    // Start in the menu: cursor free, player input disconnected.
    SetMenuOpen(true);

    InitWorldSubsystems();

    if (bypass_render_thread_) {
        ui_ = std::make_unique<ui::UiHost>();
        ui::UiConfig ui_config;
        ui_config.show_console = true;
        if (ui_->Initialize(window_, ui_config)) {
            auto* console = ui_->AddPanel<ui::ConsolePanel>();
            console->SetVisible(ui_config.show_console);
            auto* status = ui_->AddPanel<ui::StatusPanel>();
            status->SetProvider([this] { return MakeUiStatus(); });
        } else {
            MI_WARN("MacroMC: failed to initialize the UI; continuing without it.");
            ui_.reset();
        }
    } else {
        MI_WARN("MacroMC: UI is only enabled in bypass mode for now.");
    }

    RegisterMacroMCCommands(*this);

    // Keep the UI console and remote log RPC on the same infra stream. The
    // callback is installed after UiHost, which otherwise replaces it.
    GetInfra().SetLogCallback(
        [this](MIInfraLogType type, const std::string& message, const std::string& location) {
            ui::UiLogLevel level = ui::UiLogLevel::kInfo;
            if (type == MIInfraLogType::kWarning) level = ui::UiLogLevel::kWarning;
            if (type == MIInfraLogType::kError) level = ui::UiLogLevel::kError;
            remote_logs_.Push(level, message, location);
            if (ui_) ui_->Logs().Push(level, message, location);
        }
    );
    MacroMCZmqServer::Config zmq_config;
    zmq_config.bind_endpoint = cfg.zmq_endpoint;
    zmq_config.enable = cfg.zmq_enable;
    zmq_server_ = std::make_unique<MacroMCZmqServer>(this, zmq_config);
    zmq_server_->Initialize();

    if (!cfg.startup_command.empty()) {
        MI_INFO("MacroMC: executing startup command: {}", cfg.startup_command);
        if (ui_) {
            ui_->ExecuteCommand(cfg.startup_command);
        } else {
            // No console in the split model: run the command through the
            // registry directly so headless/automated startup stays usable.
            auto match = mi::CommandRegistry::Get().Match(cfg.startup_command);
            if (!match) {
                MI_WARN("MacroMC: startup command matched no registered command.");
            } else {
                const auto result = match->command->Execute(*match);
                if (!result.message.empty()) {
                    MI_LOG(MIInfraLogType::kInfo, "{}", result.message);
                }
            }
        }
    }

    MI_LOG(MIInfraLogType::kInfo, "MacroMC initialization complete.");
}

// =============================================================================
// Destroy
// =============================================================================
void MacroMCApp::Destroy() {
    auto& rhi = RHI::Get();
    // Signal gameplay/render threads to stop and join them BEFORE tearing down
    // any subsystem they touch (registry/streamer/profiler/RHI).
    stop_requested_.store(true);
    if (gameplay_thread_.joinable()) gameplay_thread_.join();
    if (render_ctx_) render_ctx_->Stop();

    zmq_server_.reset();
    GetInfra().SetLogCallback({});

    rhi.WaitForIdle();

    // Workers capture the app's worldgen and mesher by pointer. Keep those
    // objects and the global profiler alive until every task has finished.
    if (chunk_registry_) chunk_registry_->CancelAndWaitAll();
    if (meshing_context_) meshing_context_->CancelAndWaitAll();

    streamer_ = nullptr;  // release first: it holds raw ptrs to the below.
    Profiler::SetGlobal(nullptr);  // workers must not reach a dangling profiler.
    profiler_ = nullptr;
    shell_handles_.clear();    // drops game-side handles (commands already flushed)
    pending_uploads_.clear();   // drop shared_ptr refs before meshing context goes
    pending_removals_.clear();
    meshes_in_flight_.clear();
    meshing_context_ = nullptr;
    event_bus_ = nullptr;
    chunk_registry_ = nullptr;  // drops non-owning ChunkData* refs
    world_data_ = nullptr;      // releases the owning TRef<ChunkData> storage

    // Input adapter first: unhook it before the window/UI go away. Its GLFW
    // thunks stay installed but become no-ops once the instance is removed.
    if (input_) {
        input_->Shutdown();
        input_.reset();
    }

    // Must run while the RHI is still alive (font atlas, log callback).
    if (ui_) {
        ui_->Shutdown();
        ui_.reset();
    }

    // The shell registry owns GigaVoxel instances, which are scene renderables.
    // Drop them (and the RHI sync point) while the scene is still alive, so the
    // instances can be queued for delayed destruction.
    render_ctx_.reset();

    view_.reset();
    if (scene_) scene_->ForceFlushDelayedDestruction();
    scene_.reset();

    Renderer::DestroySingleton();

    pool_.SafeRelease();
    if (resource_allocator_) resource_allocator_->ForceFlushDelayedDestruction();
    resource_allocator_.SafeRelease();

    RDGShaderLibrary::Get().Deinit();
    TaskGraph::DestroySingleton();
    RHI::DestroySingleton();

    DestroyPlatformMainThreadContext();
    SetCurrentThreadType(ThreadType::kUnknown);

    if (window_) {
        glfwDestroyWindow(window_);
        window_ = nullptr;
    }
    glfwTerminate();
    GetInfra().Shutdown();
    mi::DestroyInfra();
}

// =============================================================================
// Tick stages (TICK_PACING contract).
// =============================================================================
float MacroMCApp::ComputePhysicsDeltaTime(double elapsed_seconds) const {
    const double max_multiplier = CVar_PhysicsStrictTick.Get() ? 1.0 : 2.0;
    return static_cast<float>(std::clamp(
        elapsed_seconds, kFixedTickDt, kFixedTickDt * max_multiplier));
}

void MacroMCApp::TickGameplay(float physics_dt) {
    physics_delta_time_ = physics_dt;
    // Action events from the frame thread. The local player's movement is
    // integrated on the frame thread; gameplay only consumes actions.
    DrainPlayerActions();
    // Commands posted from the main thread run at the start of the tick, before
    // the stages observe the world. In bypass this drains on the same thread.
    main_to_gameplay_.Drain();
    ++tick_index_;
    // Time the whole gameplay tick. Individual stages also self-time.
    auto tick_scope = profiler_ ? profiler_->Scope("tick.total") : Profiler::ScopeHandle{};

    StageS0_Registry();
    StageS1_Simulation();
    StageS2_Derivation();
    StageBoundary();   // transfer completed meshes to the render command queue
    uint32_t dump_delay = debug_dump_delay_ticks_.load(std::memory_order_acquire);
    if (dump_delay > 0 &&
        debug_dump_delay_ticks_.compare_exchange_strong(dump_delay, dump_delay - 1,
                                                        std::memory_order_acq_rel) &&
        dump_delay == 1) {
        RequestDebugDump();
    }
    if (debug_dump_requested_.exchange(false, std::memory_order_acq_rel)) {
        DumpGameplayDebugInfo();
    }
    StageS4_LoosePhysics();

    // Frame-end profiler merge point. All workers are idle now, so it's safe
    // to fold their accumulators into the global aggregated map.
    if (profiler_) {
        if (chunk_registry_) {
            MI_PROF_GAUGE(registry_entry_count, chunk_registry_->GetEntryCount());
        }
        if (streamer_) {
            MI_PROF_GAUGE(streamer_envelope_size, streamer_->GetEnvelopeSize());
            MI_PROF_GAUGE(streamer_pending_unloads, streamer_->GetPendingUnloadCount());
            MI_PROF_GAUGE(streamer_dirty_set, streamer_->GetDirtySetSize());
        }
        MI_PROF_GAUGE(meshes_in_flight, meshes_in_flight_.size());
        MI_PROF_GAUGE(pending_uploads, pending_uploads_.size());
        profiler_->MergeFrame();
    }
}

void MacroMCApp::StageS0_Registry() {
    auto stage_scope = profiler_ ? profiler_->Scope("stage.S0_registry") : Profiler::ScopeHandle{};
    // Sync-gate A happens conceptually before S1: after this returns, the
    // chunk set + active set is stable for the tick.
    if (!chunk_registry_ || !streamer_) return;

    // One-shot terrain-aware spawn: place the player on a gentle land column
    // near the origin as soon as the macro terrain is published. Until then the
    // player hovers at the fallback pose above sea level.
    //
    // Streaming is gated on macro readiness: chunk workers block in
    // MacroTerrainWorldgen::WaitReady, and if they were launched while the macro
    // task still needs TaskGraph threads for its parallel row passes, the two
    // would starve each other. Holding the streamer until the data is published
    // keeps the pool free for generation.
    if (!terrain_spawn_resolved_) {
        auto macro = terrain_worldgen_.TryGetMacroData();
        if (!macro) return;
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
        if (macro->FindSpawn(0.0f, 0.0f, 50000.0f, sx, sy, sz)) {
            player_->SnapTo(glm::dvec3(sx, sy, sz));
        }
        terrain_spawn_resolved_ = true;
    }

    // Compute the player chunk and drive the streamer. The streamer does
    // envelope diff, graceful unload, worldgen harvest, and dirty-set
    // production — everything that does not depend on the renderer. The
    // position comes from the frame thread's published snapshot, not from the
    // render camera (S0 must not touch render/view state).
    ChunkCoord cam_chunk{};
    {
        glm::ivec3 cam_block = glm::ivec3(glm::floor(GetStreamPosition()));
        cam_chunk = BlockWorldToChunkCoord(cam_block);
    }
    streamer_->Tick(cam_chunk);

    // A visual exit (including visual -> mesh-only halo) or a completed grace
    // unload retires the renderer host record and stale gameplay results. Full
    // registry teardown still belongs only to the grace path in ChunkStreamer.
    if (auto unloaded = streamer_->ConsumeUnloadedChunks(); !unloaded.empty()) {
        for (const auto& coord : unloaded) {
            mesh_requests_.erase(coord);
            meshes_in_flight_.erase(coord);
            pending_uploads_.erase(coord);
            pending_removals_.insert(coord);
        }
    }

    // Drop region inboxes whose region has no resident chunk anymore, so the
    // EventBus doesn't accumulate inboxes forever as the player explores. This
    // is an EventBus concern (not the streamer's), so it stays in the app's S0.
    // Runs on the already-drained previous-tick state (last S1 DrainAll flushed
    // it), so no live events are lost. See EventBus::GC.
    if (event_bus_) {
        auto live_regions = chunk_registry_->GetResidentRegions();
        event_bus_->GC(live_regions);
    }
}

void MacroMCApp::StageS1_Simulation() {
    auto stage_scope = profiler_ ? profiler_->Scope("stage.S1_simulation") : Profiler::ScopeHandle{};
    // Gameplay effects from this tick's action events (tick_player_actions_).
    // The local player's pose is frame-thread-owned; never integrate movement
    // here.
    // Checkerboard gameplay tick. Drains events from the bus at start, emits
    // new events during the tick. Stub for now.
    if (event_bus_) {
        (void)event_bus_->DrainAll();  // TODO: dispatch to active chunks.
    }
}

void MacroMCApp::StageS2_Derivation() {
    auto stage_scope = profiler_ ? profiler_->Scope("stage.S2_derivation") : Profiler::ScopeHandle{};
    if (!chunk_registry_ || !meshing_context_ || !streamer_) return;

    // Keep dirty requests until dispatch succeeds. A chunk can become dirty
    // again while its previous mesh is running; that newer request must survive
    // completion of the old task so the final voxel state is eventually meshed.
    auto dirty = streamer_->ConsumeDirtySet();
    mesh_requests_.insert(dirty.begin(), dirty.end());

    // Result bookkeeping is gameplay-thread-only. Once GetResult returns, the
    // worker no longer writes the result and it can be flattened into a command.
    for (auto it = meshes_in_flight_.begin(); it != meshes_in_flight_.end();) {
        const ChunkCoord coord = *it;
        if (!chunk_registry_->Find(coord)) {
            mesh_requests_.erase(coord);
            it = meshes_in_flight_.erase(it);
            continue;
        }
        auto result = meshing_context_->GetResult(coord);
        if (!result) {
            ++it;
            continue;
        }

        auto flat = FlattenChunkMesh(result);
        UploadChunkMeshCmd cmd;
        cmd.shell = primary_terrain_shell_;
        cmd.coord = coord;
        cmd.subchunk_vertex_offsets = std::move(flat.subchunk_vertex_offsets);
        cmd.subchunk_index_offsets = std::move(flat.subchunk_index_offsets);
        cmd.subchunk_metadata = std::move(flat.subchunk_metadata);
        cmd.vertices = std::move(flat.vertices);
        cmd.indices = std::move(flat.indices);
        cmd.triangle_materials = std::move(flat.triangle_materials);
        // Empty meshes are commands too: they replace stale geometry in the
        // renderer when a remesh removes every visible face.
        pending_uploads_[coord] = RenderCommand(std::move(cmd));
        it = meshes_in_flight_.erase(it);
    }

    ChunkCoord cam_chunk;
    {
        glm::ivec3 cam_block = glm::ivec3(glm::floor(GetStreamPosition()));
        cam_chunk = BlockWorldToChunkCoord(cam_block);
    }

    // Keep mesh tasks bounded alongside the streamer's worldgen budget. Requests
    // left in mesh_requests_ are retried by later ticks after results are harvested.
    constexpr size_t kMaxMeshesInFlight = 2048;

    // Register each ready chunk before requesting its mesh. RequestMesh rejects
    // an incomplete six-face neighborhood, leaving the request queued until the
    // missing neighbors become ready in this or a later tick.
    for (auto it = mesh_requests_.begin(); it != mesh_requests_.end();) {
        if (meshes_in_flight_.size() >= kMaxMeshesInFlight) break;
        const ChunkCoord coord = *it;
        if (!chunk_registry_->Find(coord)) {
            it = mesh_requests_.erase(it);
            continue;
        }
        if (meshes_in_flight_.contains(coord)) {
            ++it;
            continue;
        }

        mi::TRef<ChunkData> chunk;
        if (world_data_ && primary_terrain_shell_ != kInvalidShellId) {
            auto shell = world_data_->GetShell(primary_terrain_shell_);
            if (shell) chunk = shell->GetChunk(coord);
        }
        if (!chunk) {
            it = mesh_requests_.erase(it);
            continue;
        }

        meshing_context_->RegisterChunk(coord, chunk);
        if (streamer_->IsMeshHalo(coord)) {
            it = mesh_requests_.erase(it);
            continue;
        }
        if (meshing_context_->RequestMesh(coord, cam_chunk)) {
            // A completed command from an older revision is superseded now.
            pending_uploads_.erase(coord);
            meshes_in_flight_.insert(coord);
            it = mesh_requests_.erase(it);
        } else {
            ++it;
        }
    }
}

void MacroMCApp::StageBoundary() {
    auto stage_scope = profiler_ ? profiler_->Scope("stage.boundary") : Profiler::ScopeHandle{};
    if (primary_terrain_shell_ == kInvalidShellId) return;
    auto shell_it = shell_handles_.find(primary_terrain_shell_);
    if (shell_it == shell_handles_.end()) return;

    // The queue takes ownership only on a successful push. A full queue leaves
    // both the current command and the remaining commands intact for next tick.
    // Removals flush independently of uploads: an empty pending_uploads_ must
    // not skip the destroy commands queued by this tick's grace unloads.
    constexpr size_t kMaxCommandsPerTick = 32;
    size_t commands_this_tick = 0;
    for (auto it = pending_removals_.begin(); it != pending_removals_.end();) {
        if (commands_this_tick >= kMaxCommandsPerTick) break;
        if (!shell_it->second.DestroyChunk(*it)) break;
        it = pending_removals_.erase(it);
        ++commands_this_tick;
    }
    for (auto it = pending_uploads_.begin(); it != pending_uploads_.end();) {
        if (commands_this_tick >= kMaxCommandsPerTick) break;
        if (!shell_it->second.UploadChunk(it->second)) break;
        it = pending_uploads_.erase(it);
        ++commands_this_tick;
    }
}

void MacroMCApp::StageS4_LoosePhysics() {
    auto stage_scope = profiler_ ? profiler_->Scope("stage.S4_loose_physics") : Profiler::ScopeHandle{};
    // Loose physics advances by physics_delta_time_ ([T, 2T]).
    // Reads committed VoxelShape/body snapshot. Emits physics events back into
    // the bus for next tick's S1. Stub.
}

void MacroMCApp::RenderFrame() {
    if (!view_ || !scene_ || !render_ctx_) return;
    ++render_frame_count_;

    const RenderCameraSnapshot snap = render_ctx_->GetView();
    view_->camera_.position = snap.position;
    view_->camera_.direction = snap.forward;
    view_->camera_.up = snap.up;
    view_->camera_.fov_Y = snap.fov_y_rad;

    std::vector<std::string> frame_export_requests;
    if (zmq_server_) frame_export_requests = zmq_server_->PollEvents();
    if (zmq_server_ && zmq_server_->ConsumeReloadShadersRequest()) {
        RHI::Get().WaitForIdle();
        RDGShaderLibrary::Get().RecompileUpdatedCachedShaders();
        std::vector<AppZmqServer::ShaderReloadError> errors;
        for (const auto& info : RDGShaderLibrary::Get().GetLastCompileErrors()) {
            errors.push_back({info.shader_name, info.source_location, info.error_message});
        }
        const bool reload_ok = errors.empty();
        zmq_server_->ReplyReloadShaders(reload_ok, std::move(errors));
    }
    const bool should_render_scene = !render_suspended_.load(std::memory_order_acquire)
        || one_frame_rendering_requested_.exchange(false, std::memory_order_acq_rel);

    RenderGraphBuilder builder;
    auto backbuffer = builder.Import(RHI::Get().GetBackBuffer());
    builder.AddPass("ClearBackBuffer", RDGPassType::kGeneric, {}, {}, {}, {},
        [bf = backbuffer]([[maybe_unused]] RDGPass* pass, RHICommandQueueGraphics& queue) {
            queue.ClearTexture(bf->GetRHI(), {0, 0, 0, 1});
        })->AddTextureH(backbuffer, RDGTextureUsageType::kTransferWrite);

    TRef<RendererExports> exports;
    if (should_render_scene) exports = Renderer::Get().Render(view_.get(), builder);

    auto find_binding = [](const std::string& name) -> const AppZmqExportBinding* {
        for (const auto& binding : GetMacroMCFrameExportBindings()) {
            if (name == binding.name) return &binding;
        }
        return nullptr;
    };

    bool any_export_requests_pending = false;
    tonemapped_color_export_ = {};
    if (exports && !frame_export_requests.empty()) {
        const bool wants_color = std::ranges::any_of(frame_export_requests, [](const std::string& name) {
            return name == "color";
        });
        if (wants_color) {
            if (auto* radiance = exports->GetTexture("radiance")) {
                tonemapped_color_export_ = builder.CreateTexture2D(
                    view_->film_width_, view_->film_height_, PixelFormatType::kB8G8R8A8_SRGB,
                    RHITextureUsageFlagBits::kRenderTarget | RHITextureUsageFlagBits::kShaderResource
                        | RHITextureUsageFlagBits::kTransfer
                );
                tonemapped_color_export_->SetName("MacroMCTonemappedColorExport");
                tonemapped_color_export_->SetExport();
                PostProcessingFlags flags = PostProcessingFlagBits::eNone;
                if (auto* taa = CVarRegistry::GetInstance().GetCVar<bool>("r.postprocessing.enable_taa");
                    taa && taa->Get()) {
                    flags = flags | PostProcessingFlagBits::eEnableTAA;
                }
                auto& renderer = Renderer::Get();
                renderer.DrawTextureToOutput(
                    view_.get(), builder, radiance, Renderer::DrawToOutputMappingType::eRadianceToSRGB,
                    flags, tonemapped_color_export_.Raw(), RHILoadOpType::kClear
                );
                renderer.DrawTextureToOutput(
                    view_.get(), builder, view_->overlay_.Raw(),
                    Renderer::DrawToOutputMappingType::eLinearToSRGB, PostProcessingFlagBits::eNone,
                    tonemapped_color_export_.Raw(), RHILoadOpType::kLoad
                );
            }
        }

        for (const auto& name : frame_export_requests) {
            if (name.rfind("rdg:", 0) == 0) continue;
            const auto* binding = find_binding(name);
            if (!binding) continue;
            if (binding->is_tonemapped) {
                if (tonemapped_color_export_) {
                    tonemapped_color_export_->SetExport();
                    any_export_requests_pending = true;
                }
            } else {
                any_export_requests_pending |= exports->RequestExport(binding->export_id);
            }
        }
    }

    if (should_render_scene) {
        rdg_named_resource_cache_.clear();
        for (const auto& info : builder.EnumerateNamedResources()) {
            AppZmqRDGNamedResourceMeta meta;
            meta.name = info.name;
            meta.is_buffer = info.is_buffer;
            if (info.is_buffer) {
                meta.size_bytes = static_cast<RDGBuffer*>(info.resource.Raw())->GetAllocationSize();
            } else {
                const auto desc = static_cast<RDGTexture*>(info.resource.Raw())->GetDesc();
                meta.format = desc.format;
                meta.width = desc.dimensions.width;
                meta.height = desc.dimensions.height;
                meta.depth = desc.dimensions.depth;
            }
            rdg_named_resource_cache_.push_back(std::move(meta));
        }
    }

    pending_rdg_export_keepers_.clear();
    for (const auto& name : frame_export_requests) {
        if (name.rfind("rdg:", 0) != 0) continue;
        const std::string rdg_name = name.substr(4);
        auto matches = builder.FindResourcesByName(rdg_name);
        if (matches.empty()) {
            pending_rdg_export_keepers_.push_back({name, {}, false});
            any_export_requests_pending = true;
            continue;
        }
        int occurrence = 0;
        for (auto& match : matches) {
            std::string out_name = name;
            if (occurrence > 0) out_name += "#" + std::to_string(occurrence + 1);
            ++occurrence;
            match.resource->SetExport();
            if (!match.is_buffer) {
                auto* texture = static_cast<RDGTexture*>(match.resource.Raw());
                if (!texture->IsAllocated()) texture->EnsureUsage(RHITextureUsageFlagBits::kTransferSrc);
            }
            pending_rdg_export_keepers_.push_back({std::move(out_name), match.resource, match.is_buffer});
            any_export_requests_pending = true;
        }
    }

    if (ui_) ui_->RenderTo(builder, backbuffer);
    auto graph = builder.Compile("MacroMCFrame");
    graph->Execute(pool_.Raw());

    if (any_export_requests_pending && exports) {
        RHI::Get().WaitForIdle();
        exported_render_results_.clear();
        std::vector<std::string> skipped_exports;
        for (const auto& name : frame_export_requests) {
            if (name.rfind("rdg:", 0) == 0) continue;
            const auto* binding = find_binding(name);
            RDGTexture* texture = nullptr;
            PixelFormatType format = PixelFormatType::kUnknown;
            if (binding && binding->is_tonemapped) {
                texture = tonemapped_color_export_.Raw();
                format = PixelFormatType::kB8G8R8A8_SRGB;
            } else if (binding) {
                texture = exports->GetTexture(binding->export_id);
                if (texture) format = texture->GetDesc().format;
            }
            AppZmqExportedRenderResult result;
            result.name = name;
            if (texture && ReadbackRDGTextureToBytes(
                texture, format, result.bytes, result.width, result.height, &result.depth)) {
                result.format = format;
                exported_render_results_.push_back(std::move(result));
            } else {
                skipped_exports.push_back(name);
            }
        }
        for (auto& keeper : pending_rdg_export_keepers_) {
            auto* resource = keeper.resource.Raw();
            if (!resource) {
                skipped_exports.push_back(keeper.out_name);
                continue;
            }
            AppZmqExportedRenderResult result;
            result.name = keeper.out_name;
            result.is_buffer = keeper.is_buffer;
            bool ok = false;
            if (keeper.is_buffer) {
                ok = ReadbackRDGBufferToBytes(static_cast<RDGBuffer*>(resource), result.bytes);
            } else {
                auto* texture = static_cast<RDGTexture*>(resource);
                result.format = texture->GetDesc().format;
                ok = ReadbackRDGTextureToBytes(
                    texture, result.format, result.bytes, result.width, result.height, &result.depth
                );
            }
            if (ok) exported_render_results_.push_back(std::move(result));
            else skipped_exports.push_back(keeper.out_name);
        }
        pending_rdg_export_keepers_.clear();
        if (zmq_server_) zmq_server_->ReplyExportedFrame(std::move(skipped_exports));
    } else if (!frame_export_requests.empty() && zmq_server_) {
        zmq_server_->ReplyExportedFrame(frame_export_requests);
    }
}

// =============================================================================
// Run — dispatches to single- or multi-threaded mode based on bypass flag.
// =============================================================================
void MacroMCApp::Run() {
    if (bypass_render_thread_) {
        RunSingleThreaded();
    } else {
        RunMultiThreaded();
    }
}

// -----------------------------------------------------------------------------
// Bypass mode: everything on the main thread, serially. glfw → gameplay tick
// (fixed timestep accumulator) → render TickRender (which does S3 + RenderFrame
// + AdvanceFrame). This is the debug-friendly path: no concurrency, all RHI
// asserts see the single thread as kRenderThread.
// -----------------------------------------------------------------------------
void MacroMCApp::RunSingleThreaded() {
    FramePacer pacer(ResolveFrameRateHz(window_));
    auto last_tick_wall = std::chrono::steady_clock::now() -
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(kFixedTickDt));
    while (!glfwWindowShouldClose(window_)) {
        const float frame_dt = pacer.BeginFrame();
        // Clear app-level key edges before GLFW fills them this frame.
        if (input_) input_->BeginFrame();
        glfwPollEvents();

        // Esc toggles the menu (cursor + player input).
        if (input_ && input_->WasKeyPressed(input::Key::kEscape)) {
            ToggleMenu();
        }

        // Input arbitration: any focused/hovered ImGui panel owns the keyboard
        // and mouse, so the gameplay tick must not see those events.
        if (input_) {
            const bool ui_owns_input = ui_ &&
                (ui_->WantCaptureKeyboard() ||
                 (!input_->IsMouseCaptured() && ui_->WantCaptureMouse()));
            input_->SetGameplayEnabled(!menu_open_ && !ui_owns_input);
        }

        if (ui_) {
            ui_frame_ms_ = pacer.GetLastWorkSeconds() * 1000.0f;
            const float fps = frame_dt > 0.0f ? 1.0f / frame_dt : 0.0f;
            ui_fps_ = ui_fps_ > 0.0f ? ui_fps_ * 0.9f + fps * 0.1f : fps;
            ui_->BeginFrame(frame_dt);
            ui_->TickPanels();
            ui_->DrawPanels();
            ui_->EndFrame();
        }

        // Player input controller: consumes this frame's input, applies look,
        // and publishes the intent for the client tick and the gameplay thread.
        UpdatePlayerInput();

        // Client-authoritative local player: fixed 60 Hz steps, bounded catch-up.
        const int client_steps =
            client_tick_accumulator_.Advance(frame_dt, kMaxClientTicksPerFrame);
        for (int i = 0; i < client_steps; ++i) {
            TickLocalPlayer();
        }

        // One fixed tick per frame at most. A slow frame runs one tick and the
        // game slows; whole-tick backlog is discarded (game time is tick-count
        // based).
        if (world_tick_accumulator_.Advance(frame_dt, 1) > 0) {
            const auto tick_now = std::chrono::steady_clock::now();
            const double elapsed =
                std::chrono::duration<double>(tick_now - last_tick_wall).count();
            last_tick_wall = tick_now;
            TickGameplay(ComputePhysicsDeltaTime(elapsed));
        }

        // Commands the gameplay side posted to the main thread (UI/overlay
        // updates, window requests). In bypass this runs on the same thread.
        gameplay_to_main_.Drain();

        // Publish the interpolated camera pose after the client tick and any
        // commands that may have teleported the player.
        PublishPlayerView();

        // Render side: drains the (inline-applied) command queue + paints +
        // advances the frame. In bypass this is all on the main thread.
        if (render_ctx_) render_ctx_->TickRender();

        pacer.EndFrame();
    }
}

// -----------------------------------------------------------------------------
// Multi-threaded mode: main thread only does glfw + input handoff. The gameplay
// thread (GameplayThreadLoop) runs fixed-TPS ticks; the render thread
// (RenderThreadContext::RenderThreadLoop) runs free-FPS rendering. They
// communicate solely through the render command queue.
// -----------------------------------------------------------------------------
void MacroMCApp::RunMultiThreaded() {
    // The main thread was marked kRenderThread during Initialize (RHI init needs
    // that identity). Now it hands the render identity to the real render thread
    // and becomes input/window-only — mark it kUnknown so any stray RHI call
    // from main surfaces immediately rather than silently passing IsRenderThread.
    mi::SetCurrentThreadType(mi::ThreadType::kUnknown);

    // Start the gameplay + render threads.
    gameplay_thread_ = std::thread([this] { GameplayThreadLoop(); });
    render_ctx_->Start();

    // Main loop: window events, input, and the frame-rate player controller.
    // The gameplay thread ticks the world; the render thread paints. The input
    // controller runs here and publishes its view every frame, so a slow
    // gameplay tick cannot freeze it.
    FramePacer pacer(ResolveFrameRateHz(window_));
    while (!glfwWindowShouldClose(window_)) {
        const float frame_dt = pacer.BeginFrame();
        if (input_) input_->BeginFrame();
        glfwPollEvents();

        // Esc toggles the menu (cursor + player input).
        if (input_ && input_->WasKeyPressed(input::Key::kEscape)) {
            ToggleMenu();
        }

        // Commands the gameplay thread posted to the main thread.
        gameplay_to_main_.Drain();

        UpdatePlayerInput();

        // Client-authoritative local player: fixed 60 Hz steps, bounded catch-up.
        // A slow render frame does not slow the player's movement.
        const int client_steps =
            client_tick_accumulator_.Advance(frame_dt, kMaxClientTicksPerFrame);
        for (int i = 0; i < client_steps; ++i) {
            TickLocalPlayer();
        }
        PublishPlayerView();

        pacer.EndFrame();
    }

    // Shutdown: signal threads, join, then Destroy() does the subsystem teardown.
    stop_requested_.store(true);
    if (gameplay_thread_.joinable()) gameplay_thread_.join();
    render_ctx_->Stop();
}

// -----------------------------------------------------------------------------
// Gameplay thread body: fixed-rate loop running TickGameplay. Never touches
// the RHI — all rendering intent flows through the command queue.
// -----------------------------------------------------------------------------
void MacroMCApp::GameplayThreadLoop() {
    mi::SetCurrentThreadType(mi::ThreadType::kGameplayThread);
    InitializePlatformBackgroundThreadContext_Worker();

    // One fixed tick per iteration. If a tick overruns, the next starts
    // immediately: the game runs slow, without skipping or catching up ticks.
    // Game logic advances by T per tick; physics gets the real elapsed time
    // clamped to [T, 2T] ([T, T] with r.physics.strict_tick).
    FramePacer pacer(kGameplayTicksPerSecond);
    while (!stop_requested_.load(std::memory_order_relaxed)) {
        const float elapsed = pacer.BeginFrame();
        TickGameplay(ComputePhysicsDeltaTime(elapsed));
        pacer.EndFrame();
    }

    mi::SetCurrentThreadType(mi::ThreadType::kUnknown);
}

void MacroMCApp::UpdatePlayerInput() {
    if (!input_) return;

    // Raw input is consumed here, once per frame.
    player_input_ = input_->ConsumeGameplay();
    player_action_state_.Update(player_input_, action_map_);

    // ActionState -> PlayerIntent. Held state stays on this thread; action
    // events are forwarded to gameplay.
    client_player_intent_ = PlayerIntentFromActions(player_action_state_);
    client_player_intent_.actions.scroll = player_input_.scroll;

    // Look is frame-rate: the camera orientation must not wait for a tick.
    // Movement is applied by TickLocalPlayer.
    const input::ViewInputDelta look = input_->ConsumeViewDelta();
    if (player_) player_->ApplyLook(look.look);

    // Hand this frame's action events to the gameplay thread. Held state stays
    // on this thread; only edges and scroll cross the queue.
    gameplay::MergePlayerActionEvents(unsent_actions_, client_player_intent_.actions);
    if (gameplay::HasPlayerActionEvents(unsent_actions_)) {
        if (player_actions_.Push(unsent_actions_)) {
            unsent_actions_ = {};
            intent_queue_full_warned_ = false;
        } else if (!intent_queue_full_warned_) {
            MI_WARN("MacroMC: player action queue full; retrying next frame.");
            intent_queue_full_warned_ = true;
        }
    }
}

void MacroMCApp::TickLocalPlayer() {
    if (!player_) return;
    player_->ApplyIntent(client_player_intent_, static_cast<float>(kFixedTickDt));
}

void MacroMCApp::DrainPlayerActions() {
    tick_player_actions_ = {};

    gameplay::PlayerActionEvents frame_actions;
    while (player_actions_.Pop(frame_actions)) {
        gameplay::MergePlayerActionEvents(tick_player_actions_, frame_actions);
    }
}

void MacroMCApp::PublishPlayerView() {
    if (!player_) return;

    const glm::dvec3 position = player_->GetPosition();
    {
        std::lock_guard<std::mutex> lock(stream_position_mutex_);
        stream_position_ = position;
    }
    if (!render_ctx_) return;

    const float alpha = static_cast<float>(client_tick_accumulator_.GetAlpha());
    RenderCameraSnapshot view;
    view.position = glm::vec3(player_->GetInterpolatedPosition(alpha));
    view.forward = player_->GetForward();
    view.up = glm::vec3(0.0f, 1.0f, 0.0f);
    view.fov_y_rad = view_fov_y_rad_;
    render_ctx_->PublishView(view);
}

glm::dvec3 MacroMCApp::GetStreamPosition() const {
    std::lock_guard<std::mutex> lock(stream_position_mutex_);
    return stream_position_;
}

void MacroMCApp::RequestDebugDump(uint32_t delay_ticks) {
    if (delay_ticks > 0) {
        debug_dump_delay_ticks_.store(delay_ticks, std::memory_order_release);
        return;
    }
    debug_dump_delay_ticks_.store(0, std::memory_order_release);
    debug_dump_requested_.store(true, std::memory_order_release);
    if (render_ctx_) render_ctx_->RequestDebugDump();
}

void MacroMCApp::DumpGameplayDebugInfo() {
    const glm::dvec3 position = GetStreamPosition();
    const glm::ivec3 block = glm::ivec3(glm::floor(position));
    const ChunkCoord chunk = BlockWorldToChunkCoord(block);
    MI_LOG(MIInfraLogType::kInfo,
           "MacroMC gameplay stream_position=({:.3f}, {:.3f}, {:.3f}) chunk=({}, {}, {}) "
           "registry={} envelope={} dirty={} mesh_requests={} in_flight={} pending_uploads={} "
           "pending_removals={}",
           position.x, position.y, position.z, chunk.x, chunk.y, chunk.z,
           chunk_registry_ ? chunk_registry_->GetEntryCount() : 0,
           streamer_ ? streamer_->GetEnvelopeSize() : 0,
           streamer_ ? streamer_->GetDirtySetSize() : 0,
           mesh_requests_.size(), meshes_in_flight_.size(), pending_uploads_.size(),
           pending_removals_.size());
}

void MacroMCApp::SetMenuOpen(bool open) {
    if (menu_open_ == open) return;
    menu_open_ = open;
    if (input_) {
        input_->SetMouseCaptured(!open);
        input_->SetGameplayEnabled(!open);
        if (open) (void) input_->ConsumeViewDelta();
    }
    if (ui_) SetConsoleVisible(open);
    MI_LOG(MIInfraLogType::kInfo, "MacroMC: menu {}", open ? "open" : "closed");
}

void MacroMCApp::ToggleMenu() {
    SetMenuOpen(!menu_open_);
}

bool MacroMCApp::PostToGameplayThread(ThreadCommandQueue::Command command) {
    if (main_to_gameplay_.Push(std::move(command))) return true;
    MI_WARN("MacroMC: gameplay command queue full; command dropped.");
    return false;
}

bool MacroMCApp::PostToMainThread(ThreadCommandQueue::Command command) {
    if (gameplay_to_main_.Push(std::move(command))) return true;
    MI_WARN("MacroMC: main command queue full; command dropped.");
    return false;
}

// =============================================================================
// UI panel data
// =============================================================================
ui::UiStatus MacroMCApp::MakeUiStatus() const {
    ui::UiStatus status;
    status.fps = ui_fps_;
    status.frame_ms = ui_frame_ms_;
    status.frame_index = render_frame_count_;
    status.tick_index = tick_index_;
    if (chunk_registry_) {
        status.chunks = static_cast<uint32_t>(chunk_registry_->GetEntryCount());
    }
    status.uploads_pending = static_cast<uint32_t>(pending_uploads_.size());
    status.meshes_in_flight = static_cast<uint32_t>(meshes_in_flight_.size());
    return status;
}

void MacroMCApp::SetConsoleVisible(bool visible) {
    if (!ui_) return;
    if (auto* console = ui_->Console()) {
        console->SetVisible(visible);
    }
}

bool MacroMCApp::IsConsoleVisible() const {
    if (!ui_) return false;
    if (auto* console = ui_->Console()) {
        return console->IsVisible();
    }
    return false;
}

MACROMC_NAMESPACE_END
