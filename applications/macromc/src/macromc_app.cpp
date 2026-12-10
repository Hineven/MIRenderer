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
#include <format>
#include <iostream>
#include <thread>
#include <utility>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <xxhash.h>

#include "core/thr.h"
#include "core/task.h"
#include "core/util/command_line.h"
#include "renderer/mi_renderer.h"
#include "renderer/mi_resource_allocator.h"
#include "renderer/mi_scene.h"
#include "renderer/mi_renderer_view.h"
#include "renderer/mi_renderer_export.h"
#include "renderer/r_auto_exposure.h"
#include "renderer/mi_cvar.h"
#include "rdg/rdg_pool.h"
#include "rdg/rdg_shader.h"
#include "rdg/rdg_helper.h"
#include "rdg/rdg_cmd.h"
#include "rhi/rhi.h"
#include "rhi/vk/vk_export.h"

#include "world/chunk_coord.h"
#include "world/shell_data.h"

#include "gigavoxel_bridge/gigavoxel_bridge.h"

#include "selection_box.h"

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

CVar<bool> CVar_SelectionOutline(
    "r.selection.outline",
    "Draw an outline around the block the crosshair points at",
    true);

CVar<float> CVar_MoonlightIntensity(
    "mc.time.moon_intensity",
    "Full-moon intensity in the unit-Sun TOA calibration used by MacroMC.",
    0.003f);

float MoonlightIntensity() {
    return std::max(0.0f, CVar_MoonlightIntensity.Get());
}

// How long one gameplay tick may spend building collision shapes (see
// StageS4_LoosePhysics). Chunks over the budget wait for the next tick.
CVar<float> CVar_CollisionBudgetMs(
    "r.physics.collision_budget_ms",
    "Collision shapes a gameplay tick may build, in milliseconds",
    1.0f);

// How many chunks the chunk read stage copies per gameplay tick (see
// StageS1b_ChunkReads). A request over the budget waits for the next tick;
// zero stops every mesh dispatch and LOD unit that reads a resident chunk.
IntCVar CVar_ChunkReadBudget(
    "r.stream.chunk_read_budget",
    "Chunks a gameplay tick copies for asynchronous readers",
    128);

size_t ChunkReadBudget() {
    return static_cast<size_t>(std::max(0, CVar_ChunkReadBudget.Get()));
}

// What the mesh dispatch may register per tick: three quarters of the chunk
// read budget. The readers that register in S0 (the LFC chunk units) come
// behind it in the next Publish and fill the budget up to its end.
size_t MeshReadBudget(size_t chunk_read_budget) {
    return chunk_read_budget - chunk_read_budget / 4;
}

// How far the crosshair reaches, in meters.
constexpr float kPickReach = 5.0f;

// The blocks the wheel steps through, in order; the first one is in hand at
// startup. A block joins the hand by its registry name here.
constexpr const char* kHandBlockNames[] = {"grass", "oak_fence", "glass", "white_stained_glass"};

glm::vec3 QuantizeLightDirection(const glm::dvec3& direction) {
    // A bounded revision cadence lets the one-layer-per-frame shadow scheduler
    // finish a complete clipmap cycle between the smallest direction changes.
    constexpr double kScale = 1024.0;
    const glm::dvec3 quantized = glm::round(direction * kScale) / kScale;
    return glm::normalize(glm::vec3(quantized));
}

class MacroMCSuspendedDisplayShader : public RDGShader {
    DECLARE_SHADER()
public:
    struct SuspendedDisplayUB {
        glm::vec2 OutputDimensions;
        glm::vec2 Padding;
    };
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(SuspendedDisplayUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, InTexture)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        SHADER_RENDER_TARGET(PixelFormatType::kB8G8R8A8_SRGB, Output)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_GRAPHICS_SHADER(
    MacroMCSuspendedDisplayShader,
    "applications/macromc/shaders/SuspendedDisplay.hlsl", "VS_Main", "PS_Main");

void RenderSuspendedDisplay(RenderGraphBuilder& builder, RDGTexture* backbuffer,
                            RDGTexture* scene_color) {
    auto shader = RDGShaderLibrary::Get().GetShader<MacroMCSuspendedDisplayShader>();
    auto params = builder.Allocate<MacroMCSuspendedDisplayShader::ShaderParameters>();
    params->UB = builder.Allocate<MacroMCSuspendedDisplayShader::SuspendedDisplayUB>();
    const auto dimensions = backbuffer->GetDesc().dimensions;
    params->UB->OutputDimensions = glm::vec2(dimensions.width, dimensions.height);
    params->InTexture = scene_color;
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    params->Output = backbuffer;
    params->Output.load_op = RHILoadOpType::kClear;
    params->Output.store_op = RHIStoreOpType::kStore;
    builder.AddPass<MacroMCSuspendedDisplayShader>(
        {}, shader, params, [shader, params](RDGPass* pass, RHICommandQueueGraphics& queue) {
            const auto* render_pass_info =
                &MacroMCSuspendedDisplayShader::GetShaderParamStructInfo()->render_pass_info_;
            RDGCommandHelper::Draw(
                queue, shader, pass->GetParameterTableId(), render_pass_info, params, 3);
        });
}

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

// Spawn pose for the bring-up player: above sea level (512m) so the fly camera
// never starts underwater while the macro terrain is still generating. The
// terrain-aware spawn replaces it in S0 once the macro data is published.
constexpr glm::dvec3 kInitialPlayerPosition {0.0, 600.0, 0.0};

// Gameplay ticks between two publications of the profiler metrics to the
// debug UI.
constexpr uint64_t kMetricsPublishTicks = 6;

ui::DebugMetric ToDebugMetric(const MetricSnapshot& metric) {
    ui::DebugMetric result;
    result.name = metric.name;
    switch (metric.type) {
    case MetricType::kTimer: result.type = ui::DebugMetricType::kTimer; break;
    case MetricType::kCounter: result.type = ui::DebugMetricType::kCounter; break;
    default: result.type = ui::DebugMetricType::kGauge; break;
    }
    result.total_ns = metric.total_ns;
    result.call_count = metric.call_count;
    result.min_ns = metric.min_ns;
    result.max_ns = metric.max_ns;
    result.last_ns = metric.last_ns;
    result.value = metric.value;
    return result;
}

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
// VoxelVertex -> GigaVoxelVertex flattening and the block atlas bakers live in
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
    const int scaled_width = static_cast<int>(std::lround(cfg.window_width * cfg.window_scale));
    const int scaled_height = static_cast<int>(std::lround(cfg.window_height * cfg.window_scale));
    window_ = glfwCreateWindow(
        scaled_width, scaled_height, cfg.window_name.c_str(), nullptr, nullptr);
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
    CVar_DirectLightingEnableSunSampling.Set(false);
    CVar_SunShadowEnable.Set(true);
    pool_ = RDGResourcePool::Create();
    resource_allocator_ = Create<DeviceBindlessResourceAllocator>();
    scene_ = std::make_unique<Scene>();
    view_ = std::make_unique<RendererView>();
    view_->scene_ = scene_.get();
    // The outline of the picked block is drawn in the forward stage of the
    // view. The pick is the one of the last gameplay tick.
    view_->AddForwardPass(
        [this](RendererView& view, RenderGraphBuilder& builder,
               const RendererViewForwardStage& stage) {
            if (!CVar_SelectionOutline.Get()) return;
            const PlayerPickSnapshot pick = GetPickSnapshot();
            if (pick.has_hit) DrawSelectionBoxPass(view, builder, stage, pick.hit.block);
        });
    Renderer::Get().Init(resource_allocator_.Raw(), pool_.Raw());
}

void MacroMCApp::InitWorldSubsystems() {
    // Block registry (global singleton).
    block_registry_ = &GetGlobalBlockRegistry();
    block_registry_->RegisterBuiltinBlocks();

    // The blocks the wheel steps through. A name the registry does not know
    // is skipped, so the list stays valid.
    std::vector<uint16_t> hand_blocks;
    for (const char* name : kHandBlockNames) {
        const BlockId id = block_registry_->GetBlockId(name);
        if (id == kInvalidBlockId) {
            MI_WARN("MacroMC: the hand lists a block the registry does not know: {}", name);
            continue;
        }
        hand_blocks.push_back(id);
    }
    hand_.SetBlocks(std::move(hand_blocks));

    // World save: open the archive before anything that persists into it. Macro
    // terrain and exact/LOD chunks all live in this one database per world.
    if (archive_.Open("cache/macromc_world.sqlite3") != ArchiveStatus::kOk) {
        MI_WARN("MacroMC world archive open failed: {}", archive_.GetLastError());
    }

    // Macro terrain: async load-from-archive (or generation + save) on the
    // TaskGraph. Chunk workers block on the readiness gate until the data is
    // published; S0 resolves the terrain-aware spawn once it lands.
    uint64_t terrain_generator_identity = 0;
    {
        macromc::MacroTerrainConfig terrain_config {};
        terrain_config.seed = 12345;
        terrain_generator_identity = macromc::MacroTerrainGenerator::ConfigHash(terrain_config);
        terrain_worldgen_.Initialize(terrain_config, archive_.IsOpen() ? &archive_ : nullptr);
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
    // Resident chunks belong to the gameplay thread, which edits them in
    // place. Workers read copies, which the chunk read stage makes of the
    // primary terrain shell (see StageS1b_ChunkReads).
    chunk_reads_ = Create<ChunkReadStage>(
        [this](const ChunkCoord& coord) { return ResidentChunk(coord); });
    meshing_context_ = ChunkMeshingContext::Create(*block_registry_, chunk_reads_.Raw());
    physics_ = VoxelPhysicsWorld::Create();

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
    provisional_lod_gen_fn_ = [gen = &terrain_worldgen_](LodNodeKey key, ChunkData * out_data) {
        gen->GenerateProvisionalChunk(key.base_leaf_coord, key.level, out_data);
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
            if (lfc_service_) {
                lfc_service_->SaveExact(coord, chunk, 1);
                lfc_service_->NotifyExactInstall(coord, chunk);
            }
            shell->SetChunk(coord, std::move(chunk));
            return raw;
        });
    chunk_registry_->SetChunkRemoveSink(
        [this](const ChunkCoord& coord) {
            if (primary_terrain_shell_ == kInvalidShellId || !world_data_) return;
            auto shell = world_data_->GetShell(primary_terrain_shell_);
            if (shell) {
                if (lfc_service_) {
                    lfc_service_->SaveExact(coord, shell->GetChunk(coord), 1);
                    lfc_service_->NotifyExactUnload(coord);
                }
                shell->RemoveChunk(coord);
            }
        });

    // Set the global block atlas (shared by all GigaVoxel assets), baked from
    // the extracted vanilla block textures. Missing assets fall back to the
    // placeholder colors inside the baker.
    GigaVoxel::SetGlobalAtlas(BuildBlockAtlas());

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

    LFCGenerationService::Config lfc_config;
    lfc_config.shell = primary_terrain_shell_;
    constexpr char kRegistryIdentity[] = "macromc.builtin-blocks.v1";
    lfc_config.identity = {
        terrain_generator_identity,
        XXH64(kRegistryIdentity, sizeof(kRegistryIdentity) - 1, 0)
    };
    lfc_config.content_revision = 3;
    lfc_config.chunk_generator = &terrain_gen_fn_;
    lfc_config.provisional_generator = &provisional_lod_gen_fn_;
    lfc_config.root_level = lfc_root_level_;
    lfc_config.root_radius = lfc_root_level_ >= 11 ? 1 : 2;
    // Final data is refined to L5 (1 km nodes). Coarser requested nodes stay
    // provisional unless the archive already holds them: one L6 node needs its
    // 262k leaves generated before it can be reduced.
    lfc_config.max_final_level = 5;
    // The raster asks for final data within 4 km. Farther raster requests, up
    // to the L5 nodes it resolves to, stay provisional for the same reason. A
    // request by ray tracing is not limited.
    lfc_config.raster_final_distance = 4000.0f;
    // The service's in-flight units and the streamer's worldgen budget add up
    // to the 8192 streaming tasks whose priority the camera movement re-keys.
    lfc_config.max_outstanding_units = 4096;
    lfc_config.max_retained_nodes = 131072;

    lfc_service_ = std::make_unique<LFCGenerationService>();
    if (!lfc_service_->Initialize(std::move(lfc_config), &archive_, chunk_registry_.Raw(),
        block_registry_, &render_ctx_->Queue())) {
        MI_WARN("MacroMC LFC service is disabled because the world archive is unavailable.");
        lfc_service_.reset();
    } else {
        chunk_registry_->SetChunkExternalLoadSink(
            [this](const ChunkCoord & coord, ShellCategory category, TaskPriority priority,
                   uint64_t load_generation) {
                return lfc_service_ && lfc_service_->RequestExactLoad(
                    coord, category, priority, load_generation);
            });
    }
}

// =============================================================================
// Initialize
// =============================================================================
void MacroMCApp::Initialize(std::unique_ptr<MIInfraInterface> infra, const MacroMCStartConfig& cfg) {
    main_thread_id_ = std::this_thread::get_id();
    TransferInfra(std::move(infra));
    GetInfra().Init();
    config_path_ = std::filesystem::current_path() / "macromc_config.json";
    const auto config_result = LoadMacroMCConfig(config_path_, config_);
    if (!config_result.message.empty()
        && config_result.status != MacroMCConfigStatus::kMissing) {
        MI_WARN("MacroMC config: {}", config_result.message);
    }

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
    int framebuffer_width = 0;
    int framebuffer_height = 0;
    glfwGetFramebufferSize(window_, &framebuffer_width, &framebuffer_height);
    rhi.InitializeSwapChain(&surface, static_cast<uint32_t>(framebuffer_width),
                            static_cast<uint32_t>(framebuffer_height));

    InitRenderer();

    view_far_plane_ = std::max(cfg.view_distance_m, 64000.0f);
    lfc_root_level_ = static_cast<uint8_t>(cfg.lfc_root_level);
    view_->film_width_ = cfg.window_width;
    view_->film_height_ = cfg.window_height;
    view_->camera_.fov_Y = view_fov_y_rad_;
    view_->camera_.near_plane = view_near_plane_;
    view_->camera_.far_plane = view_far_plane_;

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
        return RenderFrame();
    }, [this] {
        return IsRenderSuspended();
    }, ResolveFrameRateHz(window_), bypass_render_thread_);
    // The renderer's defaults admit 8 uploads and 4 publishes per frame, about
    // 500 exact chunks per second. The visual envelope holds 3267, so a load
    // would take over six seconds on that gate alone. LOD meshes are small
    // (about a megabyte at most), so their gate is wider still: the ideal cut
    // of a horizon view counts several thousand nodes.
    {
        mi::GigaVoxelStreamingConfig exact_streaming;
        exact_streaming.max_uploads_per_frame = 32;
        exact_streaming.max_blas_builds_per_frame = 32;
        mi::GigaVoxelLFCStreamingConfig lfc_streaming;
        lfc_streaming.max_uploads_per_frame = 128;
        lfc_streaming.max_blas_builds_per_frame = 128;
        mi::GigaVoxelHostCacheConfig host_cache;
        render_ctx_->ShellRegistry().SetStreamingConfigs(exact_streaming, lfc_streaming, host_cache);
    }

    // Publish the initial view and environment before any thread starts.
    PublishPlayerView();
    PublishDayNightEnvironment();

    // Start in the menu: cursor free, player input disconnected.
    SetMenuOpen(true);

    InitWorldSubsystems();

#if MACROMC_ENABLE_DEBUG_UI
    ui_ = std::make_unique<ui::DebugUi>();
    ui::DebugUi::Config ui_config;
    ui_config.display_scale = cfg.window_scale;
    ui_config.ui_scale = cfg.ui_scale;
    if (ui_->Initialize(window_, ui_config)) {
        ui_->SetHistory(config_.console_history);
        // The menu is open: the windows follow its state and the saved choices.
        // The overlay keeps the window, so a saved one brings the window.
        if (config_.debug_overlay) config_.show_debug = true;
        ui_->SetDebugOverlay(config_.debug_overlay);
        ui_->SetConsoleVisible(config_.show_console);
        UpdateDebugVisibility();
        ui_->SetProvider([this] { return MakeDebugSnapshot(); });
        ui_->on_toggle_suspend = [this] { SetRenderSuspended(!IsRenderSuspended()); };
        ui_->on_step = [this](uint32_t count) { RequestDebugFrames(count); };
        ui_->on_reload_shaders = [this] { RequestShaderReload(); };
        ui_->on_dump_diagnostics = [this] { RequestDebugDump(); };
        // The profiler is merged on the gameplay thread; the command goes there.
        ui_->on_reset_profiler = [this] { ui_->ExecuteCommand("mc profiler reset"); };
        ui_->on_save_bookmark = [this](const std::string& name) {
            (void)SaveCameraBookmark(name);
        };
        ui_->on_apply_bookmark = [this](size_t index) {
            (void)ApplyCameraBookmark(index);
        };
        ui_->on_update_bookmark = [this](size_t index) {
            (void)UpdateCameraBookmark(index);
        };
        ui_->on_delete_bookmark = [this](size_t index) {
            (void)DeleteCameraBookmark(index);
        };
        ui_->on_teleport = [this](const glm::dvec3& position, std::optional<float> yaw,
                                  std::optional<float> pitch) {
            TeleportPlayer(position, yaw, pitch);
            MI_INFO("Teleported to ({:.1f}, {:.1f}, {:.1f}).", position.x, position.y, position.z);
        };
        ui_->on_console_visibility = [this](bool visible) { SetConsoleVisible(visible); };
        ui_->on_debug_visibility = [this](bool visible) { ShowDebugWindow(visible); };
        ui_->on_overlay_changed = [this](bool enabled) { SetDebugOverlay(enabled); };
        ui_->SetCommandDispatcher([this](std::string_view line) -> mi::CommandExecuteResult {
            auto match = mi::CommandRegistry::Get().Match(line);
            if (!match || match->kind != mi::CommandMatchKind::kFull) {
                return {false,
                    match && match->command ? "Bad arguments:\n" + match->command->ToString()
                                            : "Unknown command: " + std::string(line),
                    {}};
            }
            auto result = ExecuteConsoleCommand(*match);
            PersistConfig();
            return result;
        });
    } else {
        MI_WARN("MacroMC: failed to initialize the UI; continuing without it.");
        ui_.reset();
    }
#endif

    RegisterMacroMCCommands(*this);

    // The UI console and the remote log RPC read the same infra stream.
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
    // Initialize the socket on its polling thread. ZMQ sockets cannot migrate
    // between threads without an external full memory fence.

    if (!cfg.startup_command.empty()) {
        MI_INFO("MacroMC: executing startup command: {}", cfg.startup_command);
        if (ui_) {
            ui_->ExecuteCommand(cfg.startup_command);
        } else {
            // No console in the split model: run the command through the
            // registry directly so headless/automated startup stays usable.
            auto match = mi::CommandRegistry::Get().Match(cfg.startup_command);
            if (!match || match->kind != mi::CommandMatchKind::kFull) {
                MI_WARN("MacroMC: startup command did not match an executable command.");
            } else {
                const auto result = ExecuteConsoleCommand(*match);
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
    if (zmq_server_ && zmq_initialized_ && !bypass_render_thread_ && render_ctx_) {
        auto* server = zmq_server_.get();
        while (!render_ctx_->ExecuteOnRenderThread([server] { server->Destroy(); })) {
            std::this_thread::yield();
        }
    }
    if (render_ctx_) render_ctx_->Stop();

    zmq_server_.reset();
    GetInfra().SetLogCallback({});

    rhi.WaitForIdle();

    // Workers capture the app's worldgen and mesher by pointer. Keep those
    // objects and the global profiler alive until every task has finished.
    if (chunk_registry_) chunk_registry_->CancelAndWaitAll();
    if (meshing_context_) meshing_context_->CancelAndWaitAll();
    if (lfc_service_) {
        lfc_service_->Close();
        lfc_service_.reset();
    }
    archive_.Close();  // world save closed after the service drains its writes

    streamer_ = nullptr;  // release first: it holds raw ptrs to the below.
    Profiler::SetGlobal(nullptr);  // workers must not reach a dangling profiler.
    profiler_ = nullptr;
    shell_handles_.clear();    // drops game-side handles (commands already flushed)
    pending_uploads_.clear();   // drop shared_ptr refs before meshing context goes
    pending_removals_.clear();
    meshes_in_flight_.clear();
    physics_ = nullptr;
    pending_collision_.clear();  // drops the mesh results it kept alive
    collision_queue_.clear();
    tick_edited_chunks_.clear();
    meshing_context_ = nullptr;
    // Drops the copies and the chunks they keep alive.
    chunk_reads_ = nullptr;
    event_bus_ = nullptr;
    chunk_registry_ = nullptr;  // drops non-owning ChunkData* refs
    world_data_ = nullptr;      // releases the owning TRef<ChunkData> storage

    PersistConfig();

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
    // S0 and S2 stream around the same point within a tick.
    const glm::dvec3 stream_position = GetStreamPosition();
    stream_chunk_ = BlockWorldToChunkCoord(glm::ivec3(glm::floor(stream_position)));
    stream_camera_ = glm::vec3(stream_position);
    // Time the whole gameplay tick. Individual stages also self-time.
    auto tick_scope = profiler_ ? profiler_->Scope("tick.total") : Profiler::ScopeHandle{};

    StageS0_Registry();
    StageS1_Simulation();
    StageS1b_ChunkReads();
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
        if (chunk_reads_) {
            MI_PROF_GAUGE(chunk_snapshots_kept, chunk_reads_->GetSnapshotCount());
            MI_PROF_GAUGE(chunk_snapshots_pending, chunk_reads_->GetPendingCount());
        }
        profiler_->MergeFrame();
        // The debug UI reads the metrics from the frame thread, which must
        // not touch the profiler: hand over a copy ten times a second.
        if (tick_index_ % kMetricsPublishTicks == 0) {
            auto metrics = std::make_shared<std::vector<ui::DebugMetric>>();
            const std::vector<MetricSnapshot> snapshot = profiler_->GetSnapshot();
            metrics->reserve(snapshot.size());
            for (const MetricSnapshot& metric : snapshot) {
                metrics->push_back(ToDebugMetric(metric));
            }
            std::lock_guard lock(gameplay_debug_mutex_);
            debug_metrics_ = std::move(metrics);
        }
    }

    GameplayDebugSnapshot snapshot;
    snapshot.tick_index = tick_index_;
    const gameplay::CelestialState celestial = day_night_cycle_.Evaluate();
    snapshot.time_absolute_days = day_night_cycle_.GetAbsoluteDays();
    snapshot.time_hours = day_night_cycle_.GetTimeOfDayHours();
    snapshot.time_scale = day_night_cycle_.GetTimeScale();
    snapshot.effective_time_scale = day_night_cycle_.GetEffectiveTimeScale();
    snapshot.day_length_seconds = day_night_cycle_.GetDayLengthSeconds();
    snapshot.time_paused = day_night_cycle_.IsPaused();
    snapshot.time_auto = !day_night_cycle_.IsPaused();
    snapshot.sun_elevation_degrees = glm::degrees(celestial.sun_elevation_radians);
    snapshot.moon_elevation_degrees = glm::degrees(celestial.moon_elevation_radians);
    snapshot.moon_illumination = celestial.moon_illumination;
    snapshot.moon_active = celestial.moon_active;
    snapshot.direct_light_intensity = celestial.moon_active
        ? MoonlightIntensity() * celestial.moon_radiance_weight : celestial.sun_radiance_weight;
    snapshot.shadow_strength = celestial.moon_active
        ? celestial.moon_shadow_weight : celestial.sun_shadow_weight;
    snapshot.registry_entries = chunk_registry_ ? chunk_registry_->GetEntryCount() : 0;
    snapshot.envelope = streamer_ ? streamer_->GetEnvelopeSize() : 0;
    snapshot.pending_unloads = streamer_ ? streamer_->GetPendingUnloadCount() : 0;
    snapshot.dirty = streamer_ ? streamer_->GetDirtySetSize() : 0;
    snapshot.mesh_requests = mesh_requests_.size();
    snapshot.meshes_in_flight = meshes_in_flight_.size();
    snapshot.pending_uploads = pending_uploads_.size();
    snapshot.pending_removals = pending_removals_.size();
    snapshot.physics_chunks = physics_ ? physics_->GetChunkCount() : 0;
    snapshot.physics_bodies = physics_ ? physics_->GetBodyCount() : 0;
    snapshot.physics_pending = pending_collision_.size();
    snapshot.physics_unoptimized = physics_ ? physics_->GetUnoptimizedBodyCount() : 0;
    const VoxelPhysicsWorld::BuildStats build = physics_ ? physics_->GetBuildStats() : VoxelPhysicsWorld::BuildStats {};
    snapshot.physics_slowest_chunk_us = build.chunk_micros;
    snapshot.physics_slowest_shape_us = build.shape_micros;
    snapshot.block_edits_applied = block_edits_applied_;
    snapshot.block_edits_rejected = block_edits_rejected_;
    snapshot.block_edit_commits = block_edit_commits_;
    snapshot.last_block_edit_tick = last_block_edit_tick_;
    snapshot.last_block_edit = last_block_edit_;
    snapshot.last_block_edit_reject = last_block_edit_reject_;
    {
        const BlockDefinition* held = GetGlobalBlockRegistry().GetDefinition(hand_.Current());
        snapshot.held_block = held ? held->name : std::string("none");
    }
    if (chunk_reads_) {
        snapshot.chunk_snapshots_published = chunk_snapshots_last_;
        snapshot.chunk_snapshots_pending = chunk_reads_->GetPendingCount();
        snapshot.chunk_snapshots_total = chunk_reads_->GetPublishedTotal();
    }
    snapshot.chunks_ready_total = chunk_registry_ ? chunk_registry_->GetReadyTotal() : 0;
    snapshot.stream_age_ms = stream_started_
        ? std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - stream_start_time_).count()
        : UINT64_MAX;
    if (lfc_service_) {
        snapshot.lfc_cached = lfc_service_->GetNodeCount();
        snapshot.lfc_jobs = lfc_service_->GetOutstandingUnitCount();
        snapshot.lfc_queue = lfc_service_->GetQueuedUnitCount();
        snapshot.lfc_deferred = lfc_service_->GetDeferredUnitCount();
        snapshot.lfc_chunks_generated = lfc_service_->GetGeneratedChunkCount();
        snapshot.lfc_pending_commands = lfc_service_->GetPendingCommandCount();
        snapshot.lfc_exact_hits = lfc_service_->GetExactHitCount();
        snapshot.lfc_exact_misses = lfc_service_->GetExactMissCount();
        snapshot.lfc_lod_hits = lfc_service_->GetLodHitCount();
        snapshot.lfc_generated_nodes = lfc_service_->GetGeneratedNodeCount();
    }
    {
        std::lock_guard lock(gameplay_debug_mutex_);
        gameplay_debug_snapshot_ = std::move(snapshot);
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
        terrain_spawn_resolved_ = true;
        {
            // The terrain map of the debug UI reads the planes, which do not
            // change from here on.
            std::lock_guard lock(gameplay_debug_mutex_);
            debug_macro_terrain_ = macro;
        }
        glm::dvec3 spawn = kInitialPlayerPosition;
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
        if (macro->FindSpawn(0.0f, 0.0f, 50000.0f, sx, sy, sz)) {
            spawn = glm::dvec3(sx, sy, sz);
        }
        // The frame thread owns the player and publishes the stream position.
        // Applying the pose there keeps this thread from streaming around the
        // pre-spawn pose for the frames the teleport would otherwise need to
        // propagate.
        const bool posted = PostToMainThread([this, spawn] {
            player_->SnapTo(spawn);
            PublishPlayerView();
            spawn_applied_.store(true, std::memory_order_release);
        });
        if (!posted) {
            player_->SnapTo(spawn);
            spawn_applied_.store(true, std::memory_order_release);
        }
    }
    if (!spawn_applied_.load(std::memory_order_acquire)) return;
    if (!stream_started_) {
        stream_started_ = true;
        stream_start_time_ = std::chrono::steady_clock::now();
    }

    // Compute the player chunk and drive the streamer. The streamer does
    // envelope diff, graceful unload, worldgen harvest, and dirty-set
    // production — everything that does not depend on the renderer. The
    // position is this tick's snapshot of the frame thread's published
    // position, not the render camera (S0 must not touch render/view state).
    streamer_->Tick(stream_chunk_, stream_camera_);

    if (lfc_service_ && render_ctx_) {
        const auto requests = render_ctx_->ConsumeLFCRequests();
        lfc_service_->Tick(stream_camera_, requests);
    }

    // A visual exit (including visual -> mesh-only halo) or a completed grace
    // unload retires the renderer host record and stale gameplay results. Full
    // registry teardown still belongs only to the grace path in ChunkStreamer.
    if (auto unloaded = streamer_->ConsumeUnloadedChunks(); !unloaded.empty()) {
        for (const auto& coord : unloaded) {
            mesh_requests_.erase(coord);
            meshes_in_flight_.erase(coord);
            pending_uploads_.erase(coord);
            pending_removals_.insert(coord);
            // Its queue entry goes at the next refresh or visit.
            pending_collision_.erase(coord);
            if (chunk_reads_) chunk_reads_->Forget(coord);
            if (physics_) physics_->RemoveChunk(coord);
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

void MacroMCApp::PublishDayNightEnvironment() {
    if (!render_ctx_) return;
    const gameplay::CelestialState state = day_night_cycle_.Evaluate();
    RenderEnvironmentSnapshot snapshot;
    auto& celestial = snapshot.celestial_environment;
    celestial.enabled = true;
    celestial.sun_direction = glm::vec3(state.sun_direction);
    celestial.sun_color = glm::vec3(1.0f, 0.95f, 0.9f);
    celestial.sun_intensity = 1.0f;
    celestial.moon_direction = glm::vec3(state.moon_direction);
    celestial.moon_color = glm::vec3(0.65f, 0.78f, 1.0f);
    celestial.moon_intensity = MoonlightIntensity();
    celestial.moon_illumination = static_cast<float>(state.moon_illumination);

    auto& light = snapshot.directional_light;
    light.enabled = true;
    light.color = state.moon_active ? celestial.moon_color : celestial.sun_color;
    light.intensity = static_cast<float>(state.moon_active
        ? MoonlightIntensity() * state.moon_radiance_weight
        : state.sun_radiance_weight);
    light.shadow_strength = static_cast<float>(state.moon_active
        ? state.moon_shadow_weight : state.sun_shadow_weight);
    const glm::dvec3 towards_light = state.moon_active ? state.moon_direction : state.sun_direction;
    light.direction = -QuantizeLightDirection(towards_light);
    render_ctx_->PublishEnvironment(snapshot);
}

void MacroMCApp::StageS1_Simulation() {
    auto stage_scope = profiler_ ? profiler_->Scope("stage.S1_simulation") : Profiler::ScopeHandle{};
    day_night_cycle_.Tick();
    PublishDayNightEnvironment();
    // Gameplay effects from this tick's action events (tick_player_actions_).
    // The local player's pose is frame-thread-owned; never integrate movement
    // here.
    // The player's block edits. They aim with the pick of the previous tick's
    // S4, the newest one there is when the press is read. The voxel writes of the
    // tick happen here, before the chunk read stage copies the chunks.
    // The wheel picks the block in hand first, so a scroll of this tick counts
    // for a placement of the same tick.
    hand_.Scroll(tick_player_actions_.scroll.y);
    if (tick_player_actions_.use_pressed || tick_player_actions_.attack_pressed) {
        ApplyPlayerBlockEdits();
    }
    CommitBlockEdits();
    // Checkerboard gameplay tick. Drains events from the bus at start, emits
    // new events during the tick. Stub for now.
    if (event_bus_) {
        (void)event_bus_->DrainAll();  // TODO: dispatch to active chunks.
    }
}

mi::TRef<ChunkData> MacroMCApp::ResidentChunk(const ChunkCoord& coord) const {
    if (!world_data_ || primary_terrain_shell_ == kInvalidShellId) return nullptr;
    const mi::TRef<WorldShellData> shell = world_data_->GetShell(primary_terrain_shell_);
    return shell ? shell->GetChunk(coord) : nullptr;
}

void MacroMCApp::ApplyPlayerBlockEdits() {
    const PlayerPickSnapshot pick = GetPickSnapshot();
    if (!pick.has_hit) {
        ++block_edits_rejected_;
        last_block_edit_reject_ = "no block within reach";
        return;
    }
    std::string reason;
    // Breaking first lets both buttons of one press replace the block aimed at.
    if (tick_player_actions_.attack_pressed) EditBlock(pick.hit.block, kAirBlockId, false, reason);
    if (tick_player_actions_.use_pressed) {
        // An empty hand places nothing: air would break the block in front.
        const BlockId held = hand_.Current();
        if (held != kAirBlockId) EditBlock(pick.hit.block + pick.hit.normal, held, true, reason);
    }
}

bool MacroMCApp::SelectHand(const std::string& name) {
    const BlockDefinition* def = GetGlobalBlockRegistry().GetDefinition(name);
    return def && hand_.Select(def->id);
}

bool MacroMCApp::EditBlock(const glm::ivec3& block, BlockId new_id, bool require_air, std::string& reason) {
    reason.clear();
    const auto refuse = [&](std::string why) {
        reason = std::move(why);
        ++block_edits_rejected_;
        last_block_edit_reject_ = reason;
        MI_LOG(MIInfraLogType::kWarning, "block edit refused: {}", reason);
        return false;
    };
    const auto name_of = [](BlockId id) {
        const BlockDefinition* def = GetGlobalBlockRegistry().GetDefinition(id);
        return def ? def->name : std::format("block {}", static_cast<int>(id));
    };
    if (block.y < 0 || block.y >= static_cast<int32_t>(kWorldHeightY)) {
        return refuse(std::format("block ({}, {}, {}) is outside the world height", block.x, block.y, block.z));
    }
    const ChunkCoord coord = BlockWorldToChunkCoord(block);
    const glm::ivec3 local = BlockWorldToLocal(block);
    // The resident chunk, ready in the registry and owned by the shell. The
    // gameplay thread changes it in place.
    const mi::TRef<ChunkData> chunk =
        chunk_registry_ && chunk_registry_->Find(coord) ? ResidentChunk(coord) : nullptr;
    if (!chunk) {
        return refuse(std::format("block ({}, {}, {}) is in a chunk that is not loaded",
                                  block.x, block.y, block.z));
    }
    const BlockId old_id = chunk->GetBlockId(static_cast<uint32_t>(local.x), static_cast<uint32_t>(local.y),
                                             static_cast<uint32_t>(local.z));
    if (require_air && old_id != kAirBlockId) {
        return refuse(std::format("block ({}, {}, {}) holds {}", block.x, block.y, block.z, name_of(old_id)));
    }
    if (old_id == new_id) {
        return refuse(std::format("block ({}, {}, {}) already is {}", block.x, block.y, block.z, name_of(new_id)));
    }
    chunk->SetBlock(static_cast<uint32_t>(local.x), static_cast<uint32_t>(local.y),
                    static_cast<uint32_t>(local.z), new_id);
    tick_edited_chunks_.insert(coord);
    if (streamer_) streamer_->MarkBlockEdited(block);
    ++block_edits_applied_;
    last_block_edit_tick_ = tick_index_;
    last_block_edit_ = new_id == kAirBlockId
        ? std::format("broke {} at ({}, {}, {})", name_of(old_id), block.x, block.y, block.z)
        : std::format("placed {} at ({}, {}, {})", name_of(new_id), block.x, block.y, block.z);
    MI_LOG(MIInfraLogType::kInfo, "block edit: {}", last_block_edit_);
    return true;
}

void MacroMCApp::CommitBlockEdits() {
    if (tick_edited_chunks_.empty()) return;
    for (const ChunkCoord& coord : tick_edited_chunks_) {
        const mi::TRef<ChunkData> chunk = ResidentChunk(coord);
        if (!chunk) continue;
        if (lfc_service_) {
            // The chunk reaches the LOD service as an edited chunk, and the
            // archive under a revision above the one it has.
            lfc_service_->NotifyExactInstall(coord, chunk);
            lfc_service_->SaveExactEdit(coord, chunk);
        }
        ++block_edit_commits_;
    }
    tick_edited_chunks_.clear();
}

void MacroMCApp::StageS1b_ChunkReads() {
    auto stage_scope = profiler_ ? profiler_->Scope("stage.S1b_chunk_reads") : Profiler::ScopeHandle{};
    if (!chunk_registry_ || !meshing_context_ || !streamer_ || !chunk_reads_) return;
    QueueMeshRequests();
    // The planner fills what the readers of S0 left of the budget.
    PlanMeshReads(ChunkReadBudget());
    // The planner fills what the readers of S0 left of the budget.
    PlanMeshReads(ChunkReadBudget());
    chunk_snapshots_last_ = chunk_reads_->Publish(ChunkReadBudget());
}

void MacroMCApp::QueueMeshRequests() {
    // Re-key both queues and the pending mesh tasks once the camera has moved
    // by a chunk. Keys are bucketed, so only chunks whose bucket changed
    // reach the TaskGraph.
    if (!has_mesh_key_camera_
        || glm::length(stream_camera_ - mesh_key_camera_) >= macromc::kStreamRefreshDistance) {
        mesh_key_camera_ = stream_camera_;
        has_mesh_key_camera_ = true;
        mesh_queue_.SetCamera(stream_camera_);
        mesh_queue_.Refresh([this](const ChunkCoord& coord) { return mesh_requests_.contains(coord); });
        upload_queue_.SetCamera(stream_camera_);
        upload_queue_.Refresh([this](const ChunkCoord& coord) { return pending_uploads_.contains(coord); });
        collision_queue_.SetCamera(stream_camera_);
        collision_queue_.Refresh([this](const ChunkCoord& coord) { return pending_collision_.contains(coord); });
        meshing_context_->UpdatePriorities(stream_camera_);
    }

    // Keep dirty requests until dispatch succeeds. A chunk can become dirty
    // again while its previous mesh is running; that newer request must survive
    // completion of the old task so the final voxel state is eventually meshed.
    for (const auto& coord : streamer_->ConsumeDirtySet()) {
        if (mesh_requests_.insert(coord).second) {
            mesh_queue_.Push(coord, ChunkStreamExtent(coord));
        }
    }
}

void MacroMCApp::PlanMeshReads(size_t budget) {
    // A request whose copies are all current adds nothing, and a long queue of
    // them must not cost the tick a pass over every entry.
    constexpr size_t kMaxVisits = 1024;
    size_t visits = 0;
    mesh_queue_.Visit([&](const macromc::StreamWorkQueue<ChunkCoord>::Entry& entry)
                          -> macromc::StreamVisit {
        if (chunk_reads_->GetPendingCount() >= budget || ++visits > kMaxVisits) {
            return macromc::StreamVisit::kStop;
        }
        const ChunkCoord coord = entry.item;
        // S2 tells a request that ended from one that waits (in flight, halo,
        // gone); here both are left alone.
        if (!mesh_requests_.contains(coord)) return macromc::StreamVisit::kKeep;
        if (meshes_in_flight_.contains(coord)) return macromc::StreamVisit::kKeep;
        if (!chunk_registry_->Find(coord)) return macromc::StreamVisit::kKeep;
        if (streamer_->IsMeshHalo(coord)) return macromc::StreamVisit::kKeep;
        meshing_context_->RegisterChunk(coord);
        meshing_context_->RequestChunkReads(coord);
        return macromc::StreamVisit::kKeep;
    });
}

void MacroMCApp::StageS2_Derivation() {
    auto stage_scope = profiler_ ? profiler_->Scope("stage.S2_derivation") : Profiler::ScopeHandle{};
    if (!chunk_registry_ || !meshing_context_ || !streamer_) return;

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
            // The task could not read its whole neighbourhood. Its result is
            // no result: the mesh is requested again, and tried after the
            // next chunk read stage.
            if (meshing_context_->Failed(coord)) {
                it = meshes_in_flight_.erase(it);
                if (mesh_requests_.insert(coord).second) {
                    mesh_queue_.Push(coord, ChunkStreamExtent(coord));
                }
                continue;
            }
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
        // renderer when a remesh removes every visible face. A newer mesh of a
        // chunk that is already waiting replaces it in place.
        const bool newly_queued = !pending_uploads_.contains(coord);
        pending_uploads_[coord] = RenderCommand(std::move(cmd));
        if (newly_queued) upload_queue_.Push(coord, ChunkStreamExtent(coord));
        // S4 builds the collision shapes from the same result, within its
        // budget. Only the visual envelope keeps collision geometry.
        if (physics_ && streamer_->IsInEnvelope(coord)) {
            const bool waiting = pending_collision_.contains(coord);
            pending_collision_[coord] = result;
            if (!waiting) collision_queue_.Push(coord, ChunkStreamExtent(coord));
        }
        it = meshes_in_flight_.erase(it);
    }

    // Keep mesh tasks bounded alongside the streamer's worldgen budget. Requests
    // left in the queue are retried by later ticks after results are harvested.
    constexpr size_t kMaxMeshesInFlight = 2048;

    // Dispatch nearest-first. Register each ready chunk before requesting its
    // mesh. The copies the task reads come from the chunk read stage: a request
    // whose copies are not all there registers its whole neighbourhood again,
    // and the next chunk read stage copies them together. RequestMesh rejects
    // an incomplete six-face neighborhood or a copy that is not there yet,
    // leaving the request queued until a later tick.
    mesh_queue_.Visit([&](const macromc::StreamWorkQueue<ChunkCoord>::Entry& entry)
                          -> macromc::StreamVisit {
        if (meshes_in_flight_.size() >= kMaxMeshesInFlight) return macromc::StreamVisit::kStop;
        const ChunkCoord coord = entry.item;
        const auto request = mesh_requests_.find(coord);
        if (request == mesh_requests_.end()) return macromc::StreamVisit::kConsume;
        if (!chunk_registry_->Find(coord)) {
            mesh_requests_.erase(request);
            return macromc::StreamVisit::kConsume;
        }
        // Dirty again while its previous mesh runs: wait for that result.
        if (meshes_in_flight_.contains(coord)) return macromc::StreamVisit::kKeep;
        if (!ResidentChunk(coord)) {
            mesh_requests_.erase(request);
            return macromc::StreamVisit::kConsume;
        }

        meshing_context_->RegisterChunk(coord);
        if (streamer_->IsMeshHalo(coord)) {
            mesh_requests_.erase(request);
            return macromc::StreamVisit::kConsume;
        }
        if (meshing_context_->RequestMesh(coord, stream_camera_)) {
            // A completed command from an older revision is superseded now.
            pending_uploads_.erase(coord);
            meshes_in_flight_.insert(coord);
            mesh_requests_.erase(request);
            return macromc::StreamVisit::kConsume;
        }
        // A request that waits for its copies registered its whole
        // neighbourhood, in the order of the queue. The copies of the nearest
        // of them fill the next chunk read stage together; the ones behind
        // would only wait in front of them. The pass stops here and reaches
        // them once those are dispatched.
        if (chunk_reads_ && chunk_reads_->GetPendingCount() >= MeshReadBudget(ChunkReadBudget())) {
            return macromc::StreamVisit::kStop;
        }
        return macromc::StreamVisit::kKeep;
    });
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
    // At 60 ticks per second the cap lets 3840 exact chunks per second through,
    // so the visual envelope (3267 chunks) crosses in under a second while the
    // render thread still sees a bounded amount of work per frame.
    constexpr size_t kMaxCommandsPerTick = 64;
    size_t commands_this_tick = 0;
    for (auto it = pending_removals_.begin(); it != pending_removals_.end();) {
        if (commands_this_tick >= kMaxCommandsPerTick) break;
        if (!shell_it->second.DestroyChunk(*it)) break;
        it = pending_removals_.erase(it);
        ++commands_this_tick;
    }
    // Nearest chunks first, so what the player looks at reaches the render
    // thread ahead of the far side of the envelope.
    upload_queue_.Visit([&](const macromc::StreamWorkQueue<ChunkCoord>::Entry& entry)
                            -> macromc::StreamVisit {
        if (commands_this_tick >= kMaxCommandsPerTick) return macromc::StreamVisit::kStop;
        const auto it = pending_uploads_.find(entry.item);
        // Superseded or dropped while queued.
        if (it == pending_uploads_.end()) return macromc::StreamVisit::kConsume;
        if (!shell_it->second.UploadChunk(it->second)) return macromc::StreamVisit::kStop;
        pending_uploads_.erase(it);
        ++commands_this_tick;
        return macromc::StreamVisit::kConsume;
    });
}

void MacroMCApp::StageS4_LoosePhysics() {
    auto stage_scope = profiler_ ? profiler_->Scope("stage.S4_loose_physics") : Profiler::ScopeHandle{};
    // Loose physics advances by physics_delta_time_ ([T, 2T]). Nothing is
    // simulated yet; the stage keeps the collision geometry current and casts
    // the crosshair ray.
    glm::dvec3 position;
    glm::vec3 forward;
    {
        std::lock_guard<std::mutex> lock(stream_position_mutex_);
        position = stream_position_;
        forward = stream_view_forward_;
    }
    if (!physics_) return;

    // Build the queued collision shapes nearest first until the budget is
    // spent. The check follows each chunk, so a tick exceeds the budget by at
    // most one chunk. A chunk that lost its result meanwhile is skipped.
    const auto budget = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double, std::milli>(std::max(0.0f, CVar_CollisionBudgetMs.Get())));
    const auto deadline = std::chrono::steady_clock::now() + budget;
    collision_queue_.Visit([&](const macromc::StreamWorkQueue<ChunkCoord>::Entry& entry)
                             -> macromc::StreamVisit {
        if (std::chrono::steady_clock::now() >= deadline) return macromc::StreamVisit::kStop;
        const auto pending = pending_collision_.find(entry.item);
        if (pending == pending_collision_.end()) return macromc::StreamVisit::kConsume;
        physics_->SetChunkMesh(entry.item, *pending->second);
        pending_collision_.erase(pending);
        return macromc::StreamVisit::kConsume;
    });
    {
        // The broad phase optimization that is due costs time in proportion
        // to all bodies, so it has a timer of its own.
        auto optimize_scope = profiler_ ? profiler_->Scope("physics.broad_phase") : Profiler::ScopeHandle{};
        physics_->Maintain();
    }

    // The crosshair ray: from the eye, along the view, to the first block that
    // blocks movement. Water and other such classes are passed over.
    PlayerPickSnapshot pick;
    {
        pick.physics_chunks = physics_->GetChunkCount();
        pick.physics_bodies = physics_->GetBodyCount();
        VoxelPickHit hit;
        if (physics_->RayCast(position, forward, kPickReach, kSolidBlockClassMask, hit)) {
            // The mesh may be newer than the streamed chunk set; the chunk
            // data names the block.
            mi::TRef<WorldShellData> shell;
            if (world_data_ && primary_terrain_shell_ != kInvalidShellId) {
                shell = world_data_->GetShell(primary_terrain_shell_);
            }
            const mi::TRef<ChunkData> chunk =
                shell ? shell->GetChunk(BlockWorldToChunkCoord(hit.block)) : mi::TRef<ChunkData> {};
            if (chunk) {
                const glm::ivec3 local = BlockWorldToLocal(hit.block);
                pick.has_hit = true;
                pick.hit = hit;
                pick.block_id = chunk->GetBlockId(static_cast<uint32_t>(local.x), static_cast<uint32_t>(local.y),
                                                  static_cast<uint32_t>(local.z));
            }
        }
    }
    {
        std::lock_guard<std::mutex> lock(pick_mutex_);
        pick_snapshot_ = pick;
    }
}

PlayerPickSnapshot MacroMCApp::GetPickSnapshot() const {
    std::lock_guard<std::mutex> lock(pick_mutex_);
    return pick_snapshot_;
}

bool MacroMCApp::RenderFrame() {
    if (!view_ || !scene_ || !render_ctx_) return false;
    if (zmq_server_ && !zmq_initialized_) {
        zmq_server_->Initialize();
        zmq_initialized_ = true;
    }
    ++render_frame_count_;

    const RenderCameraSnapshot snap = render_ctx_->GetView();
    view_->camera_.position = snap.position;
    view_->camera_.direction = snap.forward;
    view_->camera_.up = snap.up;
    view_->camera_.fov_Y = snap.fov_y_rad;
    view_->camera_.near_plane = snap.near_plane;
    view_->camera_.far_plane = snap.far_plane;
    const RenderEnvironmentSnapshot environment = render_ctx_->GetEnvironment();
    scene_->directional_light_ = environment.directional_light;
    scene_->celestial_environment_ = environment.celestial_environment;

    std::vector<std::string> frame_export_requests;
    if (zmq_server_) frame_export_requests = zmq_server_->PollEvents();
    const bool zmq_reload_requested = zmq_server_ && zmq_server_->ConsumeReloadShadersRequest();
    const bool ui_reload_requested = debug_shader_reload_requested_.exchange(false);
    if (zmq_reload_requested || ui_reload_requested) {
        RHI::Get().WaitForIdle();
        RDGShaderLibrary::Get().RecompileUpdatedCachedShaders();
        std::vector<AppZmqServer::ShaderReloadError> errors;
        for (const auto& info : RDGShaderLibrary::Get().GetLastCompileErrors()) {
            errors.push_back({info.shader_name, info.source_location, info.error_message});
        }
        const bool reload_ok = errors.empty();
        if (zmq_reload_requested && zmq_server_)
            zmq_server_->ReplyReloadShaders(reload_ok, std::move(errors));
    }
    uint32_t debug_steps = debug_step_frames_remaining_.load(std::memory_order_acquire);
    bool consume_debug_step = false;
    if (debug_steps > 0) {
        consume_debug_step = debug_step_frames_remaining_.compare_exchange_strong(
            debug_steps, debug_steps - 1, std::memory_order_acq_rel);
    }
    const bool should_render_scene = !render_suspended_.load(std::memory_order_acquire)
        || one_frame_rendering_requested_.exchange(false, std::memory_order_acq_rel)
        || consume_debug_step;
    if (!should_render_scene) view_->cpu_profile_.Reset();

    RenderGraphBuilder builder;
    auto backbuffer = builder.Import(RHI::Get().GetBackBuffer());
    const auto backbuffer_desc = backbuffer->GetDesc();
    const bool snapshot_matches = suspended_scene_color_
        && suspended_scene_color_->GetDesc().format == backbuffer_desc.format
        && suspended_scene_color_->GetDesc().dimensions.width == backbuffer_desc.dimensions.width
        && suspended_scene_color_->GetDesc().dimensions.height == backbuffer_desc.dimensions.height;
    if (!should_render_scene && snapshot_matches) {
        RenderSuspendedDisplay(builder, backbuffer, suspended_scene_color_.Raw());
    } else {
        builder.AddPass("ClearBackBuffer", RDGPassType::kGeneric, {}, {}, {}, {},
            [bf = backbuffer]([[maybe_unused]] RDGPass* pass, RHICommandQueueGraphics& queue) {
                queue.ClearTexture(bf->GetRHI(), {0, 0, 0, 1});
            })->AddTextureH(backbuffer, RDGTextureUsageType::kTransferWrite);
    }

    TRef<RendererExports> exports;
    if (should_render_scene) {
        exports = Renderer::Get().Render(view_.get(), builder);
        if (!snapshot_matches) {
            suspended_scene_color_ = RDGTexture::Create2D(
                backbuffer_desc.dimensions.width, backbuffer_desc.dimensions.height,
                backbuffer_desc.format,
                RHITextureUsageFlagBits::kTransfer | RHITextureUsageFlagBits::kShaderResource);
            suspended_scene_color_->SetName("MacroMCSuspendedScene");
        }
        Helpers::CopyTexture(builder, backbuffer, suspended_scene_color_.Raw());
    }

    auto find_binding = [](const std::string& name) -> const AppZmqExportBinding* {
        for (const auto& binding : GetMacroMCFrameExportBindings()) {
            if (name == binding.name) return &binding;
        }
        return nullptr;
    };

    bool any_export_requests_pending = false;
    tonemapped_color_export_ = {};
    const bool wants_backbuffer = std::ranges::any_of(frame_export_requests,
        [](const std::string& name) { return name == "backbuffer"; });
    if (wants_backbuffer) {
        backbuffer->SetExport();
        any_export_requests_pending = true;
    }
    if (exports && !frame_export_requests.empty()) {
        const bool wants_color = std::ranges::any_of(frame_export_requests, [](const std::string& name) {
            return name == "color";
        });
        if (wants_color) {
            // The frame as the output draws it: resolved by the temporal
            // anti-aliasing and with the liquid layer composited. Without it
            // (a frame of another final output type) the binary radiance alone
            // is resolved here.
            RDGTexture * frame = exports->GetTexture("frame_radiance");
            PostProcessingFlags flags = PostProcessingFlagBits::eNone;
            if (!frame) {
                frame = exports->GetTexture("radiance");
                if (auto* taa = CVarRegistry::GetInstance().GetCVar<bool>("r.postprocessing.enable_taa");
                    taa && taa->Get()) {
                    flags = flags | PostProcessingFlagBits::eEnableTAA;
                }
            }
            if (frame) {
                tonemapped_color_export_ = builder.CreateTexture2D(
                    view_->film_width_, view_->film_height_, PixelFormatType::kB8G8R8A8_SRGB,
                    RHITextureUsageFlagBits::kRenderTarget | RHITextureUsageFlagBits::kShaderResource
                        | RHITextureUsageFlagBits::kTransfer
                );
                tonemapped_color_export_->SetName("MacroMCTonemappedColorExport");
                tonemapped_color_export_->SetExport();
                auto& renderer = Renderer::Get();
                renderer.DrawTextureToOutput(
                    view_.get(), builder, frame, Renderer::DrawToOutputMappingType::eRadianceToSRGB,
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
            if (name == "backbuffer" || name.rfind("rdg:", 0) == 0) continue;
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
    mi::TRef<mi::RenderGraph> graph;
    {
        mi::RendererViewCpuScope scope(view_->cpu_profile_.graph_compile_ms);
        graph = builder.Compile("MacroMCFrame");
    }
    {
        mi::RendererViewCpuScope scope(view_->cpu_profile_.graph_execute_ms);
        graph->Execute(pool_.Raw());
    }
    if (should_render_scene) {
        render_ctx_->SetFrameCpuProfile(view_->cpu_profile_);
        if (view_->auto_exposure_) {
            const auto & exposure = *view_->auto_exposure_;
            RenderAutoExposureDebug state;
            state.valid = true;
            state.delta_time_seconds = view_->delta_time_seconds_;
            state.current_exposure = GetOutputExposure(view_.get());
            state.target_exposure = exposure.target_exposure;
            state.metered_luminance = exposure.metered_luminance;
            state.last_histogram_frame = exposure.last_histogram_frame;
            render_ctx_->SetFrameAutoExposure(state);
        }
        // The timestamps of the graph exist after its execution. Suspended
        // display graphs leave the scene profiling history untouched.
        render_ctx_->SetFrameProfiling(graph->GetProfilingContext());
    }

    if (any_export_requests_pending) {
        RHI::Get().WaitForIdle();
        exported_render_results_.clear();
        std::vector<std::string> skipped_exports;
        for (const auto& name : frame_export_requests) {
            if (name.rfind("rdg:", 0) == 0) continue;
            const auto* binding = find_binding(name);
            RDGTexture* texture = nullptr;
            PixelFormatType format = PixelFormatType::kUnknown;
            if (name == "backbuffer") {
                texture = backbuffer;
                format = backbuffer->GetDesc().format;
            } else if (binding && binding->is_tonemapped) {
                texture = tonemapped_color_export_.Raw();
                format = PixelFormatType::kB8G8R8A8_SRGB;
            } else if (binding && exports) {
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
    return should_render_scene;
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
    while (!stop_requested_.load(std::memory_order_relaxed) && !glfwWindowShouldClose(window_)) {
        const float frame_dt = pacer.BeginFrame();
        // Clear app-level key edges before GLFW fills them this frame.
        if (input_) input_->BeginFrame();
        glfwPollEvents();

        // Esc toggles the menu (cursor + player input).
        if (input_ && input_->WasKeyPressed(input::Key::kEscape)) {
            ToggleMenu();
        }
        if (input_ && input_->WasKeyPressed(input::Key::kGrave)) {
            ToggleConsole();
        }

        // Input arbitration: any focused/hovered ImGui panel owns the keyboard
        // and mouse, so the gameplay tick must not see those events.
        if (input_) {
            const bool ui_owns_input = ui_ &&
                (ui_->WantCaptureKeyboard() ||
                 (!input_->IsMouseCaptured() && ui_->WantCaptureMouse()));
            input_->SetGameplayEnabled(!menu_open_ && !ui_owns_input);
        }

        TickUi(frame_dt);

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
    while (!stop_requested_.load(std::memory_order_relaxed) && !glfwWindowShouldClose(window_)) {
        const float frame_dt = pacer.BeginFrame();
        if (input_) input_->BeginFrame();
        glfwPollEvents();

        // Esc toggles the menu (cursor + player input).
        if (input_ && input_->WasKeyPressed(input::Key::kEscape)) {
            ToggleMenu();
        }
        if (input_ && input_->WasKeyPressed(input::Key::kGrave)) {
            ToggleConsole();
        }

        if (input_) {
            const bool ui_owns_input = ui_ &&
                (ui_->WantCaptureKeyboard() ||
                 (!input_->IsMouseCaptured() && ui_->WantCaptureMouse()));
            input_->SetGameplayEnabled(!menu_open_ && !ui_owns_input);
        }
        TickUi(frame_dt);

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
        stream_view_forward_ = player_->GetForward();
    }
    if (!render_ctx_) return;

    const float alpha = static_cast<float>(client_tick_accumulator_.GetAlpha());
    RenderCameraSnapshot view;
    view.position = player_->GetInterpolatedPosition(alpha);
    view.forward = glm::dvec3(player_->GetForward());
    view.up = glm::dvec3(0.0, 1.0, 0.0);
    view.fov_y_rad = view_fov_y_rad_;
    view.near_plane = view_near_plane_;
    view.far_plane = view_far_plane_;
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
    if (physics_) {
        MI_LOG(MIInfraLogType::kInfo,
            "MacroMC physics chunks={} bodies={} pending_collision={}",
            physics_->GetChunkCount(), physics_->GetBodyCount(), pending_collision_.size());
    }
    MI_LOG(MIInfraLogType::kInfo, "MacroMC block edits applied={} rejected={} last={} (tick {})",
        block_edits_applied_, block_edits_rejected_, last_block_edit_, last_block_edit_tick_);
    if (lfc_service_) {
        MI_LOG(MIInfraLogType::kInfo,
            "MacroMC LFC service nodes={} retained={} outstanding={} queued={} "
            "pending_commands={} exact_hits={} exact_misses={} lod_hits={} "
            "generated_chunks={} generated_nodes={}",
            lfc_service_->GetNodeCount(), lfc_service_->GetRetainedNodeCount(),
            lfc_service_->GetOutstandingUnitCount(), lfc_service_->GetQueuedUnitCount(),
            lfc_service_->GetPendingCommandCount(), lfc_service_->GetExactHitCount(),
            lfc_service_->GetExactMissCount(), lfc_service_->GetLodHitCount(),
            lfc_service_->GetGeneratedChunkCount(), lfc_service_->GetGeneratedNodeCount());
    }
}

void MacroMCApp::SetMenuOpen(bool open) {
    if (menu_open_ == open) return;
    menu_open_ = open;
    if (input_) {
        input_->SetMouseCaptured(!open);
        input_->SetGameplayEnabled(!open);
        if (open) (void) input_->ConsumeViewDelta();
    }
    if (ui_) {
        // Hiding the windows leaves what the menu shows the next time it opens.
        ui_->SetConsoleVisible(open && config_.show_console);
        UpdateDebugVisibility();
    }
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

mi::CommandExecuteResult MacroMCApp::ExecuteConsoleCommand(const mi::CommandMatchResult& match) {
    if (!match.command) return {false, "invalid command", {}};
    const bool on_main = std::this_thread::get_id() == main_thread_id_;
    const bool on_gameplay = GetCurrentThreadType() == ThreadType::kGameplayThread;
    const bool on_render = GetCurrentThreadType() == ThreadType::kRenderThread;
    const std::string_view name = match.command->GetName();
    // The block in hand is chosen by the wheel and placed on the gameplay
    // thread, so its command runs there too.
    const bool hand_command = name == "mc.player.hand";
    const bool main_command = !hand_command
        && (name.starts_with("mc.player.") || name.starts_with("mc.ui.")
            || name.starts_with("mc.camera.") || name.starts_with("mc.map.") || name == "mc.menu");
    // Block edits change the world, which the gameplay thread owns.
    const bool gameplay_command = hand_command || name.starts_with("mc.profiler.")
                                  || name.starts_with("mc.world.") || name.starts_with("mc.time.");
    // These read state that any thread may read, or only ask for a stop.
    const bool thread_safe_command = name == "mc.debug.dump" || name == "mc.quit" ||
                                     name == "mc.map.sample" || name == "mc.player.pick";

    auto execute = [this, match] {
        const auto result = match.command->Execute(match);
        if (!result.message.empty()) {
            MI_LOG(result.ok ? MIInfraLogType::kInfo : MIInfraLogType::kWarning,
                "{}", result.message);
        }
    };
    if (bypass_render_thread_ || thread_safe_command
        || (main_command && on_main) || (gameplay_command && on_gameplay)
        || (!main_command && !gameplay_command && on_render)) {
        return match.command->Execute(match);
    }

    bool queued = false;
    std::string target;
    if (main_command) {
        target = "main";
        queued = PostToMainThread(std::move(execute));
    } else if (gameplay_command) {
        target = "gameplay";
        queued = PostToGameplayThread(std::move(execute));
    } else if (render_ctx_) {
        target = "render";
        queued = render_ctx_->ExecuteOnRenderThread(std::move(execute));
    }
    if (!queued) return {false, "failed to queue command", {}};
    return {true, "queued on " + target + " thread", {}};
}

// =============================================================================
// UI
// =============================================================================
void MacroMCApp::TickUi(float frame_dt) {
    if (!ui_) return;
    // While the game has the mouse captured, the windows must not react to it.
    const bool interactive = !input_ || !input_->IsMouseCaptured();
    ui_->BeginFrame(frame_dt);
    ui_->Draw(interactive);
    ui_->EndFrame();
}

void MacroMCApp::ToggleConsole() {
    SetConsoleVisible(!IsConsoleVisible());
}

ui::DebugSnapshot MacroMCApp::MakeDebugSnapshot() {
    ui::DebugSnapshot result;
    result.render_suspended = IsRenderSuspended();
    if (player_) {
        result.camera.position = player_->GetPosition();
        result.camera.yaw_degrees = glm::degrees(player_->GetYaw());
        result.camera.pitch_degrees = glm::degrees(player_->GetPitch());
    }
    result.camera.fov_y_degrees = glm::degrees(view_fov_y_rad_);
    result.camera.near_plane = view_near_plane_;
    result.camera.far_plane = view_far_plane_;
    result.bookmark_names = GetCameraBookmarkNames();
    result.bookmark_positions = GetCameraBookmarkPositions();

    // The render thread renders at its own rate. This loop is paced to the
    // display rate, so its own interval says nothing about the frame rate.
    if (render_ctx_) {
        const RenderFrameTiming timing = render_ctx_->GetFrameTiming();
        result.frame.fps = timing.frame > 0.0f ? 1.0f / timing.frame : 0.0f;
        result.frame.frame_ms = timing.frame * 1000.0f;
        result.frame.work_ms = timing.work * 1000.0f;
        result.frame.rhi_wait_ms = timing.submit_wait * 1000.0f;
        result.frame.gpu_wait_ms = timing.gpu_wait * 1000.0f;
        result.frame.gpu_ms = timing.gpu * 1000.0f;

        for (const RenderFrameSample& sample : render_ctx_->GetFrameHistory()) {
            result.frame_history.push_back({sample.index, sample.frame_ms, sample.work_ms,
                                            sample.rhi_wait_ms, sample.gpu_wait_ms,
                                            sample.gpu_ms, sample.command_drain_ms,
                                            sample.render_callback_ms, sample.renderer_cpu});
        }
        // The section names are copied once per published list.
        const auto sections = render_ctx_->GetGpuSections();
        if (sections && sections != debug_gpu_sections_source_) {
            debug_gpu_sections_source_ = sections;
            auto converted = std::make_shared<std::vector<ui::DebugGpuSection>>();
            converted->reserve(sections->size());
            for (const RenderGpuSection& section : *sections) {
                converted->push_back({section.name, section.ms});
            }
            debug_gpu_sections_ = std::move(converted);
        }
        result.gpu_sections = debug_gpu_sections_;

        const RenderDebugSnapshot render = render_ctx_->GetDebugSnapshot();
        const mi::GigaVoxelStreamingStats& chunks = render.shells.streaming;
        const mi::GigaVoxelLFCStreamingStats& lfc = render.shells.lfc;
        static_assert(ui::DebugRenderSnapshot::kLfcLevels == mi::kGigaVoxelLFCMaxLevel + 1);
        ui::DebugRenderSnapshot& out = result.render;
        out.deferred_uploads = render.deferred_chunk_uploads;
        out.vc_opaque_draws = render.giga_voxel_opaque_draws;
        out.vc_masked_draws = render.giga_voxel_masked_draws;
        out.chunks_host_only = chunks.host_only_chunks;
        out.chunks_uploading = chunks.uploading_chunks;
        out.chunks_resident = chunks.resident_chunks;
        out.chunks_evicting = chunks.evicting_chunks;
        out.chunks_resident_vc = chunks.resident_vc_chunks;
        out.chunks_resident_tfc = chunks.resident_tfc_chunks;
        out.uploads_started = chunks.uploads_started;
        out.uploads_published = chunks.uploads_published;
        out.chunks_evicted = chunks.chunks_evicted;
        out.chunks_host_bytes = chunks.host_bytes;
        out.chunks_resident_bytes = chunks.resident_bytes;
        out.chunks_pending_bytes = chunks.pending_bytes;
        out.lfc_registered = lfc.registered_nodes;
        out.lfc_host = lfc.host_nodes;
        out.lfc_uploading = lfc.uploading_nodes;
        out.lfc_resident = lfc.resident_nodes;
        out.lfc_empty = lfc.empty_nodes;
        out.lfc_raster = lfc.raster_nodes;
        out.lfc_rt = lfc.rt_nodes;
        out.lfc_raster_unresolved = lfc.raster_unresolved_nodes;
        out.lfc_rt_unresolved = lfc.rt_unresolved_nodes;
        out.lfc_pending_requests = lfc.pending_requests;
        out.lfc_raster_occluded = lfc.raster_occluded_nodes;
        out.lfc_host_bytes = lfc.host_bytes;
        out.lfc_resident_bytes = lfc.resident_bytes;
        out.lfc_pending_bytes = lfc.pending_bytes;
        out.lfc_registered_by_level = lfc.registered_by_level;
        out.lfc_resident_by_level = lfc.resident_by_level;
        out.lfc_raster_by_level = lfc.raster_by_level;
        out.lfc_rt_by_level = lfc.rt_by_level;
    }
    {
        std::lock_guard lock(gameplay_debug_mutex_);
        const GameplayDebugSnapshot& s = gameplay_debug_snapshot_;
        ui::DebugStreamingSnapshot& out = result.streaming;
        out.tick_index = s.tick_index;
        out.stream_age_ms = s.stream_age_ms;
        out.registry_chunks = static_cast<uint32_t>(s.registry_entries);
        out.envelope_chunks = static_cast<uint32_t>(s.envelope);
        out.pending_unloads = static_cast<uint32_t>(s.pending_unloads);
        out.dirty_chunks = static_cast<uint32_t>(s.dirty);
        out.mesh_requests = static_cast<uint32_t>(s.mesh_requests);
        out.meshes_in_flight = static_cast<uint32_t>(s.meshes_in_flight);
        out.pending_uploads = static_cast<uint32_t>(s.pending_uploads);
        out.pending_removals = static_cast<uint32_t>(s.pending_removals);
        out.chunks_ready_total = static_cast<uint32_t>(s.chunks_ready_total);
        out.lfc_jobs = static_cast<uint32_t>(s.lfc_jobs);
        out.lfc_queued = static_cast<uint32_t>(s.lfc_queue);
        out.lfc_deferred = static_cast<uint32_t>(s.lfc_deferred);
        out.lfc_cached_nodes = static_cast<uint32_t>(s.lfc_cached);
        out.lfc_chunks_generated = s.lfc_chunks_generated;
        out.lfc_nodes_generated = s.lfc_generated_nodes;
        out.lfc_pending_commands = static_cast<uint32_t>(s.lfc_pending_commands);
        out.lfc_exact_hits = s.lfc_exact_hits;
        out.lfc_exact_misses = s.lfc_exact_misses;
        out.lfc_lod_hits = s.lfc_lod_hits;
        out.held_block = s.held_block;
        result.metrics = debug_metrics_;
        result.terrain = debug_macro_terrain_;
    }
    return result;
}

void MacroMCApp::TeleportPlayer(const glm::dvec3& position, std::optional<float> yaw_rad,
                                std::optional<float> pitch_rad) {
    if (!player_) return;
    player_->SnapTo(position);
    if (yaw_rad || pitch_rad) {
        player_->SetViewAngles(yaw_rad.value_or(player_->GetYaw()),
                               pitch_rad.value_or(player_->GetPitch()));
    }
    PublishPlayerView();
}

MacroMCCameraBookmark MacroMCApp::CaptureCameraBookmark(std::string name) const {
    MacroMCCameraBookmark bookmark;
    bookmark.name = std::move(name);
    if (player_) {
        bookmark.position = player_->GetPosition();
        bookmark.direction = player_->GetForward();
    }
    bookmark.fov_y = view_fov_y_rad_;
    bookmark.near_plane = view_near_plane_;
    bookmark.far_plane = view_far_plane_;
    return bookmark;
}

void MacroMCApp::PersistConfig() {
    if (config_path_.empty()) return;
    if (ui_) config_.console_history = ui_->GetHistory();
    const auto result = SaveMacroMCConfig(config_path_, config_);
    if (!result.ok()) MI_WARN("MacroMC config save failed: {}", result.message);
}

bool MacroMCApp::SaveCameraBookmark(std::string name) {
    if (name.empty()) {
        size_t suffix = config_.bookmarks.size() + 1;
        do {
            name = "camera_" + std::to_string(suffix++);
        } while (std::ranges::any_of(config_.bookmarks,
            [&](const auto& b) { return b.name == name; }));
    }
    if (std::ranges::any_of(config_.bookmarks, [&](const auto& b) { return b.name == name; })) {
        MI_WARN("Camera bookmark '{}' already exists.", name);
        return false;
    }
    config_.bookmarks.push_back(CaptureCameraBookmark(name));
    PersistConfig();
    MI_INFO("Saved camera bookmark '{}'.", name);
    return true;
}

bool MacroMCApp::ApplyCameraBookmark(size_t index) {
    if (index >= config_.bookmarks.size() || !player_) return false;
    const auto& bookmark = config_.bookmarks[index];
    player_->SnapTo(bookmark.position);
    const glm::vec3 direction = glm::normalize(bookmark.direction);
    player_->SetViewAngles(std::atan2(direction.x, -direction.z),
        std::asin(std::clamp(direction.y, -1.0f, 1.0f)));
    view_fov_y_rad_ = bookmark.fov_y;
    view_near_plane_ = bookmark.near_plane;
    view_far_plane_ = bookmark.far_plane;
    PublishPlayerView();
    MI_INFO("Applied camera bookmark '{}'.", bookmark.name);
    return true;
}

bool MacroMCApp::ApplyCameraBookmark(const std::string& name) {
    for (size_t i = 0; i < config_.bookmarks.size(); ++i) {
        if (config_.bookmarks[i].name == name) return ApplyCameraBookmark(i);
    }
    return false;
}

bool MacroMCApp::UpdateCameraBookmark(size_t index) {
    if (index >= config_.bookmarks.size()) return false;
    const std::string name = config_.bookmarks[index].name;
    config_.bookmarks[index] = CaptureCameraBookmark(name);
    PersistConfig();
    MI_INFO("Updated camera bookmark '{}'.", name);
    return true;
}

bool MacroMCApp::UpdateCameraBookmark(const std::string& name) {
    for (size_t i = 0; i < config_.bookmarks.size(); ++i) {
        if (config_.bookmarks[i].name == name) return UpdateCameraBookmark(i);
    }
    return false;
}

bool MacroMCApp::DeleteCameraBookmark(size_t index) {
    if (index >= config_.bookmarks.size()) return false;
    const std::string name = config_.bookmarks[index].name;
    config_.bookmarks.erase(config_.bookmarks.begin() + index);
    PersistConfig();
    MI_INFO("Deleted camera bookmark '{}'.", name);
    return true;
}

bool MacroMCApp::DeleteCameraBookmark(const std::string& name) {
    for (size_t i = 0; i < config_.bookmarks.size(); ++i) {
        if (config_.bookmarks[i].name == name) return DeleteCameraBookmark(i);
    }
    return false;
}

std::vector<std::string> MacroMCApp::GetCameraBookmarkNames() const {
    std::vector<std::string> names;
    names.reserve(config_.bookmarks.size());
    for (const auto& bookmark : config_.bookmarks) names.push_back(bookmark.name);
    return names;
}

std::vector<glm::dvec3> MacroMCApp::GetCameraBookmarkPositions() const {
    std::vector<glm::dvec3> positions;
    positions.reserve(config_.bookmarks.size());
    for (const auto& bookmark : config_.bookmarks) positions.push_back(bookmark.position);
    return positions;
}

std::shared_ptr<const macromc::MacroTerrainData> MacroMCApp::GetMacroTerrain() const {
    std::lock_guard lock(gameplay_debug_mutex_);
    return debug_macro_terrain_;
}

void MacroMCApp::SetConsoleVisible(bool visible) {
    config_.show_console = visible;
    if (ui_) ui_->SetConsoleVisible(visible);
    // Outside the menu the console needs the mouse, and the game waits.
    if (input_ && !menu_open_) {
        input_->SetMouseCaptured(!visible);
        input_->SetGameplayEnabled(!visible);
        (void) input_->ConsumeViewDelta();
    }
    PersistConfig();
}

bool MacroMCApp::IsConsoleVisible() const {
    return ui_ && ui_->IsConsoleVisible();
}

void MacroMCApp::UpdateDebugVisibility() {
    if (!ui_) return;
    // With a closed menu the window takes no input, so it is up only as the
    // overlay.
    ui_->SetDebugVisible(config_.show_debug && (menu_open_ || config_.debug_overlay));
}

bool MacroMCApp::IsDebugVisible() const {
    return ui_ && ui_->IsDebugVisible();
}

void MacroMCApp::ShowDebugWindow(bool visible) {
    config_.show_debug = visible;
    // The overlay is the window kept up: hiding the window turns it off, and
    // with a closed menu it is the only way to show the window.
    if (!visible || !menu_open_) config_.debug_overlay = visible;
    if (ui_) ui_->SetDebugOverlay(config_.debug_overlay);
    UpdateDebugVisibility();
    PersistConfig();
}

void MacroMCApp::SetDebugOverlay(bool enabled) {
    // The overlay is the window kept up: it comes with the window.
    config_.debug_overlay = enabled;
    if (enabled) config_.show_debug = true;
    if (ui_) ui_->SetDebugOverlay(enabled);
    UpdateDebugVisibility();
    PersistConfig();
}

bool MacroMCApp::IsDebugOverlay() const {
    return config_.debug_overlay;
}

bool MacroMCApp::ShowDebugTab(const std::string& name) {
    const auto tab = ui::ParseDebugTab(name);
    if (!tab || !ui_) return false;
    ui_->SelectTab(*tab);
    ShowDebugWindow(true);
    return true;
}

MACROMC_NAMESPACE_END
