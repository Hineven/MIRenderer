#include "viewer_app.h"

#include <fstream>
#include <algorithm>
#include <ranges>
#include <unordered_map>
#include "vulkan/vulkan.hpp"
#include <glfw/glfw3.h>
#include <imgui.h>
#include <nlohmann/json.hpp>
#include "imgui_impl_glfw.h"

#include "rhi/vk/vk_export.h"
#include "rdg/rdg_pool.h"
#include "rhi/rhi_buffer.h"
#include "rhi/rhi_texture.h"
#include "core/util/debug_prof.h"
#include "core/task.h"
#include "renderer/mi_renderer.h"
#include "renderer/mi_resource_allocator.h"
#include "dlss/ngx_context.h"
#include "renderer/mi_scene.h"
#include "renderer/mi_texture.h"
#include "renderer/mi_static_mesh.h"
#include "renderer/mi_cvar.h"

#include "rdg/rdg_shader.h"
#include "util/texture_loader.h"
#include "util/gltf_loader.h"

#include "3d_viewer.h"
#include "core/util/command_line.h"
#include "viewer_zmq.h"
#include "viewer_commands.h"
#include "viewer_control.h"
#include "renderer/mi_renderer_export.h"
#include "core/pixel_format.h"

MI_NAMESPACE_BEGIN

// Modal popup on shader compilation errors. Synced into the platform popup switch
// every frame (see ProcessDelayedOps); --no-shader-popup forces it off at startup.
// Disable for automated/headless sessions: hot-reload failures then keep the renderer
// running and surface via the reload_shaders RPC reply.
static CVar<bool> CVar_ShaderErrorPopup(
    "r.shader.error_popup",
    "Show a modal popup on shader compilation errors (disable for automated sessions)",
    true);

// Best-effort file:line parse from a DXC error message. Skips a Windows drive
// letter prefix ("F:/...") before looking for the path:line: colon pair.
static ViewerZmqServer::ShaderReloadError MakeShaderReloadError(
    const RDGShaderLibrary::ShaderCompileErrorInfo& info
) {
    ViewerZmqServer::ShaderReloadError out;
    out.shader_name = info.shader_name;
    out.source_location = info.source_location;
    out.message = info.error_message;
    const std::string& msg = info.error_message;
    size_t path_begin = 0;
    if (msg.size() > 2 && std::isalpha((unsigned char)msg[0]) && msg[1] == ':'
        && (msg[2] == '/' || msg[2] == '\\')) {
        path_begin = 2; // skip drive letter
    }
    auto c1 = msg.find(':', path_begin + 1);
    if (c1 != std::string::npos) {
        std::string pf = msg.substr(path_begin, c1 - path_begin);
        if (pf.find_first_of("/\\") != std::string::npos) {
            out.file = (path_begin == 0) ? pf : msg.substr(0, c1);
            auto c2 = msg.find(':', c1 + 1);
            if (c2 != std::string::npos) {
                try { out.line = std::stoi(msg.substr(c1 + 1, c2 - c1 - 1)); } catch (...) {}
            }
        }
    }
    return out;
}

static bool ReadbackRDGTextureToBytes(
    RDGTexture* rdg_tex,
    PixelFormatType fmt,
    std::vector<std::byte>& out_bytes,
    uint32_t& out_w,
    uint32_t& out_h
);

static bool ReadbackRDGBufferToBytes(
    RDGBuffer* rdg_buf,
    std::vector<std::byte>& out_bytes
);


const ViewerFrameExportBinding* FindViewerFrameExportBinding(std::string_view name) {
    static const std::unordered_map<std::string_view, ViewerFrameExportBinding> kBindings = {
        {"radiance",                {"radiance", nullptr, PixelFormatType::kUnknown, false}},
        {"color",                   {"tonemapped_color", "radiance", PixelFormatType::kB8G8R8A8_SRGB, true}},
        {"overlay",                 {"overlay", nullptr, PixelFormatType::kUnknown, false}},
        {"depth",                   {"depth", nullptr, PixelFormatType::kUnknown, false}},
        {"transmittance",           {"transmittance", nullptr, PixelFormatType::kUnknown, false}},
        {"visibility",              {"visibility", nullptr, PixelFormatType::kUnknown, false}},
        {"normal",                  {"normal", nullptr, PixelFormatType::kUnknown, false}},
        {"geometry_normal",         {"geometry_normal", nullptr, PixelFormatType::kUnknown, false}},
        {"albedo",                  {"albedo", nullptr, PixelFormatType::kUnknown, false}},
        {"diffuse_direct",          {"diffuse_direct", nullptr, PixelFormatType::kUnknown, false}},
        {"diffuse_indirect",        {"diffuse_indirect", nullptr, PixelFormatType::kUnknown, false}},
        {"denoised_diffuse_direct", {"denoised_diffuse_direct", nullptr, PixelFormatType::kUnknown, false}},
        {"denoised_diffuse_indirect", {"denoised_diffuse_indirect", nullptr, PixelFormatType::kUnknown, false}},
        {"cloud_radiance",          {"cloud_radiance", nullptr, PixelFormatType::kUnknown, false}},
        {"motion_vector",           {"motion_vector", nullptr, PixelFormatType::kUnknown, false}},
        {"pathtracing",             {"path_tracing_film", nullptr, PixelFormatType::kUnknown, false}},
        {"tonemapped_pathtracing",  {"tonemapped_path_tracing", "path_tracing_film", PixelFormatType::kB8G8R8A8_SRGB, true}},
    };
    auto it = kBindings.find(name);
    return it != kBindings.end() ? &it->second : nullptr;
}

const std::vector<std::string>& GetSupportedViewerFrameExportNames() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> result;
        result.reserve(18);
        result.emplace_back("radiance");
        result.emplace_back("color");
        result.emplace_back("overlay");
        result.emplace_back("depth");
        result.emplace_back("transmittance");
        result.emplace_back("visibility");
        result.emplace_back("normal");
        result.emplace_back("geometry_normal");
        result.emplace_back("albedo");
        result.emplace_back("diffuse_direct");
        result.emplace_back("diffuse_indirect");
        result.emplace_back("denoised_diffuse_direct");
        result.emplace_back("denoised_diffuse_indirect");
        result.emplace_back("cloud_radiance");
        result.emplace_back("motion_vector");
        result.emplace_back("pathtracing");
        result.emplace_back("tonemapped_pathtracing");
        return result;
    }();
    return names;
}

namespace {

struct PendingViewerFrameExportRequest {
    std::string name;
};

bool HasExportRequestForId(
    const std::vector<PendingViewerFrameExportRequest>& requests,
    const char* export_id
) {
    return std::ranges::any_of(requests, [export_id](const PendingViewerFrameExportRequest& request) {
        const auto* binding = FindViewerFrameExportBinding(request.name);
        return binding && std::strcmp(binding->export_id, export_id) == 0;
    });
}

bool HasTonemappedColorExportRequest(const std::vector<PendingViewerFrameExportRequest>& requests) {
    return HasExportRequestForId(requests, "tonemapped_color");
}

bool HasTonemappedPathTracingExportRequest(const std::vector<PendingViewerFrameExportRequest>& requests) {
    return HasExportRequestForId(requests, "tonemapped_path_tracing");
}

bool HasPathTracingExportRequest(const std::vector<PendingViewerFrameExportRequest>& requests) {
    return HasExportRequestForId(requests, "path_tracing_film")
        || HasExportRequestForId(requests, "tonemapped_path_tracing");
}

void PrepareTonemappedExportTexture(
    ViewerApp& app,
    RenderGraphBuilder& builder,
    RDGTexture * source_texture,
    TRef<RDGTexture>& output_texture,
    const char * output_name,
    PostProcessingFlags post_processing_flags
) {
    output_texture = {};
    if (!app.view_ || !source_texture) {
        return;
    }

    output_texture = builder.CreateTexture2D(
        app.view_->film_width_,
        app.view_->film_height_,
        PixelFormatType::kB8G8R8A8_SRGB,
        RHITextureUsageFlagBits::kRenderTarget | RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kTransfer
    );
    output_texture->SetName(output_name);
    output_texture->SetExport();

    auto& renderer = Renderer::Get();
    renderer.DrawTextureToOutput(
        app.view_.get(),
        builder,
        source_texture,
        Renderer::DrawToOutputMappingType::eRadianceToSRGB,
        post_processing_flags,
        output_texture.Raw(),
        RHILoadOpType::kClear
    );
    renderer.DrawTextureToOutput(
        app.view_.get(),
        builder,
        app.view_->overlay_.Raw(),
        Renderer::DrawToOutputMappingType::eLinearToSRGB,
        PostProcessingFlagBits::eNone,
        output_texture.Raw(),
        RHILoadOpType::kLoad
    );
}

void PrepareSpecialFrameExports(
    ViewerApp& app,
    RenderGraphBuilder& builder,
    const RendererExports& exports,
    const std::vector<PendingViewerFrameExportRequest>& requests
) {
    app.tonemapped_color_export_ = {};
    app.tonemapped_path_tracing_export_ = {};
    if (!app.view_) {
        return;
    }

    auto& renderer = Renderer::Get();
    PostProcessingFlags scene_color_flags = PostProcessingFlagBits::eNone;
    if (auto* taa_cvar = CVarRegistry::GetInstance().GetCVar<bool>("r.postprocessing.enable_taa");
        taa_cvar != nullptr && taa_cvar->Get()) {
        scene_color_flags = scene_color_flags | PostProcessingFlagBits::eEnableTAA;
    }

    if (HasTonemappedColorExportRequest(requests)) {
        PrepareTonemappedExportTexture(
            app,
            builder,
            exports.GetTexture("radiance"),
            app.tonemapped_color_export_,
            "ViewerTonemappedColorExport",
            scene_color_flags
        );
    }

    if (HasPathTracingExportRequest(requests) && !app.view_->did_render_path_tracing_this_frame_) {
        renderer.RenderPathTracingForExport(app.view_.get(), builder);
    }

    if (HasTonemappedPathTracingExportRequest(requests)) {
        PrepareTonemappedExportTexture(
            app,
            builder,
            exports.GetTexture("path_tracing_film"),
            app.tonemapped_path_tracing_export_,
            "ViewerTonemappedPathTracingExport",
            PostProcessingFlagBits::eNone
        );
    }
}

static bool MarkRequestedFrameExport(ViewerApp& app, const RendererExports& exports, std::string_view name) {
    const auto* binding = FindViewerFrameExportBinding(name);
    if (!binding) return false;

    if (binding->is_tonemapped) {
        if (std::strcmp(binding->export_id, "tonemapped_color") == 0 && app.tonemapped_color_export_) {
            app.tonemapped_color_export_->SetExport();
            return true;
        }
        if (std::strcmp(binding->export_id, "tonemapped_path_tracing") == 0 && app.tonemapped_path_tracing_export_) {
            app.tonemapped_path_tracing_export_->SetExport();
            return true;
        }
        return false;
    }

    return exports.RequestExport(binding->export_id);
}

static bool PackRequestedFrameExport(
    ViewerApp& app,
    const RendererExports& exports,
    const std::string& name
) {
    const auto* binding = FindViewerFrameExportBinding(name);
    if (!binding) return false;

    RDGTexture* texture = nullptr;
    PixelFormatType format = PixelFormatType::kUnknown;

    if (binding->is_tonemapped) {
        if (std::strcmp(binding->export_id, "tonemapped_color") == 0) {
            texture = app.tonemapped_color_export_.Raw();
            format = PixelFormatType::kB8G8R8A8_SRGB;
        } else if (std::strcmp(binding->export_id, "tonemapped_path_tracing") == 0) {
            texture = app.tonemapped_path_tracing_export_.Raw();
            format = PixelFormatType::kB8G8R8A8_SRGB;
        }
    } else {
        texture = exports.GetTexture(binding->export_id);
        if (texture) {
            format = texture->GetDesc().format;
        }
    }

    if (!texture) {
        return false;
    }

    std::vector<std::byte> bytes;
    uint32_t w = 0;
    uint32_t h = 0;
    if (!ReadbackRDGTextureToBytes(texture, format, bytes, w, h)) {
        return false;
    }

    ViewerApp::ExportedRenderResult res;
    res.bytes = std::move(bytes);
    res.width = w;
    res.height = h;
    res.format = format;
    res.name = name;
    app.exported_render_results_.push_back(std::move(res));
    return true;
}

} // namespace

// Generic helper: read back an RDG texture into CPU bytes.
// Returns true on success and fills out parameters.
static bool ReadbackRDGTextureToBytes(
    RDGTexture* rdg_tex,
    PixelFormatType fmt,
    std::vector<std::byte>& out_bytes,
    uint32_t& out_w,
    uint32_t& out_h
) {
    if (!rdg_tex) return false;
    auto tex = rdg_tex->GetRHI();
    if (!tex) return false;
    if (!(tex->GetUsage() & RHITextureUsageFlagBits::kTransferSrc)) {
        MI_WARN("ReadbackRDGTextureToBytes: texture does not have kTransferSrc usage, cannot read back.");
        return false;
    }

    auto& rhi = RHI::Get();
    auto& queue = rhi.GetGraphicsCommandQueue();

    // 3D texture readback is not supported yet: the readback buffer below only covers
    // w*h texels while CopyTextureToBuffer copies the full depth extent, which would
    // overflow the buffer. 2DArray textures are fine (depth == 1, only layer 0 is
    // copied). mi_check (not mi_assert) so the guard also fires under NDEBUG builds.
    mi_check(tex->GetDepth() == 1,
        "ReadbackRDGTextureToBytes: 3D texture readback is not supported yet "
        "(texture '{}' has depth {}).", rdg_tex->GetName(), tex->GetDepth());

    const uint32_t w = tex->GetWidth();
    const uint32_t h = tex->GetHeight();
    const size_t bpp = GetPixelFormatBytesPerPixel(fmt);
    const size_t byte_size = size_t(w) * size_t(h) * bpp;

    auto readback = rhi.CreateBuffer(byte_size, RHIBufferUsageFlagBits::kReadback);

    queue.MemoryBarrier();
    queue.TextureBarrier(tex, RHITextureLayoutType::kTransferSrcOptimal,
        RHIPipelineStageFlagBits::kAll, RHIPipelineStageFlagBits::kAll,
        RHIGPUAccessFlagBits::kNone, RHIGPUAccessFlagBits::kRead);
    queue.CopyTextureToBuffer(tex, readback.Raw());

    // Mark usage for RDG lifetime/alias tracking as in existing patterns
    rdg_tex->Use(
        RHIPipelineStageFlagBits::kTransfer,
        RHIGPUAccessFlagBits::kTransferRead,
        RHITextureLayoutType::kTransferSrcOptimal
    );

    queue.MemoryBarrier();
    queue.WaitForIdle("Readback RDGTexture");

    out_bytes.resize(byte_size);
    void* ptr = readback->Map();
    if (ptr && byte_size > 0) {
        std::memcpy(out_bytes.data(), ptr, byte_size);
    }
    readback->Unmap();

    out_w = w;
    out_h = h;
    return true;
}

// Generic helper: read back an RDG buffer into CPU bytes.
// Storage buffers carry transfer-src usage in the Vulkan backend, so no
// pre-marking is required; SetExport is still needed for lifetime/aliasing.
static bool ReadbackRDGBufferToBytes(
    RDGBuffer* rdg_buf,
    std::vector<std::byte>& out_bytes
) {
    if (!rdg_buf) return false;
    auto span = rdg_buf->GetRHI();
    if (!span.IsValid()) return false;

    // Copy the logical (user requested) size; the RHI span may be padded for pooling.
    size_t byte_size = rdg_buf->GetAllocationSize();
    if (byte_size == 0 || byte_size > span.size) byte_size = span.size;
    if (byte_size == 0) return false;

    auto& rhi = RHI::Get();
    auto& queue = rhi.GetGraphicsCommandQueue();

    auto readback = rhi.CreateBuffer(byte_size, RHIBufferUsageFlagBits::kReadback);

    queue.MemoryBarrier();
    queue.CopyBuffer(span, RHIBufferSpan{readback.Raw(), 0, byte_size});

    // Mark usage for RDG lifetime/alias tracking as in existing patterns
    rdg_buf->Use(RHIPipelineStageFlagBits::kTransfer, RHIGPUAccessFlagBits::kTransferRead);

    queue.MemoryBarrier();
    queue.WaitForIdle("Readback RDGBuffer");

    out_bytes.resize(byte_size);
    void* ptr = readback->Map();
    if (ptr && byte_size > 0) {
        std::memcpy(out_bytes.data(), ptr, byte_size);
    }
    readback->Unmap();
    return true;
}

static std::string GetCurrentDateTimeString();
static std::string GenerateRandomString(uint32_t len = 4);
static GLFWwindow* StartWindow(const MainLoopStartConfig& cfg);

void ViewerApp::BakingState::ClearBakingState() {
    baking_camera_positions.clear();
    baking_camera_index = 0;
    baking_frame_index = 0;
    is_baking_mode = false;
}

// Forward declarations for the file-local config helpers defined further
// below, so the persistent-camera methods can call SaveConfig().
static std::filesystem::path GetViewerAppConfigPath();
static void LoadConfig(nlohmann::json& out_config);
static void SaveConfig(const nlohmann::json& config);

// Serialize a Camera into a json object. Mirrors the format used by the
// existing F5 one-shot camera dump in camera_configs/ for consistency.
static nlohmann::json CameraToJson(const Camera& cam) {
    nlohmann::json j;
    j["position"]    = {cam.position.x, cam.position.y, cam.position.z};
    j["direction"]   = {cam.direction.x, cam.direction.y, cam.direction.z};
    j["up"]          = {cam.up.x, cam.up.y, cam.up.z};
    j["fov_y"]       = cam.fov_Y;
    j["near_plane"]  = cam.near_plane;
    j["far_plane"]   = cam.far_plane;
    return j;
}

// Deserialize a Camera from json. Returns false if the required fields are
// missing or malformed, in which case `out` is left untouched.
static bool CameraFromJson(const nlohmann::json& j, Camera& out) {
    if (!j.is_object()) return false;
    Camera c {};
    if (!j.contains("position") || !j.contains("direction")) return false;
    const auto& pos_j = j["position"];
    const auto& dir_j = j["direction"];
    if (!pos_j.is_array() || pos_j.size() != 3) return false;
    if (!dir_j.is_array() || dir_j.size() != 3) return false;
    c.position  = glm::vec3(pos_j[0].get<float>(), pos_j[1].get<float>(), pos_j[2].get<float>());
    c.direction = glm::vec3(dir_j[0].get<float>(), dir_j[1].get<float>(), dir_j[2].get<float>());

    if (j.contains("up") && j["up"].is_array() && j["up"].size() == 3) {
        c.up = glm::vec3(j["up"][0].get<float>(), j["up"][1].get<float>(), j["up"][2].get<float>());
    }
    if (j.contains("fov_y") && j["fov_y"].is_number()) {
        c.fov_Y = j["fov_y"].get<float>();
    }
    if (j.contains("near_plane") && j["near_plane"].is_number()) {
        c.near_plane = j["near_plane"].get<float>();
    }
    if (j.contains("far_plane") && j["far_plane"].is_number()) {
        c.far_plane = j["far_plane"].get<float>();
    }

    const float dir_len = glm::length(c.direction);
    if (dir_len > 1e-6f) c.direction /= dir_len;
    const float up_len = glm::length(c.up);
    if (up_len > 1e-6f) c.up /= up_len;
    out = c;
    return true;
}

void ViewerApp::LoadPersistentCamerasFromConfig(const nlohmann::json& config) {
    persistent_cameras_.clear();
    if (!config.contains("persistent_cameras") || !config["persistent_cameras"].is_array()) {
        return;
    }
    for (const auto& entry : config["persistent_cameras"]) {
        if (!entry.is_object()) continue;
        PersistentCamera pc;
        if (entry.contains("name") && entry["name"].is_string()) {
            pc.name = entry["name"].get<std::string>();
        }
        if (entry.contains("priority") && entry["priority"].is_number_integer()) {
            pc.priority = entry["priority"].get<int>();
        }
        if (entry.contains("camera")) {
            Camera c;
            if (CameraFromJson(entry["camera"], c)) {
                pc.camera = c;
            }
        }
        persistent_cameras_.push_back(std::move(pc));
    }
    MI_LOG(MIInfraLogType::kInfo, "Loaded {} persistent camera position(s).", persistent_cameras_.size());
}

void ViewerApp::SavePersistentCamerasToConfig() {
    SerializePersistentCamerasToJson(config_json_);
    SaveConfig(config_json_);
}

void ViewerApp::SerializePersistentCamerasToJson(nlohmann::json& out) const {
    auto arr = nlohmann::json::array();
    arr.get_ref<nlohmann::json::array_t&>().reserve(persistent_cameras_.size());
    for (const auto& pc : persistent_cameras_) {
        nlohmann::json entry;
        entry["name"]     = pc.name;
        entry["priority"] = pc.priority;
        entry["camera"]   = CameraToJson(pc.camera);
        arr.push_back(std::move(entry));
    }
    out["persistent_cameras"] = std::move(arr);
}

static bool IsValidPersistentCameraIndex(const std::vector<PersistentCamera>& v, size_t i) {
    return i < v.size();
}

void ViewerApp::SaveCurrentCameraAsPersistent(const std::string& name, int priority) {
    if (!view_) return;
    PersistentCamera pc;
    pc.name     = name.empty() ? std::format("camera_{}", persistent_cameras_.size()) : name;
    pc.priority = priority;
    pc.camera   = view_->camera_;
    persistent_cameras_.push_back(std::move(pc));
    SavePersistentCamerasToConfig();
    MI_LOG(MIInfraLogType::kInfo, "Saved persistent camera '{}' (priority={}).",
        persistent_cameras_.back().name, persistent_cameras_.back().priority);
}

void ViewerApp::DeletePersistentCamera(size_t index) {
    if (!IsValidPersistentCameraIndex(persistent_cameras_, index)) return;
    persistent_cameras_.erase(persistent_cameras_.begin() + static_cast<std::ptrdiff_t>(index));
    SavePersistentCamerasToConfig();
}

void ViewerApp::UpdatePersistentCamera(size_t index) {
    if (!IsValidPersistentCameraIndex(persistent_cameras_, index) || !view_) return;
    persistent_cameras_[index].camera = view_->camera_;
    SavePersistentCamerasToConfig();
    MI_LOG(MIInfraLogType::kInfo, "Updated persistent camera '{}' with current view.",
        persistent_cameras_[index].name);
}

void ViewerApp::ApplyPersistentCamera(size_t index) {
    if (!IsValidPersistentCameraIndex(persistent_cameras_, index) || !view_) return;
    view_->camera_ = persistent_cameras_[index].camera;
    MI_LOG(MIInfraLogType::kInfo, "Applied persistent camera '{}'.", persistent_cameras_[index].name);
}

void ViewerApp::MovePersistentCameraPriority(size_t index, int delta) {
    if (!IsValidPersistentCameraIndex(persistent_cameras_, index) || delta == 0) return;
    persistent_cameras_[index].priority += delta;
    SavePersistentCamerasToConfig();
}

void ViewerApp::RenamePersistentCamera(size_t index, const std::string& new_name) {
    if (!IsValidPersistentCameraIndex(persistent_cameras_, index)) return;
    persistent_cameras_[index].name = new_name;
    SavePersistentCamerasToConfig();
}

static std::string GetCurrentDateTimeString() {
    auto t = std::time(nullptr);
    auto tm = *std::localtime(&t);
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), "%Y%m%d_%H%M%S", &tm);
    return std::string(buffer);
}

static std::string GenerateRandomString(uint32_t len) {
    const char charset[] =
        "0123456789"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz";
    const size_t max_index = (sizeof(charset) - 1);
    std::string str;
    str.resize(len);
    for (uint32_t i = 0; i < len; i++) {
        str[i] = charset[rand() % max_index];
    }
    return str;
}

static GLFWwindow* StartWindow(const MainLoopStartConfig& cfg) {
    if (!glfwInit()) {
        mi_assert(false, "Failed to initialize GLFW");
        return nullptr;
    }

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);

    std::string window_name = "MIRenderer";
    if (!cfg.window_name.empty()) window_name = cfg.window_name;
    uint scaled_width = cfg.width * cfg.window_scale;
    uint scaled_height = cfg.height * cfg.window_scale;
    GLFWwindow* window = glfwCreateWindow(
        scaled_width, scaled_height, window_name.c_str(),
        nullptr, nullptr
    );
    if (!window) {
        glfwTerminate();
        mi_assert(false, "Failed to create GLFW window");
        return nullptr;
    }

    return window;
}

static std::filesystem::path GetViewerAppConfigPath() {
    // Save next to executable.
    // We avoid Infra FS helpers as requested; using current_path() works when the process
    // is launched from its executable directory (the common case for this app).
    std::error_code ec;
    auto dir = std::filesystem::current_path(ec);
    if (ec) dir = std::filesystem::path(".");
    return dir / "viewer_app_config.json";
}

static void LoadConfig(nlohmann::json &out_config) {
    const auto path = GetViewerAppConfigPath();
    std::ifstream ifs(path);
    if (!ifs) {
        MI_LOG(MIInfraLogType::kInfo, "ViewerApp config not found: {}", path.string());
        out_config = {};
        return;
    }
    try {
        ifs >> out_config;
    } catch (const std::exception &e) {
        MI_WARN("Failed to read ViewerApp config {}: {}", path.string(), e.what());
        out_config = {};
    }
}

static void LoadPinnedCVarsFromConfig(const nlohmann::json &config, std::vector<CVarBase *> &out_pinned) {
    out_pinned.clear();

    if (!config.contains("pinned_cvars") || !config["pinned_cvars"].is_array()) {
        MI_WARN("ViewerApp config malformed: missing pinned_cvars array");
        return;
    }

    auto &reg = CVarRegistry::GetInstance();
    for (const auto &idJson : config["pinned_cvars"]) {
        if (!idJson.is_string()) continue;
        const std::string id = idJson.get<std::string>();
        if (id.empty()) continue;
        if (auto *cvar = reg.GetCVar(id)) {
            out_pinned.push_back(cvar);
        } else {
            MI_WARN("ViewerApp config: pinned cvar '{}' no longer exists", id);
        }
    }

    MI_LOG(MIInfraLogType::kInfo, "Loaded {} pinned cvars", out_pinned.size());
}

static void SaveConfig(const nlohmann::json &config) {
    const auto path = GetViewerAppConfigPath();
    try {
        std::ofstream ofs(path, std::ios::out | std::ios::trunc);
        if (!ofs) {
            MI_WARN("Failed to write ViewerApp config: {}", path.string());
            return;
        }
        ofs << std::setw(4) << config << std::endl;
        MI_LOG(MIInfraLogType::kInfo, "Saved ViewerApp config: {}", path.string());
    } catch (const std::exception &e) {
        MI_WARN("Failed to save ViewerApp config {}: {}", path.string(), e.what());
    }
}

void ViewerApp::Initialize(std::unique_ptr<MIInfraInterface>&& infra, const MainLoopStartConfig& cfg) {
    auto pwd = std::filesystem::current_path();

    render_scale_ = cfg.window_scale;

    TransferInfra(std::move(infra));
    GetInfra().Init();

    // Load persisted UI state.
    LoadConfig(config_json_);
    LoadPinnedCVarsFromConfig(config_json_, pinned_cvars_);
    LoadPersistentCamerasFromConfig(config_json_);
    console_.Initialize(config_json_);

    RegisterViewerCommands(*this);

    if (GetCurrentThreadType() != ThreadType::kUnknown) {
        mi_assert(false, "MainLoop: somehow the thread calling Start() is known.");
    }
    SetCurrentThreadType(ThreadType::kRenderThread);
    InitializePlatformMainThreadContext();

    glfwInit();

    {
        std::vector<const char *> inst_extensions;
        std::vector<const char *> dev_extensions;
        uint32_t extension_count_glfw = 0;
        auto extra_inst_extensions_glfw = glfwGetRequiredInstanceExtensions(&extension_count_glfw);
        for (int i = 0; i < (int)extension_count_glfw; ++i) {
            inst_extensions.push_back(extra_inst_extensions_glfw[i]);
        }
        // Query NGX-required Vulkan extensions (instance + device)
        NGXContext::GetRequiredVulkanExtensions(inst_extensions, dev_extensions);

        VulkanRHICreateInfo info {};
        info.extra_instance_extension_count = (uint32_t)inst_extensions.size();
        info.extra_instance_extensions = inst_extensions.data();
        info.extra_device_extension_count = (uint32_t)dev_extensions.size();
        info.extra_device_extensions = dev_extensions.data();
        RHI::InitializeSingleton(RHIType::kVulkan, &info);
        RHI::Get().ResetPipelineCache(16 * 1024 * 1024);
    }

    auto limits = GetInfra().GetResourceLimits();

    if (limits.max_high_performance_thread_count < 2) {
        mi_assert(false, "At least 2 high performance threads are required.");
    }
    int task_graph_hpt_count = std::max(limits.max_high_performance_thread_count - 2, 0);
    int total_task_graph_thread_count = task_graph_hpt_count + limits.max_low_performance_thread_count;
    if (total_task_graph_thread_count < 1) {
        mi_assert(false, "At least 3 threads are required.");
    }

    TaskGraph::InitializeSingleton(0, task_graph_hpt_count);

    auto& shader_lib = RDGShaderLibrary::Get();
    shader_lib.Init();

    MI_LOG(MIInfraLogType::kInfo, "Main loop initialization complete.");

    window_ = StartWindow(cfg);

    {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGui_ImplGlfw_InitForVulkan(window_, true);
        unsigned char* pixels;
        int width, height;
        ImGuiIO& io = ImGui::GetIO();
        io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
        auto& rhi = RHI::Get();
        font_texture_ = rhi.CreateTexture(RHITextureType::k2D,
            {(uint32_t)width, (uint32_t)height, 1},
            PixelFormatType::kR8G8B8A8_UNORM,
            RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kTransferDst);
        auto staging = rhi.CreateBuffer(width * height * 4, RHIBufferUsageFlagBits::kStaging);
        memcpy(staging->Map(), pixels, width * height * 4);
        auto& cmd = rhi.GetGraphicsCommandQueue();
        cmd.TextureBarrier(font_texture_.Raw(), RHITextureLayoutType::kTransferDstOptimal,
            RHIPipelineStageFlagBits::kAll, RHIPipelineStageFlagBits::kAll, RHIGPUAccessFlagBits::kNone, RHIGPUAccessFlagBits::kWrite);
        cmd.CopyBufferToTexture(staging->GetSpan(), font_texture_.Raw());
        cmd.TextureBarrier(font_texture_.Raw(), RHITextureLayoutType::kShaderReadOnlyOptimal,
            RHIPipelineStageFlagBits::kAll, RHIPipelineStageFlagBits::kAll, RHIGPUAccessFlagBits::kWrite, RHIGPUAccessFlagBits::kRead);
        cmd.EnqueueTranslateAndSubmit();
        rhi.WaitForIdle();
        io.Fonts->SetTexID((ImTextureID)font_texture_.Raw());
        io.Fonts->ClearTexData();
    }

    VkSurfaceKHR surface_tmp;
    auto& rhi = RHI::Get();
    auto handles = static_cast<const VulkanRHIHandles*>(rhi.GetUnderlyingGraphicsAPIHandles());
    {
        auto result = glfwCreateWindowSurface(handles->instance, window_, nullptr, &surface_tmp);
        if (result != VK_SUCCESS) {
            throw std::runtime_error("Failed to create window surface");
        }
    }
    float scale = cfg.window_scale;
    uint scaled_width = cfg.width * scale;
    uint scaled_height = cfg.height * scale;
    rhi.InitializeSwapChain(&surface_tmp, scaled_width, scaled_height);

    pool_ = RDGResourcePool::Create();

    resource_allocator_ = Create<DeviceBindlessResourceAllocator>();

    renderable_node_registry_ = Create<RenderableNodeRegistry>();

    Renderer::Get().Init(resource_allocator_.Raw(), pool_.Raw());

    // Initialize ZMQ server.
    ViewerZmqServer::Config zc {};
    zmq_server_ = std::make_unique<ViewerZmqServer>(this, zc);
    zmq_server_->Initialize();

}

void ViewerApp::Destroy() {

    zmq_server_.reset();

    // Persist UI state before tearing subsystems down.
    // Reuse the config_json_ snapshot taken in Initialize() so that subsystems
    // (console history, etc.) only need to update their own keys; we then
    // refresh the keys owned by the app (pinned cvars, persistent cameras).
    nlohmann::json& json_config = config_json_;
    json_config["pinned_cvars"] = nlohmann::json::array();
    for (auto *cvar : pinned_cvars_) {
        if (!cvar) continue;
        json_config["pinned_cvars"].push_back(cvar->GetId());
    }
    SerializePersistentCamerasToJson(json_config);

    default_material_.SafeRelease();
    {
        arrow_mesh_x_instance_.SafeRelease();
        arrow_mesh_y_instance_.SafeRelease();
        arrow_mesh_z_instance_.SafeRelease();
        arrow_mesh_x_.SafeRelease();
        arrow_mesh_y_.SafeRelease();
        arrow_mesh_z_.SafeRelease();
        arrow_geometry_.SafeRelease();
    }

    view_.reset();

    loaded_scenes_.clear();

    if (scene_) {
        scene_->ForceFlushDelayedDestruction();
    }

    scene_.reset();

    sky_cube_.SafeRelease();

    Renderer::DestroySingleton();

    assert(pool_.GetRefCount() == 1);
    pool_.SafeRelease();

    renderable_node_registry_.SafeRelease();
    if (resource_allocator_) {
        resource_allocator_->ForceFlushDelayedDestruction();
    }
    resource_allocator_.SafeRelease();

    RDGShaderLibrary::Get().Deinit();

    TaskGraph::DestroySingleton();

    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    font_texture_.SafeRelease();

    RHI::DestroySingleton();

    console_.Destroy(json_config);
    SaveConfig(json_config);

    DestroyPlatformMainThreadContext();
    SetCurrentThreadType(ThreadType::kUnknown);

    GetInfra().Shutdown();
    DestroyInfra();

    glfwTerminate();
}

void ViewerApp::HandleNavigationInput(float delta_time) {
    const float move_speed = 50.f;
    const float mouse_sensitivity = 0.002f;
    float dt = delta_time;
    float move_interval = move_speed * dt;
    glm::vec3 camera_right = glm::normalize(glm::cross(view_->camera_.direction, glm::vec3(0.0f, 1.0f, 0.0f)));
    if (!ImGui::GetIO().WantCaptureKeyboard) {
        if (ImGui::IsKeyDown(ImGuiKey_W))
            view_->camera_.position += view_->camera_.direction * move_interval;
        if (ImGui::IsKeyDown(ImGuiKey_S))
            view_->camera_.position -= view_->camera_.direction * move_interval;
        if (ImGui::IsKeyDown(ImGuiKey_A))
            view_->camera_.position -= camera_right * move_interval;
        if (ImGui::IsKeyDown(ImGuiKey_D))
            view_->camera_.position += camera_right * move_interval;
        if (ImGui::IsKeyDown(ImGuiKey_Space))
            view_->camera_.position += view_->camera_.up * move_interval;
        if (ImGui::IsKeyDown(ImGuiKey_LeftShift))
            view_->camera_.position -= view_->camera_.up * move_interval;
    }

    static double last_mouse_x = 0.0, last_mouse_y = 0.0;
    static bool first_mouse = true;

    double mouse_x, mouse_y;
    glfwGetCursorPos(window_, &mouse_x, &mouse_y);

    if (first_mouse) {
        last_mouse_x = mouse_x;
        last_mouse_y = mouse_y;
        first_mouse = false;
    }

    if (ImGui::IsMouseDown(ImGuiMouseButton_Left) && !input_state_.dragging_ && !ImGui::GetIO().WantCaptureMouse) {
        float delta_x = static_cast<float>(mouse_x - last_mouse_x) * mouse_sensitivity;
        float delta_y = static_cast<float>(mouse_y - last_mouse_y) * mouse_sensitivity;

        glm::mat4 rotate_y = glm::rotate(glm::mat4(1.0f), -delta_x, glm::vec3(0, 1, 0));
        view_->camera_.direction = glm::vec3(rotate_y * glm::vec4(view_->camera_.direction, 0.0f));

        glm::mat4 rotate_x = glm::rotate(glm::mat4(1.0f), -delta_y, camera_right);
        view_->camera_.direction = glm::vec3(rotate_x * glm::vec4(view_->camera_.direction, 0.0f));

        view_->camera_.direction = glm::normalize(view_->camera_.direction);
    }

    last_mouse_x = mouse_x;
    last_mouse_y = mouse_y;
}

void ViewerApp::HandleKeyboardShortcuts(FrameInternalDelayedOps& ops) {
    if (ImGui::GetIO().WantCaptureKeyboard) {
        return;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_F5)) {
        ops.should_reload_shaders = true;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_F)) {
        auto dir = GetInfra().TranslateResPathToFilePath("applications/3d_viewer/camera_configs/");
        if (!std::filesystem::exists(dir)) {
            std::filesystem::create_directories(dir);
        }
        auto date_time = GetCurrentDateTimeString();
        auto random_str = GenerateRandomString(6);
        auto file_path = dir / (date_time + random_str + ".json");
        nlohmann::json j;
        j["camera_position"] = {view_->camera_.position.x, view_->camera_.position.y, view_->camera_.position.z};
        j["camera_direction"] = {view_->camera_.direction.x, view_->camera_.direction.y, view_->camera_.direction.z};
        j["camera_fov_Y"] = view_->camera_.fov_Y;
        j["camera_near_plane"] = view_->camera_.near_plane;
        j["camera_far_plane"] = view_->camera_.far_plane;
        j["camera_up"] = {view_->camera_.up.x, view_->camera_.up.y, view_->camera_.up.z};
        std::ofstream o(file_path);
        o << std::setw(4) << j << std::endl;
        MI_LOG(MIInfraLogType::kInfo, "Saved camera config to {}.", file_path.string());
    }

    if (ImGui::IsKeyPressed(ImGuiKey_E)) {
        ops.should_export_result = true;
    }
}

void ViewerApp::HandleControlUILogic(FrameInternalDelayedOps& ops, std::vector<RDGTimePeriod> time_periods, float cpu_duration) {
    ViewerControlUI::DrawControlUI(*this, ops, std::move(time_periods), cpu_duration);
}

void ViewerApp::ProcessClickSelect(FrameInternalDelayedOps& ops) {
    auto & io = ImGui::GetIO();
    if (ImGui::IsMouseDown(ImGuiMouseButton_Left) && io.MouseDelta.x * io.MouseDelta.x + io.MouseDelta.y * io.MouseDelta.y > 0.3f) {
        selection_state_.mouse_moved_since_pressed = true;
    }
    if (ImGui::IsMouseReleased(ImGuiMouseButton_Left) && !selection_state_.mouse_moved_since_pressed && !io.WantCaptureMouse) {
        if (io.MousePos.x > 0 && io.MousePos.y > 0) {
            ops.should_process_click_select = true;
        }
    }
    if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        selection_state_.mouse_moved_since_pressed = false;
    }
}

void ViewerApp::ProcessDelayedOps(FrameInternalDelayedOps& ops, const TRef<RendererExports>& exports) {

    auto & rhi = RHI::Get();

    // Mirror the popup cvar into the platform switch (cheap; also picks up
    // runtime changes via console / RPC).
    SetPlatformBlockingPopupsEnabled(CVar_ShaderErrorPopup.Get());

    if (ops.should_start_baking) {
        ops.should_start_baking = false;
        baking_state_.is_baking_mode = true;
        baking_state_.baking_frame_index = 0;
        baking_state_.baking_camera_index = 0;
        auto dir = GetInfra().TranslateResPathToFilePath("applications/3d_viewer/camera_configs");
        baking_state_.baking_camera_positions.clear();
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            if (entry.path().extension() == ".json") {
                std::ifstream i(entry.path());
                nlohmann::json j;
                i >> j;
                Camera cam;
                cam.position = glm::vec3(j["camera_position"][0], j["camera_position"][1], j["camera_position"][2]);
                cam.direction = glm::vec3(j["camera_direction"][0], j["camera_direction"][1], j["camera_direction"][2]);
                cam.fov_Y = j["camera_fov_Y"];
                cam.near_plane = j["camera_near_plane"];
                cam.far_plane = j["camera_far_plane"];
                cam.up = glm::vec3(j["camera_up"][0], j["camera_up"][1], j["camera_up"][2]);
                baking_state_.baking_camera_positions.push_back(cam);
            }
        }
        MI_LOG(MIInfraLogType::kInfo, "Loaded {} baking camera positions.", baking_state_.baking_camera_positions.size());
        if (!baking_state_.baking_camera_positions.empty()) {
            view_->camera_ = baking_state_.baking_camera_positions[0];
        }
    }

    auto ExportViewResourceRaw = [&](const std::filesystem::path& dir, RDGTexture* texture, const char* name) {
        if (!texture) return;
        auto tex = texture->GetRHI();
        if (!tex) return;

        std::vector<std::byte> bytes;
        uint32_t w = 0;
        uint32_t h = 0;
        auto format = texture->GetDesc().format;
        if (!ReadbackRDGTextureToBytes(texture, format, bytes, w, h)) return;

        const auto bpp = GetPixelFormatBytesPerPixel(format);
        auto bin_path = dir / std::format("{}_{}x{}_{}bpp.bin", name, w, h, bpp);
        std::ofstream ofs(bin_path, std::ios::binary);
        if (ofs && !bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }

        auto meta_path = dir / std::format("{}_meta.txt", name);
        std::ofstream meta(meta_path, std::ios::out);
        if (meta) {
            meta << std::format("name={}, width={}, height={}, bytes_per_pixel={}, fmt={}\n",
                name, w, h, bpp, ToString(format));
        }
    };

    // Store exports reference for use in delayed ops.
    // Note: exports is captured from the outer scope (Run method).
    if (ops.should_export_result && exports) {
        ops.should_export_result = false;

        auto now = std::chrono::system_clock::now();
        auto t_c = std::chrono::system_clock::to_time_t(now);
        std::tm tm_local{};
        localtime_s(&tm_local, &t_c);
        std::string stamp = std::format("{:04d}{:02d}{:02d}_{:02d}{:02d}{:02d}",
            tm_local.tm_year + 1900, tm_local.tm_mon + 1, tm_local.tm_mday,
            tm_local.tm_hour, tm_local.tm_min, tm_local.tm_sec);

        auto data_dir = std::filesystem::path(R"(F:\\CLionProjects\\naf_pre\\data\\volprims)");

        std::filesystem::path out_dir = data_dir / std::format("f{}_{}", rhi.GetFrameIndex(), stamp);
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);

        ExportViewResourceRaw(out_dir, exports->GetTexture("depth"), "depth");
        ExportViewResourceRaw(out_dir, exports->GetTexture("transmittance"), "transmittance");
        ExportViewResourceRaw(out_dir, exports->GetTexture("volume_sample_color"), "vol_sample_color");
        ExportViewResourceRaw(out_dir, exports->GetTexture("volume_sample_linear_depth"), "vol_sample_linear_depth");
        ExportViewResourceRaw(out_dir, exports->GetTexture("volume_density"), "vol_density");
        ExportViewResourceRaw(out_dir, exports->GetTexture("volume_color"), "vol_color");
        ExportViewResourceRaw(out_dir, exports->GetTexture("volume_direct"), "vol_direct_lighting");
        ExportViewResourceRaw(out_dir, exports->GetTexture("volume_indirect"), "vol_indirect_lighting");

        MI_LOG(MIInfraLogType::kInfo, "Frame data exported to {}", out_dir.string());
        ops.should_export_result = false;
    }

    if (ops.should_export_baking_result && exports) {
        ops.should_export_baking_result = false;
        auto dir = GetInfra().TranslateResPathToFilePath("baking_results/");
        if (!std::filesystem::exists(dir)) {
            std::filesystem::create_directories(dir);
        }
        auto date_time = GetCurrentDateTimeString();
        auto random_str = GenerateRandomString(6);
        auto out_dir = dir / (date_time + random_str);
        std::filesystem::create_directories(out_dir);

        ExportViewResourceRaw(out_dir, exports->GetTexture("path_tracing_film"), "baked_radiance");

        if (baking_state_.baking_camera_index <= baking_state_.baking_camera_positions.size()) {
            auto& cam = baking_state_.baking_camera_positions[baking_state_.baking_camera_index];
            view_->camera_ = cam;
            MI_LOG(MIInfraLogType::kInfo, "Switched to baking camera index {}.", baking_state_.baking_camera_index);
        }
    }
    auto & io = ImGui::GetIO();
    if (ops.should_process_click_select) {
        ops.should_process_click_select = false;
        float mouse_x_render = io.MousePos.x / render_scale_;
        float mouse_y_render = io.MousePos.y / render_scale_;
        RDGTexture* visibility_tex = exports ? exports->GetTexture("visibility") : nullptr;
        if (visibility_tex) {
            auto rhi_visibility = visibility_tex->GetRHI();
            auto rhi_fwd_depth = view_->forward_depth_->GetRHI();
            auto& queue = RHI::Get().GetGraphicsCommandQueue();
            auto readback_buffer_visibility = rhi.CreateBuffer(
                rhi_visibility->GetWidth() * rhi_visibility->GetHeight() * sizeof(uint32_t) * 4,
                RHIBufferUsageFlagBits::kReadback
            );
            auto readback_buffer_depth = rhi.CreateBuffer(
                rhi_fwd_depth->GetWidth() * rhi_fwd_depth->GetHeight() * sizeof(float),
                RHIBufferUsageFlagBits::kReadback
            );
            queue.MemoryBarrier();
            queue.TextureBarrier(rhi_visibility, RHITextureLayoutType::kTransferSrcOptimal,
                RHIPipelineStageFlagBits::kAll, RHIPipelineStageFlagBits::kAll,
                RHIGPUAccessFlagBits::kNone, RHIGPUAccessFlagBits::kRead);
            queue.TextureBarrier(rhi_fwd_depth, RHITextureLayoutType::kTransferSrcOptimal,
                RHIPipelineStageFlagBits::kAll, RHIPipelineStageFlagBits::kAll,
                RHIGPUAccessFlagBits::kNone, RHIGPUAccessFlagBits::kRead);
            queue.CopyTextureToBuffer(rhi_visibility, readback_buffer_visibility.Raw());
            queue.CopyTextureToBuffer(rhi_fwd_depth, readback_buffer_depth.Raw());
            visibility_tex->Use(
                RHIPipelineStageFlagBits::kTransfer, RHIGPUAccessFlagBits::kTransferRead,
                RHITextureLayoutType::kTransferSrcOptimal
            );
            view_->forward_depth_->Use(
                RHIPipelineStageFlagBits::kTransfer, RHIGPUAccessFlagBits::kTransferRead,
                RHITextureLayoutType::kTransferSrcOptimal
            );
            queue.MemoryBarrier();
            queue.WaitForIdle("Readback Buffers");
            auto ptr = (glm::uvec4*)readback_buffer_visibility->Map();
            glm::uvec4 pixel = ptr[(int(mouse_y_render) * rhi_visibility->GetWidth() + int(mouse_x_render))];
            auto depth_ptr = (float*)readback_buffer_depth->Map();
            input_state_.last_click_forward_depth_ = depth_ptr[(int(mouse_y_render) * rhi_fwd_depth->GetWidth() + int(mouse_x_render))];
            readback_buffer_visibility->Unmap();
            readback_buffer_depth->Unmap();
            float uv_x = std::bit_cast<float>(pixel.z);
            float uv_y = std::bit_cast<float>(pixel.w);
            auto descriptor_rank = pixel.x >> 20;
            auto renderable_index = pixel.x & 0xFFFFF;
            if (renderable_index == 0xFFFFF) {
                renderable_index = UINT32_MAX;
            }
            auto primitive_index = pixel.y;
            glm::vec2 uv = {uv_x, uv_y};
            if (selection_state_.selected_renderable_index != renderable_index) {
                if (renderable_index == UINT32_MAX) {
                    arrow_mesh_x_instance_->SetVisible(false);
                    arrow_mesh_y_instance_->SetVisible(false);
                    arrow_mesh_z_instance_->SetVisible(false);
                    selection_state_.selected_deferred_renderable_index = UINT32_MAX;
                } else if (renderable_index != arrow_mesh_x_instance_->GetIndex()
                    && renderable_index != arrow_mesh_y_instance_->GetIndex()
                    && renderable_index != arrow_mesh_z_instance_->GetIndex()
                ) {
                    selection_state_.selected_deferred_renderable_index = renderable_index;
                    auto renderable = scene_->GetRenderableByIndex(renderable_index);
                    arrow_mesh_x_instance_->EditTransform().position = renderable->GetTransform().position;
                    arrow_mesh_x_instance_->SetVisible(true);
                    arrow_mesh_y_instance_->EditTransform().position = renderable->GetTransform().position;
                    arrow_mesh_y_instance_->SetVisible(true);
                    arrow_mesh_z_instance_->EditTransform().position = renderable->GetTransform().position;
                    arrow_mesh_z_instance_->SetVisible(true);
                }
            }
            selection_state_.selected_descriptor_rank = descriptor_rank;
            selection_state_.selected_renderable_index = renderable_index;
            selection_state_.selected_primitive_index = primitive_index;
            selection_state_.selected_uv = uv;
            if (selection_state_.selected_renderable_index != UINT32_MAX) {
                MI_LOG(MIInfraLogType::kInfo, "Selected Renderable {}, Primitive {}, Descriptor Rank {}, UV ({}, {})",
                    selection_state_.selected_renderable_index, selection_state_.selected_primitive_index, selection_state_.selected_descriptor_rank, selection_state_.selected_uv.x, selection_state_.selected_uv.y
                );
            }
        }
    }

    if (ops.should_reload_shaders) {
        RHI::Get().WaitForIdle();
        RDGShaderLibrary::Get().RecompileUpdatedCachedShaders();
        ops.reload_shader_errors.clear();
        for (const auto& e : RDGShaderLibrary::Get().GetLastCompileErrors()) {
            ops.reload_shader_errors.push_back(MakeShaderReloadError(e));
        }
        ops.should_reload_shaders = false;
        ops.did_reload_shaders = true;
    }
}

void ViewerApp::ProcessAxisDragging() {
    auto io = ImGui::GetIO();
    if (ImGui::IsMouseDown(ImGuiMouseButton_Left) && !io.WantCaptureMouse) {
        int axis = -1;
        if (selection_state_.selected_renderable_index == arrow_mesh_x_instance_->GetIndex()) axis = 0;
        else if (selection_state_.selected_renderable_index == arrow_mesh_y_instance_->GetIndex()) axis = 1;
        else if (selection_state_.selected_renderable_index == arrow_mesh_z_instance_->GetIndex()) axis = 2;
        if (axis != -1) {
            glm::vec2 mouse;
            mouse.x = io.MousePos.x;
            mouse.y = io.MousePos.y;
            if (!input_state_.dragging_ && !io.WantCaptureMouse && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                // 在箭头上左键点下，此时开始拖拽
                input_state_.drag_mouse_start_pos_ = mouse;
                if (selection_state_.selected_deferred_renderable_index != UINT32_MAX) {
                    auto renderable = scene_->GetRenderableByIndex(selection_state_.selected_deferred_renderable_index);
                    input_state_.drag_start_obj_pos_ = renderable->GetTransform().position;
                }
                input_state_.dragging_ = true;
            }
            if (input_state_.dragging_) {
                glm::vec3 end_world_pos {};
                auto& camera = view_->camera_;
                glm::vec2 ndc2 = {
                    (input_state_.drag_mouse_start_pos_.x / (float)view_->film_width_) * 2.0f - 1.0f,
                    1.0f - (input_state_.drag_mouse_start_pos_.y / (float)view_->film_height_) * 2.0f
                };
                float linear_depth = camera.ReversedZDepthToLinearDepth(input_state_.last_click_forward_depth_);
                float aspect = float(view_->film_width_) / float(view_->film_height_);
                glm::vec3 start_world_pos = camera.RecoverWorldPositionNDC2(ndc2, linear_depth, aspect);
                glm::vec2 curr_ndc2 = {
                    (mouse.x / (float)view_->film_width_) * 2.0f - 1.0f,
                    1.0f - (mouse.y / (float)view_->film_height_) * 2.0f
                };
                glm::vec3 cursor_end_world_pos = camera.RecoverWorldPositionNDC2(curr_ndc2, linear_depth, aspect);
                glm::vec3 delta = cursor_end_world_pos - start_world_pos;
                glm::vec3 delta_projected = {};
                delta_projected[axis] = delta[axis];
                end_world_pos = input_state_.drag_start_obj_pos_ + delta_projected;
                if (selection_state_.selected_deferred_renderable_index != UINT32_MAX) {
                    auto renderable = scene_->GetRenderableByIndex(selection_state_.selected_deferred_renderable_index);
                    renderable->EditTransform().position = end_world_pos;
                    arrow_mesh_x_instance_->EditTransform().position = end_world_pos;
                    arrow_mesh_y_instance_->EditTransform().position = end_world_pos;
                    arrow_mesh_z_instance_->EditTransform().position = end_world_pos;
                }
            }
        } else {
            input_state_.dragging_ = false;
        }
    } else {
        input_state_.dragging_ = false;
    }
}

void ViewerApp::Run(std::unique_ptr<MIInfraInterface>&& infra, const MainLoopStartConfig& cfg) {

    auto & rhi = RHI::Get();

    float cpu_duration = 0.0f;
    std::vector<RDGTimePeriod> rdg_time_periods;
    RDGProfilingContextRef pending_profiling_context;
    // Whether the pending profiling context belongs to a frame that rendered the scene.
    // Suspended idle ticks render an ImGui-only graph; their (empty) periods must NOT
    // overwrite the published snapshot, or get_profiling can never observe a stepped
    // scene frame (the snapshot would be clobbered one display tick later).
    bool pending_profiling_scene = false;

    std::future<void> previous_frame_future;
    TRef<RHISyncPoint> previous_frame_sync_point = rhi.CreateSyncPoint();

    bool first_frame = true;

    while (!glfwWindowShouldClose(window_)) {
        glfwPollEvents();
        auto cpu_tp_start = std::chrono::steady_clock::now();

        FrameInternalDelayedOps ops {};

        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        // Start of frame operations
        for (auto e : next_frame_operations_) e();
        next_frame_operations_.clear();

        // Major UI and Input Handling
        HandleNavigationInput(cpu_duration);
        HandleKeyboardShortcuts(ops);

        // Combined UI: Console (left) + Rendering/Performance (right)
        {
            ImGui::SetNextWindowSize(ImVec2(1200, 700), ImGuiCond_FirstUseEver);
            if (ImGui::Begin("UI", nullptr, ImGuiWindowFlags_NoCollapse)) {
                float full_w = ImGui::GetContentRegionAvail().x;
                float spacing = ImGui::GetStyle().ItemSpacing.x;

                // Right column: max 550 by default.
                float right_w = std::min(550.0f, full_w * 0.7f);
                float left_w = std::max(350.0f, full_w - right_w - spacing);

                ImGui::BeginChild("UI_Left", ImVec2(left_w, 0), true);
                auto content_region = ImGui::GetContentRegionAvail();
                console_.DrawImGuiConsoleEmbedded({content_region.x, content_region.y});
                ImGui::EndChild();

                ImGui::SameLine(0.0f, spacing);

                ImGui::BeginChild("UI_Right", ImVec2(right_w, 0), true);
                HandleControlUILogic(ops, rdg_time_periods, cpu_duration);
                ImGui::EndChild();
            }
            ImGui::End();
        }

        // console_.DrawImGuiConsole(); // replaced by embedded console in combined UI window

        if (baking_state_.is_baking_mode) {
            baking_state_.baking_frame_index++;
            if (baking_state_.baking_frame_index == baking_state_.baking_max_num_frames) {
                baking_state_.baking_camera_index++;
                baking_state_.baking_frame_index = 0;
                ops.should_export_baking_result = true;
            }
            if (baking_state_.baking_camera_index >= baking_state_.baking_camera_positions.size()) {
                baking_state_.ClearBakingState();
                ops.should_export_baking_result = false;
                MI_LOG(MIInfraLogType::kInfo, "Baking complete.");
            }
        }

        ProcessClickSelect(ops);

        // Process pending ZMQ messages
        std::vector<PendingViewerFrameExportRequest> frame_export_requests;
        tonemapped_color_export_ = {};
        if (zmq_server_) {
            for (const auto& export_name : zmq_server_->PollEvents()) {
                // "rdg:<name>" requests arbitrary named RDG resources (validated at
                // marking time, once this frame's graph exists).
                if (export_name.rfind("rdg:", 0) == 0 && export_name.size() > 4) {
                    frame_export_requests.push_back({export_name});
                    continue;
                }
                if (!FindViewerFrameExportBinding(export_name)) {
                    MI_WARN("Unexpected unsupported export type '{}' reached render loop.", export_name.c_str());
                    continue;
                }
                frame_export_requests.push_back({export_name});
            }
        }
        if (zmq_server_ && zmq_server_->ConsumeReloadShadersRequest()) {
            ops.should_reload_shaders = true;
        }
        bool any_export_requests_pending = false;

        // RDG Execution!
        auto & io = ImGui::GetIO();
        RDGProfilingContextRef current_profiling_context;
        bool current_frame_rendered_scene = false;
        TRef<RendererExports> exports;
        {
            RenderGraphBuilder builder;
            bool should_render_scene = !suspended_ || one_frame_rendering_requested_;
            current_frame_rendered_scene = should_render_scene;
            exports = RenderFrame(builder, view_.get(), should_render_scene);
            // Clear flag
            one_frame_rendering_requested_ = false;

            // Mark export flags.
            if (ops.should_process_click_select && !io.WantCaptureMouse) {
                view_->forward_depth_->SetExport();
                if (exports) {
                    exports->RequestExport("visibility");
                }
            }

            if (ops.should_export_result && exports) {
                for (const auto& id : {
                    "depth",
                    "transmittance",
                    "volume_sample_color",
                    "volume_sample_linear_depth",
                    "volume_density",
                    "volume_color",
                    "volume_direct",
                    "volume_indirect"
                }) {
                    exports->RequestExport(id);
                }
            }

            if (ops.should_export_baking_result && exports) {
                exports->RequestExport("radiance");
            }

            PrepareSpecialFrameExports(*this, builder, *exports, frame_export_requests);

            for (const auto& request : frame_export_requests) {
                if (request.name.rfind("rdg:", 0) == 0) continue; // handled below
                any_export_requests_pending |= MarkRequestedFrameExport(*this, *exports, request.name);
            }

            // Refresh the named-resource discovery cache once per rendered frame.
            if (should_render_scene) {
                rdg_named_resource_cache_.clear();
                for (auto & info : builder.EnumerateNamedResources()) {
                    RDGNamedResourceMeta meta;
                    meta.name = info.name;
                    meta.is_buffer = info.is_buffer;
                    if (info.is_buffer) {
                        meta.size_bytes = ((RDGBuffer*)info.resource.Raw())->GetAllocationSize();
                    } else {
                        auto desc = ((RDGTexture*)info.resource.Raw())->GetDesc();
                        meta.format = desc.format;
                        meta.width = desc.dimensions.width;
                        meta.height = desc.dimensions.height;
                    }
                    rdg_named_resource_cache_.push_back(std::move(meta));
                }
            }

            // Mark arbitrary named RDG resources for export ("rdg:<name>" requests).
            // A null keeper entry means the name was not found and lands in skipped_channels.
            pending_rdg_export_keepers_.clear();
            for (const auto& request : frame_export_requests) {
                if (request.name.rfind("rdg:", 0) != 0) continue;
                const std::string rdg_name = request.name.substr(4);
                auto matches = builder.FindResourcesByName(rdg_name);
                if (matches.empty()) {
                    MI_WARN("No RDG resource named '{}' in this frame's graph.", rdg_name.c_str());
                    pending_rdg_export_keepers_.push_back({request.name, {}, false});
                    any_export_requests_pending = true;
                    continue;
                }
                int occurrence = 0;
                for (auto & match : matches) {
                    std::string out_name = request.name;
                    if (occurrence > 0) out_name += "#" + std::to_string(occurrence + 1);
                    occurrence++;
                    match.resource->SetExport();
                    if (!match.is_buffer) {
                        auto * tex = (RDGTexture*)match.resource.Raw();
                        // Imported textures are already allocated with a fixed usage;
                        // readback validates kTransferSrc and skips with a warning.
                        if (!tex->IsAllocated()) {
                            tex->EnsureUsage(RHITextureUsageFlagBits::kTransferSrc);
                        }
                    }
                    pending_rdg_export_keepers_.push_back({std::move(out_name), match.resource, match.is_buffer});
                    any_export_requests_pending = true;
                }
            }

            std::string frame_name = "Frame " + std::to_string(GetFrameIndexForCurrentThread());
            auto graph = builder.Compile(frame_name);
            {
                graph->Execute(pool_.Raw());
            }

            current_profiling_context = graph->GetProfilingContext();
        }

        if (any_export_requests_pending && exports) {
            // Just wait for this frame to finish and process requests.
            RHI::Get().WaitForIdle();
            // Export!
            if (!exported_render_results_.empty()) {
                MI_WARN("Seems that some exported render results are not consumed...");
                exported_render_results_.clear();
            }

            std::vector<std::string> skipped_exports;
            for (const auto& request : frame_export_requests) {
                if (request.name.rfind("rdg:", 0) == 0) continue; // packed from keepers below
                if (!PackRequestedFrameExport(*this, *exports, request.name)) {
                    MI_WARN("Failed to read back '{}' texture", request.name.c_str());
                    skipped_exports.push_back(request.name);
                }
            }
            // Pack arbitrary named RDG resources (rdg:<name>).
            for (auto & keeper : pending_rdg_export_keepers_) {
                const auto & out_name = keeper.out_name;
                auto * resource = keeper.resource.Raw();
                if (!resource) {
                    skipped_exports.push_back(out_name);
                    continue;
                }
                bool ok = false;
                ViewerApp::ExportedRenderResult res;
                res.name = out_name;
                res.is_buffer = keeper.is_buffer;
                if (keeper.is_buffer) {
                    ok = ReadbackRDGBufferToBytes(static_cast<RDGBuffer*>(resource), res.bytes);
                    res.width = 0; res.height = 0;
                    res.format = PixelFormatType::kUnknown;
                } else {
                    auto * tex = static_cast<RDGTexture*>(resource);
                    res.format = tex->GetDesc().format;
                    ok = ReadbackRDGTextureToBytes(tex, res.format, res.bytes, res.width, res.height);
                }
                if (ok) {
                    exported_render_results_.push_back(std::move(res));
                } else {
                    MI_WARN("Failed to read back RDG resource '{}'", out_name.c_str());
                    skipped_exports.push_back(out_name);
                }
            }
            pending_rdg_export_keepers_.clear();
            // Reply to the waiting ZMQ client with the exported results.
            if (zmq_server_) {
                zmq_server_->ReplyExportedFrame(std::move(skipped_exports));
            }
        }

        // An armed export whose channels could not be marked at all this frame
        // (e.g. the producing feature is disabled, like r.cloud.enable 0 for
        // cloud_radiance) never reaches the pack block above and would leave the
        // RPC pending forever. Reply immediately with everything skipped.
        if (zmq_server_ && !frame_export_requests.empty() && !(any_export_requests_pending && exports)) {
            std::vector<std::string> skipped;
            skipped.reserve(frame_export_requests.size());
            for (const auto& request : frame_export_requests) skipped.push_back(request.name);
            MI_WARN("Frame export produced no channels; skipping all requested: {}", [&] {
                std::string s; for (const auto& n : skipped) { if (!s.empty()) s += ", "; s += n; } return s;
            }());
            zmq_server_->ReplyExportedFrame(std::move(skipped));
        }


        ProcessDelayedOps(ops, exports);

        if (zmq_server_ && ops.did_reload_shaders) {
            // Evaluate ok BEFORE moving the vector out: function argument
            // evaluation order is unspecified, so empty() must not be
            // evaluated on a potentially moved-from vector.
            const bool reload_ok = ops.reload_shader_errors.empty();
            zmq_server_->ReplyReloadShaders(reload_ok, std::move(ops.reload_shader_errors));
            ops.did_reload_shaders = false;
            ops.reload_shader_errors.clear();
        }

        // 必须在 selection 更新后判定拖拽
        ProcessAxisDragging();

        if (rhi.GetFrameIndex() % 1000 == 0) {
            printf("[%llu] Pool memory: %.2f MB\n", rhi.GetFrameIndex(), pool_->GetTotalDeviceMemoryUsage() / 1024.0f / 1024.0f);
#ifndef NDEBUG
            printf("RefCounted object count: %u\n", GetRefCountedObjectCount());
            printf("RHI object count: %llu\n", RHIResource::GetLivingRHIResourceCount());
#endif
            printf("Device allocator allocated memory: %.2f MB\n", resource_allocator_->GetTotalAllocatedDeviceSize() / 1024.0f / 1024.0f);
            fflush(stdout);
        }

        if (first_frame) {
            first_frame = false;
        } else {
            if (previous_frame_future.valid()) {
                previous_frame_future.wait();
            }
            previous_frame_sync_point->Wait();
            previous_frame_sync_point->Reset();
        }

        // Time to recycle renderables and rendering resources marked for deletion from the previous frame!
        scene_->AdvanceFrameForDelayedDestruction();
        resource_allocator_->AdvanceFrameForDelayedDestruction();

        // Try resolve previous frame profiling results (non-blocking) after the previous frame has finished.
        // In case if not ready yet, keep last results.
        if (pending_profiling_context) {
            std::vector<RDGTimePeriod> resolved;
            if (pending_profiling_context->ResolveTimestampPeriods(resolved, rhi, RHI::RHITimestampQueryMode::kNonBlocking)) {
                rdg_time_periods = std::move(resolved);
                if (pending_profiling_scene)
                    latest_rdg_time_periods_ = rdg_time_periods;
            }
            pending_profiling_context.SafeRelease();
        }
        // Set current profiling context as pending for next frame.
        pending_profiling_context = current_profiling_context;
        pending_profiling_scene = current_frame_rendered_scene;

        previous_frame_future = rhi.AdvanceFrame(previous_frame_sync_point.Raw());
        fflush(stdout);
        auto cpu_tp_end = std::chrono::steady_clock::now();
        cpu_duration = std::chrono::duration<float>(cpu_tp_end - cpu_tp_start).count();
    }
}

void ViewerApp::EnqueueNextFrameOperations(std::function<void()> func) {
    // Delayed to the beginning of next frame
    next_frame_operations_.push_back(std::move(func));
}

std::vector<ViewerApp::ExportedRenderResult> ViewerApp::GetAndClearExportedFrameResults() {
    return std::move(exported_render_results_);
}

ViewerApp::ViewerStatus ViewerApp::GetStatus() {
    ViewerStatus s{};
    s.is_suspended = suspended_.load();
    auto &rhi = RHI::Get();
    s.frame_index = (uint32_t)rhi.GetFrameIndex();
    if (view_) {
        s.camera = view_->camera_;
    }
    return s;
}

std::vector<ViewerImGuiConsole::ConsoleLogEntry> ViewerApp::GetLatestUniqueLogs(size_t max_count) const {
    return console_.GetLatestUniqueLogs(max_count);
}

bool ViewerApp::LoadGLTFAbsolute(const std::filesystem::path& path, std::vector<uint32_t>* out_renderable_indices) {
    if (!scene_ || !resource_allocator_) return false;
    WaitForSceneMutation();
    FlushSceneDelayedDestruction();
    if (path.empty() || !std::filesystem::exists(path)) {
        MI_WARN("LoadGLTFAbsolute: file not found '{}'.", path.string());
        return false;
    }

    std::vector<TRef<Geometry>> geometries;
    std::vector<TRef<Material>> materials;
    std::vector<TRef<RenderableNode>> nodes;
    std::vector<TRef<StaticMeshInstance>> new_meshes;
    if (!GLTFLoader::LoadGLTF(
        path,
        *resource_allocator_,
        *scene_,
        renderable_node_registry_.Raw(),
        default_material_.Raw(),
        geometries,
        materials,
        new_meshes,
        &nodes)) {
        MI_WARN("LoadGLTFAbsolute: failed to load GLTF '{}'.", path.string());
        return false;
    }

    RegisterLoadedScene(path.filename().string(), nodes);
    auto & r = Renderer::Get();
    auto & rhi = RHI::Get();
    for (auto e : new_meshes) {
        if (e) {
            e->UpdateLights_Async(r.GetDeviceAllocator(), rhi.GetGraphicsCommandQueue());
            if (out_renderable_indices) out_renderable_indices->push_back(e->GetIndex());
        }
    }
    return true;
}

bool ViewerApp::RemoveRenderableNodeByIndex(uint32_t renderable_node_index) {
    if (!scene_) return false;
    mi_assert(false, "Not implemented yet.");
    return true;
}

bool ViewerApp::CleanAllRenderableNodes() {
    if (!scene_) return false;

    WaitForSceneMutation();
    FlushSceneDelayedDestruction();

    loaded_scenes_.clear();

    selection_state_ = {};
    if (arrow_mesh_x_instance_) arrow_mesh_x_instance_->SetVisible(false);
    if (arrow_mesh_y_instance_) arrow_mesh_y_instance_->SetVisible(false);
    if (arrow_mesh_z_instance_) arrow_mesh_z_instance_->SetVisible(false);

    FlushSceneDelayedDestruction();
    return true;
}

void Run3DViewer(std::unique_ptr<MIInfraInterface> &&infra, const MainLoopStartConfig &cfg) {
    ViewerApp app;

    app.Initialize(std::move(infra), cfg);
    app.LoadScene(cfg);

    app.Run(std::move(infra), cfg);

    RHI::Get().WaitForIdle();
    app.Destroy();
}

MI_NAMESPACE_END

