#include "viewer_commands.h"

#include <algorithm>
#include <array>
#include <sstream>
#include <filesystem>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "viewer_app.h"
#include "../../mi/renderer/renderer/r_persistent.h"
#include "core/util/command_line.h"

MI_NAMESPACE_BEGIN
namespace {

inline glm::dmat4 ToMat4(const Transform& t) {
    glm::dmat4 scale_m = glm::scale(glm::dmat4(1.0), glm::dvec3(t.scale));
    glm::quat q(t.rotation);
    glm::dmat4 rot_m = glm::dmat4(glm::mat4_cast(q));
    glm::dmat4 trans_m = glm::translate(glm::dmat4(1.0), t.position);
    return trans_m * rot_m * scale_m;
}

inline bool TryParseFloats(const std::vector<std::string>& args, size_t start, size_t count, std::array<float, 10>& out) {
    if (start + count > args.size()) return false;
    for (size_t i = 0; i < count; ++i) {
        try {
            out[i] = std::stof(args[start + i]);
        } catch (...) {
            return false;
        }
    }
    return true;
}

} // namespace

void RegisterViewerCommands(ViewerApp& app) {

    // Register viewer commands (app-owned state: pinned CVars and camera).
    auto CompleteCVarId = [](std::string_view prefix) {
        auto &reg = CVarRegistry::GetInstance();
        auto list = reg.GetAllCVars();
        std::vector<std::string> out;
        out.reserve(list.size());
        for (auto *e : list) {
            const auto &id = e->GetId();
            if (prefix.empty() || id.rfind(std::string(prefix), 0) == 0) out.push_back(id);
        }
        std::sort(out.begin(), out.end());
        return out;
    };

    CommandRegistry::Get().MakeAndRegister(
        "pin_cvar",
        {
            CommandTokenSpec::KeywordSet({"pin"}),
            CommandTokenSpec::Free({}, "cvar", CompleteCVarId),
        },
        [&app](const CommandMatchResult &match) {
            if (match.args.size() < 2) {
                MI_WARN("ViewerApp: expected 'pin <cvar>'");
                return;
            }
            const std::string &cvar_id = match.args[1];
            auto &reg = CVarRegistry::GetInstance();
            CVarBase *cvar = reg.GetCVar(cvar_id);
            if (!cvar) {
                MI_WARN("ViewerApp: unknown cvar '{}'", cvar_id);
                return;
            }

            auto it = std::find(app.pinned_cvars_.begin(), app.pinned_cvars_.end(), cvar);
            const bool already_pinned = (it != app.pinned_cvars_.end());
            if (!already_pinned) {
                app.pinned_cvars_.push_back(cvar);
                MI_LOG(MIInfraLogType::kInfo, "Pinned cvar '{}'", cvar_id);
            } else {
                app.pinned_cvars_.erase(it);
                MI_LOG(MIInfraLogType::kInfo, "Unpinned cvar '{}'", cvar_id);
            }
        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "camera_dir",
        {
            CommandTokenSpec::KeywordSet({"c"}),
            CommandTokenSpec::KeywordSet({"dir"}),
            CommandTokenSpec::Free({}, "x"),
            CommandTokenSpec::Free({}, "y"),
            CommandTokenSpec::Free({}, "z"),
        },
        [&app](const CommandMatchResult &match) {
            if (match.args.size() < 5) {
                MI_WARN("ViewerApp: expected 'c dir <x> <y> <z>'");
                return;
            }
            if (!app.view_) {
                MI_WARN("ViewerApp: camera not ready yet");
                return;
            }
            try {
                glm::vec3 dir;
                dir.x = std::stof(match.args[2]);
                dir.y = std::stof(match.args[3]);
                dir.z = std::stof(match.args[4]);
                const float len = glm::length(dir);
                if (len <= 1e-6f) {
                    MI_WARN("ViewerApp: direction length is too small");
                    return;
                }
                app.view_->camera_.direction = dir / len;
            } catch (...) {
                MI_WARN("ViewerApp: invalid float(s) for 'c dir'");
            }
        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "camera_pos",
        {
            CommandTokenSpec::KeywordSet({"c"}),
            CommandTokenSpec::KeywordSet({"pos"}),
            CommandTokenSpec::Free({}, "x"),
            CommandTokenSpec::Free({}, "y"),
            CommandTokenSpec::Free({}, "z"),
        },
        [&app](const CommandMatchResult &match) {
            if (match.args.size() < 5) {
                MI_WARN("ViewerApp: expected 'c pos <x> <y> <z>'");
                return;
            }
            if (!app.view_) {
                MI_WARN("ViewerApp: camera not ready yet");
                return;
            }
            try {
                glm::vec3 pos;
                pos.x = std::stof(match.args[2]);
                pos.y = std::stof(match.args[3]);
                pos.z = std::stof(match.args[4]);
                app.view_->camera_.position = pos;
            } catch (...) {
                MI_WARN("ViewerApp: invalid float(s) for 'c pos'");
            }
        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "camera_fovy",
        {
            CommandTokenSpec::KeywordSet({"c"}),
            CommandTokenSpec::KeywordSet({"fovy"}),
            CommandTokenSpec::Free({}, "fovy"),
        },
        [&app](const CommandMatchResult &match) {
            if (match.args.size() < 3) {
                MI_WARN("ViewerApp: expected 'c fovy <fovy>'");
                return;
            }
            if (!app.view_) {
                MI_WARN("ViewerApp: camera not ready yet");
                return;
            }
            try {
                float fovy = std::stof(match.args[2]);
                app.view_->camera_.fov_Y = fovy;
            } catch (...) {
                MI_WARN("ViewerApp: invalid float for 'c fovy'");
            }
        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "camera_fovy_deg",
        {
            CommandTokenSpec::KeywordSet({"c"}),
            CommandTokenSpec::KeywordSet({"fovy_deg"}),
            CommandTokenSpec::Free({}, "fovy_deg"),
        },
        [&app](const CommandMatchResult &match) {
            if (match.args.size() < 3) {
                MI_WARN("ViewerApp: expected 'c fovy_deg <fovy_deg>'");
                return;
            }
            if (!app.view_) {
                MI_WARN("ViewerApp: camera not ready yet");
                return;
            }
            try {
                float fovy_deg = std::stof(match.args[2]);
                fovy_deg = std::max(0.1f, std::min(179.9f, fovy_deg)); // Clamp to avoid extreme FOVs.
                app.view_->camera_.fov_Y = glm::radians(fovy_deg);
            } catch (...) {
                MI_WARN("ViewerApp: invalid float for 'c fovy_deg'");
            }
        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "camera_up",
        {
            CommandTokenSpec::KeywordSet({"c"}),
            CommandTokenSpec::KeywordSet({"up"}),
            CommandTokenSpec::Free({}, "x"),
            CommandTokenSpec::Free({}, "y"),
            CommandTokenSpec::Free({}, "z"),
        },
        [&app](const CommandMatchResult &match) {
            if (match.args.size() < 5) {
                MI_WARN("ViewerApp: expected 'c up <x> <y> <z>'");
                return;
            }
            if (!app.view_) {
                MI_WARN("ViewerApp: camera not ready yet");
                return;
            }
            try {
                glm::vec3 up;
                up.x = std::stof(match.args[2]);
                up.y = std::stof(match.args[3]);
                up.z = std::stof(match.args[4]);
                const float len = glm::length(up);
                if (len <= 1e-6f) {
                    MI_WARN("ViewerApp: up vector length is too small");
                    return;
                }
                app.view_->camera_.up = up / len;
            } catch (...) {
                MI_WARN("ViewerApp: invalid float(s) for 'c up'");
            }
        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "camera_near",
        {
            CommandTokenSpec::KeywordSet({"c"}),
            CommandTokenSpec::KeywordSet({"near"}),
            CommandTokenSpec::Free({}, "near"),
        },
        [&app](const CommandMatchResult &match) {
            if (match.args.size() < 3) {
                MI_WARN("ViewerApp: expected 'c near <near>'");
                return;
            }
            if (!app.view_) {
                MI_WARN("ViewerApp: camera not ready yet");
                return;
            }
            try {
                float near = std::stof(match.args[2]);
                app.view_->camera_.near_plane = near;
            } catch (...) {
                MI_WARN("ViewerApp: invalid float for 'c near'");
            }
        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "camera_far",
        {
            CommandTokenSpec::KeywordSet({"c"}),
            CommandTokenSpec::KeywordSet({"far"}),
            CommandTokenSpec::Free({}, "far"),
        },
        [&app](const CommandMatchResult &match) {
            if (match.args.size() < 3) {
                MI_WARN("ViewerApp: expected 'c far <far>'");
                return;
            }
            if (!app.view_) {
                MI_WARN("ViewerApp: camera not ready yet");
                return;
            }
            try {
                float far = std::stof(match.args[2]);
                app.view_->camera_.far_plane = far;
            } catch (...) {
                MI_WARN("ViewerApp: invalid float for 'c far'");
            }
        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "load",
        {
            CommandTokenSpec::KeywordSet({"load"}),
            CommandTokenSpec::Free({}, "abs_path"),
        },
        [&app](const CommandMatchResult &match) {
            if (match.args.size() < 2) {
                MI_WARN("ViewerApp: expected 'load <abs_path>'");
                return;
            }
            std::filesystem::path p(match.args[1]);
            if (p.empty()) {
                MI_WARN("ViewerApp: empty path for load");
                return;
            }
            std::string ext = p.extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c){ return (char)std::tolower(c); });
            bool ok = false;
            std::vector<uint32_t> indices;
            if (ext == ".gltf" || ext == ".glb") {
                ok = app.LoadGLTFAbsolute(p, &indices);
            } else if (ext == ".ply") {
                MI_WARN("ViewerApp: .ply loading (volume_primitives/gaussian_radiance_field) is no longer supported.");
            } else {
                MI_WARN("ViewerApp: unsupported extension '{}' for load", ext);
                return;
            }
            if (ok) {
                std::ostringstream oss;
                for (size_t i = 0; i < indices.size(); ++i) {
                    oss << indices[i];
                    if (i + 1 < indices.size()) oss << ",";
                }
                MI_LOG(MIInfraLogType::kInfo, "Loaded {} ({} renderables). Indices: {}",
                    p.string(), indices.size(), oss.str());
            } else {
                MI_WARN("ViewerApp: failed to load {}", p.string());
            }
        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "load_env",
        {
            CommandTokenSpec::KeywordSet({"load_env"}),
            CommandTokenSpec::Free({}, "image_or_exr_abs_path"),
        },
        [&app](const CommandMatchResult &match) {
            if (match.args.size() < 2) {
                MI_WARN("ViewerApp: expected 'load_env <image_or_exr_abs_path>'");
                return;
            }
            std::filesystem::path p(match.args[1]);
            if (p.empty()) {
                MI_WARN("ViewerApp: empty path for load_env");
                return;
            }
            if (app.LoadEnvironmentMapAbsolute(p)) {
                MI_LOG(MIInfraLogType::kInfo, "Loaded environment map {}", p.string());
            } else {
                MI_WARN("ViewerApp: failed to load environment map {}", p.string());
            }
        }
    );


    CommandRegistry::Get().MakeAndRegister(
        "remove",
        {
            CommandTokenSpec::KeywordSet({"remove"}),
            CommandTokenSpec::Free({}, "renderable_node_index"),
        },
        [&app](const CommandMatchResult &match) {
            if (match.args.size() < 2) {
                MI_WARN("ViewerApp: expected 'remove <renderable_node_index>'");
                return;
            }
            uint32_t idx = UINT32_MAX;
            try { idx = static_cast<uint32_t>(std::stoul(match.args[1])); } catch (...) {}
            if (idx == UINT32_MAX) {
                MI_WARN("ViewerApp: invalid renderable node index '{}'", match.args[1]);
                return;
            }
            if (app.RemoveRenderableNodeByIndex(idx)) {
                MI_LOG(MIInfraLogType::kInfo, "Removed renderable node {}", idx);
            } else {
                MI_WARN("ViewerApp: failed to remove renderable node {}", idx);
            }
        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "set_transform",
        {
            CommandTokenSpec::KeywordSet({"set_transform"}),
            CommandTokenSpec::Free({}, "renderable_node_index"),
            CommandTokenSpec::Free({}, "world_pos_x"),
            CommandTokenSpec::Free({}, "world_pos_y"),
            CommandTokenSpec::Free({}, "world_pos_z"),
            CommandTokenSpec::Free({}, "world_rot_x_euler_deg"),
            CommandTokenSpec::Free({}, "world_rot_y_euler_deg"),
            CommandTokenSpec::Free({}, "world_rot_z_euler_deg"),
            CommandTokenSpec::Free({}, "world_scale_x"),
            CommandTokenSpec::Free({}, "world_scale_y"),
            CommandTokenSpec::Free({}, "world_scale_z"),
        },
        [&app](const CommandMatchResult &match) {
            constexpr size_t kExpected = 11; // cmd + 10 params
            if (match.args.size() < kExpected) {
                MI_WARN("ViewerApp: expected 'set_transform <idx> <px> <py> <pz> <rx_deg> <ry_deg> <rz_deg> <sx> <sy> <sz>'");
                return;
            }
            uint32_t idx = UINT32_MAX;
            try { idx = static_cast<uint32_t>(std::stoul(match.args[1])); } catch (...) {}
            if (idx == UINT32_MAX) {
                MI_WARN("ViewerApp: invalid renderable node index '{}'", match.args[1]);
                return;
            }
            std::array<float, 10> vals{};
            if (!TryParseFloats(match.args, 2, 9, vals)) {
                MI_WARN("ViewerApp: set_transform failed to parse float parameters");
                return;
            }
            if (idx >= app.renderable_node_registry_->GetMaxNumRenderableNodes() || !app.renderable_node_registry_->GetByIndex(idx)) {
                MI_WARN("ViewerApp: renderable node index {} not found", idx);
                return;
            }
            auto node = app.renderable_node_registry_->GetByIndex(idx);
            glm::dmat4 parent_world = glm::dmat4(1.0);
            if (node->GetParent()) {
                parent_world = ToMat4(node->GetParent()->GetWorldTransform());
            }
            Transform target_world{};
            target_world.position = {vals[0], vals[1], vals[2]};
            target_world.rotation = glm::radians(glm::vec3(vals[3], vals[4], vals[5]));
            target_world.scale    = {vals[6], vals[7], vals[8]};

            glm::dmat4 world_m = ToMat4(target_world);
            glm::dmat4 local_m = glm::inverse(parent_world) * world_m;
            Transform local = Transform::FromMatrix(local_m);
            node->SetLocalTransform(local);
            MI_LOG(MIInfraLogType::kInfo, "set_transform applied to renderable {}", idx);
        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "set_renderable_transform",
        {
            CommandTokenSpec::KeywordSet({"set_renderable_transform"}),
            CommandTokenSpec::Free({}, "renderable_index"),
            CommandTokenSpec::Free({}, "world_pos_x"),
            CommandTokenSpec::Free({}, "world_pos_y"),
            CommandTokenSpec::Free({}, "world_pos_z"),
            CommandTokenSpec::Free({}, "world_rot_x_euler_deg"),
            CommandTokenSpec::Free({}, "world_rot_y_euler_deg"),
            CommandTokenSpec::Free({}, "world_rot_z_euler_deg"),
            CommandTokenSpec::Free({}, "world_scale_x"),
            CommandTokenSpec::Free({}, "world_scale_y"),
            CommandTokenSpec::Free({}, "world_scale_z"),
        },
        [&app](const CommandMatchResult &match) {
            constexpr size_t kExpected = 11;
            if (match.args.size() < kExpected) {
                MI_WARN("ViewerApp: expected 'set_renderable_transform <idx> <px> <py> <pz> <rx_deg> <ry_deg> <rz_deg> <sx> <sy> <sz>'");
                return;
            }
            uint32_t idx = UINT32_MAX;
            try { idx = static_cast<uint32_t>(std::stoul(match.args[1])); } catch (...) {}
            auto * renderable = app.scene_->GetRenderableByIndex(idx);
            if (!renderable) {
                MI_WARN("ViewerApp: renderable index {} not found", idx);
                return;
            }
            std::array<float, 10> vals{};
            if (!TryParseFloats(match.args, 2, 9, vals)) {
                MI_WARN("ViewerApp: set_renderable_transform failed to parse float parameters");
                return;
            }
            Transform target_world{};
            target_world.position = {vals[0], vals[1], vals[2]};
            target_world.rotation = glm::radians(glm::vec3(vals[3], vals[4], vals[5]));
            target_world.scale = {vals[6], vals[7], vals[8]};
            renderable->SetTransform(target_world);
        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "set_visible",
        {
            CommandTokenSpec::KeywordSet({"set_visible"}),
            CommandTokenSpec::Free({}, "renderable_index"),
            CommandTokenSpec::KeywordSet({"true", "false"}),
        },
        [&app](const CommandMatchResult &match) {
            uint32_t idx = UINT32_MAX;
            try { idx = static_cast<uint32_t>(std::stoul(match.args[1])); } catch (...) {}
            auto * renderable = app.scene_->GetRenderableByIndex(idx);
            if (!renderable) {
                MI_WARN("ViewerApp: renderable index {} not found", idx);
                return;
            }
            renderable->SetVisible(match.args[2] == "true");
        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "set_material_flags",
        {
            CommandTokenSpec::KeywordSet({"set_material_flags"}),
            CommandTokenSpec::Free({}, "renderable_index"),
            CommandTokenSpec::Free({}, "geometry_index"),
            CommandTokenSpec::KeywordSet({"true", "false"}),
            CommandTokenSpec::KeywordSet({"true", "false"}),
        },
        [&app](const CommandMatchResult &match) {
            uint32_t renderable_index = UINT32_MAX;
            uint32_t geometry_index = UINT32_MAX;
            try {
                renderable_index = static_cast<uint32_t>(std::stoul(match.args[1]));
                geometry_index = static_cast<uint32_t>(std::stoul(match.args[2]));
            } catch (...) {}
            auto * renderable = app.scene_->GetRenderableByIndex(renderable_index);
            auto * instance = renderable ? renderable->As<StaticMeshInstance>() : nullptr;
            auto * mesh = instance ? instance->GetStaticMesh() : nullptr;
            if (!mesh) {
                MI_WARN("ViewerApp: renderable index {} is not a static mesh", renderable_index);
                return;
            }
            const auto & materials = mesh->GetMaterials();
            if (geometry_index >= materials.size() || !materials[geometry_index]) {
                MI_WARN("ViewerApp: geometry index {} not found", geometry_index);
                return;
            }
            materials[geometry_index]->SetForward(match.args[3] == "true");
            materials[geometry_index]->SetDoubleSided(match.args[4] == "true");
        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "clean",
        {
            CommandTokenSpec::KeywordSet({"clean"}),
        },
        [&app](const CommandMatchResult & /*match*/) {
            auto ok = app.CleanAllRenderableNodes();
            if (ok) {
                MI_LOG(MIInfraLogType::kInfo, "Cleaned all renderable nodes");
            } else {
                MI_WARN("ViewerApp: failed to clean all renderable nodes");
            }

        }
    );

    CommandRegistry::Get().MakeAndRegister(
        "set_suspended",
        {
            CommandTokenSpec::KeywordSet({"set_suspended"}),
            CommandTokenSpec::KeywordSet({"true", "false"}),
        },
        [&app](const CommandMatchResult &match) {
            if (match.args.size() < 2) {
                MI_WARN("ViewerApp: expected 'set_suspended <true_or_false>'");
                return;
            }
            std::string val = match.args[1];
            std::transform(val.begin(), val.end(), val.begin(), [](unsigned char c){ return (char)std::tolower(c); });
            if (val == "true") {
                app.SetSuspended(true);
                MI_LOG(MIInfraLogType::kInfo, "Viewer suspended");
            } else if (val == "false") {
                app.SetSuspended(false);
                MI_LOG(MIInfraLogType::kInfo, "Viewer resumed");
            } else {
                MI_WARN("ViewerApp: expected 'set_suspended <true_or_false>'");
            }
        }
    );

    auto LogSunState = [&app](const char * prefix) {
        const auto & light = app.scene_->directional_light_;
        MI_LOG(MIInfraLogType::kInfo,
            "{}: enabled={}, direction=({:.3f}, {:.3f}, {:.3f}), color=({:.3f}, {:.3f}, {:.3f}), intensity={:.3f}",
            prefix, light.enabled,
            light.direction.x, light.direction.y, light.direction.z,
            light.color.x, light.color.y, light.color.z,
            light.intensity);
    };

    CommandRegistry::Get().MakeAndRegister(
        "sun",
        {
            CommandTokenSpec::KeywordSet({"sun"}),
        },
        [&app, LogSunState](const CommandMatchResult & /*match*/) {
            if (!app.scene_) {
                MI_WARN("ViewerApp: scene not ready yet");
                return;
            }
            LogSunState("sun");
        },
        "Print the directional light state (enabled, travel direction, color, intensity)."
    );

    CommandRegistry::Get().MakeAndRegister(
        "sun_dir",
        {
            CommandTokenSpec::KeywordSet({"sun_dir"}),
            CommandTokenSpec::Free({}, "x"),
            CommandTokenSpec::Free({}, "y"),
            CommandTokenSpec::Free({}, "z"),
        },
        [&app, LogSunState](const CommandMatchResult &match) {
            if (match.args.size() < 4) {
                MI_WARN("ViewerApp: expected 'sun_dir <x> <y> <z>' (light travel direction)");
                return;
            }
            if (!app.scene_) {
                MI_WARN("ViewerApp: scene not ready yet");
                return;
            }
            try {
                glm::vec3 dir;
                dir.x = std::stof(match.args[1]);
                dir.y = std::stof(match.args[2]);
                dir.z = std::stof(match.args[3]);
                const float len = glm::length(dir);
                if (len <= 1e-6f) {
                    MI_WARN("ViewerApp: direction length is too small");
                    return;
                }
                app.scene_->directional_light_.direction = dir / len;
                LogSunState("sun_dir applied");
            } catch (...) {
                MI_WARN("ViewerApp: invalid float(s) for 'sun_dir'");
            }
        },
        "Set the directional light's travel direction (normalized on input). Sun elevation experiments: keep y<0."
    );

    CommandRegistry::Get().MakeAndRegister(
        "sun_intensity",
        {
            CommandTokenSpec::KeywordSet({"sun_intensity"}),
            CommandTokenSpec::Free({}, "intensity"),
        },
        [&app, LogSunState](const CommandMatchResult &match) {
            if (match.args.size() < 2) {
                MI_WARN("ViewerApp: expected 'sun_intensity <intensity>'");
                return;
            }
            if (!app.scene_) {
                MI_WARN("ViewerApp: scene not ready yet");
                return;
            }
            try {
                float intensity = std::stof(match.args[1]);
                app.scene_->directional_light_.intensity = std::max(0.0f, intensity);
                LogSunState("sun_intensity applied");
            } catch (...) {
                MI_WARN("ViewerApp: invalid float for 'sun_intensity'");
            }
        },
        "Set the directional light intensity (clamped >= 0)."
    );

    CommandRegistry::Get().MakeAndRegister(
        "sun_color",
        {
            CommandTokenSpec::KeywordSet({"sun_color"}),
            CommandTokenSpec::Free({}, "r"),
            CommandTokenSpec::Free({}, "g"),
            CommandTokenSpec::Free({}, "b"),
        },
        [&app, LogSunState](const CommandMatchResult &match) {
            if (match.args.size() < 4) {
                MI_WARN("ViewerApp: expected 'sun_color <r> <g> <b>'");
                return;
            }
            if (!app.scene_) {
                MI_WARN("ViewerApp: scene not ready yet");
                return;
            }
            try {
                glm::vec3 color;
                color.x = std::stof(match.args[1]);
                color.y = std::stof(match.args[2]);
                color.z = std::stof(match.args[3]);
                app.scene_->directional_light_.color = color;
                LogSunState("sun_color applied");
            } catch (...) {
                MI_WARN("ViewerApp: invalid float(s) for 'sun_color'");
            }
        },
        "Set the directional light color (linear RGB)."
    );

    CommandRegistry::Get().MakeAndRegister(
        "sun_enabled",
        {
            CommandTokenSpec::KeywordSet({"sun_enabled"}),
            CommandTokenSpec::KeywordSet({"true", "false"}),
        },
        [&app, LogSunState](const CommandMatchResult &match) {
            if (match.args.size() < 2) {
                MI_WARN("ViewerApp: expected 'sun_enabled <true_or_false>'");
                return;
            }
            if (!app.scene_) {
                MI_WARN("ViewerApp: scene not ready yet");
                return;
            }
            std::string val = match.args[1];
            std::transform(val.begin(), val.end(), val.begin(), [](unsigned char c){ return (char)std::tolower(c); });
            if (val == "true") {
                app.scene_->directional_light_.enabled = true;
                LogSunState("sun_enabled applied");
            } else if (val == "false") {
                app.scene_->directional_light_.enabled = false;
                LogSunState("sun_enabled applied");
            } else {
                MI_WARN("ViewerApp: expected 'sun_enabled <true_or_false>'");
            }
        },
        "Enable or disable the directional light."
    );
}

MI_NAMESPACE_END
