/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "macromc_config.h"

#include <format>
#include <fstream>
#include <iomanip>
#include <string_view>
#include <system_error>
#include <utility>

#include <nlohmann/json.hpp>

#ifdef _WIN32
#include <windows.h>
#endif

MACROMC_NAMESPACE_BEGIN

namespace {

nlohmann::json DVec3ToJson(const glm::dvec3& v) {
    return {v.x, v.y, v.z};
}

nlohmann::json Vec3ToJson(const glm::vec3& v) {
    return {v.x, v.y, v.z};
}

// Array of exactly three numbers -> vec3. Returns false otherwise.
bool ReadVec3(const nlohmann::json& j, glm::vec3& out) {
    if (!j.is_array() || j.size() != 3) return false;
    for (size_t i = 0; i < 3; ++i) {
        if (!j[i].is_number()) return false;
    }
    out = glm::vec3(j[0].get<float>(), j[1].get<float>(), j[2].get<float>());
    return true;
}

bool ReadDVec3(const nlohmann::json& j, glm::dvec3& out) {
    if (!j.is_array() || j.size() != 3) return false;
    for (size_t i = 0; i < 3; ++i) {
        if (!j[i].is_number()) return false;
    }
    out = glm::dvec3(j[0].get<double>(), j[1].get<double>(), j[2].get<double>());
    return true;
}

bool ReadFloat(const nlohmann::json& j, float& out) {
    if (!j.is_number()) return false;
    out = j.get<float>();
    return true;
}

// Parses one camera object in the viewer format: position/direction are
// required, up and the fov/clip scalars keep `bookmark`'s values when absent.
bool ReadCamera(const nlohmann::json& j, MacroMCCameraBookmark& bookmark) {
    if (!j.is_object()) return false;
    if (!j.contains("position") || !j.contains("direction")) return false;
    glm::dvec3 position;
    glm::vec3 direction;
    if (!ReadDVec3(j["position"], position)) return false;
    if (!ReadVec3(j["direction"], direction)) return false;

    bookmark.position = position;
    bookmark.direction = direction;
    if (j.contains("up")) (void)ReadVec3(j["up"], bookmark.up);
    if (j.contains("fov_y")) (void)ReadFloat(j["fov_y"], bookmark.fov_y);
    if (j.contains("near_plane")) (void)ReadFloat(j["near_plane"], bookmark.near_plane);
    if (j.contains("far_plane")) (void)ReadFloat(j["far_plane"], bookmark.far_plane);

    // Normalize orientation vectors like the viewer's camera loader.
    const float dir_len = glm::length(bookmark.direction);
    if (dir_len > 1e-6f) bookmark.direction /= dir_len;
    const float up_len = glm::length(bookmark.up);
    if (up_len > 1e-6f) bookmark.up /= up_len;
    return true;
}

void MarkSkipped(MacroMCConfigResult& result, std::string_view what) {
    result.status = MacroMCConfigStatus::kPartial;
    if (!result.message.empty()) result.message += "; ";
    result.message += what;
}

} // namespace

MacroMCConfigResult LoadMacroMCConfig(const std::filesystem::path& path,
                                      MacroMCConfig& out) {
    out = MacroMCConfig{};

    std::ifstream ifs(path);
    if (!ifs) {
        std::error_code ec;
        if (std::filesystem::exists(path, ec)) {
            return {MacroMCConfigStatus::kIoError,
                    "failed to open " + path.string()};
        }
        return {MacroMCConfigStatus::kMissing, "no config file at " + path.string()};
    }

    nlohmann::json j;
    try {
        ifs >> j;
    } catch (const std::exception& e) {
        return {MacroMCConfigStatus::kInvalidJson, e.what()};
    }
    if (!j.is_object()) {
        return {MacroMCConfigStatus::kInvalidJson,
                "top level value is not an object"};
    }

    MacroMCConfigResult result {MacroMCConfigStatus::kOk, {}};

    if (j.contains("persistent_cameras")) {
        const auto& arr = j["persistent_cameras"];
        if (arr.is_array()) {
            for (size_t i = 0; i < arr.size(); ++i) {
                const auto& entry = arr[i];
                if (!entry.is_object()) {
                    MarkSkipped(result,
                                std::format("persistent_cameras[{}]: not an object", i));
                    continue;
                }
                MacroMCCameraBookmark bookmark;
                if (entry.contains("name") && entry["name"].is_string()) {
                    bookmark.name = entry["name"].get<std::string>();
                }
                if (entry.contains("camera") && ReadCamera(entry["camera"], bookmark)) {
                    out.bookmarks.push_back(std::move(bookmark));
                } else {
                    MarkSkipped(result, std::format(
                        "persistent_cameras[{}]: malformed camera", i));
                }
            }
        } else {
            MarkSkipped(result, "persistent_cameras: not an array");
        }
    }

    if (j.contains("console_history")) {
        const auto& arr = j["console_history"];
        if (arr.is_array()) {
            for (size_t i = 0; i < arr.size(); ++i) {
                if (arr[i].is_string()) {
                    out.console_history.push_back(arr[i].get<std::string>());
                } else {
                    MarkSkipped(result,
                                std::format("console_history[{}]: not a string", i));
                }
            }
        } else {
            MarkSkipped(result, "console_history: not an array");
        }
    }

    if (j.contains("show_console")) {
        if (j["show_console"].is_boolean()) {
            out.show_console = j["show_console"].get<bool>();
        } else {
            MarkSkipped(result, "show_console: not a boolean");
        }
    }
    if (j.contains("show_debug")) {
        if (j["show_debug"].is_boolean()) {
            out.show_debug = j["show_debug"].get<bool>();
        } else {
            MarkSkipped(result, "show_debug: not a boolean");
        }
    }
    if (j.contains("debug_overlay")) {
        if (j["debug_overlay"].is_boolean()) {
            out.debug_overlay = j["debug_overlay"].get<bool>();
        } else {
            MarkSkipped(result, "debug_overlay: not a boolean");
        }
    }

    return result;
}

MacroMCConfigResult SaveMacroMCConfig(const std::filesystem::path& path,
                                      const MacroMCConfig& config) {
    nlohmann::json cameras = nlohmann::json::array();
    cameras.get_ref<nlohmann::json::array_t&>().reserve(config.bookmarks.size());
    for (const auto& bookmark : config.bookmarks) {
        nlohmann::json entry;
        entry["name"] = bookmark.name;
        nlohmann::json camera;
        camera["position"] = DVec3ToJson(bookmark.position);
        camera["direction"] = Vec3ToJson(bookmark.direction);
        camera["up"] = Vec3ToJson(bookmark.up);
        camera["fov_y"] = bookmark.fov_y;
        camera["near_plane"] = bookmark.near_plane;
        camera["far_plane"] = bookmark.far_plane;
        entry["camera"] = std::move(camera);
        cameras.push_back(std::move(entry));
    }

    nlohmann::json j;
    j["persistent_cameras"] = std::move(cameras);
    j["console_history"] = config.console_history;
    j["show_console"] = config.show_console;
    j["show_debug"] = config.show_debug;
    j["debug_overlay"] = config.debug_overlay;

    std::filesystem::path tmp = path;
    tmp += ".tmp";
    std::error_code ec;
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        ec.clear();
    }
    try {
        std::ofstream ofs(tmp, std::ios::out | std::ios::trunc);
        if (!ofs) return {MacroMCConfigStatus::kIoError, "failed to open " + tmp.string()};
        ofs << std::setw(4) << j << std::endl;
        ofs.close();
        if (!ofs) {
            std::filesystem::remove(tmp, ec);
            return {MacroMCConfigStatus::kIoError, "failed to write " + tmp.string()};
        }
    } catch (const std::exception& e) {
        std::filesystem::remove(tmp, ec);
        return {MacroMCConfigStatus::kIoError, e.what()};
    }

    // Replace the previous config only after the new file is complete.
#ifdef _WIN32
    if (!MoveFileExW(tmp.wstring().c_str(), path.wstring().c_str(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const std::string message = std::system_category().message(GetLastError());
        std::filesystem::remove(tmp, ec);
        return {MacroMCConfigStatus::kIoError, message};
    }
#else
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        const std::string message = "rename failed: " + ec.message();
        std::filesystem::remove(tmp, ec);
        return {MacroMCConfigStatus::kIoError, message};
    }
#endif
    return {MacroMCConfigStatus::kOk, {}};
}

MACROMC_NAMESPACE_END
