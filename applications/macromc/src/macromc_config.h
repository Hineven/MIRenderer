/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_CONFIG_H
#define MACROMC_CONFIG_H

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "macromc/macromc.h"  // MACROMC_NAMESPACE_*; core helpers only.

MACROMC_NAMESPACE_BEGIN

// A named camera pose persisted in the MacroMC config file. Angles are in
// radians (mirrors mi::Camera); position is double precision because world
// coordinates exceed float range.
struct MacroMCCameraBookmark {
    std::string name;
    glm::dvec3 position {};
    glm::vec3 direction {0.0f, 0.0f, -1.0f};
    glm::vec3 up {0.0f, 1.0f, 0.0f};
    float fov_y = 1.0f;
    float near_plane = 0.1f;
    float far_plane = 1000.0f;
};

// Persistent MacroMC application state, stored as JSON next to the
// executable. Pure data: no UI or renderer types.
struct MacroMCConfig {
    std::vector<MacroMCCameraBookmark> bookmarks;
    std::vector<std::string> console_history;
    bool show_console = true;
    bool show_debug = true;
    // Keeps the debug window up while the menu is closed.
    bool debug_overlay = false;
};

enum class MacroMCConfigStatus : uint8_t {
    kOk,           // File parsed (or written) cleanly.
    kMissing,      // File does not exist; defaults were kept (benign).
    kPartial,      // Loaded, but malformed entries were skipped (see message).
    kInvalidJson,  // File exists but did not parse; defaults were kept.
    kIoError,      // The file could not be opened, written or renamed.
};

struct MacroMCConfigResult {
    MacroMCConfigStatus status = MacroMCConfigStatus::kOk;
    // Human-readable detail; empty when clean. Collects all skip reasons on
    // kPartial, joined with "; ".
    std::string message;

    // True when the resulting config is usable (a clean load, a partial load,
    // or defaults after a missing file).
    bool ok() const {
        return status == MacroMCConfigStatus::kOk ||
               status == MacroMCConfigStatus::kPartial ||
               status == MacroMCConfigStatus::kMissing;
    }
};

// Loads config from `path`. `out` is always reset first: a missing or
// unparsable file yields defaults. Individual malformed entries (bookmarks,
// history lines, flags) are skipped and reported via kPartial instead of
// failing the whole load. Never throws.
MacroMCConfigResult LoadMacroMCConfig(const std::filesystem::path& path,
                                      MacroMCConfig& out);

// Serializes `config` to JSON and writes it to `path` via a temp file plus a
// rename, so a crash mid-write cannot destroy the previous file. Never throws.
MacroMCConfigResult SaveMacroMCConfig(const std::filesystem::path& path,
                                      const MacroMCConfig& config);

MACROMC_NAMESPACE_END

#endif // MACROMC_CONFIG_H
