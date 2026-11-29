/*
 * Created: 2026/11/28
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_sun_shadow.h>

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <limits>

#include <glm/gtc/matrix_transform.hpp>

#include <rdg/rdg_resource.h>

MI_NAMESPACE_BEGIN

void SunShadowClipmap::CreateResources() {
    if (depth_array_) return;
    depth_array_ = RDGTexture::Create2DArray(
        kSunShadowResolution, kSunShadowResolution, kSunShadowLevelCount,
        PixelFormatType::kD32_FLOAT,
        RHITextureUsageFlagBits::kDepthStencil
            | RHITextureUsageFlagBits::kShaderResource
            | RHITextureUsageFlagBits::kTransferSrc
            | RHITextureUsageFlagBits::kTransferDst);
    depth_array_->SetName("SunShadowDepthArray");
    depth_array_->SetExport();
}

SunShadowRasterState SunShadowClipmap::BuildLevelRasterState(uint32_t level_index,
    const CullViewState & main_view, const glm::vec3 & light_travel_direction,
    const WorldAABB & caster_bounds) const {
    mi_assert(level_index < kSunShadowLevelCount, "Invalid sun shadow level.");
    const auto & level = levels_[level_index];
    const auto previous_camera = level.cull_view.GetCurrentState().camera;

    glm::dvec3 forward = glm::dvec3(light_travel_direction);
    const double direction_len2 = glm::dot(forward, forward);
    forward = direction_len2 > 1e-12 ? glm::normalize(forward) : glm::dvec3(0.0, -1.0, 0.0);
    glm::dvec3 up = level.update_serial != 0
        ? glm::dvec3(previous_camera.up) : glm::dvec3(0.0, 1.0, 0.0);
    if (level.update_serial == 0 && std::abs(forward.y) > 0.999) up = {0.0, 0.0, 1.0};
    up -= forward * glm::dot(forward, up);
    if (glm::dot(up, up) < 1e-12) {
        up = std::abs(forward.y) > 0.999
            ? glm::dvec3(0.0, 0.0, 1.0) : glm::dvec3(0.0, 1.0, 0.0);
        up -= forward * glm::dot(forward, up);
    }
    up = glm::normalize(up);

    const double extent = static_cast<double>(GetLevelExtentMeters(level_index));
    const double texel_size = extent / static_cast<double>(kSunShadowResolution);
    const glm::dmat4 orientation = glm::lookAt(glm::dvec3(0.0), forward, up);
    const glm::dmat4 inverse_orientation = glm::inverse(orientation);
    const glm::dvec3 center_light = orientation * glm::dvec4(glm::dvec3(main_view.camera.position), 1.0);
    const glm::dvec3 snapped_center_light {
        std::round(center_light.x / texel_size) * texel_size,
        std::round(center_light.y / texel_size) * texel_size,
        center_light.z};
    const glm::dvec3 center = inverse_orientation * glm::dvec4(snapped_center_light, 1.0);

    const WorldAABB bounds = caster_bounds.IsValid() ? caster_bounds
        : WorldAABB(glm::dvec3(main_view.camera.position) - glm::dvec3(64.0),
            glm::dvec3(main_view.camera.position) + glm::dvec3(64.0));
    const double scene_diameter = glm::length(bounds.max - bounds.min);
    const double eye_distance = std::max(1024.0, scene_diameter + extent);
    const glm::dvec3 eye = center - forward * eye_distance;
    const glm::dmat4 world_to_view = glm::lookAt(eye, center, up);

    double min_depth = DBL_MAX;
    double max_depth = -DBL_MAX;
    const auto include_depth = [&](const glm::dvec3 & world_position) {
        const glm::dvec4 light_position = world_to_view * glm::dvec4(world_position, 1.0);
        const double depth = -light_position.z;
        min_depth = std::min(min_depth, depth);
        max_depth = std::max(max_depth, depth);
    };
    for (uint32_t corner = 0; corner < 8; ++corner) {
        include_depth({
            (corner & 1) ? static_cast<double>(bounds.max.x) : static_cast<double>(bounds.min.x),
            (corner & 2) ? static_cast<double>(bounds.max.y) : static_cast<double>(bounds.min.y),
            (corner & 4) ? static_cast<double>(bounds.max.z) : static_cast<double>(bounds.min.z)});
    }
    include_depth(glm::dvec3(main_view.camera.position));
    const double depth_margin = std::max(1.0, texel_size * 16.0);
    const double near_plane = std::max(0.001, min_depth - depth_margin);
    const double far_plane = std::max(near_plane + 1.0, max_depth + depth_margin);

    const double half_extent = extent * 0.5;
    glm::dmat4 projection = glm::orthoRH_ZO(
        -half_extent, half_extent, -half_extent, half_extent, near_plane, far_plane);
    for (uint32_t column = 0; column < 4; ++column) {
        projection[column][2] = projection[column][3] - projection[column][2];
    }

    SunShadowRasterState result {};
    auto & state = result.view_state;
    state.kind = CullViewKind::kOrthographic;
    state.camera.position = eye;
    state.camera.direction = forward;
    state.camera.up = up;
    state.camera.fov_Y = 1.0;
    state.camera.near_plane = near_plane;
    state.camera.far_plane = far_plane;
    state.world_to_view = world_to_view;
    state.world_to_ndc_reversed_z = projection * world_to_view;
    state.viewport_dimensions = glm::uvec2(kSunShadowResolution);
    state.hiz_dimensions = glm::uvec2(kSunShadowResolution / 2);
    state.world_origin = main_view.world_origin;
    state.frame_index = main_view.frame_index;
    result.light_origin = center;
    result.light_depth_range = {near_plane, far_plane};
    result.texel_world_size = texel_size;
    return result;
}

bool SunShadowClipmap::NeedsLevelRaster(uint32_t level_index, const SunShadowRasterState & state,
    uint64_t sun_direction_revision, uint64_t geometry_revision) const {
    mi_assert(level_index < kSunShadowLevelCount, "Invalid sun shadow level.");
    const auto & level = levels_[level_index];
    return !level.ready || level.dirty
        || level.sun_direction_revision != sun_direction_revision
        || level.build_geometry_revision != geometry_revision
        || level.capture_world_to_view != state.view_state.world_to_view
        || level.capture_world_to_ndc_reversed_z != state.view_state.world_to_ndc_reversed_z
        || level.light_origin != state.light_origin
        || level.light_depth_range != state.light_depth_range
        || level.texel_world_size != state.texel_world_size;
}

uint32_t SunShadowClipmap::SelectLevelToRaster(uint64_t frame_index) const {
    for (uint32_t level = 0; level < kSunShadowLevelCount; ++level) {
        if (!levels_[level].ready) return level;
    }
    constexpr uint64_t kMaxWaitFrames = 32;
    uint32_t best_level = kInvalidSunShadowLevel;
    uint64_t best_wait = 0;
    double best_priority = -1.0;
    for (uint32_t level = 0; level < kSunShadowLevelCount; ++level) {
        const auto & candidate = levels_[level];
        if (!candidate.dirty) continue;
        const uint64_t wait = candidate.last_raster_frame_index == UINT64_MAX
            ? 1 : frame_index - candidate.last_raster_frame_index + 1;
        if (wait >= kMaxWaitFrames && (best_level == kInvalidSunShadowLevel
            || wait > best_wait || (wait == best_wait && level < best_level))) {
            best_level = level;
            best_wait = wait;
            best_priority = std::numeric_limits<double>::infinity();
            continue;
        }
        if (best_priority == std::numeric_limits<double>::infinity()) continue;
        const double priority = static_cast<double>(wait) / static_cast<double>(level + 1);
        if (best_level == kInvalidSunShadowLevel || priority > best_priority
            || (priority == best_priority && level < best_level)) {
            best_level = level;
            best_wait = wait;
            best_priority = priority;
        }
    }
    return best_level;
}

void SunShadowClipmap::BeginLevelRaster(uint32_t level_index, const SunShadowRasterState & state) {
    mi_assert(level_index < kSunShadowLevelCount, "Invalid sun shadow level.");
    auto & level = levels_[level_index];
    level.building = true;
    level.cull_view.BeginRaster(state.view_state);
}

void SunShadowClipmap::CommitLevelRaster(uint32_t level_index, const SunShadowRasterState & state,
    uint64_t sun_direction_revision, uint64_t geometry_revision) {
    mi_assert(level_index < kSunShadowLevelCount, "Invalid sun shadow level.");
    auto & level = levels_[level_index];
    level.capture_world_to_view = state.view_state.world_to_view;
    level.capture_world_to_ndc_reversed_z = state.view_state.world_to_ndc_reversed_z;
    level.light_origin = state.light_origin;
    level.light_depth_range = state.light_depth_range;
    level.texel_world_size = state.texel_world_size;
    ++level.update_serial;
    level.build_geometry_revision = geometry_revision;
    level.sun_direction_revision = sun_direction_revision;
    level.last_raster_frame_index = state.view_state.frame_index;
    level.dirty = false;
    level.building = false;
    level.ready = true;
    level.failed = false;
}

void SunShadowClipmap::CancelLevelRaster(uint32_t level_index) {
    mi_assert(level_index < kSunShadowLevelCount, "Invalid sun shadow level.");
    auto & level = levels_[level_index];
    level.dirty = true;
    level.building = false;
    level.failed = true;
}

bool SunShadowClipmap::ConsumeInitialClearRequest() {
    const bool requested = needs_initial_clear_;
    needs_initial_clear_ = false;
    return requested;
}

bool SunShadowClipmap::IsReady() const {
    for (const auto & level : levels_) {
        if (!level.ready) return false;
    }
    return true;
}

float SunShadowClipmap::GetLevelExtentMeters(uint32_t level) {
    return kSunShadowFinestExtentMeters * std::exp2(static_cast<float>(level));
}

MI_NAMESPACE_END
