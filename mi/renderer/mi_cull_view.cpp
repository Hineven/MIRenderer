/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_cull_view.h>

#include <array>
#include <cmath>

#include <rdg/rdg_resource.h>

MI_NAMESPACE_BEGIN

namespace {

glm::dvec4 GetMatrixRow(const glm::dmat4 & matrix, uint32_t row) {
    return {matrix[0][row], matrix[1][row], matrix[2][row], matrix[3][row]};
}

bool IsFinite(const glm::dvec4 & value) {
    return std::isfinite(value.x) && std::isfinite(value.y)
        && std::isfinite(value.z) && std::isfinite(value.w);
}

} // namespace

const char * ToCString(CullHistoryInvalidationReason reason) {
    switch (reason) {
        case CullHistoryInvalidationReason::kNone: return "none";
        case CullHistoryInvalidationReason::kNotCaptured: return "not_captured";
        case CullHistoryInvalidationReason::kResourceMissing: return "resource_missing";
        case CullHistoryInvalidationReason::kCurrentOrFutureRaster: return "current_or_future_raster";
        case CullHistoryInvalidationReason::kTooOld: return "too_old";
        case CullHistoryInvalidationReason::kViewKindChanged: return "view_kind_changed";
        case CullHistoryInvalidationReason::kViewportChanged: return "viewport_changed";
        case CullHistoryInvalidationReason::kCameraChanged: return "camera_changed";
        case CullHistoryInvalidationReason::kWorldOriginChanged: return "world_origin_changed";
        case CullHistoryInvalidationReason::kExplicit: return "explicit";
    }
    return "unknown";
}

CullView::CullView(CullViewKind kind) {
    current_state_.kind = kind;
    previous_state_.kind = kind;
    history_.view_state.kind = kind;
}

void CullView::BeginRaster(const CullViewState & state) {
    previous_state_ = current_state_;
    current_state_ = state;
    current_state_.raster_serial = next_raster_serial_++;
    current_state_.view_revision = ++view_revision_;
}

bool CullView::CaptureHistory(const TRef<RDGTexture> & hiz, const TRef<RDGTexture> & far_hiz,
    const TRef<RDGTexture> & or_flags) {
    if (!hiz || !far_hiz || !or_flags) {
        InvalidateHistory(CullHistoryInvalidationReason::kResourceMissing);
        return false;
    }
    const auto hiz_desc = hiz->GetDesc();
    const auto far_hiz_desc = far_hiz->GetDesc();
    const auto flags_desc = or_flags->GetDesc();
    if (hiz_desc.dimensions.width != flags_desc.dimensions.width
        || hiz_desc.dimensions.height != flags_desc.dimensions.height
        || hiz_desc.dimensions.depth != flags_desc.dimensions.depth
        || hiz_desc.mip_levels != flags_desc.mip_levels
        || far_hiz_desc.dimensions.width != hiz_desc.dimensions.width
        || far_hiz_desc.dimensions.height != hiz_desc.dimensions.height
        || far_hiz_desc.dimensions.depth != hiz_desc.dimensions.depth
        || far_hiz_desc.mip_levels != hiz_desc.mip_levels
        || hiz_desc.dimensions.width == 0 || hiz_desc.dimensions.height == 0) {
        InvalidateHistory(CullHistoryInvalidationReason::kResourceMissing);
        return false;
    }

    history_.hiz_texture = hiz;
    history_.far_hiz_texture = far_hiz;
    history_.or_flags_texture = or_flags;
    history_.hiz_texture->SetExport();
    history_.far_hiz_texture->SetExport();
    history_.or_flags_texture->SetExport();
    history_.view_state = current_state_;
    history_.view_state.hiz_dimensions = glm::uvec2(hiz_desc.dimensions.width, hiz_desc.dimensions.height);
    history_.valid = true;
    history_.invalidation_reason = CullHistoryInvalidationReason::kNone;
    return true;
}

void CullView::InvalidateHistory(CullHistoryInvalidationReason reason) {
    history_.valid = false;
    history_.invalidation_reason = reason == CullHistoryInvalidationReason::kNone
        ? CullHistoryInvalidationReason::kExplicit : reason;
}

void CullView::ClearHistory() {
    history_ = {};
    history_.view_state.kind = current_state_.kind;
}

CullHistoryInvalidationReason CullView::CheckHistory(const CullViewState & current_state) const {
    if (!history_.valid) return history_.invalidation_reason;
    if (!history_.hiz_texture || !history_.far_hiz_texture || !history_.or_flags_texture) {
        return CullHistoryInvalidationReason::kResourceMissing;
    }
    const auto history_raster = history_.view_state.raster_serial;
    if (current_state.raster_serial == 0 || history_raster == 0
        || current_state.raster_serial <= history_raster) {
        return CullHistoryInvalidationReason::kCurrentOrFutureRaster;
    }
    if (current_state.raster_serial - history_raster > max_history_raster_age_) {
        return CullHistoryInvalidationReason::kTooOld;
    }
    if (current_state.kind != history_.view_state.kind) {
        return CullHistoryInvalidationReason::kViewKindChanged;
    }
    if (current_state.viewport_dimensions != history_.view_state.viewport_dimensions
        || current_state.hiz_dimensions != history_.view_state.hiz_dimensions) {
        return CullHistoryInvalidationReason::kViewportChanged;
    }
    if (!(current_state.camera == history_.view_state.camera)) {
        return CullHistoryInvalidationReason::kCameraChanged;
    }
    if (current_state.world_origin != history_.view_state.world_origin) {
        return CullHistoryInvalidationReason::kWorldOriginChanged;
    }
    return CullHistoryInvalidationReason::kNone;
}

void VisibleSet::Clear() {
    candidate_items.clear();
    visible_items.clear();
    visible_ranges.clear();
    item_visibility.clear();
    frustum_rejected_items = 0;
    unknown_bounds_items = 0;
}

bool IsDrawItemAABBVisible(const AABB & world_bounds, const CullViewState & view_state) {
    // Unknown bounds stay visible until an adapter supplies a conservative volume.
    if (!world_bounds.IsValid()) return true;
    const glm::dmat4 & matrix = view_state.world_to_ndc_reversed_z;
    const glm::dvec4 row0 = GetMatrixRow(matrix, 0);
    const glm::dvec4 row1 = GetMatrixRow(matrix, 1);
    const glm::dvec4 row2 = GetMatrixRow(matrix, 2);
    const glm::dvec4 row3 = GetMatrixRow(matrix, 3);
    // RH_ZO and its reversed-Z variant both use a zero-to-one clip depth range.
    const std::array<glm::dvec4, 6> planes = {
        row3 + row0, row3 - row0,
        row3 + row1, row3 - row1,
        row2, row3 - row2,
    };

    const glm::dvec3 center = glm::dvec3(world_bounds.GetCenter());
    const glm::dvec3 extent = glm::dvec3(world_bounds.max - world_bounds.min) * 0.5;
    for (const auto & plane : planes) {
        if (!IsFinite(plane)) return true;
        const glm::dvec3 normal {plane};
        const double distance = glm::dot(normal, center) + plane.w;
        const double radius = glm::dot(glm::abs(normal), extent);
        if (distance + radius < 0.0) return false;
    }
    return true;
}

void CullDrawItemsCPU(
    const DrawRegistry & registry, const CullView & view,
    DrawPassFlags pass_family, VisibleSet & output, bool collect_reference_lists) {
    output.Clear();
    const size_t pass_index = GetDrawPassFamilyIndex(pass_family);
    if (pass_index == kDrawPassFamilyCount) return;
    const auto & view_state = view.GetCurrentState();
    output.item_visibility.assign(registry.GetItems().size(), 0);

    for (const auto & item : registry.GetItems()) {
        if (!item.active || item.retired
            || (item.desc.candidate_pass_mask.flags & pass_family.flags) == 0) continue;
        if (collect_reference_lists) output.candidate_items.push_back(item.id);
        if (!item.desc.world_bounds.IsValid()) ++output.unknown_bounds_items;
        if (!IsDrawItemAABBVisible(item.desc.world_bounds, view_state)) {
            ++output.frustum_rejected_items;
            continue;
        }
        if (collect_reference_lists) output.visible_items.push_back(item.id);
        output.item_visibility[item.id] = 1;
        if (!collect_reference_lists) continue;
        const DrawVariantId variant_id = item.variants[pass_index];
        const auto * variant = registry.GetVariant(variant_id);
        if (!variant || !variant->active || variant->retired) continue;
        for (const DrawRangeId range_id : variant->ranges) {
            const auto * range = registry.GetRange(range_id);
            if (!range || !range->active || range->retired) continue;
            const auto * batch = registry.GetBatch(range->batch_id);
            if (!batch || !batch->active || batch->retired) continue;
            output.visible_ranges.push_back(range_id);
        }
    }
}

MI_NAMESPACE_END
