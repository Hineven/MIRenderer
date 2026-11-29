/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_CULL_VIEW_H
#define MI_CULL_VIEW_H

#include <cstdint>
#include <vector>

#include <core/refcounted.h>
#include <renderer/mi_aabb.h>
#include <renderer/mi_camera.h>
#include <renderer/mi_draw_registry.h>
#include <rdg/rdg_fwd.h>

MI_NAMESPACE_BEGIN

enum class CullViewKind : uint8_t {
    kPerspective,
    kOrthographic,
};

struct CullViewState {
    CullViewKind kind = CullViewKind::kPerspective;
    Camera camera {};
    glm::dmat4 world_to_view {1.0};
    glm::dmat4 world_to_ndc_reversed_z {1.0};
    glm::uvec2 viewport_dimensions {};
    glm::uvec2 hiz_dimensions {};
    glm::dvec2 camera_jitter {};
    glm::dvec3 world_origin {};
    // Global frame index is diagnostic only. Raster serial advances once per
    // actual rasterization of this view and drives history age checks.
    uint64_t frame_index = UINT64_MAX;
    uint64_t raster_serial = 0;
    uint64_t view_revision = 0;
};

enum class CullHistoryInvalidationReason : uint8_t {
    kNone,
    kNotCaptured,
    kResourceMissing,
    kCurrentOrFutureRaster,
    kTooOld,
    kViewKindChanged,
    kViewportChanged,
    kCameraChanged,
    kWorldOriginChanged,
    kExplicit,
};

const char * ToCString(CullHistoryInvalidationReason reason);

struct CullHistoryHiZ {
    TRef<RDGTexture> hiz_texture;
    TRef<RDGTexture> far_hiz_texture;
    TRef<RDGTexture> or_flags_texture;
    CullViewState view_state {};
    bool valid = false;
    CullHistoryInvalidationReason invalidation_reason = CullHistoryInvalidationReason::kNotCaptured;
};

// A persistent logical view. Current and historical camera states are values;
// the history textures retain their RDG allocations through SetExport().
class CullView : public NonCopyable, public NonMovable {
public:
    explicit CullView(CullViewKind kind = CullViewKind::kPerspective);

    // Begin one actual rasterization of this view. Call only when this view
    // will rasterize; sparse views do not advance with the main camera frame.
    void BeginRaster(const CullViewState & state);
    bool CaptureHistory(const TRef<RDGTexture> & hiz, const TRef<RDGTexture> & far_hiz,
        const TRef<RDGTexture> & or_flags);
    void InvalidateHistory(CullHistoryInvalidationReason reason = CullHistoryInvalidationReason::kExplicit);
    void ClearHistory();


    CullHistoryInvalidationReason CheckHistory(const CullViewState & current_state) const;
    bool CanUseHistory() const { return CheckHistory(current_state_) == CullHistoryInvalidationReason::kNone; }

    const CullViewState & GetCurrentState() const { return current_state_; }
    const CullViewState & GetPreviousState() const { return previous_state_; }
    const CullHistoryHiZ & GetHistory() const { return history_; }
    uint64_t GetViewRevision() const { return view_revision_; }

    void SetMaxHistoryRasterAge(uint32_t rasters) { max_history_raster_age_ = rasters; }
    uint32_t GetMaxHistoryRasterAge() const { return max_history_raster_age_; }

private:
    CullViewState current_state_ {};
    CullViewState previous_state_ {};
    CullHistoryHiZ history_ {};
    uint64_t view_revision_ = 0;
    uint32_t max_history_raster_age_ = 2;
    uint64_t next_raster_serial_ = 1;
};

struct VisibleSet {
    std::vector<DrawItemId> candidate_items;
    std::vector<DrawItemId> visible_items;
    std::vector<DrawRangeId> visible_ranges;
    // Indexed by DrawItemId for fixed-capacity sparse command emitters.
    std::vector<uint8_t> item_visibility;
    uint32_t frustum_rejected_items = 0;
    uint32_t unknown_bounds_items = 0;

    void Clear();
    bool IsItemVisible(DrawItemId id) const {
        return id < item_visibility.size() && item_visibility[id] != 0;
    }
};

// Conservative AABB/frustum test shared by the CPU reference path and smoke checks.
bool IsDrawItemAABBVisible(const WorldAABB & world_bounds, const CullViewState & view_state);

// Reference implementation for validating adapters and future GPU culling.
// History HiZ is deliberately not consumed by this frustum-only reference.
void CullDrawItemsCPU(
    const DrawRegistry & registry, const CullView & view,
    DrawPassFlags pass_family, VisibleSet & output,
    bool collect_reference_lists = true);

MI_NAMESPACE_END

#endif // MI_CULL_VIEW_H
