/*
 * Created: 2026/11/28
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_SUN_SHADOW_H
#define MI_SUN_SHADOW_H

#include <array>

#include <core/base.h>
#include <core/refcounted.h>
#include <rdg/rdg_fwd.h>
#include <renderer/mi_cull_view.h>

MI_NAMESPACE_BEGIN

constexpr uint32_t kSunShadowLevelCount = 11;
constexpr uint32_t kSunShadowResolution = 2048;
constexpr float kSunShadowFinestExtentMeters = 128.0f;
constexpr uint32_t kInvalidSunShadowLevel = kSunShadowLevelCount;

struct SunShadowRasterState {
    CullViewState view_state {};
    glm::dvec3 light_origin {};
    glm::dvec2 light_depth_range {0.0, 1.0};
    double texel_world_size = 0.0;
};

// One independently sampled light view. Its matrices and depth contents are
// published together after a complete array-layer rasterization.
struct SunShadowLevel {
    CullView cull_view {CullViewKind::kOrthographic};
    glm::dmat4 capture_world_to_view {1.0};
    glm::dmat4 capture_world_to_ndc_reversed_z {1.0};
    glm::dvec3 light_origin {};
    glm::dvec2 light_depth_range {0.0, 1.0};
    double texel_world_size = 0.0;
    uint64_t update_serial = 0;
    uint64_t build_geometry_revision = 0;
    uint64_t sun_direction_revision = 0;
    uint64_t last_raster_frame_index = UINT64_MAX;
    bool dirty = true;
    bool building = false;
    bool ready = false;
    bool failed = false;
};

// Owns the single depth array shared by all clipmap levels. Persistent RDG
// resources are created once per renderer view; layer updates never allocate a
// second complete array.
class SunShadowClipmap : public RefCounted<>, public NonCopyable, public NonMovable {
public:
    SunShadowClipmap() = default;

    void CreateResources();
    SunShadowRasterState BuildLevelRasterState(uint32_t level, const CullViewState & main_view,
        const glm::vec3 & light_travel_direction, const WorldAABB & caster_bounds) const;
    bool NeedsLevelRaster(uint32_t level, const SunShadowRasterState & state,
        uint64_t sun_direction_revision, uint64_t geometry_revision) const;
    uint32_t SelectLevelToRaster(uint64_t frame_index) const;
    void BeginLevelRaster(uint32_t level, const SunShadowRasterState & state);
    void CommitLevelRaster(uint32_t level, const SunShadowRasterState & state,
        uint64_t sun_direction_revision, uint64_t geometry_revision);
    void CancelLevelRaster(uint32_t level);
    bool ConsumeInitialClearRequest();
    bool IsReady() const;

    RDGTexture * GetDepthArray() const { return depth_array_.Raw(); }
    const TRef<RDGTexture> & GetDepthArrayRef() const { return depth_array_; }
    std::array<SunShadowLevel, kSunShadowLevelCount> & GetLevels() { return levels_; }
    const std::array<SunShadowLevel, kSunShadowLevelCount> & GetLevels() const { return levels_; }

    static float GetLevelExtentMeters(uint32_t level);

private:
    TRef<RDGTexture> depth_array_;
    std::array<SunShadowLevel, kSunShadowLevelCount> levels_ {};
    bool needs_initial_clear_ = true;
};

MI_NAMESPACE_END

#endif // MI_SUN_SHADOW_H
