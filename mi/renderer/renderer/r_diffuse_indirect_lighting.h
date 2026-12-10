/*
 * Created: 2025/10/2
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_R_DIFFUSE_INDIRECT_LIGHTING_H
#define MI_R_DIFFUSE_INDIRECT_LIGHTING_H
#include "renderer/mi_renderer.h"
MI_NAMESPACE_BEGIN

class DiffuseIndirectLightingParams;

bool IsDiffuseIndirectLightingResetRequested();

// Scratch buffers for shading the hits of a ray batch through direct lighting and the world cache.
// One entry per ray (up to the maximum ray count of the batch).
struct SecondaryHitResolveScratch : public RefCounted<> {
    // Hit shading points: the hits whose radiance is not resolved after the first resolve layer.
    // The allocator holds their number. It is cleared when the scratch is allocated: the first
    // layer of the batch owner appends the hits to the list through it.
    TRef<RDGBuffer> hit_shading_point_allocator;
    TRef<RDGBuffer> hit_shading_point_list;               // Shading point -> ray index
    TRef<RDGBuffer> hit_resolve_bucket_and_cell_offset;   // Ray -> world cache cell written for the hit
    // Light (transmittance) rays spawned for the hit shading points. Their allocator is cleared
    // when the scratch is allocated and before each light sampling.
    TRef<RDGBuffer> light_ray_allocator;
    TRef<RDGBuffer> light_ray_direction;
    TRef<RDGBuffer> light_ray_origin;
    TRef<RDGBuffer> light_ray_state;
    TRef<RDGBuffer> light_ray_tmax;
    TRef<RDGBuffer> light_ray_transmittance;
    TRef<RDGBuffer> light_ray_sampled_light_index;
    TRef<RDGBuffer> light_ray_contribution;               // FP16x4 (shaded radiance, valid flag)
    // FP16x4: the sun of each hit shading point through the shadow maps, per shading point.
    // Independent of the light ray.
    TRef<RDGBuffer> light_ray_sun_radiance;
    TRef<RDGBuffer> shading_point_to_light_ray_index;

    // Allocate the hit list and world-cache indirection shared by every resolve.
    void AllocateHitResolve (RenderGraphBuilder & builder, uint32_t max_num_rays);
    // Allocate the light-sampling and shadow-ray buffers used only by direct lighting.
    void AllocateDirectLighting (RenderGraphBuilder & builder, uint32_t max_num_rays);
    void Allocate (RenderGraphBuilder & builder, uint32_t max_num_rays);
};

// A batch of rays whose hits are shaded through the shared layers of the GI hit resolve: the
// direct lighting at the hit, which accumulates into the world cache
// (Renderer::Render_ShadeSecondaryHitsWithDirectLighting), then the radiance of the world cache
// (Renderer::Render_ResolveSecondaryHitsFromWorldCache). The screen probe update rays and the
// reflection rays of the specular lighting are two batches. The ray owner traces the batch and
// performs the first layer on its own (e.g. reprojection into screen history), which appends the
// hits it cannot resolve to the shading points of the scratch, then hands the batch over.
struct SecondaryHitRayBatch {
    TRef<SecondaryHitResolveScratch> scratch;
    // Prefix of the optional indirect-bounce debug exports for this owner.
    const char * debug_name = "SecondaryHit";
    // Seed of the light sampling at the hits. The owner freezes it or lets it follow the frame.
    uint32_t sample_seed = 0;
    // Name of the buffer of the counters of the sun shadow queries at the hits (the layout of
    // SunShadowStats), for exports and debugging
    const char * sun_shadow_stats_name = "SecondaryHitSunShadowStats";
    // Number of rays (uint). Also the indirect dispatch count.
    TRef<RDGBuffer> count;
    // Ray origin (float3) per ray
    TRef<RDGBuffer> origin;
    // Ray direction (float3) per ray
    TRef<RDGBuffer> direction;
    // Packed ray-to-trace state per ray: TMin before tracing, hit distance after tracing
    TRef<RDGBuffer> state;
    // Packed uint2x16 pixel coordinates of the origin per ray. Only seeds random numbers.
    TRef<RDGBuffer> origin_screen_coords;
    // Packed CachedHitMaterial (uint2) of the hit per ray
    TRef<RDGBuffer> result;
    // FP16x4 (radiance, flag) per ray, laid out like the screen probe update ray radiance:
    //   Before the resolve: the radiance resolved by the first layer and whether the hit bypasses
    //   the world cache (hits closer than a cache cell must not leak through cache filtering).
    //   After the resolve: the complete hit radiance.
    TRef<RDGBuffer> radiance;
};

// The screen probe atlas of the current frame, for consumers other than the diffuse lighting
// (e.g. the specular lighting). Valid after Render_UpdateDiffuseIndirectLighting.
struct ScreenProbeAtlasView {
    RDGTexture * radiance_depth_atlas; // Filtered radiance (RGB) + hit distance (A), 8x8 hemisphere per probe
    RDGTexture * probe_headers;        // Mipmapped probe headers
    glm::uvec2 tile_dimensions;
    uint32_t header_tile_dimension;
    uint32_t header_mip_level_count;
    float reprojection_search_size;
};
ScreenProbeAtlasView GetScreenProbeAtlas (RendererView * view);

struct DiffuseIndirectLightingData : public RefCounted<> {
    TRef<RDGTexture> screen_probe_radiance_depth;
    // Exposed for updating persistent data
    TRef<RDGBuffer>  screen_probe_cache_updated_mru_queue_buffer;
    TRef<RDGTexture> tile_screen_probe_header_texture;
    TRef<RDGTexture> radiance;

    // Internally used for state keeping.
    DiffuseIndirectLightingParams * shader_params;
    TRef<RDGBuffer> spawn_list_command; // 1 thread per probe spawn list entry

    // The batch of the screen probe update rays of the frame, with the scratch of their hits. The
    // hit shading passes read it, and so does the world cache debug view (r.debug.view_mode 2).
    // Filled by Render_UpdateDiffuseIndirectLighting.
    SecondaryHitRayBatch update_ray_batch;

    void Allocate (RenderGraphBuilder & builder, RendererView * view) ;
};

struct DiffuseIndirectLightingPersistentData : public RefCounted<> {
    TRef<RDGTexture> ScreenProbeRadianceDepthTexture;
    TRef<RDGBuffer>  ScreenProbeCacheData;
    TRef<RDGTexture> ScreenProbeCacheRadianceDepthTexture;
    TRef<RDGBuffer>  ScreenProbeCacheMRUQueueBuffer;
    TRef<RDGTexture> TileScreenProbeHeaderTexture;
    TRef<RDGBuffer>  ScreenProbeCacheMRUFlagBuffer;

    bool MakeSureExists (RenderGraphBuilder & builder, glm::uvec2 tile_dimensions, uint32_t header_tile_dimension) ;

    void FinalUpdate (RendererView * view);
};

MI_NAMESPACE_END
#endif //MI_R_DIFFUSE_INDIRECT_LIGHTING_H