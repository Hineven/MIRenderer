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

// Scratch buffers for shading the hits of a ray batch through the world cache and direct lighting.
// One entry per ray (up to the maximum ray count of the batch).
struct SecondaryHitResolveScratch : public RefCounted<> {
    // Hit shading points: hits whose radiance is not yet resolved after the first resolve layer
    TRef<RDGBuffer> hit_shading_point_allocator;
    TRef<RDGBuffer> hit_shading_point_list;               // Shading point -> ray index
    TRef<RDGBuffer> hit_resolve_bucket_and_cell_offset;   // Ray -> world cache cell written for the hit
    // Light (transmittance) rays spawned for the hit shading points
    TRef<RDGBuffer> light_ray_allocator;
    TRef<RDGBuffer> light_ray_direction;
    TRef<RDGBuffer> light_ray_origin;
    TRef<RDGBuffer> light_ray_state;
    TRef<RDGBuffer> light_ray_tmax;
    TRef<RDGBuffer> light_ray_transmittance;
    TRef<RDGBuffer> light_ray_sampled_light_index;
    TRef<RDGBuffer> light_ray_contribution;               // FP16x4 (shaded radiance, valid flag)
    TRef<RDGBuffer> shading_point_to_light_ray_index;

    void Allocate (RenderGraphBuilder & builder, uint32_t max_num_rays);
};

// A batch of rays sharing the last two layers of the screen probe update ray resolve (world cache
// radiance, then direct lighting at the hit). The ray owner traces the batch and performs the
// first layer on its own (e.g. reprojection into screen history), then hands the batch over.
struct SecondaryHitRayBatch {
    TRef<SecondaryHitResolveScratch> scratch;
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
    TRef<RDGBuffer> shading_point_command; // 1 thread per shading point from update rays
    TRef<RDGBuffer> spawn_list_command; // 1 thread per probe spawn list entry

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