/*
 * Created: 2025/10/2
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_R_PERSISTENT_H
#define MI_R_PERSISTENT_H

#include <renderer/mi_renderer.h>
#include <renderer/mi_sun_shadow.h>
#include "dlss/dlss_rr_context.h"
#include "r_view_common.h"

MI_NAMESPACE_BEGIN

// Baked coverage (weather) map: one origin-centered world-space tile. The coverage field
// is evaluated once into this 2D texture by a GPU bake pass and sampled by the march;
// positions outside the tile have no low-band clouds.
constexpr uint32_t kCloudCoverageMapRes = 1024;
constexpr float kCloudCoverageMapExtent = 16000.0f;   // >= 2x the coverage drift scale (8 km)

// Snapshot of the shape generation CVars at the last bake. March-time placement and
// density composition parameters intentionally stay outside this snapshot.
struct CloudDensityParams {
    float frequency;
    int seed;
    float vertical_cells;

    bool operator==(const CloudDensityParams & o) const {
        return frequency == o.frequency && seed == o.seed
            && vertical_cells == o.vertical_cells;
    }
};

// The data kept across frames for a view.
struct RendererViewPersistentData {

    RendererViewPersistentData() ;
    ~RendererViewPersistentData() ;

    void Init ();
    void FinalUpdate (RendererView * view);

    // Denoised results from last frame
    TRef<RDGTexture> prev_radiance_;
    // Denoised results from last frame (shaded diffuse radiance without emission)
    TRef<RDGTexture> prev_shaded_radiance_no_emission_;
    // Shaded surface radiance of the last frame (diffuse and specular, without emission)
    TRef<RDGTexture> prev_shaded_surface_radiance_;
    // Denoised volume radiance from last frame
    TRef<RDGTexture> prev_shaded_volume_radiance_;
    // TAA-resolved radiance from last frame
    TRef<RDGTexture> prev_taa_radiance_;
    // TAA-resolved liquid layer of the last frame
    TRef<RDGTexture> prev_liquid_taa_layer_;

    // --- Persistent sky / atmosphere textures ---
    // Created once in Init() and reused every frame. They MUST NOT be recreated per frame:
    // the pool recycles released physical textures through a free list keyed by the texture
    // desc (the M-LUTs and the aerial LUTs share one bucket - identical 32x32x32 2D-array
    // descs), so per-frame recreation hands each LUT an arbitrary physical texture and
    // corrupts the multi-scatter cross-frame iteration state (sky flicker).
    // NOTE: the dynamic sky cubemaps (raw/out) are NOT here - they are fully rewritten every
    // frame and carry no cross-frame state, so the per-frame recreation in InitFrame is fine.
    // Precomputed atmosphere transmittance LUT (256x64 R16G16B16A16_FLOAT; RGB = optical
    // depth per channel to the atmosphere top, A = normalized height).
    TRef<RDGTexture> transmittance_lut_;
    // Multi-scattering LUTs: source_lut_ (2D 64x64: h x mu_sun) and the ping-pong M-LUTs
    // (32^3 as 32-layer 2D arrays: h x mu_sun x mu_view). lut_write_index_ /
    // lut_initialized_ track the cross-frame fixed-point iteration.
    struct {
        TRef<RDGTexture> source_lut_;
        TRef<RDGTexture> lut_[2];
        uint8_t lut_write_index_ = 0;  // lut_[lut_write_index_] was written by the last bake
        bool lut_initialized_ = false; // false until the first bake (no iteration history)
    } multi_scatter_;
    // Per-frame aerial perspective LUTs (32 layers of 32x32, R16G16B16A16_FLOAT): RGB =
    // in-scattered radiance from the camera to the slice's view depth and the per-channel
    // transmittance over the same segment.
    TRef<RDGTexture> aerial_perspective_lut_;
    TRef<RDGTexture> aerial_perspective_transmittance_lut_;

    // --- Procedural cloud density field (r_cloud) ---
    // 128^3 R8 world-tiling raw shape noise texture, created once in Init() and
    // re-baked only when the shape CVars change (snapshot comparison in r_cloud.cpp).
    // Coverage / weather is applied at march time, not baked. Both textures live here -
    // never recreated per frame, same rule as the atmosphere LUTs above.
    // The optional 2D weather map is CPU-generated data (the "CPU data channel",
    // R = coverage, G = cloud type); it is uploaded through a dedicated RDG pass
    // (staging buffer + CopyBufferToTexture, see r_cloud.cpp).
    struct {
        TRef<RDGTexture> density_;          // 3D 256^3 RGBA8 world-tiling Worley shape noise (bake target)
        TRef<RDGTexture> detail_;           // 3D 128^3 RGBA8 high-frequency Worley detail (edge erosion, bake target)
        TRef<RDGTexture> coverage_;         // 2D 1024^2 RGBA8 weather map (bake target / authored upload target)
        TRef<RDGTexture> aux_field_;        // 2D per-position fields baked with the coverage (base offset / top modulator / shape / warp)
        TRef<RDGTexture> high_band_;        // 2D 2048^2 RGBA16F cirrus-family slab field (BakeCloudHighBand), full mip chain
        // Slab multi-scatter table for lighting mode 2, keyed by cos, tau, and density.
        // Re-baked when sun elevation or side-entry weight changes.
        TRef<RDGTexture> lighting_lut_;
        bool need_lighting_lut_bake_ { true };
        bool lighting_lut_valid_ { false };
        float lut_baked_sun_y_ { -1.0f };   // sun elevation the slab-MC LUT was baked for (MsMode 2)
        bool need_bake_ { true };           // density / detail fields need re-baking
        bool need_coverage_update_ { true }; // coverage map needs GPU re-bake (BakeCloudCoverage)
        bool need_high_band_update_ { true }; // high-band slab field needs GPU re-bake (BakeCloudHighBand)
        bool coverage_map_active_ { false }; // authored weather map owns the coverage texture (r.cloud.coverage.map_file)
        bool shape_file_active_ { false };   // authored 3D shape texture owns density mip 0 (r.cloud.density.shape_file)
        bool detail_file_active_ { false };  // authored detail texture owns detail mip 0 (r.cloud.detail.file)
        bool need_shape_mips_ { false };     // regenerate mip chains after an authored shape upload
        bool params_valid_ { false };       // baked_params_ holds a snapshot of the last bake
        // Density CVar snapshot at the last bake (compared every frame in r_cloud.cpp).
        CloudDensityParams baked_params_ {};
        // --- temporal accumulation history (half-resolution, persistent, ping-pong) ---
        // Two persistent history textures per channel, swapped each frame. history_radiance_
        // is READ this frame (the previous frame's denoised result), history_radiance_write_
        // is WRITTEN with this frame's denoised result. Keeping read and write on separate
        // physical textures avoids any cross-thread read/write hazard in the reprojection
        // bilinear tap (which touches neighboring texels that other threads write) and keeps
        // each texture purely read OR purely write within the pass. Created once with
        // SetExport(); recreated only on resolution change.
        //
        // The depth history is R16G16B16A16_FLOAT: R = scaled centroid depth (zero for sky),
        // G = scaled first-dense-sample depth, B = effective temporal sample count,
        // A = short-term raw luminance variance for adaptive march sampling.
        // Packing these values here avoids another texture pair. Count is point-sampled.
        // TODO(later): the RELAX denoiser (r_denoiser.cpp) keeps ONE history texture per
        // channel and feeds it back via FinalUpdate TRef aliasing (prev_X = current_X),
        // letting the RDG pool alias/reclaim the transient current-frame texture between
        // frames instead of holding two persistent textures live. Switching to that pattern
        // here would halve the persistent history VRAM; deferred until the cloud denoiser
        // stabilizes so we don't churn the feedback path mid-iteration.
        TRef<RDGTexture> history_radiance_;        // half-res R32G32B32A32_FLOAT: denoised radiance + transmittance (read this frame)
        TRef<RDGTexture> history_depth_;           // half-res R16G16B16A16_FLOAT: depth + temporal metadata (read this frame)
        TRef<RDGTexture> history_radiance_write_;  // half-res: this frame's denoised result (write target this frame)
        TRef<RDGTexture> history_depth_write_;     // half-res: this frame's depth+count (write target this frame)
        bool temporal_valid_ { false };            // history holds valid data (false until first temporal pass completes)
        uint32_t history_w_ { 0 };                 // tracked history width (for resize detection)
        uint32_t history_h_ { 0 };                 // tracked history height
        // Dense-march warm-up frames remaining after a history reset. Sparse (1/16) sampling
        // only marches each pixel every 16 frames, so convergence is 16x slower in wall-clock
        // frames; after a reset the history needs ~20 dense frames (one sample per pixel per
        // frame) to reach a ~5% residual, then it switches back to sparse for the steady state.
        // Decremented once per frame by the march pass while > 0.
    } cloud_;

     // Per view persistent data
     TRef<DebugPersistentData> debug_persistent_data_;

    TRef<RDGTexture> path_tracing_film_;

    // Single 11-layer sun shadow depth array and independently versioned light views.
    TRef<SunShadowClipmap> sun_shadow_clipmap_;

    // CPU camera and matrix history stays double precision. The GPU copy is
    // uploaded as PreviousCamera and is never used to rebuild CPU history.
    Camera prev_camera {};
    glm::dmat4 prev_unjittered_world_to_ndc_ {1.0};
    glm::dmat4 prev_world_to_ndc_ {1.0};
    glm::dmat4 prev_world_to_view_ {1.0};
    glm::dmat4 prev_world_to_ndc_reversed_z_ {1.0};
    bool prev_unjittered_world_to_ndc_valid_ = false;
    CameraParameters prev_camera_parameters_ {};
    // The render origin of the previous frame. Positions kept across frames in the render space
    // are shifted by its difference from the current one (View.PreviousSnapOffset).
    glm::dvec3 prev_render_origin_ {0.0};

    // Jitter used in previous frame (in NDC space per-axis)
    glm::dvec2 prev_camera_jitter_ {};

    // History renderable transforms for motion vectors
    std::vector<glm::mat4x3> prev_renderable_transforms_;

    uint32_t view_index_ {};
    uint32_t frame_index_ {};

    TRef<GeometryBufferPersistentData> g_buffer_data_;
    TRef<DenoiserPersistentData> denoiser_persistent_data_;
    TRef<DiffuseIndirectLightingPersistentData> diffuse_indirect_lighting_persistent_data_;
    TRef<SpecularDenoiserPersistentData> specular_denoiser_persistent_data_;
    TRef<SunShadowDenoiserPersistentData> sun_shadow_denoiser_persistent_data_;
    TRef<LightStructurePersistentData> light_structure_persistent_data_;
    TRef<HashGridPersistentData> hash_grid_persistent_data_;

    TRef<DLSSRRContext> dlss_rr_context_;

    Scene * prev_scene_ {};
};


MI_NAMESPACE_END

#endif //MI_R_PERSISTENT_H