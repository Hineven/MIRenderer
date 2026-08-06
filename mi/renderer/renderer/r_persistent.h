/*
 * Created: 2025/10/2
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_R_PERSISTENT_H
#define MI_R_PERSISTENT_H

#include <renderer/mi_renderer.h>
#include "dlss/dlss_rr_context.h"
#include "r_view_common.h"

MI_NAMESPACE_BEGIN
    // The data kept across frames for a view.
struct RendererViewPersistentData {

    RendererViewPersistentData() ;
    ~RendererViewPersistentData() ;

    void Init ();
    void FinalUpdate (RendererView * view);

    // Denoised results from last frame
    TRef<RDGTexture> prev_radiance_;
    // Denoised results from last frame (shaded radiance without emission)
    TRef<RDGTexture> prev_shaded_radiance_no_emission_;
    // Denoised volume radiance from last frame
    TRef<RDGTexture> prev_shaded_volume_radiance_;
    // TAA-resolved radiance from last frame
    TRef<RDGTexture> prev_taa_radiance_;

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

     // Per view persistent data
     TRef<DebugPersistentData> debug_persistent_data_;

    TRef<RDGTexture> path_tracing_film_;


    // Keep track of camera parameters from the previous frame
    Camera prev_camera {};
    CameraParameters prev_camera_parameters_ {};

    // Jitter used in previous frame (in NDC space per-axis)
    glm::vec2 prev_camera_jitter_ {};

    // History renderable transforms for motion vectors
    std::vector<glm::mat4x3> prev_renderable_transforms_;

    uint32_t view_index_ {};
    uint32_t frame_index_ {};

    TRef<GeometryBufferPersistentData> g_buffer_data_;
    TRef<DenoiserPersistentData> denoiser_persistent_data_;
    TRef<DiffuseIndirectLightingPersistentData> diffuse_indirect_lighting_persistent_data_;
    TRef<LightStructurePersistentData> light_structure_persistent_data_;
    TRef<HashGridPersistentData> hash_grid_persistent_data_;

    TRef<DLSSRRContext> dlss_rr_context_;

    Scene * prev_scene_ {};
};


MI_NAMESPACE_END

#endif //MI_R_PERSISTENT_H