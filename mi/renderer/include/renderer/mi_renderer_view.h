/*
 * Created: 2025/4/14
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_RENDERER_VIEW_H
#define MI_RENDERER_VIEW_H

#include <array>
#include <chrono>
#include <functional>
#include <utility>
#include <vector>

#include <core/util/alloc.h>
#include <rhi/rhi_fwd.h>
#include <rhi/rhi_desc.h>
#include <rdg/rdg_fwd.h>
#include <renderer/mi_renderer_fwd.h>
#include <renderer/mi_camera.h>
#include <renderer/mi_cull_view.h>
#include <renderer/mi_cvar.h>

#include "mi_aabb.h"
MI_NAMESPACE_BEGIN
class BatchedUploadContext : public NonCopyable, public NonMovable {
protected:
    BatchedUploadContext() = default;
    // Current manual staging buffer. Allocate sub-buffers for staging purposes from it within the frame.
    // A new one will be allocated if the current one ran out. Allocation may also not be necessarily
    // on the current buffer.
    TRef<RHIBuffer> manual_staging_buffer_;
    uint32_t manual_staging_buffer_top_ {};
    // Keep track of the total size of the staging buffer allocated
    size_t manual_staging_memory_footprint_ {};

    // Whether the batched uploads are fired or not.
    bool fired_ {};

    struct PendingUpload {
        std::span<const uint8_t> data;
        RHIBufferSpan dst_buffer;
    };

    struct PendingRDGUpload {
        std::span<const uint8_t> data;
        TRef<RDGBuffer> dst_buffer;
        size_t dst_offset {};
    };

    std::vector<PendingUpload> pending_uploads_;
    std::vector<PendingRDGUpload> pending_rdg_uploads_;
    std::vector<RDGBuffer * > extra_barriers_;
    std::vector<std::pair<RHIBufferSpan, RHIPipelineStageFlags>> extra_rhi_barriers_;

public:
    friend struct RendererView;

    constexpr static uint32_t kStagingBufferDefaultSize = 1024 * 1024 * 64; // 64MB

    // Allocate a staging buffer from the context for manual use
    RHIBufferSpan AllocateManualStagingBuffer(size_t size) ;

    // Add an upload to the context. The upload will be batched and fired at the late beginning of the frame
    // You should manually place barriers.
    void AddUnsafe (RHIBufferSpan buffer, const void * data, size_t size);
    // Add an upload to the context with a TransferWrite -> memory RW barrier
    void AddWithBarrier (RHIBufferSpan buffer, const void * data, size_t size, RHIPipelineStageFlags dst_stages = RHIPipelineStageFlagBits::kAll);
    // Add an upload to the context. The upload will be batched and fired at the late beginning of the frame.
    void Add(RDGBuffer *buffer, const void * data, size_t size, size_t dst_offset = 0);
    // Add an extra kTransferWrite usage to the context. The usage will be added to the upload pass.
    void AddExtraBarrier(RDGBuffer * buffer);

    // Add an RDG upload pass. Close the context.
    void Fire (RenderGraphBuilder & builder);
    void Init ();

};

// Per-frame CPU timings recorded on the render thread. Applications can copy
// this POD into their frame-history telemetry without querying averaged stats.
struct RendererViewCpuProfile {
    float renderer_total_ms = 0.0f;
    float renderable_update_ms = 0.0f;
    float giga_voxel_chunk_streaming_ms = 0.0f;
    float giga_voxel_chunk_stats_ms = 0.0f;
    float giga_voxel_lfc_streaming_ms = 0.0f;
    float giga_voxel_lfc_cut_update_ms = 0.0f;
    uint32_t giga_voxel_lfc_cut_visits = 0;
    uint32_t giga_voxel_lfc_merge_candidates = 0;
    uint32_t giga_voxel_lfc_split_transactions = 0;
    uint32_t giga_voxel_lfc_merge_transactions = 0;
    uint32_t giga_voxel_lfc_forced_split_transactions = 0;
    uint32_t giga_voxel_lfc_forced_merge_transactions = 0;
    float giga_voxel_lfc_visibility_ms = 0.0f;
    float giga_voxel_lfc_upload_ms = 0.0f;
    float giga_voxel_blas_build_ms = 0.0f;
    float giga_voxel_blas_size_query_ms = 0.0f;
    float giga_voxel_blas_resource_create_ms = 0.0f;
    float giga_voxel_blas_as_create_ms = 0.0f;
    float giga_voxel_blas_scratch_create_ms = 0.0f;
    float giga_voxel_blas_command_record_ms = 0.0f;
    uint32_t giga_voxel_blas_build_count = 0;
    float giga_voxel_blas_cache_ms = 0.0f;
    uint32_t giga_voxel_blas_download_count = 0;
    uint32_t giga_voxel_blas_restore_count = 0;
    uint64_t giga_voxel_blas_download_bytes = 0;
    uint64_t giga_voxel_blas_restore_bytes = 0;
    float giga_voxel_visible_aabb_ms = 0.0f;
    float rt_instance_sync_ms = 0.0f;
    float ptlas_write_ms = 0.0f;
    uint32_t ptlas_write_instance_count = 0;
    uint32_t ptlas_update_instance_count = 0;
    uint32_t ptlas_dirty_partition_count = 0;
    uint32_t ptlas_full_rebuild_count = 0;
    uint32_t ptlas_full_rewrite_count = 0;
    uint32_t rt_instance_reused_slot_count = 0;
    float draw_registry_sync_ms = 0.0f;
    float draw_transform_upload_ms = 0.0f;
    float graph_compile_ms = 0.0f;
    float graph_execute_ms = 0.0f;

    void Reset() { *this = {}; }
};

// Adds one synchronous region to a view's CPU profile. Nested regions are
// intentional: parent totals and their detailed breakdown share one timeline.
class RendererViewCpuScope {
public:
    explicit RendererViewCpuScope(float & destination)
        : destination_(destination), begin_(Clock::now()) {}
    ~RendererViewCpuScope() {
        destination_ += std::chrono::duration<float, std::milli>(Clock::now() - begin_).count();
    }

private:
    using Clock = std::chrono::steady_clock;
    float & destination_;
    Clock::time_point begin_;
};

struct RendererView;

// What the forward stage hands to the application passes that are registered
// with RendererView::AddForwardPass.
struct RendererViewForwardStage {
    // Linear color, kR8G8B8A8_UNORM. The stage starts cleared and is composited
    // over the resolved frame, with the sRGB conversion, when it ends. A pass
    // draws into it with alpha blending and load op kLoad.
    RDGTexture * color {};
    // The scene depth of the frame, reversed-Z (1 near, 0 far). The renderer has
    // finished writing it: bind it as a depth attachment that is only tested, or
    // sample it. Never clear it or write it.
    RDGTexture * depth {};
};

// An application-defined pass of the forward stage. It records its passes into
// the graph of the frame. Called on the render thread.
using RendererViewForwardPass =
    std::function<void(RendererView & view, RenderGraphBuilder & builder, const RendererViewForwardStage & stage)>;

// Holds all the states that a renderer uses to render a view of a frame.
struct RendererView {

    RendererView ();
    ~RendererView ();

    // Called once per frame to initialize the view.
    void InitFrame ();

    // Update view common shader parameters
    void SetupViewCommonShaderParameters (RenderGraphBuilder & builder);
    // Update debug common shader parameters
    void SetupDebugCommonShaderParameters (RenderGraphBuilder & builder);

    Camera camera_ {};
    // Double-precision CPU matrices retained for history. GPU parameters are
    // converted from these values during SetupViewCommonShaderParameters.
    glm::dmat4 unjittered_world_to_ndc_ {1.0};
    glm::dmat4 world_to_ndc_ {1.0};
    glm::dmat4 world_to_view_ {1.0};
    glm::dmat4 world_to_ndc_reversed_z_ {1.0};
    // Integer snapped origin shared by raster, temporal history, culling and RT.
    glm::ivec3 render_base_ {};
    glm::dvec3 render_origin_ {};
    // Persistent culling state for the main camera. Other views own independent instances.
    CullView main_cull_view_ {};

    uint32_t film_width_ {};
    uint32_t film_height_ {};
    // Wall-clock duration between successive Render calls for this view. The
    // first frame uses 1/60 s. Temporal effects read this instead of owning clocks.
    float delta_time_seconds_ {1.0f / 60.0f};
    // Elapsed render time of this view, accumulated only by Renderer::Render.
    // Rendering components use this shared timeline instead of frame-count clocks.
    double time_seconds_ {0.0};
    std::chrono::steady_clock::time_point last_render_time_ {};

    Scene * scene_ {};

    // Geometry buffers, rendered by deferred passes & some special passes
    TRef<GeometryBufferData> g_buffer_;
    // Per-frame sorted translucent primitives and delayed capacity feedback.
    TRef<TranslucentViewData> translucent_;
    // Delayed luminance statistics and CPU exposure adaptation for this view.
    TRef<AutoExposureViewData> auto_exposure_;

    // Depth for forward rendering pass
    TRef<RDGTexture> forward_depth_;
    // Shadow map (d, blurred d2) for the main directional light
	TRef<RDGTexture> shadow_map_moments_;

    // HiZ buffer
    TRef<RDGTexture> hzb_;
    // Farthest-depth pyramid used only by conservative history occlusion tests.
    TRef<RDGTexture> far_hzb_;
    // Mipmapped G_flags_ using bitwise OR, has the same dimensions as hzb_
    TRef<RDGTexture> or_flags_;

    struct RasterDepthBoundsReadbackSlot {
        TRef<RHIBuffer> buffer;
        glm::uvec2 dimensions {};
        Camera camera {};
        glm::dmat4 world_to_ndc_reversed_z {1.0};
        uint64_t frame_index = UINT64_MAX;
    };
    struct RasterDepthBoundsSnapshot {
        std::vector<std::vector<glm::vec2>> pyramid;
        glm::uvec2 dimensions {};
        Camera camera {};
        glm::dmat4 world_to_ndc_reversed_z {1.0};
        uint64_t frame_index = UINT64_MAX;
        bool valid = false;
    };
    std::array<RasterDepthBoundsReadbackSlot, 3> raster_depth_bounds_readback_slots_;
    RasterDepthBoundsSnapshot raster_depth_bounds_snapshot_;
    void ResolveRasterDepthBoundsReadback(uint64_t frame_index);
    RasterDepthBoundsReadbackSlot & PrepareRasterDepthBoundsReadback(uint64_t frame_index);

    // Shared world radiance cache data
    TRef<WorldRadianceCacheData> world_cache_;
    // Shared data for light sampling
    TRef<LightStructureData> light_structure_;
    // Shared data from diffuse direct lighting (mesh)
    TRef<DiffuseDirectLightingData> diffuse_direct_lighting_;
    // Independent near/far sun visibility and unshaded solar contribution.
    TRef<SunShadowLightingData> sun_shadow_lighting_;
    // Shared data from the denoiser of the sun lighting
    TRef<SunShadowDenoiserData> sun_shadow_denoiser_;
    // Shared data from volume grid direct lighting
    TRef<VolumeGridDirectLightingData> volume_grid_direct_lighting_;
    // Shared data from the procedural cloud ray march (independent channel so a
    // dedicated cloud denoiser can consume it later; see r_cloud.h)
    TRef<CloudLightingData> cloud_lighting_;
    // Shared data from diffuse indirect lighting (mesh)
    TRef<DiffuseIndirectLightingData> diffuse_indirect_lighting_;
    // Shared data from specular indirect lighting (reflections)
    TRef<SpecularIndirectLightingData> specular_indirect_lighting_;
    // Perfect-mirror reflection of the shared liquid layer. It reuses the
    // specular ray batch and secondary-hit resolve data layout.
    TRef<SpecularIndirectLightingData> liquid_reflection_;
    // Shared data from the specular denoiser
    TRef<SpecularDenoiserData> specular_denoiser_;
    // Pass-through output of the liquid reflection denoiser.
    TRef<LiquidReflectionDenoiserData> liquid_reflection_denoiser_;
    // Shared data from denoiser
    TRef<DenoiserViewData> denoiser_;

    // Final radiance (after composition)
    TRef<RDGTexture> radiance_;
    // TAA-resolved radiance (after temporal accumulation)
    TRef<RDGTexture> taa_radiance_;
    // Linear color overlay for gaussian RDF / forward passes (kR8G8B8A8_UNORM)
    TRef<RDGTexture> overlay_;

    // Application passes of the forward stage. They run in registration order,
    // after the forward static meshes and before the overlay is composited. The
    // stage is after TAA and tonemapping: what a pass draws is not accumulated.
    // An application shader takes part in the view through
    // SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View) set to view_common_params_.
    // The type is defined by shaders/shared/SharedView.hlsl, which the shader
    // and the C++ side of the application both include.
    // Register before the first frame: the render thread reads the list.
    std::vector<RendererViewForwardPass> forward_passes_;
    void AddForwardPass (RendererViewForwardPass pass) { forward_passes_.push_back(std::move(pass)); }
    // Shaded diffuse radiance without emission, created & written by final composition, used for
    // lighting reuse (diffuse indirect lighting)
    TRef<RDGTexture> shaded_radiance_no_emission_;
    // Shaded surface radiance (diffuse and specular) without emission, created & written by final
    // composition, used for lighting reuse (specular indirect lighting)
    TRef<RDGTexture> shaded_surface_radiance_;
    // Shaded volume radiance, created & written by final composition, used for lighting reuse
    TRef<RDGTexture> shaded_volume_radiance_;

    // Debug output, can be written to for debug purposes
    // This is tone mapped the same as radiance_
    TRef<RDGTexture> debug_output_;

    constexpr static uint32_t kDynamicSkyResolution = 2048;
    constexpr static uint32_t kDynamicSkyMips       = 12;
    // Dynamic sky cubemaps. Persistent (created lazily once, imported into the graph every
    // frame): the integrate / blur passes are camera-independent, so they only re-run when
    // the atmosphere fingerprint below changes (+ a warmup window for the multi-scatter
    // fixed-point iteration to converge).
    struct {
        TRef<RDGTexture> raw_skycube_;
        TRef<RDGTexture> out_skycube_;
        // Atmosphere fingerprint of the last integrate (see Renderer::Render_UpdateDynamicSky).
        glm::vec3 last_to_sun_ = glm::vec3(0.0f, -1.0f, 0.0f); // impossible default: dirty
        glm::vec3 last_solar_irradiance_ = glm::vec3(-1.0f);
        glm::vec3 last_to_moon_ = glm::vec3(0.0f);
        glm::vec3 last_moon_irradiance_ = glm::vec3(-1.0f);
        glm::vec3 last_night_sky_radiance_ = glm::vec3(-1.0f);
        float last_aerosol_scale_ = -1.0f;
        uint32_t last_lut_flags_ = 0xFFFFFFFFu;
        // Frames remaining in which the integrate is forced after a fingerprint change
        // (the multi-scatter LUT ping-pong iteration converges over a few frames).
        uint32_t warmup_frames_left_ = 0;
    } dynamic_sky_;

    // NOTE: the sky / atmosphere persistent LUTs (transmittance_lut_, multi_scatter_,
    // aerial_perspective_lut_ / _transmittance_lut_) live in RendererViewPersistentData
    // (r_persistent.h) - they are created once and reused every frame. Recreating them per
    // frame churns the pool free list and corrupts the multi-scatter cross-frame iteration
    // state.

    struct {
        // Outputs from debug paasses, can be used as we like
        TRef<RDGTexture> visualize_ray_tracing_scene_output_;
        TRef<RDGTexture> visualize_traced_rays_output_;
        TRef<RDGTexture> visualize_world_cache_output_;
        TRef<RDGTexture> visualize_gigavoxel_lod_output_;
        TRef<RDGTexture> visualize_spatial_positions_output_;
    } debug_views_;

    struct DebugBuffers {
        // For visualizing traced rays. Can be created and written to in various passes.
        TRef<RDGBuffer> traced_ray_count;
        TRef<RDGBuffer> traced_ray_origins;
        TRef<RDGBuffer> traced_ray_directions;
        TRef<RDGBuffer> traced_ray_states;
        TRef<RDGBuffer> traced_ray_colors;

        // Persistent RHI backing for the traced-ray debug buffers. Imported
        // into the graph every frame so dump contents survive across frames
        // (transient RDG buffers are recycled by the pool each frame, which
        // makes cross-frame debug dumps unreliable).
        TRef<RHIBuffer> traced_ray_count_rhi_;
        TRef<RHIBuffer> traced_ray_origins_rhi_;
        TRef<RHIBuffer> traced_ray_directions_rhi_;
        TRef<RHIBuffer> traced_ray_states_rhi_;
        uint32_t traced_ray_capacity_ = 0;
        bool traced_ray_count_needs_clear_ = true;

        // Visualizing a series of spatial positions in the scene
        TRef<RDGBuffer> visualize_spatial_positions_count;
        TRef<RDGBuffer> visualize_spatial_positions;
        uint32_t visualize_spatial_positions_capacity_ = 0;

        void CreateTracedRayBuffers (RenderGraphBuilder & builder, uint32_t max_num_rays);
        void CreateVisualizeSpatialPositionsBuffers (RenderGraphBuilder & builder, uint32_t max_num_positions);
    } debug_buffers_;

    struct ShadowMappingData {
        // If true, use the whole scene bounds as mapping_world_bounds_.
        // Otherwise, use the existing mapping_world_bounds_.
        bool use_world_bounds_ {true};
        WorldAABB mapping_world_bounds_ {};
        glm::mat4x4 light_world_to_ndc_ {};
    } shadow_mapping_;

    // Used for uploading data to the device on this frame. Batching small uploading calls for performance.
    BatchedUploadContext upload_context_;

    // Temporaries allocated for the frame
    // Indirect binding tables can exceed the 512 KiB default block.
    TOneTimeLinearAllocator<2 * 1024 * 1024> temp_allocator_;
    // Render-thread CPU timings for the current frame.
    RendererViewCpuProfile cpu_profile_ {};

    // Generated view common parameters (for this frame)
    ViewCommonShaderParameters * view_common_params_;

    // Common parameters may be useful in debugging
    DebugCommonShaderParameters * debug_common_params_;

    // Persistent data
    RendererViewPersistentData * persistent_data_ {};
    void CreateSharedResources (RenderGraphBuilder & builder, bool should_render_volume_lighting = true);
    void MakeSurePersistentDataExists (RenderGraphBuilder & builder);

    // Current frame jitter (NDC space per-axis)
    glm::dvec2 camera_jitter_ {};

    // Whether path tracing has already been scheduled for this frame.
    bool did_render_path_tracing_this_frame_ {false};
};

// Used for setting cursor positions in debug uniform buffers
extern CVar<int> CVar_DebugCursorScreenCoordsX;
extern CVar<int> CVar_DebugCursorScreenCoordsY;

MI_NAMESPACE_END

#endif //MI_RENDERER_VIEW_H

