/*
 * Created: 2025/4/13
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_RENDERER_H
#define MI_RENDERER_H

#include <stack>
#include <vector>

#include "core/base.h"
#include "core/common.h"
#include "core/refcounted.h"
#include "rhi/rhi_desc.h"
#include "rdg/rdg_base.h"
#include "renderer/mi_renderer_fwd.h"
#include "renderer/mi_renderer_view.h"
#include "renderer/mi_renderer_export.h"
#include "renderer/mi_async_streamer.h"
#include "renderer/mi_draw_registry.h"
#include "renderer/mi_draw_registry_adapter.h"
#include "renderer/mi_sun_shadow.h"
#include "renderer/mi_camera.h"
#include "renderer/mi_console.h"
#include "renderer/mi_renderer_fwd.h"

MI_NAMESPACE_BEGIN
class RHIBuffer;
class RenderGraphBuilder;
class RHITexture;

struct Render_StaticMeshesData;

enum class PostProcessingFlagBits : unsigned {
    eNone = 0,
    // Use TAA (using visibility buffer and motion vectors)
    eEnableTAA = 1 << 0,
    // Override alpha mask to 1 for all pixels (useful for full-screen drawing)
    eOverrideAlphaMaskTo1 = 1 << 1
};
MAKE_FLAGS(PostProcessing);

struct AtmosphereUB;

extern CVar<bool> CVar_DrawRegistryEnable;
extern CVar<bool> CVar_DrawRegistryGPUCulling;
extern CVar<bool> CVar_DrawRegistryGPUDraw;
extern CVar<bool> CVar_DrawRegistryHistoryHiZ;
extern CVar<bool> CVar_DirectLightingEnableSunSampling;
extern CVar<bool> CVar_SunShadowEnable;
extern CVar<bool> CVar_SunShadowDebugCulling;
extern CVar<bool> CVar_SunShadowDebugDepth;
extern CVar<bool> CVar_RenderOriginSnap;
extern CVar<float> CVar_RenderOriginSnapCellSize;

// Integrated with scene resource management... Maybe I'll separate it later
class Renderer : public NonCopyable, public NonMovable {
public:

    enum class DrawToOutputMappingType : unsigned {
        eRadianceToSRGB = 0,
        eLinearToSRGB
    };

    friend class BindlessRendererTexture;
    friend class Material;

    static Renderer & Get () ;
    static Renderer * GetPointer ();
    static void DestroySingleton () ;

    void Init (DeviceBindlessResourceAllocator * allocator, RDGResourcePool * pool) ;

    // Called each frame. Returns a registry of all exportable resources produced this frame.
    TRef<RendererExports> Render (RendererView * view_state, RenderGraphBuilder & builder) ;

    FORCEINLINE DeviceBindlessResourceAllocator * GetDeviceAllocator () {
        return device_allocator_.Raw();
    }

    FORCEINLINE AsyncStreamer & GetAsyncStreamer () {
        return async_streamer_;
    }

    FORCEINLINE DrawRegistry & GetDrawRegistry () {
        return draw_registry_;
    }

    FORCEINLINE const DrawRegistry & GetDrawRegistry () const {
        return draw_registry_;
    }

    Console& GetConsole() { return console_; }

    FORCEINLINE void DrawTextureToOutput (
        RendererView * view,
        RenderGraphBuilder & builder,
        RDGTexture * texture,
        DrawToOutputMappingType mapping_type = DrawToOutputMappingType::eRadianceToSRGB,
        PostProcessingFlags post_processing_flags = PostProcessingFlagBits::eNone,
        RDGTexture * output_texture = nullptr,
        RHILoadOpType output_load_op = RHILoadOpType::kLoad
    ) {
        Render_DrawToOutput(view, builder, texture, mapping_type, post_processing_flags, output_texture, output_load_op);
    }

    FORCEINLINE void RenderPathTracingForExport (
        RendererView * view,
        RenderGraphBuilder & builder
    ) {
        Render_PathTracing(view, builder);
    }

    // Default shadow map resolution
    constexpr static uint32_t kDefaultShadowMapResolution = 1024;

    // Subchunk draws of the GigaVoxel raster pass of this frame: the opaque
    // ones, and the ones that test an alpha mask. Render thread only.
    FORCEINLINE void GetGigaVoxelVCDrawCounts (uint32_t & opaque, uint32_t & masked) const {
        using VC = FrameContext::GigaVoxelVC;
        opaque = ctx.giga_voxel_vc.visible_command_count[VC::kOpaqueDrawGroup];
        masked = ctx.giga_voxel_vc.visible_command_count[VC::kMaskedDrawGroup];
    }

protected:

    Renderer();
    ~Renderer();

    struct DrawInvocationSortingHeader {
        uint32_t descriptor_index;
        uint32_t world_renderable_handle;
        RHIBuffer * vertex_buffer;
        RHIBuffer * index_buffer;
        RHICullModeType cull_mode;
        RHIDrawIndexedIndirectCommand indirect_command;
    };

    // Per-subchunk draw header for GigaVoxel VC raster. Each non-empty subchunk
    // across all visible GigaVoxelInstance renderables becomes one draw; the
    // renderer uploads (renderable_index, draw_item_id, subchunk_index,
    // global_chunk_index) per draw for transform lookup and payload decoding.
    struct GigaVoxelDrawHeader {
        uint32_t renderable_index;
        uint32_t global_chunk_index;
        uint32_t subchunk_index;
        uint32_t draw_item_id = kInvalidDrawItemId;
        RHIDrawIndexedIndirectCommand indirect_command;
    };

    void Render_PrepareStaticMeshes (
        RendererView * view, RenderGraphBuilder & builder
    );
    void Render_CullDrawBatch(
        RenderGraphBuilder & builder, const CullView & cull_view, const glm::ivec3 & render_base,
        const DrawBatch & batch, RDGBuffer * item_cull_data, RDGBuffer * output_commands, RDGBuffer * output_command_counts,
        uint32_t output_command_offset, uint32_t output_command_count_offset, uint32_t output_first_instance
    );
    void Render_DrawDeferredStaticMeshes (
        RendererView * view, RenderGraphBuilder & builder
    ) ;

    // GigaVoxel VC chunk visibility-buffer rasterization.
    void Render_PrepareGigaVoxel(RendererView * view, RenderGraphBuilder & builder);
    void Render_UploadGigaVoxelTransforms(RendererView * view, RenderGraphBuilder & builder);
    void Render_DrawGigaVoxelVC(RendererView * view, RenderGraphBuilder & builder);
    // Fills the pixels the pass above left empty although the centre of the
    // pixel lies on a triangle.
    void Render_FixGigaVoxelVisibilityHoles(RendererView * view, RenderGraphBuilder & builder);
    // The raster pass of the liquid layer, after the visibility decode.
    void Render_DrawGigaVoxelLiquid(RendererView * view, RenderGraphBuilder & builder);
    // Wave-cooperative emission of the translucent subchunk ranges.
    void Render_EmitGigaVoxelTranslucent(RendererView * view, RenderGraphBuilder & builder);

    // Unified visibility-buffer decode -> G-buffer. Runs AFTER both the static
    // mesh deferred raster and the GigaVoxel VC raster (both write G_visibility_
    // + G_depth_) so one decode dispatch resolves every renderable type.
    void Render_DecodeVisibility(RendererView * view, RenderGraphBuilder & builder);

    void Render_DrawShadowMap (
        RendererView* view, RenderGraphBuilder& builder
    );

    // Build one light-space clipmap level with the shared GPU culling path.
    // Debug switches can isolate command generation or retain a depth copy.
    void Render_PrepareSunShadow (
        RendererView * view, RenderGraphBuilder & builder
    );
    void Render_DrawSunShadow (
        RendererView * view, RenderGraphBuilder & builder
    );
    void Render_UploadSunShadowParameters (
        RendererView * view, RenderGraphBuilder & builder
    );
    void Render_SunShadowLighting (
        RendererView * view, RenderGraphBuilder & builder
    );
    // Temporal accumulation and spatial filtering of the sun lighting
    void Render_DenoiseSunShadow (
        RendererView * view, RenderGraphBuilder & builder
    );

    void Render_ComputeHiZBuffer (
        RendererView * view, RenderGraphBuilder & builder
    ) ;

    // Reset light structure history (when a reset is needed)
    void Render_PrepareLightStructureHistory (
        RendererView * view, RenderGraphBuilder & builder
    ) ;
    // Prepare light structure upload data (called before upload_context_.Fire)
    void Render_PrepareLightStructure (
        RendererView * view, RenderGraphBuilder & builder
    );
    // Build light structure for light sampling
    void Render_BuildLightStructure (
        RendererView * view, RenderGraphBuilder & builder
    ) ;

    void Render_UpdateDynamicSky (
        RendererView * view, RenderGraphBuilder & builder
    );

    // Bake the atmosphere transmittance LUT (optical depth) used by the dynamic sky.
    void Render_UpdateTransmittanceLUT (
        RendererView * view, RenderGraphBuilder & builder
    );

    // Bake the multi-scattering LUTs (isotropic source + multi-scattered radiance).
    void Render_UpdateMultiScatterLUTs (
        RendererView * view, RenderGraphBuilder & builder
    );

    // Bake the per-frame aerial perspective LUTs (in-scattering + transmittance from the camera).
    void Render_UpdateAerialPerspectiveLUT (
        RendererView * view, RenderGraphBuilder & builder
    );

    // Update light structure history for temporal reuse, usually at the end of frames
    void Render_UpdateLightStructureHistory (
        RendererView * view, RenderGraphBuilder & builder
    );

    // Compute direct lighting
    void Render_ComputeDiffuseDirectLighting (
        RendererView * view, RenderGraphBuilder & builder
    ) ;
    void Render_ComputeVolumeGridDirectLighting (
        RendererView * view, RenderGraphBuilder & builder
    ) ;

    void Render_PrepareHashGridCache ( // Called by Render_ComputeIndirectDiffuseLighting()
        RendererView * view, RenderGraphBuilder & builder
    );
    void Render_UpdateDiffuseIndirectLighting (
        RendererView * view, RenderGraphBuilder & builder
    ) ;
    // Clear newly allocated tiles before indirect-hit reads.
    void Render_ClearNewHashGridTileCells (
        RendererView * view, RenderGraphBuilder & builder
    );
    // Fold direct and indirect samples into the cache before the primary hits read it.
    void Render_FilterHashGridCache (
        RendererView * view, RenderGraphBuilder & builder
    );
    void Render_FinishDiffuseIndirectLighting (
        RendererView * view, RenderGraphBuilder & builder
    ) ;

    // Shade the hits of a ray batch with direct lighting at the hit, accumulating the samples into
    // the world cache. Shares the kernels of the screen probe update ray resolve. The batch must
    // have gone through its first resolve layer.
    void Render_ShadeSecondaryHitsWithDirectLighting (
        RendererView * view, RenderGraphBuilder & builder, const SecondaryHitRayBatch & batch
    );
    // Add one diffuse visibility bounce before cache filtering.
    void Render_ShadeSecondaryHitsWithIndirectLighting (
        RendererView * view, RenderGraphBuilder & builder, const SecondaryHitRayBatch & batch
    );
    // Read cached radiance for hits that do not bypass the cache.
    void Render_ResolveSecondaryHitsFromWorldCache (
        RendererView * view, RenderGraphBuilder & builder, const SecondaryHitRayBatch & batch
    );

    // Specular indirect lighting (reflections). Split around the world cache update like the
    // diffuse indirect lighting: the traced reflection hits are shaded before it and read back after.
    void Render_UpdateSpecularIndirectLighting (
        RendererView * view, RenderGraphBuilder & builder
    ) ;
    void Render_FinishSpecularIndirectLighting (
        RendererView * view, RenderGraphBuilder & builder
    ) ;
    // Temporal accumulation and spatial filtering of the specular reflection
    void Render_DenoiseSpecularIndirectLighting (
        RendererView * view, RenderGraphBuilder & builder
    ) ;
    // Perfect-mirror liquid reflections reuse the secondary-hit resolve of
    // specular indirect lighting. Their denoiser is a pass-through until the
    // raw reflection has been validated.
    void Render_UpdateLiquidReflection (
        RendererView * view, RenderGraphBuilder & builder
    ) ;
    void Render_FinishLiquidReflection (
        RendererView * view, RenderGraphBuilder & builder
    ) ;
    void Render_DenoiseLiquidReflection (
        RendererView * view, RenderGraphBuilder & builder
    ) ;

    void Render_DenoiseLighting (
        RendererView * view, RenderGraphBuilder & builder
    ) ;

    // Procedural cloud density field: re-bake when the density cvars changed (snapshot
    // compare), upload the CPU coverage map on demand (see r_cloud.cpp).
    void Render_UpdateCloudDensity (
        RendererView * view, RenderGraphBuilder & builder
    );
    // Screen-space ray-marched cloud lighting into the independent cloud channel
    // (CloudLightingData, composed by Render_LightingComposition).
    void Render_CloudRayMarch (
        RendererView * view, RenderGraphBuilder & builder
    );
    // Temporal accumulation of the half-resolution noisy cloud channel: depth reprojection
    // + YCoCg neighborhood clamp. Reads/writes the persistent history textures in
    // RendererViewPersistentData::cloud_. Output replaces cloud_lighting_->radiance.
    void Render_CloudTemporal (
        RendererView * view, RenderGraphBuilder & builder
    );
    // Depth-aware bilateral upscale of the (temporally denoised) half-resolution cloud
    // channel to full film resolution, feeding Render_LightingComposition.
    void Render_CloudUpscale (
        RendererView * view, RenderGraphBuilder & builder
    );

    void Render_LightingComposition (
        RendererView * view, RenderGraphBuilder & builder
    ) ;
    // Resolves the composed frame by temporal anti-aliasing and returns the
    // texture that holds the result. The nearest binary or liquid surface
    // supplies depth and motion; translucent coverage supplies a reactive mask.
    RDGTexture * Render_TemporalAntiAliasing (
        RendererView * view, RenderGraphBuilder & builder, RDGTexture * source
    ) ;
    void Render_PrepareTranslucent(
        RendererView * view, RenderGraphBuilder & builder
    );
    void Render_SortAndDrawTranslucent(
        RendererView * view, RenderGraphBuilder & builder
    );
    // Initializes the liquid G-buffer shared by every renderable: the depth
    // and motion vectors start from the binary layer, the coverage and normal
    // start empty. Liquid raster passes run after it and load their targets.
    // Render thread only.
    void Render_PrepareLiquidLayer (
        RendererView * view, RenderGraphBuilder & builder
    ) ;
    // Resolves the wave normal and coverage shared by liquid reflection and
    // refraction after every renderable has drawn its liquid surfaces.
    void Render_ResolveLiquidSurface (
        RendererView * view, RenderGraphBuilder & builder
    ) ;
    // Shades the liquid of every pixel over the current binary radiance into
    // the shaded texture of the liquid layer. Render thread only.
    void Render_LiquidShading (
        RendererView * view, RenderGraphBuilder & builder, RDGTexture * binary_radiance
    ) ;
    // Composites liquid and sorted translucent layers over the current binary
    // radiance and returns the complete current frame for the final TAA.
    // Render thread only.
    RDGTexture * Render_LiquidLayerOverFrame (
        RendererView * view, RenderGraphBuilder & builder, RDGTexture * binary_radiance
    ) ;
    // Builds the final-HDR luminance histogram and queues its non-blocking
    // readback. CPU exposure adaptation consumes the n-2 result.
    RDGBuffer * Render_AutoExposure(
        RendererView * view, RenderGraphBuilder & builder, RDGTexture * frame
    );
    void Render_DrawToOutput (
        RendererView * view, RenderGraphBuilder & builder,
        RDGTexture * texture,
        DrawToOutputMappingType mapping_type = DrawToOutputMappingType::eRadianceToSRGB,
        PostProcessingFlags post_processing_flags = PostProcessingFlagBits::eNone,
        RDGTexture * output_texture = nullptr,
        RHILoadOpType output_load_op = RHILoadOpType::kLoad
    ) ;

    void Render_DrawForwardStaticMeshes (
        RendererView * view, RenderGraphBuilder & builder
    ) ;

    // The application passes registered with RendererView::AddForwardPass, in
    // the forward stage of the frame.
    void Render_ForwardPasses (
        RendererView * view, RenderGraphBuilder & builder
    ) ;

    void Render_PathTracing (
        RendererView * view, RenderGraphBuilder & builder
    ) ;
    void Render_PathTracingAccumulation (
        RendererView * view, RenderGraphBuilder & builder
    ) ;
    void Render_PathTracingDLSS (
        RendererView * view, RenderGraphBuilder & builder
    ) ;

    template<typename ShaderParams>
    void FillPathTracerCommonParams(
        ShaderParams * params,
        RendererView * view,
        RenderGraphBuilder & builder
    );

    void Render_DebugView (
        RendererView * view, RenderGraphBuilder & builder
    );

    void Render_HardwareShadowRayTracing (
        RendererView * view, RenderGraphBuilder & builder,
        RDGBuffer * ray_to_trace_list_length,
        RDGBuffer * ray_to_trace_list,
        RDGBuffer * ray_to_trace_direction,
        RDGBuffer * ray_to_trace_state,
        // Either ray_to_trace_origin_screen_coords or ray_to_trace_origin should be used. The
        // other one should be nullptr.
        RDGBuffer * ray_to_trace_origin_screen_coords,
        RDGBuffer * ray_to_trace_origin,
        RDGBuffer * ray_to_trace_tmax,
        bool two_sided = false,
        bool origin_in_render_space = false
    );

    void Render_HardwareTransmittanceRayTracing (
        RendererView * view, RenderGraphBuilder & builder,
        RDGBuffer * ray_to_trace_list_length,
        RDGBuffer * ray_to_trace_list,
        RDGBuffer * ray_to_trace_direction,
        RDGBuffer * ray_to_trace_state,
        // Either ray_to_trace_origin_screen_coords or ray_to_trace_origin should be used. The
        // other one should be nullptr.
        RDGBuffer * ray_to_trace_origin_screen_coords,
        RDGBuffer * ray_to_trace_origin,
        RDGBuffer * ray_to_trace_tmax,
        RDGBuffer * ray_to_trace_transmittance,
        uint32_t seed = 0,
        // The origins of the batch are relative to the render origin, as GI writes them.
        // Otherwise they are world positions.
        bool origin_in_render_space = false
    );

    void Render_HardwareRadianceRayTracing (
        RendererView * view, RenderGraphBuilder & builder,
        RDGBuffer * ray_to_trace_list_length,
        RDGBuffer * ray_to_trace_list,
        RDGBuffer * ray_to_trace_direction,
        RDGBuffer * ray_to_trace_state,
        // Either ray_to_trace_origin_screen_coords or ray_to_trace_origin should be used. The
        // other one should be nullptr.
        RDGBuffer * ray_to_trace_origin_screen_coords,
        RDGBuffer * ray_to_trace_origin,
        RDGBuffer * ray_to_trace_tmax,
        RDGBuffer * ray_to_trace_result, // Output fp16x4 (rgb, thit)
        uint32_t seed
    );

    void Render_HardwareVisibilityRayTracing (
        RendererView * view, RenderGraphBuilder & builder,
        RDGBuffer * ray_to_trace_list_length,
        RDGBuffer * ray_to_trace_list,
        RDGBuffer * ray_to_trace_direction,
        RDGBuffer * ray_to_trace_state,
        // Either ray_to_trace_origin_screen_coords or ray_to_trace_origin should be used. The
        // other one should be nullptr.
        RDGBuffer * ray_to_trace_origin_screen_coords,
        RDGBuffer * ray_to_trace_origin,
        RDGBuffer * ray_to_trace_tmax,
        // For normal tracing: uint2 (packed normal, packed cached material)
        // For full tracing: uint4 (full visibility)
        RDGBuffer * ray_to_trace_result,
        uint32_t seed, VisibilityTraceType trace_type,
        // The origins of the batch are relative to the render origin, as GI writes them.
        // Otherwise they are world positions.
        bool origin_in_render_space = false
    );

    // TODO: isolate ctx as renderer-implementation internal context struct
    struct FrameContext {
        std::vector<TRef<Renderable>> visible_renderables;
        VisibleSet main_visible_set;
        TRef<RDGBuffer> d_draw_item_cull_data;
        struct StaticMeshes {
            struct GPUDrawBatchSpan {
                RHIBuffer * vertex_buffer;
                RHIBuffer * index_buffer;
                RHICullModeType cull_mode;
                uint32_t first_command;
                uint32_t command_capacity;
                uint32_t command_count_offset;
            };
            std::vector<GPUDrawBatchSpan> gpu_draw_batches;
            std::vector<DrawInvocationSortingHeader> draw_invocation_sorting_headers;
            std::vector<RHIDrawIndexedIndirectCommand> draw_indirect_commands;
            // Indirect draw commands (device side)
            TRef<RDGBuffer> d_static_draw_commands;
            TRef<RDGBuffer> d_static_draw_command_counts;
            // Used to index the renderable & material for draw commands, used for viewport rasterization
            TRef<RDGBuffer> d_static_mesh_draw_command_renderable_descriptor_indices;
        } deferred_static_meshes, forward_static_meshes;

        struct GigaVoxelVC {
            // The draw groups in the order of GigaVoxelDrawGroup
            // (mi_giga_voxel.h): opaque, masked, translucent, liquid.
            constexpr static uint32_t kDrawGroupCount = 4;
            constexpr static uint32_t kOpaqueDrawGroup = 0;
            constexpr static uint32_t kMaskedDrawGroup = 1;

            std::vector<GigaVoxelDrawHeader> draw_invocation_sorting_headers;
            std::vector<RHIDrawIndexedIndirectCommand> draw_indirect_commands;
            // The commands are laid out by draw group: those of a group start
            // at first_command[g] and number command_capacity[g]. The opaque
            // and the masked group are drawn into the depth buffer of the
            // binary layer, the liquid group into the liquid layer after it.
            // The translucent group feeds the common primitive emit pass.
            std::array<uint32_t, kDrawGroupCount> first_command {};
            std::array<uint32_t, kDrawGroupCount> command_capacity {};
            std::array<uint32_t, kDrawGroupCount> visible_command_count {};
            // Capacity of the command buffer when the GPU culls; 0 otherwise.
            uint32_t gpu_command_capacity = 0;
            // Indirect draw commands (device side), bound to a single global index uber buffer.
            TRef<RDGBuffer> d_draw_commands;
            TRef<RDGBuffer> d_draw_command_counts;
            // (RenderableIndex, GlobalChunkIndex) per draw, for the VS.
            TRef<RDGBuffer> d_renderable_chunk_indices;
            // Sorted (chunk_header_index, level) rows derived from actual raster draws.
            std::vector<glm::uvec2> lod_debug_rows;
            TRef<RDGBuffer> d_lod_debug_rows;
        } giga_voxel_vc;

        struct SunShadow {
            struct BatchOutput {
                DrawBatchId batch_id = kInvalidDrawBatchId;
                TRef<RDGBuffer> commands;
                TRef<RDGBuffer> command_count;
                TRef<RDGBuffer> bindings;
            };
            std::vector<BatchOutput> batches;
            uint32_t active_level = kInvalidSunShadowLevel;
            SunShadowRasterState raster_state {};
            uint64_t sun_direction_revision = 0;
            uint64_t geometry_revision = 0;
            TRef<RDGBuffer> d_level_view_matrix;
            TRef<RDGBuffer> d_level_parameters;
            TRef<RDGTexture> d_debug_depth_copy;
        } sun_shadow;

        struct LightStructure {
            std::vector<uint32_t> active_mesh_light_instance_indices;
            std::vector<RHIDrawIndirectCommand> triangle_draw_commands;
            std::vector<RHIDrawIndirectCommand> finalize_cluster_draw_commands;
            std::vector<std::vector<RHIDrawIndirectCommand>> level_draw_commands;
        } light_structure;

        struct DynamicSky {
            AtmosphereUB * atmosphere;
        } dynamic_sky;

        void Init ();
        void Deinit ();
    } ctx;

    TRef<DeviceBindlessResourceAllocator> device_allocator_;
    TRef<RDGResourcePool> pool_;
    DrawRegistry draw_registry_;
    TRef<DrawRegistryAdapter> draw_registry_adapter_;
    // DrawItemId-indexed GigaVoxel transforms. Imported into RDG for every
    // upload and shader read; re-snap alone never dirties these buffers.
    TRef<RHIBuffer> giga_voxel_draw_transforms_buffer_;
    TRef<RHIBuffer> prev_giga_voxel_draw_transforms_buffer_;
    size_t giga_voxel_draw_transform_capacity_ = 0;
    AsyncStreamer async_streamer_;

    // Sampling related resources
    TRef<RHITexture> blue_noise_128x128_;
    TRef<RHIBuffer> sobol_256x256_;
    TRef<RHIBuffer> sobol_scrambling_tile_256x256x8_;

    Console console_;

    TRef<NGXContext> ngx_context_;
};


MI_NAMESPACE_END
#endif //MI_RENDERER_H
