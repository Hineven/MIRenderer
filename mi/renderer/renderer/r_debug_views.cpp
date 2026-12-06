/*
 * Created: 2025/9/19
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include <algorithm>
#include "rdg/rdg_shader.h"
#include "rdg/rdg_builder.h"
#include "rdg/rdg_helper.h"
#include "renderer/mi_cvar.h"
#include "renderer/mi_renderer.h"
#include "renderer/mi_resource_allocator.h"
#include "renderer/mi_giga_voxel.h"
#include "renderer/mi_scene.h"
#include "renderer/mi_texture.h"
#include "renderer/r_geometry_buffer.h"
#include "r_view_common.h"
#include "r_world_radiance_cache.h"
#include "r_diffuse_indirect_lighting.h"
#include "r_debug.h"
#include "r_light_structure.h"
#include "r_cloud.h"
#include "../shaders/shared/SharedLight.hlsl"
#include "r_sky.h"
#include "renderer/mi_buffer_heap.h"
MI_NAMESPACE_BEGIN
    static CVar<int> CVar_DebugViewMode(
    "r.debug.view_mode",
    "Debug view mode. 0: visualize raytracing scene, 1: visualize traced rays, "
    "2: world cache, 3: GigaVoxel raster LOD, 4: spatial positions, "
    "5: cloud channel (requires r.cloud.enable 1)",
    0
);

static CVar<bool> CVar_DebugGigaVoxelLODBoundaries(
    "r.debug.gigavoxel_lod_boundaries",
    "Show chunk boundaries in the GigaVoxel raster LOD debug view.",
    true
);

bool IsGigaVoxelLODDebugViewEnabled() {
    return CVar_DebugViewMode.Get() == 3;
}

static CVar<int> CVar_DebugViewVisualizeRayColors(
    "r.debug.visualize_ray_colors",
    "0: disabled, 1: enabled",
    0
);

static CVar<int> CVar_DebugWorldCacheMode(
    "r.debug.world_cache.mode",
    "Content of the world cache debug view (r.debug.view_mode 2). 0: radiance, 1: mip level, "
    "2: sample count, 3: error against the shaded radiance of the previous frame, 4: cell size, "
    "5: tile age, 6: direction bin, 7: entries for rays from within and from outside the tile, "
    "8 to 11: the same quantities as numbers, 12: the entry with the most samples over the direction "
    "bins. See VisualizeWorldCache.hlsl",
    0
);

static CVar<bool> CVar_DebugWorldCacheMarkMiss(
    "r.debug.world_cache.mark_miss",
    "Paint pixels without a cache entry magenta in the color modes of the world cache debug view.",
    true
);

static CVar<float> CVar_DebugWorldCacheErrorScale(
    "r.debug.world_cache.error_scale",
    "Relative error at the ends of the color scale of the error mode of the world cache debug view.",
    0.25f
);

static CVar<int> CVar_DebugWorldCachePopulation(
    "r.debug.world_cache.population",
    "Entries read at the visible surface in the world cache debug view. 0: those for a ray coming "
    "from the camera, 1: those for rays that started within the same tile, 2: those for rays that "
    "started outside of it.",
    0
);

static CVar<int> CVar_DebugWorldCacheRays(
    "r.debug.world_cache.rays",
    "Draw the hits that the screen probes send into the world cache over the world cache debug "
    "view, where they are visible now. 0: off, 1: mip level, 2: sample count, 3: a ray that started "
    "within the tile of the hit (blue) or outside of it (green), 4: the value the ray reads. The "
    "hits are counted into the buffer \"HashGrid Ray Stats\", see VisualizeWorldCache.hlsl.",
    0
);

DebugPersistentData::DebugPersistentData() {

}

DebugPersistentData::~DebugPersistentData() {

}

void DebugPersistentData::MakeSureExists([[maybe_unused]] RendererView * view, [[maybe_unused]] RenderGraphBuilder & builder) {
    // Do nothing.
}

class VisualizeRayTracingSceneShader : public RDGShader {
public:
    struct VisualizeRayTracingSceneUB {
        glm::vec3 EnvironmentMapMultiplier;
        float EnvironmentMapLOD;
    };

    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(VisualizeRayTracingSceneUB, UB)
        SHADER_RESOURCE_PARAMETER(PartitionedAccelerationStructure, PTLAS)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, StaticMeshDescriptionBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GeometryHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, StaticMeshHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, VertexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, IndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, MaterialHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelVertexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelInstanceRTHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkNonEmptySubchunkMetadataBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelMaterialBuffer)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWDebugOutput)
        SHADER_RESOURCE_PARAMETER(TextureCube, EnvironmentMap)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointWrapSampler)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
};

IMPLEMENT_RDG_RAY_TRACING_SHADER(VisualizeRayTracingSceneShader, "mi/renderer/shaders/VisualizeRayTracingScene.hlsl",
    "VisualizeRayTracingScene", "VisualizeRayTracingScene",
    "VisualizeRayTracingSceneRaygen", "VisualizeRayTracingSceneMiss")

class VisualizeTracedRaysShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, TracedRaysOriginBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, TracedRaysDirectionBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, TracedRaysStateBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, TracedRaysColorBuffer)

        SHADER_RENDER_TARGET(PixelFormatType::kR16G16B16A16_FLOAT, DebugOutput)
        SHADER_RENDER_TARGET(PixelFormatType::kD32_FLOAT, Depth)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()

    static std::vector<std::string> GetShaderOptionalMacros () {
        return {"VISUALIZE_RAY_COLORS"};
    }

    static RDGShaderPipelineConfig GetShaderPipelineConfig () {
        RDGShaderPipelineConfig config {};
        // Enable comparison but disable depth write
        config.depth_test_enabled = true;
        config.depth_write_enabled = false;
        // Reversed-z
        config.depth_compare_op = RHIDepthCompareOpType::kGreater;
        // Render lines only
        config.topology = RHIPrimitiveTopologyType::kLineList;
        return config;
    }
};

IMPLEMENT_RDG_GRAPHICS_SHADER(VisualizeTracedRaysShader, "mi/renderer/shaders/VisualizeTracedRays.hlsl", "VisualizeTracedRaysVS", "VisualizeTracedRaysPS")

class VisualizeWorldCacheShader : public RDGShader {
public:
    // Scalars only: keeps the C++ and HLSL layouts identical.
    struct VisualizeWorldCacheUB {
        uint32_t Mode;
        uint32_t MarkMiss;
        float ErrorScale;
        uint32_t Population;
    };
    static_assert(sizeof(VisualizeWorldCacheUB) % 16 == 0);

    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(VisualizeWorldCacheUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_GeometryNormal)
        SHADER_RESOURCE_PARAMETER(Texture2D, PreviousShadedDiffuseRadianceWithoutEmission)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWDebugOutputTexture)
        // Tile allocator
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_FreeTileCount)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_FreeTileListBuffer)
        // Hash table for tiles
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_BucketHashBuffer)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_BucketTileIndexBuffer) // Store indices of tiles in the bucket
        // Tile properties
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileTimestampBuffer)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileBucketHashBuffer)
        // Cell values (radiance) cached in hash grids
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_CellValueBuffer) // 2 elements per cell
        // This is quantilized and atomic accumulated, and only contains mip0 cells
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateCellValueXBuffer) // 4 elements per cell
        // A list of tiles that should be updated this frame
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateTileCount)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateTileListBuffer)
        // A list of active tile indices
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_ActiveTileCountBeforeAllocationBuffer)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_ActiveTileCount)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_ActiveTileListBuffer)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_HistoryActiveTileCount)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_HistoryActiveTileListBuffer)

        SHADER_UNIFORM_BUFFER(HashGridWorldCacheUB, HashGrids_UB)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
};

IMPLEMENT_RDG_COMPUTE_SHADER(VisualizeWorldCacheShader, "mi/renderer/shaders/VisualizeWorldCache.hlsl", "VisualizeWorldCache")

// The hits that the screen probes send into the world cache: what they read there.
// While the statistics of the cache are on (r.debug.world_cache.tile_stats), the shader is built
// with HASHGRIDS_TILE_INFO and HIT_KEYS_CAPACITY, a variant of the cache headers, and exports the
// entry of each hit.
class VisualizeWorldCacheRaysShader : public RDGShader {
public:
    // Hits whose entry is exported, at most
    constexpr static uint32_t kHitKeysCapacity = 256 * 1024;

    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(VisualizeWorldCacheShader::VisualizeWorldCacheUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWDebugOutputTexture)
        // The update rays of the screen probes and their hits
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, UpdateRayCount)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, UpdateRayOrigin)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, UpdateRayDirection)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, UpdateRayState)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, UpdateRayRadiance)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, UpdateRayResult)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, HitShadingPointList)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, HitShadingPointCount)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, HitResolveBucketAndCellOffset)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, ShadingPointToLightRayIndex)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, LightRayState)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, LightRayTransmittance)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, LightRayContribution)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, LightRaySunRadiance)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RayStats)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HitKeys)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HitValues)
        // Tile allocator
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_FreeTileCount)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_FreeTileListBuffer)
        // Hash table for tiles
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_BucketHashBuffer)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_BucketTileIndexBuffer) // Store indices of tiles in the bucket
        // Tile properties
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileTimestampBuffer)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileBucketHashBuffer)
        // Cell values (radiance) cached in hash grids
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_CellValueBuffer) // 2 elements per cell
        // This is quantilized and atomic accumulated, and only contains mip0 cells
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateCellValueXBuffer) // 4 elements per cell
        // A list of tiles that should be updated this frame
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateTileCount)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateTileListBuffer)
        // A list of active tile indices
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_ActiveTileCountBeforeAllocationBuffer)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_ActiveTileCount)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_ActiveTileListBuffer)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_HistoryActiveTileCount)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_HistoryActiveTileListBuffer)

        SHADER_UNIFORM_BUFFER(HashGridWorldCacheUB, HashGrids_UB)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
};

IMPLEMENT_RDG_COMPUTE_SHADER(VisualizeWorldCacheRaysShader, "mi/renderer/shaders/VisualizeWorldCache.hlsl", "VisualizeWorldCacheRays")

// The tiles of the cache: counted per level, and listed for scripts. Built with HASHGRIDS_TILE_INFO:
// the information of the tiles exists only there.
class VisualizeWorldCacheTilesShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, TileStats)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, TileList)
        // A list of active tile indices
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_ActiveTileCountBeforeAllocationBuffer)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_ActiveTileCount)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_ActiveTileListBuffer)
        // Tile properties
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileTimestampBuffer)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileBucketHashBuffer)
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileInfoBuffer)
        // Cell values (radiance) cached in hash grids
        SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_CellValueBuffer)

        SHADER_UNIFORM_BUFFER(HashGridWorldCacheUB, HashGrids_UB)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
};

IMPLEMENT_RDG_COMPUTE_SHADER(VisualizeWorldCacheTilesShader, "mi/renderer/shaders/VisualizeWorldCache.hlsl", "VisualizeWorldCacheTiles")

class VisualizeGigaVoxelLODShader : public RDGShader {
public:
    struct VisualizeGigaVoxelLODUB {
        uint32_t RowCount;
        uint32_t ShowNodeBoundaries;
        glm::uvec2 Padding;
    };

    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(VisualizeGigaVoxelLODUB, UB)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Visibility)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelLODRows)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWDebugOutputTexture)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
};

IMPLEMENT_RDG_COMPUTE_SHADER(VisualizeGigaVoxelLODShader, "mi/renderer/shaders/VisualizeGigaVoxelLOD.hlsl", "VisualizeGigaVoxelLOD")

class VisualizeSpatialPositionsShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWDebugOutputTexture)

        SHADER_RESOURCE_PARAMETER(StructuredBuffer, SpatialPositionsBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, SpatialPositionsCount)

        SHADER_RESOURCE_PARAMETER(SamplerState, PointEdgeSampler)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()

    constexpr static uint32_t kThreadGroupSize = 128; // 128 threads per group
    static std::vector<std::string> GetShaderDefaultMacros () {
        return {"THREAD_GROUP_SIZE=" + std::to_string(kThreadGroupSize)};
    }
};

IMPLEMENT_RDG_COMPUTE_SHADER(VisualizeSpatialPositionsShader, "mi/renderer/shaders/VisualizeSpatialPositions.hlsl", "VisualizeSpatialPositions")

void Renderer::Render_DebugView(RendererView *view, RenderGraphBuilder &builder) {
    // Visualize the scene used for ray tracing
    {
        view->debug_views_.visualize_ray_tracing_scene_output_ = builder.CreateTexture2D(view->film_width_, view->film_height_,
            PixelFormatType::kR16G16B16A16_FLOAT,
            RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kShaderResource
            | RHITextureUsageFlagBits::kRenderTarget | RHITextureUsageFlagBits::kTransfer);
        view->debug_views_.visualize_ray_tracing_scene_output_->SetName("Debug Vis RT Scene");

        auto shader = RDGShaderLibrary::Get().GetShader<VisualizeRayTracingSceneShader>();
        auto params = builder.Allocate<VisualizeRayTracingSceneShader::Params>();
        params->View = view->view_common_params_;
        {
            auto UB = builder.Allocate<VisualizeRayTracingSceneShader::VisualizeRayTracingSceneUB>();
            UB->EnvironmentMapMultiplier = CVar_EnvironmentLightMultiplier.Get();
            UB->EnvironmentMapLOD = CVar_EnvironmentLightEvaluateLOD.Get();
            params->UB = UB;
        }
        params->PTLAS = view->scene_->GetDeviceScene()->PTLAS_.Raw();
        params->RenderableHeaderBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_headers_.Raw());
        params->StaticMeshDescriptionBuffer = builder.Import(device_allocator_->GetStaticMeshDescriptionUberBuffer()->GetRHI());
        params->GeometryHeaderBuffer = builder.Import(device_allocator_->GetGeometryHeaderBuffer());
        params->StaticMeshHeaderBuffer = builder.Import(device_allocator_->GetStaticMeshHeaderBuffer());
        params->VertexBuffer = builder.Import(device_allocator_->GetVertexUberBuffer()->GetRHI());
        params->IndexBuffer = builder.Import(device_allocator_->GetIndexUberBuffer()->GetRHI());
        params->MaterialHeaderBuffer = builder.Import(device_allocator_->GetMaterialHeaderBuffer());
        params->GigaVoxelHeaderBuffer = builder.Import(device_allocator_->GetGigaVoxelHeaderBuffer());
        params->GigaVoxelVertexBuffer = builder.Import(GigaVoxel::GetGlobalGeometryHeap()->GetGPUVertexBuffer());
        params->GigaVoxelIndexBuffer = builder.Import(GigaVoxel::GetGlobalGeometryHeap()->GetGPUIndexBuffer());

        params->GigaVoxelChunkHeaderBuffer = builder.Import(GigaVoxel::GetGlobalGeometryHeap()->GetGPUChunkHeaderBuffer());
        params->GigaVoxelInstanceRTHeaderBuffer = builder.Import(device_allocator_->GetGigaVoxelInstanceRTHeaderBuffer());
        params->GigaVoxelChunkNonEmptySubchunkMetadataBuffer = builder.Import(device_allocator_->GetGigaVoxelChunkNonEmptySubchunkMetadataBuffer()->GetRHI(0));
        params->GigaVoxelMaterialBuffer = builder.Import(device_allocator_->GetGigaVoxelChunkMaterialBuffer()->GetRHI(0));
        params->RWDebugOutput = view->debug_views_.visualize_ray_tracing_scene_output_.Raw();
        params->EnvironmentMap = GetSceneEnvironmentMap(view->scene_, view, builder);
        params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
        params->PointWrapSampler = RHI::Get().GetGlobalSamplers().point_wrap;
        Helpers::AddTraceRaysPass(builder, shader, params, view->film_width_, view->film_height_);
    }
    // Visualize traced rays
    {
        if (!view->debug_buffers_.traced_ray_origins || !view->debug_buffers_.traced_ray_directions
            || !view->debug_buffers_.traced_ray_states || !view->debug_buffers_.traced_ray_count) {
            // Robustness feature makes sure that null -> 0 rays, so we dont need to do anything except popping up a warning
            // MI_WARN("No traced rays debug buffers, cannot visualize traced rays");
        }
        // Prepare debug output
        view->debug_views_.visualize_traced_rays_output_ = builder.CreateTexture2D(view->film_width_, view->film_height_,
            PixelFormatType::kR16G16B16A16_FLOAT,
            RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kShaderResource
            | RHITextureUsageFlagBits::kRenderTarget | RHITextureUsageFlagBits::kTransfer);
        view->debug_views_.visualize_traced_rays_output_->SetName("Debug Vis Traced Rays");
        // Duplicate lighting to debug output
        Helpers::CopyTexture(builder, view->radiance_.Raw(), view->debug_views_.visualize_traced_rays_output_.Raw());

        bool should_visualize_colors = CVar_DebugViewVisualizeRayColors.Get() && view->debug_buffers_.traced_ray_colors;
        auto ini = RDGShaderInitializationInfo {};
        if (should_visualize_colors) ini.optional_macros.push_back("VISUALIZE_RAY_COLORS");
        auto shader = RDGShaderLibrary::Get().GetShader<VisualizeTracedRaysShader>(ini);
        auto params = builder.Allocate<VisualizeTracedRaysShader::Params>();
        params->View = view->view_common_params_;
        params->TracedRaysOriginBuffer = view->debug_buffers_.traced_ray_origins.Raw();
        params->TracedRaysDirectionBuffer = view->debug_buffers_.traced_ray_directions.Raw();
        params->TracedRaysStateBuffer = view->debug_buffers_.traced_ray_states.Raw();
        params->TracedRaysColorBuffer = view->debug_buffers_.traced_ray_colors.Raw();
        params->DebugOutput = view->debug_views_.visualize_traced_rays_output_.Raw();
        params->Depth = view->g_buffer_->G_depth_.Raw();
        auto cmd = Helpers::SpawnDrawIndirectCommand(builder, 2, view->debug_buffers_.traced_ray_count.Raw(),
            2, view->debug_buffers_.traced_ray_capacity_);
        builder.AddPass<VisualizeTracedRaysShader>({}, shader, params,
            [shader, params, dcmd = cmd.Raw()](RDGPass * pass, RHICommandQueueGraphics & queue) {
            auto tid = pass->GetParameterTableId();
            RDGCommandHelper::BeginGraphicsRender(queue, shader, tid,
                &VisualizeTracedRaysShader::GetShaderParamStructInfo()->render_pass_info_, params);
            queue.DrawIndirect(dcmd->GetRHI(), 1);
            RDGCommandHelper::EndGraphicsRender(queue);
        })->AddBufferH(cmd.Raw(), RHIGPUAccessFlagBits::kIndirectCommandRead, RHIPipelineStageFlagBits::kIndirect);
    }
    // Visualize world cache. It only runs when the view is shown: the other debug views do not
    // need its texture.
    if (CVar_DebugViewMode.Get() == 2) {
        view->debug_views_.visualize_world_cache_output_ = builder.CreateTexture2D(view->film_width_, view->film_height_,
            PixelFormatType::kR16G16B16A16_FLOAT,
            RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kShaderResource
            | RHITextureUsageFlagBits::kRenderTarget | RHITextureUsageFlagBits::kTransfer);
        view->debug_views_.visualize_world_cache_output_->SetName("Debug Vis World Cache");
        // It keys the entries like the cache does: the variants with 27 bins and with the direction
        // alone while those switches are off
        auto face_ini = RDGShaderInitializationInfo {};
        if (!CVar_WorldCacheSixFaceDirection.Get()) face_ini.optional_macros.push_back(kHashGrid27DirectionBinsMacro);
        if (!CVar_WorldCacheDirectionWithNormal.Get()) face_ini.optional_macros.push_back(kHashGridDirectionWithoutNormalMacro);
        auto shader = RDGShaderLibrary::Get().GetShader<VisualizeWorldCacheShader>(face_ini);
        auto params = builder.Allocate<VisualizeWorldCacheShader::Params>();
        params->View = view->view_common_params_;
        params->G_Depth = view->g_buffer_->G_depth_.Raw();
        params->G_GeometryNormal = view->g_buffer_->G_geometry_normal_.Raw();
        params->PreviousShadedDiffuseRadianceWithoutEmission = view->persistent_data_->prev_shaded_radiance_no_emission_.Raw();
        params->RWDebugOutputTexture = view->debug_views_.visualize_world_cache_output_.Raw();
        FillParametersForHashGridCache(view, params);
        auto HashGrids_UB = builder.Allocate<HashGridWorldCacheUB>();
        FillUniformBufferForHashGridCache(view, HashGrids_UB);
        params->HashGrids_UB = HashGrids_UB;
        auto UB = builder.Allocate<VisualizeWorldCacheShader::VisualizeWorldCacheUB>();
        UB->Mode = static_cast<uint32_t>(std::max(CVar_DebugWorldCacheMode.Get(), 0));
        UB->MarkMiss = CVar_DebugWorldCacheMarkMiss.Get() ? 1u : 0u;
        UB->ErrorScale = std::max(CVar_DebugWorldCacheErrorScale.Get(), 1e-6f);
        UB->Population = static_cast<uint32_t>(std::clamp(CVar_DebugWorldCachePopulation.Get(), 0, 2));
        params->UB = UB;
        Helpers::AddComputePass(builder, shader, params, DivideAndRoundUp(view->film_width_, 8), DivideAndRoundUp(view->film_height_, 8));

        // The hits that GI sends into the cache: counted, and drawn over the view where they are
        // visible now. The hits are the shading points of the update rays of the frame.
        const auto & batch = view->diffuse_indirect_lighting_->update_ray_batch;
        const uint32_t rays_mode = static_cast<uint32_t>(std::clamp(CVar_DebugWorldCacheRays.Get(), 0, 4));
        if (rays_mode != 0 && batch.scratch && batch.scratch->hit_shading_point_allocator && batch.direction) {
            auto stats = builder.CreateBuffer<uint32_t>(256);
            stats->SetName("HashGrid Ray Stats");
            Helpers::Clear(builder, stats.Raw());
            // With the statistics of the cache on, the entry of every hit is exported as well.
            // That variant of the shader is built only then.
            TRef<RDGBuffer> hit_keys;
            TRef<RDGBuffer> hit_values;
            auto ini = RDGShaderInitializationInfo {};
            if (CVar_DebugWorldCacheTileStats.Get()) {
                hit_keys = builder.CreateBuffer<glm::uvec4>(VisualizeWorldCacheRaysShader::kHitKeysCapacity);
                hit_keys->SetName("HashGrid Hit Keys");
                // What each hit reads, and its own sample
                hit_values = builder.CreateBuffer<glm::vec2>(VisualizeWorldCacheRaysShader::kHitKeysCapacity);
                hit_values->SetName("HashGrid Hit Values");
                AddHashGridCacheShaderMacros(ini);
                ini.optional_macros.push_back("HIT_KEYS_CAPACITY=" + std::to_string(VisualizeWorldCacheRaysShader::kHitKeysCapacity));
            }
            auto ray_shader = RDGShaderLibrary::Get().GetShader<VisualizeWorldCacheRaysShader>(ini);
            auto ray_params = builder.Allocate<VisualizeWorldCacheRaysShader::Params>();
            ray_params->View = view->view_common_params_;
            auto RayUB = builder.Allocate<VisualizeWorldCacheShader::VisualizeWorldCacheUB>();
            RayUB->Mode = 20u + rays_mode;
            RayUB->MarkMiss = 0;
            RayUB->ErrorScale = 0;
            RayUB->Population = 0;
            ray_params->UB = RayUB;
            ray_params->G_Depth = view->g_buffer_->G_depth_.Raw();
            ray_params->RWDebugOutputTexture = view->debug_views_.visualize_world_cache_output_.Raw();
            auto scratch = batch.scratch.Raw();
            ray_params->UpdateRayCount = batch.count.Raw();
            ray_params->UpdateRayOrigin = batch.origin.Raw();
            ray_params->UpdateRayDirection = batch.direction.Raw();
            ray_params->UpdateRayState = batch.state.Raw();
            ray_params->UpdateRayRadiance = batch.radiance.Raw();
            ray_params->UpdateRayResult = batch.result.Raw();
            ray_params->HitShadingPointList = scratch->hit_shading_point_list.Raw();
            ray_params->HitShadingPointCount = scratch->hit_shading_point_allocator.Raw();
            ray_params->HitResolveBucketAndCellOffset = scratch->hit_resolve_bucket_and_cell_offset.Raw();
            ray_params->ShadingPointToLightRayIndex = scratch->shading_point_to_light_ray_index.Raw();
            ray_params->LightRayState = scratch->light_ray_state.Raw();
            ray_params->LightRayTransmittance = scratch->light_ray_transmittance.Raw();
            ray_params->LightRayContribution = scratch->light_ray_contribution.Raw();
            ray_params->LightRaySunRadiance = scratch->light_ray_sun_radiance.Raw();
            ray_params->RayStats = stats.Raw();
            ray_params->HitKeys = hit_keys.Raw();
            ray_params->HitValues = hit_values.Raw();
            FillParametersForHashGridCache(view, ray_params);
            ray_params->HashGrids_UB = HashGrids_UB;
            const uint32_t max_num_rays = static_cast<uint32_t>(batch.direction->GetAllocationSize() / sizeof(glm::vec3));
            auto cmd = Helpers::SpawnDispatchIndirectCommand1D(builder, scratch->hit_shading_point_allocator.Raw(), max_num_rays, 64);
            Helpers::AddComputeIndirectPass(builder, ray_shader, ray_params, cmd.Raw());
        }
        // The tiles of the cache: counted per level into "HashGrid Tile Stats" and listed, one
        // uint4 each, in "HashGrid Tile List". Both are exported by name. They need the statistics
        // of the cache (r.debug.world_cache.tile_stats), which also fill "HashGrid Tile Events".
        if (CVar_DebugWorldCacheTileStats.Get()) {
            auto tile_stats = builder.CreateBuffer<uint32_t>(512);
            tile_stats->SetName("HashGrid Tile Stats");
            Helpers::Clear(builder, tile_stats.Raw());
            // Two uint4 per active tile
            auto tile_list = builder.CreateBuffer<glm::uvec4>(2 * kHashGridMaxNumTiles);
            tile_list->SetName("HashGrid Tile List");
            // Reads the information of the tiles, which only this variant of the cache headers has
            auto ini = RDGShaderInitializationInfo {};
            ini.optional_macros.push_back(kHashGridTileInfoMacro);
            auto tile_shader = RDGShaderLibrary::Get().GetShader<VisualizeWorldCacheTilesShader>(ini);
            auto tile_params = builder.Allocate<VisualizeWorldCacheTilesShader::Params>();
            FillParametersForHashGridCache(view, tile_params);
            tile_params->HashGrids_UB = HashGrids_UB;
            tile_params->TileStats = tile_stats.Raw();
            tile_params->TileList = tile_list.Raw();
            auto tile_cmd = Helpers::SpawnDispatchIndirectCommand1D(builder, view->world_cache_->active_tile_count.Raw(),
                kHashGridMaxNumTiles, 64);
            Helpers::AddComputeIndirectPass(builder, tile_shader, tile_params, tile_cmd.Raw());
        }
    }
    // Visualize the actual raster LOD of each GigaVoxel pixel.
    if (IsGigaVoxelLODDebugViewEnabled()) {
        view->debug_views_.visualize_gigavoxel_lod_output_ = builder.CreateTexture2D(
            view->film_width_, view->film_height_, PixelFormatType::kR16G16B16A16_FLOAT,
            RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kShaderResource
            | RHITextureUsageFlagBits::kRenderTarget | RHITextureUsageFlagBits::kTransfer);
        view->debug_views_.visualize_gigavoxel_lod_output_->SetName("Debug Vis GigaVoxel LOD");
        const auto & data = ctx.giga_voxel_vc;
        if (data.d_lod_debug_rows) {
            auto shader = RDGShaderLibrary::Get().GetShader<VisualizeGigaVoxelLODShader>();
            auto params = builder.Allocate<VisualizeGigaVoxelLODShader::Params>();
            params->View = view->view_common_params_;
            auto UB = builder.Allocate<VisualizeGigaVoxelLODShader::VisualizeGigaVoxelLODUB>();
            UB->RowCount = static_cast<uint32_t>(data.lod_debug_rows.size());
            UB->ShowNodeBoundaries = CVar_DebugGigaVoxelLODBoundaries.Get() ? 1 : 0;
            UB->Padding = glm::uvec2 {0};
            params->UB = UB;
            params->G_Depth = view->g_buffer_->G_depth_.Raw();
            params->G_Visibility = view->g_buffer_->G_visibility_.Raw();
            params->GigaVoxelLODRows = data.d_lod_debug_rows.Raw();
            params->RWDebugOutputTexture = view->debug_views_.visualize_gigavoxel_lod_output_.Raw();
            Helpers::AddComputePass(builder, shader, params,
                DivideAndRoundUp(view->film_width_, 8), DivideAndRoundUp(view->film_height_, 8));
        } else {
            Helpers::Clear(builder, view->debug_views_.visualize_gigavoxel_lod_output_.Raw(),
                glm::vec4 {0, 0, 0, 1});
        }
    }
    // Visualize spatial positions
    {
        auto dbg_persistent = view->persistent_data_->debug_persistent_data_;
        if (view->debug_buffers_.visualize_spatial_positions && view->debug_buffers_.visualize_spatial_positions_count) {
            dbg_persistent->visualize_spatial_positions_ = view->debug_buffers_.visualize_spatial_positions;
            dbg_persistent->visualize_spatial_positions_->SetExport();
            dbg_persistent->visualize_spatial_positions_count_ = view->debug_buffers_.visualize_spatial_positions_count;
            dbg_persistent->visualize_spatial_positions_count_->SetExport();
        }
        view->debug_views_.visualize_spatial_positions_output_ = builder.CreateTexture2D(view->film_width_, view->film_height_,
            PixelFormatType::kR16G16B16A16_FLOAT,
            RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kShaderResource
            | RHITextureUsageFlagBits::kRenderTarget | RHITextureUsageFlagBits::kTransfer);
        view->debug_views_.visualize_spatial_positions_output_->SetName("Debug Vis Spatial Positions");
        // Copy radiance to debug output first
        Helpers::CopyTexture(builder, view->radiance_.Raw(), view->debug_views_.visualize_spatial_positions_output_.Raw());
        auto shader = RDGShaderLibrary::Get().GetShader<VisualizeSpatialPositionsShader>();
        auto params = builder.Allocate<VisualizeSpatialPositionsShader::Params>();
        params->View = view->view_common_params_;
        params->G_Depth = view->g_buffer_->G_depth_.Raw();
        params->SpatialPositionsCount = dbg_persistent->visualize_spatial_positions_count_.Raw();
        params->SpatialPositionsBuffer = dbg_persistent->visualize_spatial_positions_.Raw();
        params->RWDebugOutputTexture = view->debug_views_.visualize_spatial_positions_output_.Raw();
        params->PointEdgeSampler = RHI::Get().GetGlobalSamplers().point_edge;
        auto indirect_cmd = Helpers::SpawnDispatchIndirectCommand1D(
            builder, dbg_persistent->visualize_spatial_positions_count_.Raw(),
            view->debug_buffers_.visualize_spatial_positions_capacity_,
            VisualizeSpatialPositionsShader::kThreadGroupSize);
        Helpers::AddComputeIndirectPass<VisualizeSpatialPositionsShader>(
            builder, shader, params, indirect_cmd.Raw());
    }
    if (CVar_DebugViewMode.Get() == 0) {
        Helpers::CopyTexture(builder, view->debug_views_.visualize_ray_tracing_scene_output_.Raw(), view->debug_output_.Raw());
    } else if (CVar_DebugViewMode.Get() == 1) {
        Helpers::CopyTexture(builder, view->debug_views_.visualize_traced_rays_output_.Raw(), view->debug_output_.Raw());
    } else if (CVar_DebugViewMode.Get() == 2) {
        Helpers::CopyTexture(builder, view->debug_views_.visualize_world_cache_output_.Raw(), view->debug_output_.Raw());
    } else if (CVar_DebugViewMode.Get() == 3) {
        Helpers::CopyTexture(builder, view->debug_views_.visualize_gigavoxel_lod_output_.Raw(), view->debug_output_.Raw());
    } else if (CVar_DebugViewMode.Get() == 4) {
        Helpers::CopyTexture(builder, view->debug_views_.visualize_spatial_positions_output_.Raw(), view->debug_output_.Raw());
    } else if (CVar_DebugViewMode.Get() == 5 && view->cloud_lighting_) {
        // Cloud channel (r_cloud): RGB = cloud radiance, A = transmittance; the
        // r.cloud.debug.mode cvars rewrite the channel for density-field debugging.
        Helpers::CopyTexture(builder, view->cloud_lighting_->radiance_full.Raw(), view->debug_output_.Raw());
    }
}


MI_NAMESPACE_END