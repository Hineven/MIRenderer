/*
 * Created: 2025/9/25
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <cstring>

#include <rdg/rdg.h>
#include <rdg/rdg_shader.h>
#include <rdg/rdg_helper.h>
#include <renderer/mi_renderer.h>
#include <renderer/util/scan_sum.h>
#include <renderer/mi_resource_allocator.h>
#include <renderer/mi_scene.h>
#include <renderer/mi_texture.h>
#include <renderer/mi_buffer_heap.h>
#include <renderer/r_geometry_buffer.h>

#include "r_view_common.h"
#include "r_diffuse_indirect_lighting.h"

#include "r_light_structure.h"
#include "r_persistent.h"
#include "r_sky.h"
#include "r_world_radiance_cache.h"
#include "r_directional_light.h"
#include "r_sun_shadow_lighting.h"

MI_NAMESPACE_BEGIN
static CVar<float> CVar_ProbeSearchSize(
    "r.diffuse_indirect_lighting.probe_reprojection_search_size",
    "Size (in pixels) of the search region when reprojecting probes from the previous frame.",
    8.f
);

static CVar<bool> CVar_ScreenProbesRayImportanceSampling(
    "r.diffuse_indirect_lighting.screen_probes_ray_importance_sampling",
    "Whether to use importance sampling when generating probe update rays. If disabled, uniform hemisphere sampling will be used.",
    true
);

static CVar<bool> CVar_ScreenProbesRayFreezeSeed(
    "r.diffuse_indirect_lighting.screen_probes_ray_freeze_seed",
    "Whether to freeze the random seed for probe update rays. This is used for debugging only.",
    false
);

static CVar<bool> CVar_ResetDiffuseIndirectLighting(
    "r.diffuse_indirect_lighting.reset",
    "Reset the diffuse indirect lighting system. This will clear all cache and reinitialize.",
    false
);

bool IsDiffuseIndirectLightingResetRequested() {
    return CVar_ResetDiffuseIndirectLighting.Get();
}

// TODO this can introduce large artifacts when overflowing the total ray budget per frame
// It can cause ray over-allocation on certain probes, overflowing the ray budget, making some newly spawned probes
// to not being updated at all, ultimately leading to black spots in the lighting.
// Consider a better strategy or disable this option permanently.
static CVar<bool> CVar_AdaptiveProbeUpdateRayAllocation(
    "r.diffuse_indirect_lighting.adaptive_probe_update_ray_allocation",
    "Whether to adaptively allocate probe update rays based on the reprojection results. If disabled, a fixed number of rays will be used for all probes.",
    false
);

static CVar<bool> CVar_Debug_OutputProbeUpdateRays(
    "r.diffuse_indirect_lighting.debug.output_probe_update_rays",
    "Output the probe update rays for debugging purposes.",
    false
);

static CVar<bool> CVar_EnableSpatialProbeFiltering(
    "r.diffuse_indirect_lighting.enable_spatial_probe_filtering",
    "Enable spatial filtering of probes to reduce noise and make the primary cache converge faster.",
    true
);

static CVar<bool> CVar_NoEnvironmentLight(
    "r.diffuse_indirect_lighting.no_environment_light",
    "Disable the environment light when updating probes.",
    false
);

static CVar<glm::vec2> CVar_DebugProbeTile(
    "r.diffuse_indirect_lighting.debug.probe_tile",
    "Tile coords (in 8x8 probe tiles) of the screen probe whose update rays are dumped "
    "when r.diffuse_indirect_lighting.debug.output_probe_update_rays is enabled. "
    "Negative disables the dump.",
    glm::vec2{-1.0f}
);
// The sun of the hit points leaves the light sampling and goes through the shadow maps, like the
// sun of the surfaces. Off: the sun is a candidate of the light sampling again.
static CVar<bool> CVar_SunThroughShadowMapsForHits(
    "r.diffuse_indirect_lighting.sun_through_shadow_maps",
    "Evaluate the sun at the hits of GI through the shadow maps instead of the light sampling.",
    true
);
// The light march of the hits through the clipmap (SunShadow_LightMarchVisibility): the samples
// of a march, the step in texels of the clipmap level and its growth with the distance travelled.
static CVar<int> CVar_SunMarchStepsForHits(
    "r.diffuse_indirect_lighting.sun_march_steps",
    "Samples of the light march that tests the sun at the hits of GI against the shadow maps.",
    8
);
static CVar<float> CVar_SunMarchStepTexelsForHits(
    "r.diffuse_indirect_lighting.sun_march_step_texels",
    "Smallest step of the light march of the hits, in texels of the clipmap level of the sample.",
    8.0f
);
static CVar<float> CVar_SunMarchStepGrowthForHits(
    "r.diffuse_indirect_lighting.sun_march_step_growth",
    "Growth of the step of the light march of the hits with the distance travelled.",
    2.0f
);

static CVar<bool> CVar_NoSecondaryRadianceForWorldRadianceCache(
    "r.diffuse_indirect_lighting.no_secondary_radiance_for_cache",
    "Shutdown bounce 2+ radiance for the world cache.",
    false
);

struct DiffuseIndirectLightingUB {
    uint32_t MaxNumUpdateRays;
    uint32_t HeaderTileDimension;
    glm::uvec2 TileDimensions;

    glm::vec2 InvTileDimensions;
    uint32_t  TileCount;
    uint32_t  ResetCache;

    float ProbeReprojectionSearchSize;
    uint32_t  MaxProbesToSpawnPerFrame;
    glm::vec2 InvProbeAtlasDimensions;

    uint32_t FrameIndex;
    uint32_t ProbeUpdateRaysNoImportanceSampling;
    uint32_t ProbeHeaderIndexMipLevelCount;
    uint32_t ProbeUpdateRaySampleSeed;

    uint32_t ProbeUpdateRaysNoAdaptiveAllocation;
    uint32_t ProbeSpawnSubTileJitterSeed;
    uint32_t TileProbeSpawnSeed;
    uint32_t EnableSpatialProbeFiltering;

    uint32_t NoEnvironmentLight;
    float GRF_EmitterIntensityScale;
    glm::uvec2 DebugProbeTile; // was Padding

    uint32_t DebugProbeTileEnabled;
    // The sun of the hits goes through the shadow maps and is not a candidate of the light sampling
    // (the path of the surface sun lighting). The light march that tests it:
    // SunShadow_LightMarchVisibility.
    uint32_t SunThroughShadowMaps;
    uint32_t SunMarchSteps;
    float    SunMarchStepTexels;
    float    SunMarchStepGrowth;
    uint32_t NoSecondaryRadianceForWorldRadianceCache;
};

BEGIN_SHADER_PARAMETERS(DiffuseIndirectLightingParams)
    SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
    SHADER_UNIFORM_BUFFER(DirectionalLightUniform, DirectionalLight_UB)

    SHADER_RESOURCE_PARAMETER(Texture2D, PreviousScreenProbeRadianceDepthTexture)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWScreenProbeRadianceDepthTexture)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWScreenProbeVerticalFilteredRadianceDepthTexture)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWScreenProbeFilteredRadianceDepthTexture)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWScreenProbeIrradianceTexture)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWScreenProbeSHCoefficientsRTexture)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWScreenProbeSHCoefficientsGTexture)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWScreenProbeSHCoefficientsBTexture)

    SHADER_RESOURCE_PARAMETER(Texture2D, PreviousShadedDiffuseRadianceWithoutEmission)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWTileScreenProbeCacheIndexListBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWTileScreenProbeCacheIndexListLengthsBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWTileScreenProbeCacheIndexListOffsetsBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWTileScreenProbeCacheIndexListAllocator)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeCacheIndexReprojectionEntryBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeCacheIndexReprojectionCount)

    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWScreenProbeReconstructedRadianceDepthTexture)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeSpawnCacheMatchesBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeCacheMRUQueueBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeCacheUpdatedMRUQueueBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeCacheToMRUQueueIndexBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeCacheMRUFlagBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeCacheMRUFlagPrefixSumBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeCacheMRUQueueEntryAllocator)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeCacheDataBuffer)

    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWScreenProbeCacheRadianceDepthTexture)
    SHADER_RESOURCE_PARAMETER(Texture2D, PreviousTileScreenProbeHeaderTexture)
    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWTileScreenProbeHeaderTexture)
    SHADER_RESOURCE_PARAMETER(Texture2D, TileScreenProbeHeaderTexture)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWReprojectionFailTileCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWReprojectionFailTileListBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeSpawnCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeSpawnListBuffer)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayOffsetsBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayCountsBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayDirectionBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayStateBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayOriginScreenCoordsBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayOriginBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayAllocator)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayResultBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayRadianceBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayInvPdfBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayHitResolveBucketAndCellOffsetBuffer)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayHitShadingPointAllocator)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayHitShadingPointListBuffer)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWShadePointTransmittanceRayAllocator)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWShadePointTransmittanceRayDirectionBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWShadePointTransmittanceRayOriginBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWShadePointTransmittanceRayStateBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWShadePointTransmittanceRayTMaxBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, ShadePointTransmittanceRayTransmittanceBuffer)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWShadePointTransmittanceRaySampledLightIndexBuffer)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWShadePointTransmittanceRayContributionBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWShadePointToTransmittanceRayIndexBuffer)

    SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
    SHADER_RESOURCE_PARAMETER(Texture2D, G_Normal)
    SHADER_RESOURCE_PARAMETER(Texture2D, G_GeometryNormal)
    // GI works in the render space: positions are relative to the render origin
    SHADER_RESOURCE_PARAMETER(Texture2D, G_RenderPosition)
    SHADER_RESOURCE_PARAMETER(TextureCube, EnvironmentMap)
    SHADER_RESOURCE_PARAMETER(Texture2D, PreviousDepthTexture)
    SHADER_RESOURCE_PARAMETER(Texture2D, PreviousNormalTexture)

    SHADER_RESOURCE_PARAMETER(RWTexture2D, RWDiffuseIndirectLightingTexture)

    SHADER_UNIFORM_BUFFER(DiffuseIndirectLightingUB, UB)
    SHADER_UNIFORM_BUFFER(DebugCommonShaderParameters, Debug)

    // Hash grid
    // Tile allocator
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_FreeTileCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_FreeTileListBuffer)
    // Hash table for tiles
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_BucketHashBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_BucketTileIndexBuffer) // Store indices of tiles in the bucket
    // Tile properties
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileTimestampBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileBucketHashBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileLevelBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileInfoBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileEventBuffer)
    // Cell values (radiance) cached in hash grids
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_CellValueBuffer) // 2 elements per cell
    // This is quantilized and atomic accumulated, and only contains mip0 cells
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateCellValueXBuffer) // 4 elements per cell
    // A list of tiles that should be updated this frame
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateTileCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateTileListBuffer)
    // A list of active tile indices
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_ActiveTileCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_ActiveTileListBuffer)

    SHADER_UNIFORM_BUFFER(HashGridWorldCacheUB, HashGrids_UB)

    // Light grid
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, LightGrid_RWActiveGridFlagBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, LightGrid_RWListMeshLightInstanceElementIndexBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, LightGrid_RWGridLightListOffsetBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, LightGrid_RWGridLightListCdfBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, LightGrid_RWGridLightListLengthBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, LightGrid_RWEnvironmentVisibilityHistoryBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, LightGrid_RWBloomFilterBuffer)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, LightGrid_RWNextBloomFilterBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, LightGrid_RWNextEnvironmentVisibilityBuffer)

    SHADER_UNIFORM_BUFFER(LightStructureUB, LightStructure_UB)

    // Geometry & Material & Lighting
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableTransformBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableWorldBaseBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, MaterialHeaderBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, StaticMeshHeaderBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, GeometryHeaderBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, StaticMeshDescriptionBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, VertexBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, IndexBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, LCH_MeshLightTriangleBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, LCH_MeshLightClusterNodeBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, LCH_MeshLightBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, LCH_MeshLightInstanceBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, LCH_MeshLightInstanceClusterHeaderBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, LCH_MeshLightInstanceClusterNodeBuffer)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, LCH_MeshLightInstanceTriangleBuffer)

    // Samplers
    SHADER_RESOURCE_PARAMETER(SamplerState, PointEdgeSampler)
    SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)


    // Debugging
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWDebugTracedRaysCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWDebugTracedRayOrigins)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWDebugTracedRayDirections)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWDebugTracedRayStates)

    // The sun of the hits through the shadow maps: the parameters of the queries of the frame,
    // the clipmap and the counters of the light marches (FillSunShadowParametersForHitShading)
    SHADER_UNIFORM_BUFFER(SunShadowLightingShaderParameters, SunShadow_UB)
    SHADER_RESOURCE_PARAMETER(Texture2DArray, SunShadowDepthArray)
    SHADER_RESOURCE_PARAMETER(StructuredBuffer, SunShadowLevels)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWSunShadowStats)
    // The sun radiance of each hit shading point (FP16x4)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWShadePointSunRadianceBuffer)

END_SHADER_PARAMETERS()

IMPLEMENT_SHADER_PARAMETERS(DiffuseIndirectLightingParams)

// Resources for the additional diffuse visibility bounce.
BEGIN_SHADER_PARAMETERS(SecondaryHitIndirectLightingParams)
    SHADER_UNIFORM_BUFFER(DiffuseIndirectLightingUB, UB)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayOriginBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayDirectionBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayStateBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayResultBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayRadianceBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayHitShadingPointAllocator)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayHitShadingPointListBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWScreenProbeUpdateRayHitResolveBucketAndCellOffsetBuffer)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWIndirectUpdateRayOriginBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWIndirectUpdateRayDirectionBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWIndirectUpdateRayStateBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWIndirectUpdateRayResultBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, RWIndirectUpdateRayRadianceBuffer)

    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_BucketTileIndexBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_TileTimestampBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateCellValueXBuffer)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateTileCount)
    SHADER_RESOURCE_PARAMETER(RWStructuredBuffer, HashGrids_UpdateTileListBuffer)
    SHADER_UNIFORM_BUFFER(HashGridWorldCacheUB, HashGrids_UB)
END_SHADER_PARAMETERS()

IMPLEMENT_SHADER_PARAMETERS(SecondaryHitIndirectLightingParams)

namespace DiffuseIndirectLightingShaders {
    class DiffuseIndirectLightingShader : public RDGShader {
    public:
        constexpr static uint32_t kTileSize = 8;
        static std::vector<std::string> GetShaderDefaultMacros() {
            return {
                "WAVE_SIZE=" + std::to_string(RHI::Get().GetDeviceProperties().wave_size),
                "TILE_SIZE=" + std::to_string(kTileSize)
            };
        }
        static std::vector<std::string> GetShaderOptionalMacros() {
            return GetLightStructureShaderMacros();
        }
        using RDGShader::RDGShader;
    };

    class ClearCountersShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ClearCountersShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "ClearCounters");

    class ClearTileScreenProbeCacheIndexListLengthsShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ClearTileScreenProbeCacheIndexListLengthsShader,
        "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "ClearTileScreenProbeCacheIndexListLengths");

    class InitializeScreenProbeCacheShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(InitializeScreenProbeCacheShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "InitializeScreenProbeCache");

    class ReprojectScreenProbesShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ReprojectScreenProbesShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "ReprojectScreenProbes");

    class ReprojectCachedProbesShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ReprojectCachedProbesShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "ReprojectCachedProbes");

    class AllocateTileCachedScreenProbeListsShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(AllocateTileCachedScreenProbeListsShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "AllocateTileCachedScreenProbeLists");

    class ScatterReprojectedCachedProbesToTileListShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ScatterReprojectedCachedProbesToTileListShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "ScatterReprojectedCachedProbesToTileList");

    class SpawnScreenProbesShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(SpawnScreenProbesShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "SpawnScreenProbes");

    class SubstituteScreenProbesShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(SubstituteScreenProbesShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "SubstituteScreenProbes");

    class UpdateScreenProbeSpawnCountShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(UpdateScreenProbeSpawnCountShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "UpdateScreenProbeSpawnCount");

    class ReconstructRadiance_SampleSpawnScreenProbeUpdateRays_LocateCacheEntries_Shader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(
        ReconstructRadiance_SampleSpawnScreenProbeUpdateRays_LocateCacheEntries_Shader,
        "mi/renderer/shaders/DiffuseIndirectLighting.hlsl",
        "ReconstructRadiance_SampleSpawnScreenProbeUpdateRays_LocateCacheEntries");

    class ClipUpdateRayCountShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ClipUpdateRayCountShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "ClipUpdateRayCount");


    // Trace update rayus...

    class ResolveHitLightingFromScreenHistoryAndSpecialEmitterShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ResolveHitLightingFromScreenHistoryAndSpecialEmitterShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "ResolveHitLightingFromScreenHistoryAndSpecialEmitter");

    class SampleLightRaysForUpdateRayHitsShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(SampleLightRaysForUpdateRayHitsShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "SampleLightRaysForUpdateRayHits");

    // Trace light rays ... (stochastic transmittance rays)

    class ResolveUpdateRayHitsDirectLightingFromTraceResultShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ResolveUpdateRayHitsDirectLightingFromTraceResultShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "ResolveUpdateRayHitsDirectLightingFromTraceResult");

    // Hash grid update ...

    class ResolveProbeUpdateRayRadianceFromCellsShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ResolveProbeUpdateRayRadianceFromCellsShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "ResolveProbeUpdateRayRadianceFromCells");

    class SampleIndirectRaysForUpdateRayHitsShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(SecondaryHitIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(SampleIndirectRaysForUpdateRayHitsShader,
        "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "SampleIndirectRaysForUpdateRayHits");

    class LocateIndirectUpdateRayHitsInWorldCacheShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(LocateIndirectUpdateRayHitsInWorldCacheShader,
        "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "LocateIndirectUpdateRayHitsInWorldCache");

    class AccumulateIndirectUpdateRayHitsShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(SecondaryHitIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(AccumulateIndirectUpdateRayHitsShader,
        "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "AccumulateIndirectUpdateRayHits");

    class UpdateScreenProbesAndCacheShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
        static std::vector<std::string> GetShaderOptionalMacros() {
            auto macros = DiffuseIndirectLightingShader::GetShaderOptionalMacros();
            macros.push_back("DEBUG_OUTPUT_TRACED_RAY");
            return macros;
        }
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(UpdateScreenProbesAndCacheShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "UpdateScreenProbesAndCache");

    class FilterScreenProbesShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
        static std::vector<std::string> GetShaderOptionalMacros() {
            auto macros = DiffuseIndirectLightingShader::GetShaderOptionalMacros();
            macros.push_back("FIRST_PASS_VERTICAL_FILTER_DIRECTION");
            return macros;
        }
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(FilterScreenProbesShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "FilterScreenProbes");

    class WriteBackFilteredScreenProbesShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(WriteBackFilteredScreenProbesShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "WriteBackFilteredScreenProbes");

    class UpdateScreenProbeCacheMRUQueueShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(UpdateScreenProbeCacheMRUQueueShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "UpdateScreenProbeCacheMRUQueue");


    class MakeTileScreenProbeHeaderIndexShader : public RDGShader {
    public:
        BEGIN_SHADER_PARAMETERS(Params)
            SHADER_RESOURCE_PARAMETER(RWTexture2D, RWInTileScreenProbeHeaderTexture)
            SHADER_RESOURCE_PARAMETER(RWTexture2D, RWOutTileScreenProbeHeaderTexture)
        END_SHADER_PARAMETERS()
        RDG_SHADER_USE_PARAMETERS(Params)
        DECLARE_SHADER()
    };

    IMPLEMENT_RDG_COMPUTE_SHADER(MakeTileScreenProbeHeaderIndexShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "MakeTileScreenProbeHeaderIndex");

    class ComputeScreenProbeSHCoefficientsShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ComputeScreenProbeSHCoefficientsShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "ComputeScreenProbeSHCoefficients");

    class ComputeDiffuseIndirectLightingShader : public DiffuseIndirectLightingShader {
    public:
        RDG_SHADER_USE_PARAMETERS(DiffuseIndirectLightingParams)
        DECLARE_SHADER(DiffuseIndirectLightingShader)
    };

    IMPLEMENT_RDG_COMPUTE_SHADER_SHADER_SHARED_PARAMETER(ComputeDiffuseIndirectLightingShader, "mi/renderer/shaders/DiffuseIndirectLighting.hlsl", "ComputeDiffuseIndirectLighting");
}

using namespace DiffuseIndirectLightingShaders;

static glm::uvec2 GetTileDimensions(RendererView * view) {
    return glm::uvec2(
        DivideAndRoundUp(view->film_width_, DiffuseIndirectLightingShader::kTileSize),
        DivideAndRoundUp(view->film_height_, DiffuseIndirectLightingShader::kTileSize)
    );
}

static uint32_t GetTileIndexMipLevels(glm::uvec2 tile_dimensions) {
    uint32_t tile_index_mip_levels = 0;
    while ((1u << tile_index_mip_levels) < std::max(tile_dimensions.x, tile_dimensions.y))
        tile_index_mip_levels++;
    return tile_index_mip_levels;
}

// Binds what the hit shading kernels need for the sun through the shadow maps: the parameters of
// the queries of the frame, the clipmap and, when stats_name is set, a buffer of counters for the
// marches of the batch. The uniform buffer of the parameters and the flag of the diffuse indirect
// lighting uniform buffer are always set: the sun stays a candidate of the light sampling when it
// does not go through the shadow maps in the frame.
static void FillSunShadowParametersForHitShading (
    RendererView * view, RenderGraphBuilder & builder, DiffuseIndirectLightingParams * params,
    RDGBuffer * sun_shadow_levels, const char * stats_name
) {
    auto sun_shadow_ub = builder.Allocate<SunShadowLightingShaderParameters>();
    FillSunShadowQueryUniformBuffer(view, sun_shadow_ub);
    params->SunShadow_UB = sun_shadow_ub;
    params->SunShadowDepthArray = nullptr;
    params->SunShadowLevels = nullptr;
    params->RWSunShadowStats = nullptr;
    params->UB->SunThroughShadowMaps = 0;
    params->UB->SunMarchSteps = (uint32_t)std::max(CVar_SunMarchStepsForHits.Get(), 0);
    params->UB->SunMarchStepTexels = CVar_SunMarchStepTexelsForHits.Get();
    params->UB->SunMarchStepGrowth = CVar_SunMarchStepGrowthForHits.Get();
    // A batch without the hit shading kernels (resolved from the world cache only) binds no more
    if (!stats_name || !CVar_SunThroughShadowMapsForHits.Get() || !sun_shadow_levels
        || !IsSunThroughShadowMaps(view)) return;
    params->SunShadowDepthArray = view->persistent_data_->sun_shadow_clipmap_->GetDepthArray();
    params->SunShadowLevels = sun_shadow_levels;
    auto stats = builder.CreateBuffer<uint32_t>(SUN_SHADOW_STATS_COUNT);
    stats->SetName(stats_name);
    stats->SetExport();
    Helpers::Clear(builder, stats.Raw(), 0);
    params->RWSunShadowStats = stats.Raw();
    params->UB->SunThroughShadowMaps = 1;
}

void DiffuseIndirectLightingData::Allocate(RenderGraphBuilder &builder, RendererView * view) {
    auto tile_dimensions = GetTileDimensions(view);
    auto atlas_dimensions = tile_dimensions * DiffuseIndirectLightingShader::kTileSize;
    screen_probe_radiance_depth = builder.CreateTexture2D(
        atlas_dimensions, PixelFormatType::kR16G16B16A16_FLOAT
    );
    screen_probe_radiance_depth->SetName("ScreenProbeRadianceDepth");
    auto num_tiles = tile_dimensions.x * tile_dimensions.y;
    screen_probe_cache_updated_mru_queue_buffer = builder.CreateBuffer<uint32_t>(num_tiles);
    screen_probe_cache_updated_mru_queue_buffer->SetName("ScreenProbeCacheUpdatedMRUQueue");
    auto tile_index_mip_levels = GetTileIndexMipLevels(tile_dimensions);
    tile_screen_probe_header_texture = builder.CreateTexture2D(
        1 << tile_index_mip_levels, 1 << tile_index_mip_levels, PixelFormatType::kR32_UINT,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess,
        tile_index_mip_levels
    );
    tile_screen_probe_header_texture->SetName("TileScreenProbeHeader");
    radiance = builder.CreateTexture2D(
        view->film_width_, view->film_height_, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kShaderResource
        | RHITextureUsageFlagBits::kTransfer
    );
    radiance->SetName("DiffuseIndirectLightingRadiance");
}

bool DiffuseIndirectLightingPersistentData::MakeSureExists(RenderGraphBuilder & builder, glm::uvec2 tile_dimensions, uint32_t header_tile_dimension) {
    bool flag = true;
    auto atlas_dimensions = tile_dimensions * DiffuseIndirectLightingShader::kTileSize;

    if (!ScreenProbeRadianceDepthTexture) {
        ScreenProbeRadianceDepthTexture = builder.CreateTexture2D(
            atlas_dimensions.x, atlas_dimensions.y, PixelFormatType::kR16G16B16A16_FLOAT
        );
        ScreenProbeRadianceDepthTexture->SetName("ScreenProbeRadianceDepth");
        ScreenProbeRadianceDepthTexture->SetExport();
        flag = false;
    }
    if (!ScreenProbeCacheData) {
        ScreenProbeCacheData = builder.CreateBuffer(
            RHIBufferUsageFlagBits::kStorage,
            atlas_dimensions.x * atlas_dimensions.y * sizeof(uint32_t) * 4
        );
        ScreenProbeCacheData->SetName("ScreenProbeCacheData");
        ScreenProbeCacheData->SetExport();
        flag = false;
    }
    if (!ScreenProbeCacheRadianceDepthTexture) {
        ScreenProbeCacheRadianceDepthTexture = builder.CreateTexture2D(
            atlas_dimensions.x, atlas_dimensions.y, PixelFormatType::kR16G16B16A16_FLOAT
        );
        ScreenProbeCacheRadianceDepthTexture->SetName("ScreenProbeCacheRadianceDepth");
        ScreenProbeCacheRadianceDepthTexture->SetExport();
        flag = false;
    }
    if (!ScreenProbeCacheMRUQueueBuffer) {
        ScreenProbeCacheMRUQueueBuffer = builder.CreateBuffer(
            RHIBufferUsageFlagBits::kStorage,
            atlas_dimensions.x * atlas_dimensions.y * sizeof(uint32_t)
        );
        ScreenProbeCacheMRUQueueBuffer->SetName("ScreenProbeCacheMRUQueue");
        ScreenProbeCacheMRUQueueBuffer->SetExport();
        flag = false;
    }
    if (!TileScreenProbeHeaderTexture) {
        TileScreenProbeHeaderTexture = builder.CreateTexture2D(
            header_tile_dimension, header_tile_dimension, PixelFormatType::kR32_UINT
        );
        TileScreenProbeHeaderTexture->SetName("TileScreenProbeHeader");
        TileScreenProbeHeaderTexture->SetExport();
        flag = false;
    }
    if (!ScreenProbeCacheMRUFlagBuffer) {
        ScreenProbeCacheMRUFlagBuffer = builder.CreateBuffer(
            RHIBufferUsageFlagBits::kStorage,
            tile_dimensions.x * tile_dimensions.y * sizeof(uint32_t)
        );
        ScreenProbeCacheMRUFlagBuffer->SetName("ScreenProbeCacheMRUFlag");
        ScreenProbeCacheMRUFlagBuffer->SetExport();
        flag = false;
    }
    return flag;
}

void DiffuseIndirectLightingPersistentData::FinalUpdate(RendererView *view) {
    // Update persistent data
    if (view->diffuse_indirect_lighting_) {
        ScreenProbeRadianceDepthTexture = view->diffuse_indirect_lighting_->screen_probe_radiance_depth;
        ScreenProbeRadianceDepthTexture->SetExport();
        ScreenProbeCacheMRUQueueBuffer = view->diffuse_indirect_lighting_->screen_probe_cache_updated_mru_queue_buffer;
        ScreenProbeCacheMRUQueueBuffer->SetExport();
        TileScreenProbeHeaderTexture = view->diffuse_indirect_lighting_->tile_screen_probe_header_texture;
        TileScreenProbeHeaderTexture->SetExport();
    }
}

static RDGShaderInitializationInfo GetDiffuseIndirectLightingShaderInitializationInfo() {
    auto ini = RDGShaderInitializationInfo {};
    ini.optional_macros = GetLightStructureShaderMacros();
    return ini;
}

void Renderer::Render_UpdateDiffuseIndirectLighting(RendererView * view, RenderGraphBuilder & builder) {
    RDGSectionGuard section(builder, "Render_UpdateDiffuseIndirectLighting");

    auto ini = GetDiffuseIndirectLightingShaderInitializationInfo();
    ini.optional_macros = GetLightStructureShaderMacros();
    auto & lib = RDGShaderLibrary::Get();

    if (!view->persistent_data_->diffuse_indirect_lighting_persistent_data_) {
        view->persistent_data_->diffuse_indirect_lighting_persistent_data_ = new DiffuseIndirectLightingPersistentData();
    }
    bool need_reset = false;
    mi_check(view->film_width_ % DiffuseIndirectLightingShader::kTileSize == 0, "View width not a multiple of tile size");
    mi_check(view->film_height_ % DiffuseIndirectLightingShader::kTileSize == 0, "View height not a multiple of tile size");
    auto tile_dimensions = GetTileDimensions(view);
    auto tile_index_mip_levels = GetTileIndexMipLevels(tile_dimensions);

    uint32_t header_tile_dimension = 1 << tile_index_mip_levels;

    if (!view->persistent_data_->diffuse_indirect_lighting_persistent_data_
        ->MakeSureExists(builder, tile_dimensions, header_tile_dimension))
        need_reset = true;
    need_reset |= CVar_ResetDiffuseIndirectLighting.Get();

    auto atlas_dimensions = tile_dimensions * DiffuseIndirectLightingShader::kTileSize;
    auto screen_probe_vertical_filtered_radiance_depth = builder.CreateTexture2D(
        atlas_dimensions, PixelFormatType::kR16G16B16A16_FLOAT
    );
    auto screen_probe_filtered_radiance_depth = builder.CreateTexture2D(
        atlas_dimensions, PixelFormatType::kR16G16B16A16_FLOAT
    );
    auto sh_coeff_atlas_dimensions = glm::uvec2{tile_dimensions.x * 2, tile_dimensions.y};
    auto screen_probe_irradiance = builder.CreateTexture2D(
        tile_dimensions, PixelFormatType::kR16G16B16A16_FLOAT
    );
    auto screen_probe_sh_coefficients_r = builder.CreateTexture2D(
        sh_coeff_atlas_dimensions, PixelFormatType::kR16G16B16A16_FLOAT
    );
    auto screen_probe_sh_coefficients_g = builder.CreateTexture2D(
        sh_coeff_atlas_dimensions, PixelFormatType::kR16G16B16A16_FLOAT
    );
    auto screen_probe_sh_coefficients_b = builder.CreateTexture2D(
        sh_coeff_atlas_dimensions, PixelFormatType::kR16G16B16A16_FLOAT
    );

    auto num_tiles = tile_dimensions.x * tile_dimensions.y;
    auto tile_screen_probe_cache_index_list_buffer = builder.CreateBuffer<uint32_t>(num_tiles);
    auto tile_screen_probe_cache_index_list_lengths_buffer = builder.CreateBuffer<uint32_t>(num_tiles);
    auto tile_screen_probe_cache_index_list_offsets_buffer = builder.CreateBuffer<uint32_t>(num_tiles);
    auto tile_screen_probe_cache_index_list_allocator = builder.CreateBuffer<uint32_t>();

    auto screen_probe_cache_index_reprojection_entry_buffer = builder.CreateBuffer<glm::uvec4>(num_tiles);
    auto screen_probe_cache_index_reprojection_count = builder.CreateBuffer<uint32_t>();

    auto screen_probe_reconstructed_radiance_depth_texture = builder.CreateTexture2D(
        atlas_dimensions, PixelFormatType::kR16G16B16A16_FLOAT
    );

    auto screen_probe_spawn_cache_matches_buffer = builder.CreateBuffer<glm::uvec2>(num_tiles);
    auto screen_probe_cache_to_mru_queue_index_buffer = builder.CreateBuffer<uint32_t>(num_tiles);
    auto screen_probe_cache_mru_flag_prefix_sum_buffer = builder.CreateBuffer<uint32_t>(num_tiles);
    auto screen_probe_cache_mru_queue_entry_allocator = builder.CreateBuffer<uint32_t>();

    auto reprojection_fail_tile_count = builder.CreateBuffer<uint32_t>();
    auto reprojection_fail_tile_list_buffer = builder.CreateBuffer<uint32_t>(num_tiles);
    auto screen_probe_spawn_count = builder.CreateBuffer<uint32_t>();
    auto screen_probe_spawn_list_buffer = builder.CreateBuffer<uint32_t>(num_tiles);

    auto screen_probe_update_ray_offsets_buffer = builder.CreateBuffer<uint32_t>(num_tiles);
    auto screen_probe_update_ray_counts_buffer = builder.CreateBuffer<uint32_t>(num_tiles);

    // Wave size is the default thread group size in almost all shaders.
    uint32_t wave_size = RHI::Get().GetDeviceProperties().wave_size;
    uint32_t max_num_update_rays = num_tiles * 64; // Theoretically this can be configured
    mi_check(max_num_update_rays % wave_size == 0, "Must be a multiple of wave_size");
    
    // Add validation to prevent excessive memory allocation
    const uint32_t kMaxUpdateRays = 128 * 128 * 128; // Reasonable upper limit
    max_num_update_rays = std::min(max_num_update_rays, kMaxUpdateRays);

    auto screen_probe_update_ray_direction_buffer = builder.CreateBuffer<glm::vec3>(max_num_update_rays);
    auto screen_probe_update_ray_state_buffer = builder.CreateBuffer<uint32_t>(max_num_update_rays);
    auto screen_probe_update_ray_origin_screen_coords_buffer = builder.CreateBuffer<uint32_t>(max_num_update_rays);
    auto screen_probe_update_ray_origin_buffer = builder.CreateBuffer<float>(max_num_update_rays * 3);
    auto screen_probe_update_ray_allocator = builder.CreateBuffer<uint32_t>();

    auto screen_probe_update_ray_result_buffer = builder.CreateBuffer<glm::uvec2>(max_num_update_rays);
    auto screen_probe_update_ray_radiance_buffer = builder.CreateBuffer<glm::uvec2>(max_num_update_rays);
    auto screen_probe_update_ray_inv_pdf_buffer = builder.CreateBuffer<float>(max_num_update_rays);
    auto screen_probe_update_ray_hit_resolve_bucket_and_cell_offset_buffer = builder.CreateBuffer<uint32_t>(max_num_update_rays);

    auto screen_probe_update_ray_hit_shading_point_allocator = builder.CreateBuffer<uint32_t>();
    auto screen_probe_update_ray_hit_shading_point_list_buffer = builder.CreateBuffer<uint32_t>(max_num_update_rays);

    auto shade_point_transmittance_ray_allocator = builder.CreateBuffer<uint32_t>();
    auto shade_point_transmittance_ray_direction = builder.CreateBuffer<glm::vec3>(max_num_update_rays);
    auto shade_point_transmittance_ray_origin = builder.CreateBuffer<glm::vec3>(max_num_update_rays);
    auto shade_point_transmittance_ray_state = builder.CreateBuffer<uint32_t>(max_num_update_rays);
    auto shade_point_transmittance_ray_tmax = builder.CreateBuffer<float>(max_num_update_rays);
    auto shade_point_transmittance_ray_transmittance = builder.CreateBuffer<float>(max_num_update_rays);
    auto shade_point_transmittance_ray_sampled_light_index = builder.CreateBuffer<uint32_t>(max_num_update_rays);

    auto shade_point_transmittance_ray_contribution = builder.CreateBuffer<glm::uvec2>(max_num_update_rays);
    auto shade_point_sun_radiance = builder.CreateBuffer<glm::uvec2>(max_num_update_rays);
    auto shade_point_to_transmittance_ray_index = builder.CreateBuffer<uint32_t>(max_num_update_rays);

    // The seed of the light sampling at the hits of the update rays
    const uint32_t update_ray_sample_seed =
        CVar_ScreenProbesRayFreezeSeed.Get() ? 0 : (view->persistent_data_->frame_index_ + 7198272u);
    {
        // The batch of the update rays: the shared hit shading passes shade its hits through the
        // scratch, and the world cache debug view (r.debug.view_mode 2) reads both.
        auto scratch = new SecondaryHitResolveScratch();
        scratch->hit_shading_point_allocator = screen_probe_update_ray_hit_shading_point_allocator;
        scratch->hit_shading_point_list = screen_probe_update_ray_hit_shading_point_list_buffer;
        scratch->hit_resolve_bucket_and_cell_offset = screen_probe_update_ray_hit_resolve_bucket_and_cell_offset_buffer;
        scratch->light_ray_allocator = shade_point_transmittance_ray_allocator;
        scratch->light_ray_direction = shade_point_transmittance_ray_direction;
        scratch->light_ray_origin = shade_point_transmittance_ray_origin;
        scratch->light_ray_state = shade_point_transmittance_ray_state;
        scratch->light_ray_tmax = shade_point_transmittance_ray_tmax;
        scratch->light_ray_transmittance = shade_point_transmittance_ray_transmittance;
        scratch->light_ray_sampled_light_index = shade_point_transmittance_ray_sampled_light_index;
        scratch->light_ray_contribution = shade_point_transmittance_ray_contribution;
        scratch->light_ray_sun_radiance = shade_point_sun_radiance;
        scratch->shading_point_to_light_ray_index = shade_point_to_transmittance_ray_index;
        auto & batch = view->diffuse_indirect_lighting_->update_ray_batch;
        batch.scratch = scratch;
        batch.sample_seed = update_ray_sample_seed;
        batch.sun_shadow_stats_name = "DiffuseIndirectSunShadowStats";
        batch.debug_name = "Diffuse";
        batch.count = screen_probe_update_ray_allocator;
        batch.origin = screen_probe_update_ray_origin_buffer;
        batch.direction = screen_probe_update_ray_direction_buffer;
        batch.state = screen_probe_update_ray_state_buffer;
        batch.origin_screen_coords = screen_probe_update_ray_origin_screen_coords_buffer;
        batch.result = screen_probe_update_ray_result_buffer;
        batch.radiance = screen_probe_update_ray_radiance_buffer;
    }

    auto params = builder.Allocate<DiffuseIndirectLightingParams>();
    {
        params->View = view->view_common_params_;
        params->PreviousScreenProbeRadianceDepthTexture =
            view->persistent_data_->diffuse_indirect_lighting_persistent_data_->ScreenProbeRadianceDepthTexture.Raw();
        params->RWScreenProbeRadianceDepthTexture =
            view->diffuse_indirect_lighting_->screen_probe_radiance_depth.Raw();
        params->RWScreenProbeVerticalFilteredRadianceDepthTexture =
            screen_probe_vertical_filtered_radiance_depth.Raw();
        params->RWScreenProbeFilteredRadianceDepthTexture =
            screen_probe_filtered_radiance_depth.Raw();
        params->RWScreenProbeIrradianceTexture =
            screen_probe_irradiance.Raw();
        params->RWScreenProbeSHCoefficientsRTexture =
            screen_probe_sh_coefficients_r.Raw();
        params->RWScreenProbeSHCoefficientsGTexture =
            screen_probe_sh_coefficients_g.Raw();
        params->RWScreenProbeSHCoefficientsBTexture =
            screen_probe_sh_coefficients_b.Raw();

        params->PreviousShadedDiffuseRadianceWithoutEmission =
            view->persistent_data_->prev_shaded_radiance_no_emission_.Raw();

        params->RWTileScreenProbeCacheIndexListBuffer =
            tile_screen_probe_cache_index_list_buffer.Raw();
        params->RWTileScreenProbeCacheIndexListLengthsBuffer =
            tile_screen_probe_cache_index_list_lengths_buffer.Raw();
        params->RWTileScreenProbeCacheIndexListOffsetsBuffer =
            tile_screen_probe_cache_index_list_offsets_buffer.Raw();
        params->RWTileScreenProbeCacheIndexListAllocator =
            tile_screen_probe_cache_index_list_allocator.Raw();

        params->RWScreenProbeCacheIndexReprojectionEntryBuffer =
            screen_probe_cache_index_reprojection_entry_buffer.Raw();
        params->RWScreenProbeCacheIndexReprojectionCount =
            screen_probe_cache_index_reprojection_count.Raw();

        params->RWScreenProbeReconstructedRadianceDepthTexture =
            screen_probe_reconstructed_radiance_depth_texture.Raw();

        params->RWScreenProbeSpawnCacheMatchesBuffer =
            screen_probe_spawn_cache_matches_buffer.Raw();
        params->RWScreenProbeCacheMRUQueueBuffer =
            view->persistent_data_->diffuse_indirect_lighting_persistent_data_->ScreenProbeCacheMRUQueueBuffer.Raw();
        params->RWScreenProbeCacheUpdatedMRUQueueBuffer =
            view->diffuse_indirect_lighting_->screen_probe_cache_updated_mru_queue_buffer.Raw();
        params->RWScreenProbeCacheToMRUQueueIndexBuffer =
            screen_probe_cache_to_mru_queue_index_buffer.Raw();
        params->RWScreenProbeCacheMRUFlagBuffer =
            view->persistent_data_->diffuse_indirect_lighting_persistent_data_->ScreenProbeCacheMRUFlagBuffer.Raw();
        params->RWScreenProbeCacheMRUFlagPrefixSumBuffer =
            screen_probe_cache_mru_flag_prefix_sum_buffer.Raw();
        params->RWScreenProbeCacheMRUQueueEntryAllocator =
            screen_probe_cache_mru_queue_entry_allocator.Raw();

        params->RWScreenProbeCacheDataBuffer =
            view->persistent_data_->diffuse_indirect_lighting_persistent_data_->ScreenProbeCacheData.Raw();

        params->RWScreenProbeCacheRadianceDepthTexture =
            view->persistent_data_->diffuse_indirect_lighting_persistent_data_->ScreenProbeCacheRadianceDepthTexture.Raw();
        params->PreviousTileScreenProbeHeaderTexture =
            view->persistent_data_->diffuse_indirect_lighting_persistent_data_->TileScreenProbeHeaderTexture.Raw();
        params->RWTileScreenProbeHeaderTexture =
            view->diffuse_indirect_lighting_->tile_screen_probe_header_texture.Raw();
        params->TileScreenProbeHeaderTexture =
            view->diffuse_indirect_lighting_->tile_screen_probe_header_texture.Raw();

        params->RWReprojectionFailTileCount =
            reprojection_fail_tile_count.Raw();
        params->RWReprojectionFailTileListBuffer =
            reprojection_fail_tile_list_buffer.Raw();
        params->RWScreenProbeSpawnCount =
            screen_probe_spawn_count.Raw();
        params->RWScreenProbeSpawnListBuffer =
            screen_probe_spawn_list_buffer.Raw();

        params->RWScreenProbeUpdateRayOffsetsBuffer =
            screen_probe_update_ray_offsets_buffer.Raw();
        params->RWScreenProbeUpdateRayCountsBuffer =
            screen_probe_update_ray_counts_buffer.Raw();
        params->RWScreenProbeUpdateRayDirectionBuffer =
            screen_probe_update_ray_direction_buffer.Raw();
        params->RWScreenProbeUpdateRayStateBuffer =
            screen_probe_update_ray_state_buffer.Raw();
        params->RWScreenProbeUpdateRayOriginScreenCoordsBuffer =
            screen_probe_update_ray_origin_screen_coords_buffer.Raw();
        params->RWScreenProbeUpdateRayOriginBuffer =
            screen_probe_update_ray_origin_buffer.Raw();
        params->RWScreenProbeUpdateRayAllocator =
            screen_probe_update_ray_allocator.Raw();

        params->RWScreenProbeUpdateRayResultBuffer =
            screen_probe_update_ray_result_buffer.Raw();
        params->RWScreenProbeUpdateRayRadianceBuffer =
            screen_probe_update_ray_radiance_buffer.Raw();
        params->RWScreenProbeUpdateRayInvPdfBuffer =
            screen_probe_update_ray_inv_pdf_buffer.Raw();

        // The hit shading passes bind the scratch of the hits themselves (the cell of each hit,
        // the light rays and the sun radiance of the shading points) from the batch of the update
        // rays: the kernels dispatched with this parameter struct do not use it. The allocator of
        // the light rays is still cleared together with the counters of the frame.
        params->RWScreenProbeUpdateRayHitResolveBucketAndCellOffsetBuffer = nullptr;

        params->RWScreenProbeUpdateRayHitShadingPointAllocator =
            screen_probe_update_ray_hit_shading_point_allocator.Raw();
        params->RWScreenProbeUpdateRayHitShadingPointListBuffer =
            screen_probe_update_ray_hit_shading_point_list_buffer.Raw();

        params->RWShadePointTransmittanceRayAllocator =
            shade_point_transmittance_ray_allocator.Raw();
        params->RWShadePointTransmittanceRayDirectionBuffer = nullptr;
        params->RWShadePointTransmittanceRayOriginBuffer = nullptr;
        params->RWShadePointTransmittanceRayStateBuffer = nullptr;
        params->RWShadePointTransmittanceRayTMaxBuffer = nullptr;
        params->ShadePointTransmittanceRayTransmittanceBuffer = nullptr;
        params->RWShadePointTransmittanceRaySampledLightIndexBuffer = nullptr;
        params->RWShadePointTransmittanceRayContributionBuffer = nullptr;
        params->RWShadePointSunRadianceBuffer = nullptr;
        params->RWShadePointToTransmittanceRayIndexBuffer = nullptr;

        params->G_Depth = view->g_buffer_->G_depth_.Raw();
        params->G_Normal = view->g_buffer_->G_normal_.Raw();
        params->G_GeometryNormal = view->g_buffer_->G_geometry_normal_.Raw();
        params->G_RenderPosition = view->g_buffer_->G_render_position_.Raw();
        params->EnvironmentMap = GetSceneEnvironmentMap(view->scene_, view, builder);
        params->PreviousDepthTexture =
            view->persistent_data_->g_buffer_data_->prev_G_depth_.Raw();
        params->PreviousNormalTexture =
            view->persistent_data_->g_buffer_data_->prev_G_normal_.Raw();

        params->RWDiffuseIndirectLightingTexture =
            view->diffuse_indirect_lighting_->radiance.Raw();

        params->PointEdgeSampler = RHI::Get().GetGlobalSamplers().point_edge;
        params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;

        auto UB = builder.Allocate<DiffuseIndirectLightingUB>();
        {
            UB->MaxNumUpdateRays = max_num_update_rays;
            UB->HeaderTileDimension = header_tile_dimension;
            UB->TileDimensions = tile_dimensions;
            UB->InvTileDimensions = 1.0f / glm::vec2(tile_dimensions);

            UB->TileCount = num_tiles;
            UB->ResetCache = need_reset;

            UB->ProbeReprojectionSearchSize = CVar_ProbeSearchSize.Get();
            UB->MaxProbesToSpawnPerFrame = num_tiles;
            UB->InvProbeAtlasDimensions = 1.0f / glm::vec2(atlas_dimensions);

            UB->FrameIndex = view->persistent_data_->frame_index_;
            UB->ProbeUpdateRaysNoImportanceSampling =
                CVar_ScreenProbesRayImportanceSampling.Get() ? 0 : 1;
            UB->ProbeHeaderIndexMipLevelCount = tile_index_mip_levels;
            UB->ProbeUpdateRaySampleSeed = update_ray_sample_seed;

            UB->ProbeUpdateRaysNoAdaptiveAllocation = CVar_AdaptiveProbeUpdateRayAllocation.Get() ? 0 : 1;
            UB->ProbeSpawnSubTileJitterSeed =
                CVar_ScreenProbesRayFreezeSeed.Get() ? 0 : view->persistent_data_->frame_index_;
            UB->TileProbeSpawnSeed =
                CVar_ScreenProbesRayFreezeSeed.Get() ? 0 : view->persistent_data_->frame_index_;
            UB->EnableSpatialProbeFiltering = CVar_EnableSpatialProbeFiltering.Get() ? 1 : 0;

            UB->NoEnvironmentLight = CVar_NoEnvironmentLight.Get() ? 1 : 0;
            UB->GRF_EmitterIntensityScale = 0;
            {
                glm::vec2 tile = CVar_DebugProbeTile.Get();
                UB->DebugProbeTileEnabled = (tile.x >= 0.0f && tile.y >= 0.0f) ? 1 : 0;
                UB->DebugProbeTile = glm::uvec2(glm::max(glm::ivec2(0), glm::ivec2(glm::round(tile))));
            }
            UB->NoSecondaryRadianceForWorldRadianceCache = CVar_NoSecondaryRadianceForWorldRadianceCache.Get();
        }
        params->UB = UB;
        params->Debug = view->debug_common_params_;

        // Hash grid
        {
            FillParametersForHashGridCache(view, params);
            auto HashGrid_UB = builder.Allocate<HashGridWorldCacheUB>();
            FillUniformBufferForHashGridCache(view, HashGrid_UB);
            params->HashGrids_UB = HashGrid_UB;
        }

        // Light grid
        {
            FillParametersForLightStructure(view, params);
            auto LightStructure_UB = builder.Allocate<LightStructureUB>();
            FillUniformBufferForLightStructure(view, LightStructure_UB);
            params->LightStructure_UB = LightStructure_UB;

            auto directional_light_ub = builder.Allocate<DirectionalLightUniform>();
            FillUniformBufferForDirectionalLight(view, directional_light_ub);
            params->DirectionalLight_UB = directional_light_ub;
        }
        // The sun shadow slots of the parameter struct. The kernels dispatched with it do not read
        // them: the sun of the hits is bound by the shared hit shading passes of the batch.
        FillSunShadowParametersForHitShading(view, builder, params, nullptr, nullptr);

        // Geometry & Material & Lighting
        {
            params->RenderableHeaderBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_headers_.Raw());
            params->RenderableTransformBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_transforms_.Raw());
            params->RenderableWorldBaseBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_world_bases_.Raw());
            params->MaterialHeaderBuffer = builder.Import(device_allocator_->GetMaterialHeaderBuffer());
            params->StaticMeshHeaderBuffer = builder.Import(device_allocator_->GetStaticMeshHeaderBuffer());
            params->GeometryHeaderBuffer = builder.Import(device_allocator_->GetGeometryHeaderBuffer());
            params->StaticMeshDescriptionBuffer = builder.Import(device_allocator_->GetStaticMeshDescriptionUberBuffer()->GetRHI());
            params->VertexBuffer = builder.Import(device_allocator_->GetVertexUberBuffer()->GetRHI());
            params->IndexBuffer = builder.Import(device_allocator_->GetIndexUberBuffer()->GetRHI());
            params->LCH_MeshLightTriangleBuffer = builder.Import(device_allocator_->GetMeshLightTriangleUberBufferArray()->GetRHI(0));
            params->LCH_MeshLightClusterNodeBuffer = builder.Import(device_allocator_->GetMeshLightClusterUberBufferArray()->GetRHI(1));
            params->LCH_MeshLightBuffer = builder.Import(device_allocator_->GetMeshLightUberBuffer()->GetRHI());
            params->LCH_MeshLightInstanceBuffer = builder.Import(device_allocator_->GetMeshLightInstanceUberBuffer()->GetRHI());
            params->LCH_MeshLightInstanceClusterHeaderBuffer = builder.Import(device_allocator_->GetMeshLightInstanceClusterUberBufferArray()->GetRHI(0));
            params->LCH_MeshLightInstanceClusterNodeBuffer = builder.Import(device_allocator_->GetMeshLightInstanceClusterUberBufferArray()->GetRHI(1));
            params->LCH_MeshLightInstanceTriangleBuffer = builder.Import(device_allocator_->GetMeshLightInstanceTriangleUberBuffer()->GetRHI());
        }
    }
    if (CVar_Debug_OutputProbeUpdateRays.Get()) {
        view->debug_buffers_.CreateTracedRayBuffers(builder, 256);
        params->RWDebugTracedRaysCount = view->debug_buffers_.traced_ray_count.Raw();
        params->RWDebugTracedRayOrigins = view->debug_buffers_.traced_ray_origins.Raw();
        params->RWDebugTracedRayDirections = view->debug_buffers_.traced_ray_directions.Raw();
        params->RWDebugTracedRayStates = view->debug_buffers_.traced_ray_states.Raw();
    } else {
        params->RWDebugTracedRaysCount = nullptr;
        params->RWDebugTracedRayOrigins = nullptr;
        params->RWDebugTracedRayDirections = nullptr;
        params->RWDebugTracedRayStates = nullptr;
    }

    view->diffuse_indirect_lighting_->shader_params = params;

    {
        auto shader = lib.GetShader<ClearCountersShader>(ini);
        Helpers::AddComputePass<ClearCountersShader>(builder, shader, params);
    }
    {
        auto shader = lib.GetShader<ClearTileScreenProbeCacheIndexListLengthsShader>(ini);
        Helpers::AddComputePass<ClearTileScreenProbeCacheIndexListLengthsShader>(
            builder, shader, params, DivideAndRoundUp(num_tiles, wave_size)
        );
    }
    if (need_reset) {
        auto shader = lib.GetShader<InitializeScreenProbeCacheShader>(ini);
        Helpers::AddComputePass<InitializeScreenProbeCacheShader>(
            builder, shader, params, DivideAndRoundUp(num_tiles, wave_size)
        );
    }
    {
        auto shader = lib.GetShader<ReprojectScreenProbesShader>(ini);
        Helpers::AddComputePass<ReprojectScreenProbesShader>(
            builder, shader, params, tile_dimensions.x, tile_dimensions.y
        );
    }
    {
        auto shader = lib.GetShader<ReprojectCachedProbesShader>(ini);
        Helpers::AddComputePass<ReprojectCachedProbesShader>(
            builder, shader, params,
            DivideAndRoundUp(num_tiles, wave_size)
        );
    }
    {
        auto shader = lib.GetShader<AllocateTileCachedScreenProbeListsShader>(ini);
        Helpers::AddComputePass<AllocateTileCachedScreenProbeListsShader>(
            builder, shader, params, DivideAndRoundUp(num_tiles, wave_size)
        );
    }
    {
        auto shader = lib.GetShader<ScatterReprojectedCachedProbesToTileListShader>(ini);
        Helpers::AddComputePass<ScatterReprojectedCachedProbesToTileListShader>(
            builder, shader, params, DivideAndRoundUp(num_tiles, wave_size)
        );
    }
    {
        auto shader = lib.GetShader<SpawnScreenProbesShader>(ini);
        Helpers::AddComputePass<SpawnScreenProbesShader>(
            builder, shader, params,
            DivideAndRoundUp(num_tiles, wave_size)
        );
    }
    {
        auto command = Helpers::SpawnDispatchIndirectCommand1D(
            builder, reprojection_fail_tile_count.Raw(), num_tiles, wave_size
        );
        auto shader = lib.GetShader<SubstituteScreenProbesShader>(ini);
        Helpers::AddComputeIndirectPass<SubstituteScreenProbesShader>(
            builder, shader, params, command.Raw()
        );
    }
    {
        auto shader = lib.GetShader<UpdateScreenProbeSpawnCountShader>(ini);
        Helpers::AddComputePass<UpdateScreenProbeSpawnCountShader>(
            builder, shader, params
        );
    }
    view->diffuse_indirect_lighting_->spawn_list_command = Helpers::SpawnDispatchIndirectCommand1D(
        builder, screen_probe_spawn_count.Raw(), num_tiles, 1
    );
    {
        auto shader = lib.GetShader<ReconstructRadiance_SampleSpawnScreenProbeUpdateRays_LocateCacheEntries_Shader>(ini);
        Helpers::AddComputeIndirectPass<ReconstructRadiance_SampleSpawnScreenProbeUpdateRays_LocateCacheEntries_Shader>(
            builder, shader, params,
            view->diffuse_indirect_lighting_->spawn_list_command.Raw()
        );
    }
    {
        auto shader = lib.GetShader<ClipUpdateRayCountShader>(ini);
        Helpers::AddComputePass<ClipUpdateRayCountShader>(builder, shader, params);
    }

    // Ray tracing...
    // TODO screen space tracing
    // The ray origins of GI are in the render space.
    Render_HardwareVisibilityRayTracing(
        view, builder,
        screen_probe_update_ray_allocator.Raw(),
        nullptr,
        screen_probe_update_ray_direction_buffer.Raw(),
        screen_probe_update_ray_state_buffer.Raw(),
        nullptr,
        screen_probe_update_ray_origin_buffer.Raw(),
        nullptr,
        screen_probe_update_ray_result_buffer.Raw(),
        view->persistent_data_->frame_index_ * 718 + 21,
        VisibilityTraceType::kCoarseWithExactVolumeScattering, // Coarse visibility will be okay
        true
    );

    {
        auto shader = lib.GetShader<ResolveHitLightingFromScreenHistoryAndSpecialEmitterShader>(ini);
        auto cmd = Helpers::SpawnDispatchIndirectCommand1D(
            builder, screen_probe_update_ray_allocator.Raw(), max_num_update_rays, wave_size
        );
        Helpers::AddComputeIndirectPass<ResolveHitLightingFromScreenHistoryAndSpecialEmitterShader>(
            builder, shader, params, cmd.Raw()
        );
    }

    // The hits that the screen history does not resolve: the direct lighting at the hit,
    // accumulated into the world cache, through the shared hit shading pass of the batch
    Render_ShadeSecondaryHitsWithDirectLighting(view, builder, view->diffuse_indirect_lighting_->update_ray_batch);
}

void Renderer::Render_FinishDiffuseIndirectLighting(RendererView * view, RenderGraphBuilder & builder) {
    RDGSectionGuard section(builder, "Render_FinishDiffuseIndirectLighting");
    auto & lib = RDGShaderLibrary::Get();
    auto ini = GetDiffuseIndirectLightingShaderInitializationInfo();
    auto params = view->diffuse_indirect_lighting_->shader_params;
    // The radiance of the world cache at the hits of the update rays, through the shared pass
    Render_ResolveSecondaryHitsFromWorldCache(view, builder, view->diffuse_indirect_lighting_->update_ray_batch);

    {
        auto ini_s = ini;
        if (CVar_Debug_OutputProbeUpdateRays.Get()) ini_s.optional_macros.push_back("DEBUG_OUTPUT_TRACED_RAY");
        auto shader = lib.GetShader<UpdateScreenProbesAndCacheShader>(ini_s);
        Helpers::AddComputeIndirectPass<UpdateScreenProbesAndCacheShader>(
            builder, shader, params,
            view->diffuse_indirect_lighting_->spawn_list_command.Raw()
        );
    }

    // Filter probes (separable 2-pass: vertical then horizontal)
    auto tile_dimensions = GetTileDimensions(view);
    {
        auto ini_s = ini;
        ini_s.optional_macros.push_back("FIRST_PASS_VERTICAL_FILTER_DIRECTION");
        auto shader  = lib.GetShader<FilterScreenProbesShader>(ini_s);
        Helpers::AddComputePass<FilterScreenProbesShader>(
            builder, shader, params,
            tile_dimensions.x, tile_dimensions.y
        );
    }
    {
        auto shader  = lib.GetShader<FilterScreenProbesShader>(ini);
        Helpers::AddComputePass<FilterScreenProbesShader>(
            builder, shader, params,
            tile_dimensions.x, tile_dimensions.y
        );
    }

    // Write back filtered probes to history for unstable probes (faster convergence)
    {
        auto shader = lib.GetShader<WriteBackFilteredScreenProbesShader>(ini);
        Helpers::AddComputePass<WriteBackFilteredScreenProbesShader>(
            builder, shader, params,
            tile_dimensions.x, tile_dimensions.y
        );
    }
    auto num_tiles = tile_dimensions.x * tile_dimensions.y;
    auto tile_index_mip_levels = GetTileIndexMipLevels(tile_dimensions);
    // Scan sum
    DeviceScanSum::AddScanSum32BitsPass(builder, num_tiles,
        view->persistent_data_->diffuse_indirect_lighting_persistent_data_->ScreenProbeCacheMRUFlagBuffer.Raw(),
        params->RWScreenProbeCacheMRUFlagPrefixSumBuffer
    );

    auto wave_size = RHI::Get().GetDeviceProperties().wave_size;
    {
        auto shader = lib.GetShader<UpdateScreenProbeCacheMRUQueueShader>(ini);
        Helpers::AddComputePass<UpdateScreenProbeCacheMRUQueueShader>(
            builder, shader, params, DivideAndRoundUp(num_tiles, wave_size)
        );
    }
    // MakeTileScreenProbeHeaderIndex
    {
        for (uint i = 1; i < tile_index_mip_levels; i++) {
            auto index_params = builder.Allocate<MakeTileScreenProbeHeaderIndexShader::Params>();
            {
                index_params->RWInTileScreenProbeHeaderTexture = view->diffuse_indirect_lighting_->tile_screen_probe_header_texture.Raw();
                index_params->RWInTileScreenProbeHeaderTexture.mip_level = i - 1;
                index_params->RWOutTileScreenProbeHeaderTexture = view->diffuse_indirect_lighting_->tile_screen_probe_header_texture.Raw();
                index_params->RWOutTileScreenProbeHeaderTexture.mip_level = i;
            }
            auto shader = lib.GetShader<MakeTileScreenProbeHeaderIndexShader>(ini);
            Helpers::AddComputePass<MakeTileScreenProbeHeaderIndexShader>(
                builder, shader, index_params,
                DivideAndRoundUp(
                    1 << (tile_index_mip_levels - i),
                    DiffuseIndirectLightingShader::kTileSize
                ),
                DivideAndRoundUp(
                    1 << (tile_index_mip_levels - i),
                    DiffuseIndirectLightingShader::kTileSize
                ),
                i
            );
        }
    }

    {
        auto shader = lib.GetShader<ComputeScreenProbeSHCoefficientsShader>(ini);
        Helpers::AddComputePass<ComputeScreenProbeSHCoefficientsShader>(
            builder, shader, params,
            tile_dimensions.x, tile_dimensions.y
        );
    }
    {
        auto shader = lib.GetShader<ComputeDiffuseIndirectLightingShader>(ini);
        Helpers::AddComputePass<ComputeDiffuseIndirectLightingShader>(
            builder, shader, params,
            DivideAndRoundUp(view->film_width_, DiffuseIndirectLightingShader::kTileSize),
            DivideAndRoundUp(view->film_height_, DiffuseIndirectLightingShader::kTileSize)
        );
    }
}

ScreenProbeAtlasView GetScreenProbeAtlas (RendererView * view) {
    auto data = view->diffuse_indirect_lighting_.Raw();
    auto params = data ? data->shader_params : nullptr;
    if (!params) return {};
    return {
        params->RWScreenProbeFilteredRadianceDepthTexture.texture,
        params->TileScreenProbeHeaderTexture.texture,
        GetTileDimensions(view),
        params->UB->HeaderTileDimension,
        params->UB->ProbeHeaderIndexMipLevelCount,
        params->UB->ProbeReprojectionSearchSize
    };
}

void SecondaryHitResolveScratch::AllocateHitResolve(RenderGraphBuilder &builder, uint32_t max_num_rays) {
    hit_shading_point_allocator = builder.CreateBuffer<uint32_t>();
    hit_shading_point_allocator->SetName("SecondaryHitShadingPointAllocator");
    hit_shading_point_list = builder.CreateBuffer<uint32_t>(max_num_rays);
    hit_shading_point_list->SetName("SecondaryHitShadingPointList");
    hit_resolve_bucket_and_cell_offset = builder.CreateBuffer<uint32_t>(max_num_rays);
    hit_resolve_bucket_and_cell_offset->SetName("SecondaryHitResolveBucketAndCellOffset");
    Helpers::Clear(builder, hit_shading_point_allocator.Raw());
}

void SecondaryHitResolveScratch::AllocateDirectLighting(RenderGraphBuilder &builder, uint32_t max_num_rays) {
    light_ray_allocator = builder.CreateBuffer<uint32_t>();
    light_ray_allocator->SetName("SecondaryHitLightRayAllocator");
    light_ray_direction = builder.CreateBuffer<glm::vec3>(max_num_rays);
    light_ray_direction->SetName("SecondaryHitLightRayDirection");
    light_ray_origin = builder.CreateBuffer<glm::vec3>(max_num_rays);
    light_ray_origin->SetName("SecondaryHitLightRayOrigin");
    light_ray_state = builder.CreateBuffer<uint32_t>(max_num_rays);
    light_ray_state->SetName("SecondaryHitLightRayState");
    light_ray_tmax = builder.CreateBuffer<float>(max_num_rays);
    light_ray_tmax->SetName("SecondaryHitLightRayTMax");
    light_ray_transmittance = builder.CreateBuffer<float>(max_num_rays);
    light_ray_transmittance->SetName("SecondaryHitLightRayTransmittance");
    light_ray_sampled_light_index = builder.CreateBuffer<uint32_t>(max_num_rays);
    light_ray_sampled_light_index->SetName("SecondaryHitLightRaySampledLightIndex");
    light_ray_contribution = builder.CreateBuffer<glm::uvec2>(max_num_rays);
    light_ray_contribution->SetName("SecondaryHitLightRayContribution");
    light_ray_sun_radiance = builder.CreateBuffer<glm::uvec2>(max_num_rays);
    light_ray_sun_radiance->SetName("SecondaryHitLightRaySunRadiance");
    shading_point_to_light_ray_index = builder.CreateBuffer<uint32_t>(max_num_rays);
    shading_point_to_light_ray_index->SetName("SecondaryHitToLightRayIndex");
    Helpers::Clear(builder, light_ray_allocator.Raw());
}

void SecondaryHitResolveScratch::Allocate(RenderGraphBuilder &builder, uint32_t max_num_rays) {
    AllocateHitResolve(builder, max_num_rays);
    AllocateDirectLighting(builder, max_num_rays);
}

// Bind the inputs of the shared hit shading kernels for a batch: the ray batch, the scene (for
// the light sampling) and the world cache. The kernels are declared with the parameter struct of
// the screen probe lighting, so the buffers of the batch are exposed to them under the names of
// the update rays.
static void FillSecondaryHitResolveParameters (
    RendererView * view, RenderGraphBuilder & builder,
    DiffuseIndirectLightingParams * params, const SecondaryHitRayBatch & batch,
    RDGBuffer * renderable_header_buffer, RDGBuffer * renderable_transform_buffer,
    RDGBuffer * renderable_world_base_buffer, DeviceBindlessResourceAllocator * device_allocator,
    RDGBuffer * sun_shadow_levels
) {
    params->View = view->view_common_params_;
    // The secondary hit kernels use a part of the shared parameter struct only. Every declared
    // resource must still be bound or explicitly null, so the resource fields are cleared first.
    // (RDG keeps a reference to each declared resource that the shader does not use, and does not
    // tolerate the "unset" default there.)
    {
        auto param_struct_info = DiffuseIndirectLightingParams::GetParamStructInfo();
        for (auto & member : param_struct_info->cpp_members) {
            if (member.type == RHIParamType::kUniformBuffer) continue;
            // Resource members are pointers (buffers, samplers) or start with the resource pointer (textures)
            memset(reinterpret_cast<uint8_t*>(params) + member.cpp_offset, 0, sizeof(void*));
        }
    }
    {
        auto UB = builder.Allocate<DiffuseIndirectLightingUB>();
        UB->ProbeUpdateRaySampleSeed = batch.sample_seed;
        UB->ResetCache = IsDiffuseIndirectLightingResetRequested() ? 1u : 0u;
        UB->NoEnvironmentLight = CVar_NoEnvironmentLight.Get() ? 1u : 0u;
        UB->GRF_EmitterIntensityScale = 0.0f;
        params->UB = UB;
        // Every uniform buffer of the shared struct belongs to the root signature and must be bound
        params->Debug = view->debug_common_params_;
    }
    // Hash grid
    {
        FillParametersForHashGridCache(view, params);
        auto HashGrid_UB = builder.Allocate<HashGridWorldCacheUB>();
        FillUniformBufferForHashGridCache(view, HashGrid_UB);
        params->HashGrids_UB = HashGrid_UB;
    }
    // Light grid and environment map.
    {
        FillParametersForLightStructure(view, params);
        auto LightStructure_UB = builder.Allocate<LightStructureUB>();
        FillUniformBufferForLightStructure(view, LightStructure_UB);
        params->LightStructure_UB = LightStructure_UB;
        params->EnvironmentMap = GetSceneEnvironmentMap(view->scene_, view, builder);

        auto directional_light_ub = builder.Allocate<DirectionalLightUniform>();
        FillUniformBufferForDirectionalLight(view, directional_light_ub);
        params->DirectionalLight_UB = directional_light_ub;
    }
    // The sun of the hits through the shadow maps; the counters take the name of the batch
    FillSunShadowParametersForHitShading(view, builder, params, sun_shadow_levels, batch.sun_shadow_stats_name);
    // Geometry & Material & Lighting
    {
        params->RenderableHeaderBuffer = renderable_header_buffer;
        params->RenderableTransformBuffer = renderable_transform_buffer;
        params->RenderableWorldBaseBuffer = renderable_world_base_buffer;
        params->MaterialHeaderBuffer = builder.Import(device_allocator->GetMaterialHeaderBuffer());
        params->StaticMeshHeaderBuffer = builder.Import(device_allocator->GetStaticMeshHeaderBuffer());
        params->GeometryHeaderBuffer = builder.Import(device_allocator->GetGeometryHeaderBuffer());
        params->StaticMeshDescriptionBuffer = builder.Import(device_allocator->GetStaticMeshDescriptionUberBuffer()->GetRHI());
        params->VertexBuffer = builder.Import(device_allocator->GetVertexUberBuffer()->GetRHI());
        params->IndexBuffer = builder.Import(device_allocator->GetIndexUberBuffer()->GetRHI());
        params->LCH_MeshLightTriangleBuffer = builder.Import(device_allocator->GetMeshLightTriangleUberBufferArray()->GetRHI(0));
        params->LCH_MeshLightClusterNodeBuffer = builder.Import(device_allocator->GetMeshLightClusterUberBufferArray()->GetRHI(1));
        params->LCH_MeshLightBuffer = builder.Import(device_allocator->GetMeshLightUberBuffer()->GetRHI());
        params->LCH_MeshLightInstanceBuffer = builder.Import(device_allocator->GetMeshLightInstanceUberBuffer()->GetRHI());
        params->LCH_MeshLightInstanceClusterHeaderBuffer = builder.Import(device_allocator->GetMeshLightInstanceClusterUberBufferArray()->GetRHI(0));
        params->LCH_MeshLightInstanceClusterNodeBuffer = builder.Import(device_allocator->GetMeshLightInstanceClusterUberBufferArray()->GetRHI(1));
        params->LCH_MeshLightInstanceTriangleBuffer = builder.Import(device_allocator->GetMeshLightInstanceTriangleUberBuffer()->GetRHI());
    }
    // The ray batch and the history used by the shared first resolve layer.
    auto scratch = batch.scratch.Raw();
    params->RWScreenProbeUpdateRayAllocator = batch.count.Raw();
    params->RWScreenProbeUpdateRayOriginScreenCoordsBuffer = batch.origin_screen_coords.Raw();
    params->RWScreenProbeUpdateRayOriginBuffer = batch.origin.Raw();
    params->RWScreenProbeUpdateRayDirectionBuffer = batch.direction.Raw();
    params->RWScreenProbeUpdateRayStateBuffer = batch.state.Raw();
    params->RWScreenProbeUpdateRayResultBuffer = batch.result.Raw();
    params->RWScreenProbeUpdateRayRadianceBuffer = batch.radiance.Raw();
    params->RWScreenProbeUpdateRayHitShadingPointAllocator = scratch->hit_shading_point_allocator.Raw();
    params->RWScreenProbeUpdateRayHitShadingPointListBuffer = scratch->hit_shading_point_list.Raw();
    params->RWScreenProbeUpdateRayHitResolveBucketAndCellOffsetBuffer = scratch->hit_resolve_bucket_and_cell_offset.Raw();
    params->RWShadePointTransmittanceRayAllocator = scratch->light_ray_allocator.Raw();
    params->RWShadePointTransmittanceRayDirectionBuffer = scratch->light_ray_direction.Raw();
    params->RWShadePointTransmittanceRayOriginBuffer = scratch->light_ray_origin.Raw();
    params->RWShadePointTransmittanceRayStateBuffer = scratch->light_ray_state.Raw();
    params->RWShadePointTransmittanceRayTMaxBuffer = scratch->light_ray_tmax.Raw();
    params->ShadePointTransmittanceRayTransmittanceBuffer = scratch->light_ray_transmittance.Raw();
    params->RWShadePointTransmittanceRaySampledLightIndexBuffer = scratch->light_ray_sampled_light_index.Raw();
    params->RWShadePointTransmittanceRayContributionBuffer = scratch->light_ray_contribution.Raw();
    params->RWShadePointSunRadianceBuffer = scratch->light_ray_sun_radiance.Raw();
    params->RWShadePointToTransmittanceRayIndexBuffer = scratch->shading_point_to_light_ray_index.Raw();
    params->PreviousDepthTexture = view->persistent_data_->g_buffer_data_->prev_G_depth_.Raw();
    params->PreviousNormalTexture = view->persistent_data_->g_buffer_data_->prev_G_normal_.Raw();
    params->PreviousShadedDiffuseRadianceWithoutEmission =
        view->persistent_data_->prev_shaded_radiance_no_emission_.Raw();
    // Samplers
    params->PointEdgeSampler = RHI::Get().GetGlobalSamplers().point_edge;
    params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
}

static SecondaryHitIndirectLightingParams * FillSecondaryHitIndirectLightingParameters (
    RendererView * view, RenderGraphBuilder & builder,
    const SecondaryHitRayBatch & first, const SecondaryHitRayBatch & second
) {
    auto params = builder.Allocate<SecondaryHitIndirectLightingParams>();
    auto UB = builder.Allocate<DiffuseIndirectLightingUB>();
    UB->ProbeUpdateRaySampleSeed = second.sample_seed;
    params->UB = UB;

    params->RWScreenProbeUpdateRayOriginBuffer = first.origin.Raw();
    params->RWScreenProbeUpdateRayDirectionBuffer = first.direction.Raw();
    params->RWScreenProbeUpdateRayStateBuffer = first.state.Raw();
    params->RWScreenProbeUpdateRayResultBuffer = first.result.Raw();
    params->RWScreenProbeUpdateRayRadianceBuffer = first.radiance.Raw();
    params->RWScreenProbeUpdateRayHitShadingPointAllocator = first.scratch->hit_shading_point_allocator.Raw();
    params->RWScreenProbeUpdateRayHitShadingPointListBuffer = first.scratch->hit_shading_point_list.Raw();
    params->RWScreenProbeUpdateRayHitResolveBucketAndCellOffsetBuffer =
        first.scratch->hit_resolve_bucket_and_cell_offset.Raw();

    params->RWIndirectUpdateRayOriginBuffer = second.origin.Raw();
    params->RWIndirectUpdateRayDirectionBuffer = second.direction.Raw();
    params->RWIndirectUpdateRayStateBuffer = second.state.Raw();
    params->RWIndirectUpdateRayResultBuffer = second.result.Raw();
    params->RWIndirectUpdateRayRadianceBuffer = second.radiance.Raw();

    FillParametersForHashGridCache(view, params);
    auto HashGrid_UB = builder.Allocate<HashGridWorldCacheUB>();
    FillUniformBufferForHashGridCache(view, HashGrid_UB);
    params->HashGrids_UB = HashGrid_UB;
    return params;
}

void Renderer::Render_ShadeSecondaryHitsWithDirectLighting (
    RendererView * view, RenderGraphBuilder & builder, const SecondaryHitRayBatch & batch
) {
    RDGSectionGuard section(builder, "Render_ShadeSecondaryHitsWithDirectLighting");
    auto & lib = RDGShaderLibrary::Get();
    auto ini = GetDiffuseIndirectLightingShaderInitializationInfo();
    auto params = builder.Allocate<DiffuseIndirectLightingParams>();
    auto scene_ds = view->scene_->GetDeviceScene();
    FillSecondaryHitResolveParameters(view, builder, params, batch,
        builder.Import(scene_ds->d_renderable_headers_.Raw()),
        builder.Import(scene_ds->d_renderable_transforms_.Raw()),
        builder.Import(scene_ds->d_renderable_world_bases_.Raw()),
        device_allocator_.Raw(), ctx.sun_shadow.d_level_parameters.Raw());
    uint32_t wave_size = RHI::Get().GetDeviceProperties().wave_size;
    const uint32_t max_num_rays = static_cast<uint32_t>(
        batch.direction->GetAllocationSize() / sizeof(glm::vec3));
    auto scratch = batch.scratch.Raw();
    // The shading points are the list that the first layer of the owner built: it is read here,
    // never reset. The light rays of the sampling are counted from 0.
    Helpers::Clear(builder, scratch->light_ray_allocator.Raw());
    {
        // Dispatched per shading point, like the other two kernels
        auto cmd = Helpers::SpawnDispatchIndirectCommand1D(builder, scratch->hit_shading_point_allocator.Raw(), max_num_rays, wave_size);
        // The variants with the statistics and with a direction key that is switched off are built
        // only while they are used.
        auto ini_s = ini;
        AddHashGridCacheShaderMacros(ini_s);
        auto shader = lib.GetShader<SampleLightRaysForUpdateRayHitsShader>(ini_s);
        Helpers::AddComputeIndirectPass<SampleLightRaysForUpdateRayHitsShader>(
            builder, shader, params, cmd.Raw()
        );
    }
    // Trace light rays ...
    Render_HardwareTransmittanceRayTracing(
        view, builder,
        scratch->light_ray_allocator.Raw(),
        nullptr,
        scratch->light_ray_direction.Raw(),
        scratch->light_ray_state.Raw(),
        nullptr,
        scratch->light_ray_origin.Raw(),
        scratch->light_ray_tmax.Raw(),
        scratch->light_ray_transmittance.Raw(),
        0, true // The origins are in the render space
    );
    {
        auto cmd = Helpers::SpawnDispatchIndirectCommand1D(
            builder, scratch->hit_shading_point_allocator.Raw(), max_num_rays, wave_size
        );
        auto shader = lib.GetShader<ResolveUpdateRayHitsDirectLightingFromTraceResultShader>(ini);
        Helpers::AddComputeIndirectPass<ResolveUpdateRayHitsDirectLightingFromTraceResultShader>(
            builder, shader, params, cmd.Raw()
        );
    }
}

void Renderer::Render_ShadeSecondaryHitsWithIndirectLighting (
    RendererView * view, RenderGraphBuilder & builder, const SecondaryHitRayBatch & batch
) {
    if (!batch.direction || !batch.scratch || !batch.scratch->hit_shading_point_allocator) return;
    RDGSectionGuard section(builder, "Render_ShadeSecondaryHitsWithIndirectLighting");
    auto & lib = RDGShaderLibrary::Get();
    auto ini = GetDiffuseIndirectLightingShaderInitializationInfo();
    const uint32_t max_num_rays = static_cast<uint32_t>(
        batch.direction->GetAllocationSize() / sizeof(glm::vec3));
    const uint32_t wave_size = RHI::Get().GetDeviceProperties().wave_size;

    // One indirect ray per unresolved first-hit shading point.
    SecondaryHitRayBatch indirect;
    indirect.count = batch.scratch->hit_shading_point_allocator;
    indirect.origin = builder.CreateBuffer<glm::vec3>(max_num_rays);
    indirect.origin->SetName("IndirectHitRayOrigin");
    indirect.direction = builder.CreateBuffer<glm::vec3>(max_num_rays);
    indirect.direction->SetName("IndirectHitRayDirection");
    indirect.state = builder.CreateBuffer<uint32_t>(max_num_rays);
    indirect.state->SetName("IndirectHitRayState");
    indirect.origin_screen_coords = batch.origin_screen_coords;
    indirect.result = builder.CreateBuffer<glm::uvec2>(max_num_rays);
    indirect.result->SetName("IndirectHitRayMaterial");
    indirect.radiance = builder.CreateBuffer<glm::uvec2>(max_num_rays);
    const std::string debug_prefix = batch.debug_name;
    indirect.radiance->SetName(debug_prefix + "IndirectHitRayRadiance");
    indirect.radiance->SetExport();
    indirect.scratch = new SecondaryHitResolveScratch();
    indirect.scratch->AllocateHitResolve(builder, max_num_rays);
    indirect.count->SetName(debug_prefix + "IndirectHitRayCount");
    indirect.count->SetExport();
    indirect.scratch->hit_shading_point_allocator->SetName(debug_prefix + "IndirectHitCacheResolveCount");
    indirect.scratch->hit_shading_point_allocator->SetExport();
    indirect.sample_seed = batch.sample_seed ^ 0x68bc21ebu;

    auto indirect_params = FillSecondaryHitIndirectLightingParameters(view, builder, batch, indirect);
    {
        auto cmd = Helpers::SpawnDispatchIndirectCommand1D(
            builder, batch.scratch->hit_shading_point_allocator.Raw(), max_num_rays, wave_size);
        auto shader = lib.GetShader<SampleIndirectRaysForUpdateRayHitsShader>(ini);
        Helpers::AddComputeIndirectPass(builder, shader, indirect_params, cmd.Raw());
    }
    Render_HardwareVisibilityRayTracing(
        view, builder,
        indirect.count.Raw(), nullptr,
        indirect.direction.Raw(), indirect.state.Raw(), nullptr,
        indirect.origin.Raw(), nullptr, indirect.result.Raw(),
        view->persistent_data_->frame_index_ * 718 + 97,
        VisibilityTraceType::kCoarse,
        true
    );

    auto scene_ds = view->scene_->GetDeviceScene();
    auto second_params = builder.Allocate<DiffuseIndirectLightingParams>();
    FillSecondaryHitResolveParameters(view, builder, second_params, indirect,
        builder.Import(scene_ds->d_renderable_headers_.Raw()),
        builder.Import(scene_ds->d_renderable_transforms_.Raw()),
        builder.Import(scene_ds->d_renderable_world_bases_.Raw()),
        device_allocator_.Raw(), ctx.sun_shadow.d_level_parameters.Raw());
    {
        auto cmd = Helpers::SpawnDispatchIndirectCommand1D(
            builder, indirect.count.Raw(), max_num_rays, wave_size);
        auto shader = lib.GetShader<ResolveHitLightingFromScreenHistoryAndSpecialEmitterShader>(ini);
        Helpers::AddComputeIndirectPass(builder, shader, second_params, cmd.Raw());
    }
    {
        auto cmd = Helpers::SpawnDispatchIndirectCommand1D(
            builder, indirect.scratch->hit_shading_point_allocator.Raw(), max_num_rays, wave_size);
        auto ini_s = ini;
        AddHashGridCacheShaderMacros(ini_s);
        auto shader = lib.GetShader<LocateIndirectUpdateRayHitsInWorldCacheShader>(ini_s);
        Helpers::AddComputeIndirectPass(builder, shader, second_params, cmd.Raw());
    }
    Render_ResolveSecondaryHitsFromWorldCache(view, builder, indirect);
    {
        auto cmd = Helpers::SpawnDispatchIndirectCommand1D(
            builder, batch.scratch->hit_shading_point_allocator.Raw(), max_num_rays, wave_size);
        auto shader = lib.GetShader<AccumulateIndirectUpdateRayHitsShader>(ini);
        Helpers::AddComputeIndirectPass(builder, shader, indirect_params, cmd.Raw());
    }
}

void Renderer::Render_ResolveSecondaryHitsFromWorldCache (
    RendererView * view, RenderGraphBuilder & builder, const SecondaryHitRayBatch & batch
) {
    RDGSectionGuard section(builder, "Render_ResolveSecondaryHitsFromWorldCache");
    auto & lib = RDGShaderLibrary::Get();
    auto ini = GetDiffuseIndirectLightingShaderInitializationInfo();
    auto params = builder.Allocate<DiffuseIndirectLightingParams>();
    auto scene_ds = view->scene_->GetDeviceScene();
    FillSecondaryHitResolveParameters(view, builder, params, batch,
        builder.Import(scene_ds->d_renderable_headers_.Raw()),
        builder.Import(scene_ds->d_renderable_transforms_.Raw()),
        builder.Import(scene_ds->d_renderable_world_bases_.Raw()),
        device_allocator_.Raw(), ctx.sun_shadow.d_level_parameters.Raw());
    uint32_t wave_size = RHI::Get().GetDeviceProperties().wave_size;
    const uint32_t max_num_rays = static_cast<uint32_t>(
        batch.direction->GetAllocationSize() / sizeof(glm::vec3));
    auto scratch = batch.scratch.Raw();
    auto cmd = Helpers::SpawnDispatchIndirectCommand1D(
        builder, scratch->hit_shading_point_allocator.Raw(), max_num_rays, wave_size
    );
    auto shader = lib.GetShader<ResolveProbeUpdateRayRadianceFromCellsShader>(ini);
    Helpers::AddComputeIndirectPass<ResolveProbeUpdateRayRadianceFromCellsShader>(
        builder, shader, params, cmd.Raw()
    );
}

MI_NAMESPACE_END
