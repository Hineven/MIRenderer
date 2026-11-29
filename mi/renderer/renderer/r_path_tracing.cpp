/*
 * Created: 2025/9/13
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include <array>

#include "rdg/rdg_shader.h"
#include "rdg/rdg_builder.h"
#include "rdg/rdg_helper.h"
#include "renderer/mi_renderer.h"
#include "renderer/mi_resource_allocator.h"
#include "renderer/mi_giga_voxel.h"
#include "renderer/mi_scene.h"
#include "renderer/mi_texture.h"
#include "renderer/mi_volume_texture.h"
#include "renderer/mi_volume_grid.h"
#include "r_view_common.h"
#include "r_persistent.h"
#include "r_cloud.h"
#include "r_diffuse_direct_lighting.h"
#include "r_light_structure.h"
#include "r_directional_light.h"
#include "r_light_cluster_hiearchy.h"
#include "r_sky.h"
#include "dlss/ngx_context.h"
#include "dlss/dlss_rr_context.h"
#include "renderer/mi_buffer_heap.h"

MI_NAMESPACE_BEGIN
    static CVar CVar_PathTracingEnableAccumulation(
    "r.pathtracing.enable_accumulation",
    "Enable accumulation for path tracing.",
    false
);
static CVar<int> CVar_MaxNumBounces(
    "r.pathtracing.max_num_bounces",
    "Maximum number of bounces for path tracing.",
    8
);
static CVar<bool> CVar_EnableDLSSRR(
    "r.pathtracing.dlss_rr",
    "Enable DLSS Ray Reconstruction for path tracing (requires RTX GPU + NGX).",
    true
);
static CVar<int> CVar_PTDebugMode(
    "r.pathtracing.debug_mode",
    "PT diagnostic output mode (0=off, 1=first-scatter sun-T pair dump, 2=event depth dump, 6=cloud environment only).",
    0
);
static CVar<bool> CVar_PTAerialPerspective(
    "r.pathtracing.aerial_perspective",
    "Apply aerial perspective (camera->first-interaction fog from the per-frame atmospheric LUTs) to path-traced references, matching the production compositor (LightingComposition). Only affects the reference output.",
    true
);

struct ReferencePathTracerUB {
    uint FrameIndex;
    uint EnableAccumulation;
    uint MaxNumBounces;
    float EnvironmentMapLOD;
    glm::vec3 EnvironmentMapMultiplier;
    uint NumMeshLightInstances; // total mesh light instances
    uint3 Padding;
};

// --- Standard path tracer (accumulation mode, no DLSS auxiliary outputs) ---

class ReferencePathTracerShader : public RDGShader {
public:
    BEGIN_SHADER_PARAMETERS(Params)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(ReferencePathTracerUB, UB)
        SHADER_UNIFORM_BUFFER(DirectionalLightUniform, DirectionalLight_UB)
        SHADER_RESOURCE_PARAMETER(PartitionedAccelerationStructure, PTLAS)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableWorldBaseBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableInverseTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, RenderableNormalTransformBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, StaticMeshDescriptionBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GeometryHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, StaticMeshHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, VertexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, IndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, MaterialHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, VolumeGridHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelVertexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelIndexBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelInstanceRTHeaderBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelChunkNonEmptySubchunkMetadataBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, GigaVoxelMaterialBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, LCH_MeshLightInstanceTriangleBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, LCH_MeshLightInstanceBuffer)
        SHADER_RESOURCE_PARAMETER(StructuredBuffer, LCH_MeshLightBuffer)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWRadiance)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWDepth)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWNormal)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWMotionVector)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWAlbedo)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWSpecularAlbedo)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWRoughness)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, RWAlpha)
        SHADER_RESOURCE_PARAMETER(TextureCube, EnvironmentMap)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(Texture3D, CloudDensity)
        SHADER_RESOURCE_PARAMETER(Texture3D, CloudDetail)
        SHADER_RESOURCE_PARAMETER(Texture2D, CloudCoverageMap)
        SHADER_RESOURCE_PARAMETER(Texture2D, CloudAuxField)
        SHADER_RESOURCE_PARAMETER(Texture2D, CloudHighBand)
        SHADER_RESOURCE_PARAMETER(Texture3D, AerialPerspectiveLUT)
        SHADER_RESOURCE_PARAMETER(Texture3D, AerialPerspectiveTransmittanceLUT)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointWrapSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Params)
    DECLARE_SHADER()
};

IMPLEMENT_RDG_RAY_TRACING_SHADER(ReferencePathTracerShader,
    "mi/renderer/shaders/ReferencePathTracer.hlsl",
    "ReferencePathTracer", "ReferencePathTracer",
    "ReferencePathTracerRaygen", "ReferencePathTracerMiss")

template<typename ShaderParams>
void Renderer::FillPathTracerCommonParams(
    ShaderParams * params,
    RendererView * view,
    RenderGraphBuilder & builder)
{
    params->View = view->view_common_params_;
    auto directional_light_ub = builder.Allocate<DirectionalLightUniform>();
    FillUniformBufferForDirectionalLight(view, directional_light_ub);
    params->DirectionalLight_UB = directional_light_ub;
    params->PTLAS = view->scene_->GetDeviceScene()->PTLAS_.Raw();
    params->RenderableHeaderBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_headers_.Raw());
    params->RenderableTransformBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_transforms_.Raw());
    params->RenderableWorldBaseBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_world_bases_.Raw());
    params->RenderableInverseTransformBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_inverse_transforms_.Raw());
    params->RenderableNormalTransformBuffer = builder.Import(view->scene_->GetDeviceScene()->d_renderable_normal_transforms_.Raw());
    params->StaticMeshDescriptionBuffer = builder.Import(device_allocator_->GetStaticMeshDescriptionUberBuffer()->GetRHI());
    params->GeometryHeaderBuffer = builder.Import(device_allocator_->GetGeometryHeaderBuffer());
    params->StaticMeshHeaderBuffer = builder.Import(device_allocator_->GetStaticMeshHeaderBuffer());
    params->VertexBuffer = builder.Import(device_allocator_->GetVertexUberBuffer()->GetRHI());
    params->IndexBuffer = builder.Import(device_allocator_->GetIndexUberBuffer()->GetRHI());
    params->MaterialHeaderBuffer = builder.Import(device_allocator_->GetMaterialHeaderBuffer());
    params->VolumeGridHeaderBuffer = builder.Import(device_allocator_->GetVolumeGridHeaderBuffer());
    params->GigaVoxelHeaderBuffer = builder.Import(device_allocator_->GetGigaVoxelHeaderBuffer());
    params->GigaVoxelVertexBuffer = builder.Import(GigaVoxel::GetGlobalGeometryHeap()->GetGPUVertexBuffer());
    params->GigaVoxelIndexBuffer = builder.Import(GigaVoxel::GetGlobalGeometryHeap()->GetGPUIndexBuffer());

    params->GigaVoxelChunkHeaderBuffer = builder.Import(GigaVoxel::GetGlobalGeometryHeap()->GetGPUChunkHeaderBuffer());
    params->GigaVoxelInstanceRTHeaderBuffer = builder.Import(device_allocator_->GetGigaVoxelInstanceRTHeaderBuffer());
    params->GigaVoxelChunkNonEmptySubchunkMetadataBuffer = builder.Import(device_allocator_->GetGigaVoxelChunkNonEmptySubchunkMetadataBuffer()->GetRHI(0));
    params->GigaVoxelMaterialBuffer = builder.Import(device_allocator_->GetGigaVoxelChunkMaterialBuffer()->GetRHI(0));
    params->LCH_MeshLightInstanceTriangleBuffer = builder.Import(device_allocator_->GetMeshLightInstanceTriangleUberBuffer()->GetRHI());
    params->LCH_MeshLightInstanceBuffer = builder.Import(device_allocator_->GetMeshLightInstanceUberBuffer()->GetRHI());
    params->LCH_MeshLightBuffer = builder.Import(device_allocator_->GetMeshLightUberBuffer()->GetRHI());
    params->EnvironmentMap = GetSceneEnvironmentMap(view->scene_, view, builder);
    // Volumetric clouds: bind the march's appearance field (baked density / detail /
    // coverage textures + parameters) so the path tracer integrates the SAME medium
    // unbiasedly — the ground truth for the march's lighting approximations. When clouds
    // are disabled, zeroing the density scale kills the majorant: no interaction.
    {
        auto cloud_ub = builder.Allocate<CloudUB>();
        FillCloudUB(*cloud_ub, view);
        if (!CVar_EnableCloud.Get()) {
            cloud_ub->DensityScale = 0.0f;
            cloud_ub->Coverage = 0.0f;
        }
        params->Cloud = cloud_ub;
        params->CloudDensity = view->persistent_data_->cloud_.density_.Raw();
        params->CloudDetail = view->persistent_data_->cloud_.detail_.Raw();
        params->CloudCoverageMap = view->persistent_data_->cloud_.coverage_.Raw();
        params->CloudAuxField = view->persistent_data_->cloud_.aux_field_.Raw();
        params->CloudHighBand = view->persistent_data_->cloud_.high_band_.Raw();
    }
    params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
    params->PointWrapSampler = RHI::Get().GetGlobalSamplers().point_wrap;
    // Aerial perspective LUTs (per-frame bakes, persistent): bound unconditionally like the
    // compositor does; the UB flag gates the application. Baked every frame the dynamic sky
    // is on, so the content is never stale.
    params->AerialPerspectiveLUT = view->persistent_data_->aerial_perspective_lut_.Raw();
    params->AerialPerspectiveTransmittanceLUT = view->persistent_data_->aerial_perspective_transmittance_lut_.Raw();
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
}

void Renderer::Render_PathTracing (RendererView *view, RenderGraphBuilder &builder) {
    view->did_render_path_tracing_this_frame_ = true;
    if (CVar_RenderOriginSnap.Get() && view->view_common_params_->SnapPosition != glm::vec3(0.0f)) {
        static bool warned = false;
        if (!warned) {
            MI_LOG(MIInfraLogType::kWarning,
                "ReferencePathTracer is disabled while the snapped render-origin experiment is active.");
            warned = true;
        }
        return;
    }

    bool use_dlss = CVar_EnableDLSSRR.Get() && ngx_context_ && ngx_context_->IsInitialized();

    if (use_dlss) {
        Render_PathTracingDLSS(view, builder);
    } else {
        Render_PathTracingAccumulation(view, builder);
    }
}

void Renderer::Render_PathTracingAccumulation (RendererView *view, RenderGraphBuilder &builder) {
    auto ini = RDGShaderInitializationInfo {};
    ini.optional_macros.push_back("MAX_NUM_GRID_LIGHTS=" + std::to_string(CVar_MaxNumGridLights.Get()));
    ini.optional_macros.push_back("NUM_LIGHT_SAMPLER_SAMPLES=" + std::to_string(CVar_NumLightSamplerSamples.Get()));
    auto shader = RDGShaderLibrary::Get().GetShader<ReferencePathTracerShader>(ini);

    if (!view->persistent_data_->path_tracing_film_) {
        view->persistent_data_->path_tracing_film_ = builder.CreateTexture2D(view->film_width_, view->film_height_, PixelFormatType::kR32G32B32A32_FLOAT,
            RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kTransferSrc);
        view->persistent_data_->path_tracing_film_->SetName("PathTracingFilm");
        view->persistent_data_->path_tracing_film_->SetExport();
    }
    auto params = builder.Allocate<ReferencePathTracerShader::ShaderParameters>();

    auto UB = builder.Allocate<ReferencePathTracerUB>();
    {
        UB->FrameIndex = view->persistent_data_->frame_index_;
        UB->EnableAccumulation = CVar_PathTracingEnableAccumulation.Get() ? 1 : 0;
        UB->MaxNumBounces = glm::clamp(CVar_MaxNumBounces.Get(), 1, 256);
        UB->EnvironmentMapLOD = CVar_EnvironmentLightEvaluateLOD.Get();
        UB->EnvironmentMapMultiplier = CVar_EnvironmentLightMultiplier.Get();
        UB->NumMeshLightInstances = (uint)(device_allocator_->GetMeshLightInstanceUberBuffer()->GetAllocationLimitByteOffset() / sizeof(MeshLightInstance));
        UB->Padding = {(uint)glm::clamp(CVar_PTDebugMode.Get(), 0, 6),
                       (CVar_PTAerialPerspective.Get() && CVar_EnableAerialPerspective.Get()
                        && view->persistent_data_->aerial_perspective_lut_) ? 1u : 0u, 0};
        bool camera_dirty = view->camera_ != view->persistent_data_->prev_camera;
        if (CVar_MaxNumBounces.IsDirty() || CVar_PTDebugMode.IsDirty() || CVar_PTAerialPerspective.IsDirty() || camera_dirty) {
            UB->EnableAccumulation = 0;
            CVar_MaxNumBounces.ClearDirty();
            CVar_PTDebugMode.ClearDirty();
            CVar_PTAerialPerspective.ClearDirty();
        }
    }

    FillPathTracerCommonParams(params, view, builder);
    params->UB = UB;
    params->RWRadiance = view->persistent_data_->path_tracing_film_.Raw();
    params->RWDepth = nullptr;
    params->RWNormal = nullptr;
    params->RWMotionVector = nullptr;
    params->RWAlbedo = nullptr;
    params->RWSpecularAlbedo = nullptr;
    params->RWRoughness = nullptr;
    params->RWAlpha = nullptr;

    Helpers::AddTraceRaysPass(builder, shader, params, view->film_width_, view->film_height_);

    // Blit accumulated result to debug_output_ for downstream DrawToOutput
    // Uses Blit instead of Copy because path_tracing_film_ is R32F while debug_output_ is R16F
    Helpers::BlitTexture(builder, view->persistent_data_->path_tracing_film_.Raw(), view->debug_output_.Raw());
}

void Renderer::Render_PathTracingDLSS (RendererView *view, RenderGraphBuilder &builder) {
    // Ensure per-view DLSS-RR context exists
    if (!view->persistent_data_->dlss_rr_context_) {
        view->persistent_data_->dlss_rr_context_ = TRef<DLSSRRContext>(new DLSSRRContext());
        if (!view->persistent_data_->dlss_rr_context_->Initialize(ngx_context_.Raw(), view->film_width_, view->film_height_)) {
            MI_LOG(MIInfraLogType::kWarning, "DLSS-RR: Failed to initialize for view, falling back to accumulation.");
            view->persistent_data_->dlss_rr_context_ = nullptr;
            Render_PathTracingAccumulation(view, builder);
            return;
        }
    }

    auto ini = RDGShaderInitializationInfo {};
    ini.optional_macros.push_back("MAX_NUM_GRID_LIGHTS=" + std::to_string(CVar_MaxNumGridLights.Get()));
    ini.optional_macros.push_back("NUM_LIGHT_SAMPLER_SAMPLES=" + std::to_string(CVar_NumLightSamplerSamples.Get()));
    ini.optional_macros.push_back("ENABLE_DLSS_RR=1");
    auto shader = RDGShaderLibrary::Get().GetShader<ReferencePathTracerShader>(ini);

    // Noisy input radiance — per-frame, no persistence needed (DLSS handles temporal)
    auto noisy_radiance_ref = builder.CreateTexture2D(view->film_width_, view->film_height_, PixelFormatType::kR16G16B16A16_FLOAT);
    auto * noisy_radiance = noisy_radiance_ref.Raw();

    auto params = builder.Allocate<ReferencePathTracerShader::ShaderParameters>();

    auto UB = builder.Allocate<ReferencePathTracerUB>();
    {
        UB->FrameIndex = view->persistent_data_->frame_index_;
        UB->EnableAccumulation = 0;
        UB->MaxNumBounces = glm::clamp(CVar_MaxNumBounces.Get(), 1, 256);
        UB->EnvironmentMapLOD = CVar_EnvironmentLightEvaluateLOD.Get();
        UB->EnvironmentMapMultiplier = CVar_EnvironmentLightMultiplier.Get();
        UB->NumMeshLightInstances = (uint)(device_allocator_->GetMeshLightInstanceUberBuffer()->GetAllocationLimitByteOffset() / sizeof(MeshLightInstance));
        UB->Padding = {(uint)glm::clamp(CVar_PTDebugMode.Get(), 0, 6),
                       (CVar_PTAerialPerspective.Get() && CVar_EnableAerialPerspective.Get()
                        && view->persistent_data_->aerial_perspective_lut_) ? 1u : 0u, 0};
        CVar_MaxNumBounces.ClearDirty();
    }

    FillPathTracerCommonParams(params, view, builder);
    params->UB = UB;
    params->RWRadiance = noisy_radiance;

    auto dlss_rr = view->persistent_data_->dlss_rr_context_;
    params->RWDepth = dlss_rr->GetDepthBuffer();
    params->RWNormal = dlss_rr->GetNormalBuffer();
    params->RWMotionVector = dlss_rr->GetMotionVectorBuffer();
    params->RWAlbedo = dlss_rr->GetAlbedoBuffer();
    params->RWSpecularAlbedo = dlss_rr->GetSpecularAlbedoBuffer();
    params->RWRoughness = dlss_rr->GetRoughnessBuffer();
    params->RWAlpha = dlss_rr->GetAlphaBuffer();

    Helpers::AddTraceRaysPass(builder, shader, params, view->film_width_, view->film_height_);

    // Only reset DLSS-RR history on first frame or resolution change.
    // Camera movement is handled by DLSS internally via motion vectors — do NOT reset on camera dirty.
    bool resolution_changed = dlss_rr->IsResolutionChanged(view->film_width_, view->film_height_);
    bool reset_history = view->persistent_data_->frame_index_ == 0 || resolution_changed;
    dlss_rr->OnResolutionChanged(view->film_width_, view->film_height_);

    auto * dlss_output = dlss_rr->GetDLSSOutput();
    auto * depth = dlss_rr->GetDepthBuffer();
    auto * normal = dlss_rr->GetNormalBuffer();
    auto * motion_vector = dlss_rr->GetMotionVectorBuffer();
    auto * albedo = dlss_rr->GetAlbedoBuffer();
    auto * specular_albedo = dlss_rr->GetSpecularAlbedoBuffer();
    auto * roughness = dlss_rr->GetRoughnessBuffer();
    auto * alpha = dlss_rr->GetAlphaBuffer();
    const glm::vec2 jitter = glm::vec2(view->camera_jitter_);

    // Copy view matrices into the RHI-thread lambda instead of retaining
    // pointers into the view's transient parameter allocation.
    glm::mat4 world_to_view = view->view_common_params_->Camera.WorldToView;
    glm::mat4 view_to_clip = view->view_common_params_->Camera.ViewToNDC;

    builder.AddPass("DLSS Ray Reconstruction", RDGPassFlagBits::kNeverCull,
        [dlss_rr, noisy_radiance, depth, normal, motion_vector, albedo, specular_albedo, roughness, alpha, dlss_output, jitter, reset_history, world_to_view, view_to_clip]
        ([[maybe_unused]] RDGPass * pass, RHICommandQueueGraphics & queue) {
            // Extract Vulkan resource handles on the Render Thread before entering the RHI thread lambda.
            // RDG resource access (GetRHI, RHIGetVulkanTextureInfo) is only valid on the Render Thread.
            auto res_snapshot = dlss_rr->BuildResourceSnapshot(
                noisy_radiance, depth, normal, motion_vector,
                albedo, specular_albedo, roughness, alpha, dlss_output);

            std::array<RHIResource *, 9> retained_resources {
                noisy_radiance->GetRHI(), depth->GetRHI(), normal->GetRHI(),
                motion_vector->GetRHI(), albedo->GetRHI(),
                specular_albedo->GetRHI(), roughness->GetRHI(), alpha->GetRHI(),
                dlss_output->GetRHI()
            };
            queue.RHIExecute([=]([[maybe_unused]] RHICommandQueueBase & q) {
                dlss_rr->Evaluate_RHI(
                    res_snapshot,
                    jitter.x, jitter.y,
                    reset_history,
                    &world_to_view[0][0],
                    &view_to_clip[0][0]
                );
            }, retained_resources);
        })
        // Use precise storage access flags (not kShaderRead which includes kShaderSampledRead).
        // DLSS-RR reads all inputs as UAV (storage read via Load), not as sampled textures.
        // DLSS-RR internally dispatches compute shaders, so kCompute is the correct stage mask.
        ->AddTexture(noisy_radiance, RHITextureLayoutType::kGeneral,
            RHIGPUAccessFlagBits::kShaderStorageRead, RHIPipelineStageFlagBits::kCompute)
        ->AddTexture(depth, RHITextureLayoutType::kGeneral,
            RHIGPUAccessFlagBits::kShaderStorageRead, RHIPipelineStageFlagBits::kCompute)
        ->AddTexture(normal, RHITextureLayoutType::kGeneral,
            RHIGPUAccessFlagBits::kShaderStorageRead, RHIPipelineStageFlagBits::kCompute)
        ->AddTexture(motion_vector, RHITextureLayoutType::kGeneral,
            RHIGPUAccessFlagBits::kShaderStorageRead, RHIPipelineStageFlagBits::kCompute)
        ->AddTexture(albedo, RHITextureLayoutType::kGeneral,
            RHIGPUAccessFlagBits::kShaderStorageRead, RHIPipelineStageFlagBits::kCompute)
        ->AddTexture(specular_albedo, RHITextureLayoutType::kGeneral,
            RHIGPUAccessFlagBits::kShaderStorageRead, RHIPipelineStageFlagBits::kCompute)
        ->AddTexture(roughness, RHITextureLayoutType::kGeneral,
            RHIGPUAccessFlagBits::kShaderStorageRead, RHIPipelineStageFlagBits::kCompute)
        ->AddTexture(alpha, RHITextureLayoutType::kGeneral,
            RHIGPUAccessFlagBits::kShaderStorageRead, RHIPipelineStageFlagBits::kCompute)
        ->AddTexture(dlss_output, RHITextureLayoutType::kGeneral,
            RHIGPUAccessFlagBits::kShaderStorageRW, RHIPipelineStageFlagBits::kCompute);

    // Copy DLSS denoised result to debug_output_ for downstream DrawToOutput
    Helpers::CopyTexture(builder, dlss_output, view->debug_output_.Raw());
}

MI_NAMESPACE_END
