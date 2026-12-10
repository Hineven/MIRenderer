/*
 * Created: 2025/4/13
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <algorithm>
#include <cstring>
#include <ranges>

#include "shaders/shared/SharedRenderable.hlsl"

#include <barrier>
#include <core/infra.h>
#include <rhi/rhi_as.h>
#include <rhi/rhi_ptlas.h>
#include <rdg/rdg_builder.h>
#include <rdg/rdg_cmd.h>

#include <renderer/mi_renderer.h>
#include <renderer/mi_static_mesh.h>
#include <renderer/mi_renderer_view.h>
#include <renderer/mi_material.h>
#include <renderer/mi_rt_instances.h>

#include "core/util/debug_prof.h"
#include "core/util/unordered_hashing.h"
#include "rdg/rdg_helper.h"
#include "renderer/mi_cvar.h"
#include "renderer/mi_noise.h"
#include "rdg/rdg_ray_tracing_registry.h"
#include "renderer/r_denoiser.h"
#include "renderer/r_diffuse_direct_lighting.h"
#include "renderer/r_sun_shadow_lighting.h"
#include "renderer/r_sun_shadow_denoiser.h"
#include "renderer/r_diffuse_indirect_lighting.h"
#include "renderer/r_specular_indirect_lighting.h"
#include "renderer/r_specular_denoiser.h"
#include "include/renderer/r_geometry_buffer.h"
#include "renderer/r_internal_common.h"
#include "renderer/r_light_structure.h"
#include "renderer/r_persistent.h"
#include "renderer/r_cloud.h"
#include "renderer/r_volume_grid_direct_lighting.h"
#include "renderer/r_world_radiance_cache.h"
#include "renderer/r_translucent.h"
#include "renderer/r_auto_exposure.h"

#include "dlss/ngx_context.h"
#include "dlss/dlss_rr_context.h"

MI_NAMESPACE_BEGIN
static CVar<int> CVar_FinalOutputType(
    "r.debug.final_output_type",
    "Final output on screen.\n"
    "0 - Radiance\n"
    "1 - Albedo\n"
    "...\n",
    0
);

static CVar<bool> CVar_EnableTAA(
    "r.postprocessing.enable_taa",
    "Enable temporal anti-aliasing before tonemapping.",
    true
);

CVar<bool> CVar_DrawRegistryEnable(
    "r.draw_registry.enable",
    "Use persistent draw records, CPU reference culling and sparse indirect commands for the main raster.",
    true
);
CVar<bool> CVar_DrawRegistryGPUCulling(
    "r.draw_registry.gpu_culling",
    "Emit sparse draw commands on the GPU instead of using the CPU reference culling path.",
    false
);
CVar<bool> CVar_DrawRegistryGPUDraw(
    "r.draw_registry.gpu_draw",
    "Allow raster passes to consume GPU-generated indirect commands. Used for command-buffer validation.",
    false
);
CVar<bool> CVar_DrawRegistryHistoryHiZ(
    "r.draw_registry.history_hiz",
    "Allow the GPU draw emitter to use compatible History HiZ occlusion tests.",
    false
);
CVar<bool> CVar_SunShadowEnable(
    "r.sun_shadow.enable",
    "Generate sun-shadow clipmap depth through the shared GPU culling path.",
    true
);
CVar<bool> CVar_SunShadowDebugCulling(
    "r.sun_shadow.debug_culling",
    "Build and export L0 sun-shadow culling without consuming the commands in a depth draw.",
    false
);
CVar<bool> CVar_SunShadowDebugDepth(
    "r.sun_shadow.debug_depth",
    "Consume L0 sun-shadow commands in a depth-only array-layer raster pass.",
    false
);

Renderer::Renderer() {

}

Renderer::~Renderer() {

}

static Renderer * g_renderer = nullptr;

Renderer *Renderer::GetPointer() {
    return g_renderer;
}

Renderer &Renderer::Get() {
    if (!g_renderer) g_renderer = new Renderer();
    return * g_renderer;
}

void Renderer::DestroySingleton() {
    if (g_renderer) {
        delete g_renderer;
        g_renderer = nullptr;
    }
}

void Renderer::FrameContext::Init() {

}

void Renderer::FrameContext::Deinit() {
    visible_renderables.clear();
    main_visible_set.Clear();
    d_draw_item_cull_data = nullptr;
    deferred_static_meshes = {};
    forward_static_meshes = {};
    light_structure = {};
}

TRef<RendererExports> Renderer::Render(RendererView * view, RenderGraphBuilder & builder) {
    const auto render_time = std::chrono::steady_clock::now();
    if (view->last_render_time_.time_since_epoch().count() != 0) {
        view->delta_time_seconds_ = std::max(0.0f,
            std::chrono::duration<float>(render_time - view->last_render_time_).count());
    }
    view->last_render_time_ = render_time;
    view->time_seconds_ += view->delta_time_seconds_;

    TRef<RendererExports> exports(new RendererExports());
    struct RenderFunctionContext {
        Renderer * r_;
        RenderFunctionContext (Renderer * r): r_(r) {
            r_->ctx.Init();
        }
        ~RenderFunctionContext() {
            r_->ctx.Deinit();
        }
    } context_holder(this);

    if (!view->scene_) {
        MI_WARN("World is not present in the view.");
        return exports;
    }
    if (!view->scene_->GetDeviceScene()) {
        MI_WARN("Device scene is not present in the world.");
        return exports;
    }

    view->InitFrame();
    view->cpu_profile_.Reset();
    RendererViewCpuScope total_scope(view->cpu_profile_.renderer_total_ms);
    draw_registry_.AdvanceFrame();
    exports->RegisterResource("radiance", view->radiance_.Raw());
    exports->RegisterResource("overlay", view->overlay_.Raw());

    // Stage history buffers for motion vectors (GPU-side copy before the current frame)
    {
        auto curr_transform = builder.Import(
            view->scene_->GetDeviceScene()->d_renderable_transforms_.Raw(),
            RHIGPUAccessFlagBits::kTransferWrite | RHIGPUAccessFlagBits::kShaderRead,
            RHIPipelineStageFlagBits::kAllGraphics | RHIPipelineStageFlagBits::kRayTracing
            | RHIPipelineStageFlagBits::kCompute | RHIPipelineStageFlagBits::kTransfer
        );
        auto prev_transform = builder.Import(
            device_allocator_->GetPrevRenderableTransformBuffer(),
            RHIGPUAccessFlagBits::kTransferWrite | RHIGPUAccessFlagBits::kShaderRead,
            RHIPipelineStageFlagBits::kAllGraphics | RHIPipelineStageFlagBits::kRayTracing
            | RHIPipelineStageFlagBits::kCompute | RHIPipelineStageFlagBits::kTransfer
        );
        auto curr_world_base = builder.Import(
            view->scene_->GetDeviceScene()->d_renderable_world_bases_.Raw(),
            RHIGPUAccessFlagBits::kTransferWrite | RHIGPUAccessFlagBits::kShaderRead,
            RHIPipelineStageFlagBits::kAllGraphics | RHIPipelineStageFlagBits::kRayTracing
            | RHIPipelineStageFlagBits::kCompute | RHIPipelineStageFlagBits::kTransfer
        );
        auto prev_world_base = builder.Import(
            device_allocator_->GetPrevRenderableWorldBaseBuffer(),
            RHIGPUAccessFlagBits::kTransferWrite | RHIGPUAccessFlagBits::kShaderRead,
            RHIPipelineStageFlagBits::kAllGraphics | RHIPipelineStageFlagBits::kRayTracing
            | RHIPipelineStageFlagBits::kCompute | RHIPipelineStageFlagBits::kTransfer
        );
        auto curr_hash = builder.Import(
            device_allocator_->GetRenderableHashBuffer(),
            RHIGPUAccessFlagBits::kTransferWrite | RHIGPUAccessFlagBits::kShaderRead,
            RHIPipelineStageFlagBits::kAllGraphics | RHIPipelineStageFlagBits::kRayTracing
            | RHIPipelineStageFlagBits::kCompute | RHIPipelineStageFlagBits::kTransfer
        );
        auto prev_hash = builder.Import(
            device_allocator_->GetPrevRenderableHashBuffer(),
            RHIGPUAccessFlagBits::kTransferWrite | RHIGPUAccessFlagBits::kShaderRead,
            RHIPipelineStageFlagBits::kAllGraphics | RHIPipelineStageFlagBits::kRayTracing
            | RHIPipelineStageFlagBits::kCompute | RHIPipelineStageFlagBits::kTransfer
        );
        builder.AddPass("StageRenderableHistory", RDGPassFlagBits::kNeverCull,
            [curr_transform, prev_transform, curr_world_base, prev_world_base, curr_hash, prev_hash](
                [[maybe_unused]] RDGPass * pass, RHICommandQueueGraphics & queue) {
                queue.CopyBuffer(curr_transform->GetRHI(), prev_transform->GetRHI());
                queue.CopyBuffer(curr_world_base->GetRHI(), prev_world_base->GetRHI());
                queue.CopyBuffer(curr_hash->GetRHI(), prev_hash->GetRHI());
            })
            ->AddBufferH(prev_transform, RHIGPUAccessFlagBits::kTransferWrite)
            ->AddBufferH(curr_transform, RHIGPUAccessFlagBits::kTransferRead)
            ->AddBufferH(prev_world_base, RHIGPUAccessFlagBits::kTransferWrite)
            ->AddBufferH(curr_world_base, RHIGPUAccessFlagBits::kTransferRead)
            ->AddBufferH(prev_hash, RHIGPUAccessFlagBits::kTransferWrite)
            ->AddBufferH(curr_hash, RHIGPUAccessFlagBits::kTransferRead);
    }

    // Allocate and set view->view_common_params_
    view->SetupViewCommonShaderParameters(builder);
    // Allocate and set view->debug_common_params_
    view->SetupDebugCommonShaderParameters(builder);

    mi_assert(view->persistent_data_->view_index_ == 0, "Only one view is supported for now");
    auto all_renderables = view->scene_->GetRenderables();

    // Update dirty renderables with custom logic. Triggered on explicit dirty OR
    // transform-dirty: a transform change may need per-renderable recomputation
    // (e.g. GigaVoxelInstance rebuilds its cached per-chunk instances with the new
    // transform here). This runs before the TLAS gather below, so IsTransformDirty()
    // is still true here (ClearTransformDirty happens in the gather loop).
    {
        RendererViewCpuScope scope(view->cpu_profile_.renderable_update_ms);
        for (auto & e : all_renderables) {
            if (e && (e->IsDirty() || e->IsTransformDirty())) {
                e->Update(view, builder);
            }
        }
    }

    // Update scene AABB
    view->scene_->UpdateAABB();

    // If the scene contains any VolumeGrid, enable related rendering.
    // Defaults to false and is flipped on below when a volume renderable is found.
    // When false, volume_*_lighting_ stay null and downstream passes (denoiser/composition)
    // bind them as nullptr -> treated as pure-black. No unwritten-texture flicker.
    bool should_render_volume_lighting = false;

    // Gather renderable common data for upload
    std::vector<glm::mat4x3> renderable_transforms;
    std::vector<glm::ivec4> renderable_world_bases;
    std::vector<glm::mat4x3> renderable_inverse_transforms;
    std::vector<glm::mat3x3> renderable_normal_transforms;
    std::vector<RenderableHeader> renderable_headers;
    std::vector<uint32_t> renderable_hashes;
    {
        renderable_transforms.reserve(all_renderables.size());
        renderable_world_bases.reserve(all_renderables.size());
        renderable_inverse_transforms.reserve(all_renderables.size());
        renderable_headers.reserve(all_renderables.size());
        renderable_hashes.reserve(all_renderables.size());
        for (const auto& [i, e] : all_renderables | std::views::enumerate) {
            glm::mat4x3 to_base {};
            glm::ivec4 world_base {};
            glm::mat4x3 to_local {};
            glm::mat3x3 normal_transform {};
            RenderableHeader renderable_header {};
            uint32_t renderable_hash = 0;
            if (e) {
                to_base = e->GetBaseTransform().to_base_transform;
                world_base = glm::ivec4(e->GetBaseTransform().world_base, 0);
                to_local = glm::mat4x3(e->GetTransform().GetToLocalTransformMatrix());
                normal_transform = glm::transpose(glm::inverse(glm::mat3(to_base)));
                renderable_header = e->GetDeviceRenderableHeader();
                renderable_hash = e->GetHash();
                if (e->IsVisible()) {
                    if (e->GetType() == RenderableType::kVolumeGridInstance) {
                        should_render_volume_lighting = true;
                    }
                }
            }
            renderable_transforms.push_back(to_base);
            renderable_world_bases.push_back(world_base);
            renderable_inverse_transforms.push_back(to_local);
            renderable_normal_transforms.push_back(normal_transform);
            renderable_headers.push_back(renderable_header);
            renderable_hashes.push_back(renderable_hash);
        }
    }
    // Upload renderable transforms and headers
    view->upload_context_.Add(
        builder.Import(view->scene_->GetDeviceScene()->d_renderable_transforms_.Raw(),
            RHIGPUAccessFlagBits::kAll, RHIPipelineStageFlagBits::kAll),
        renderable_transforms.data(),
        renderable_transforms.size() * sizeof(glm::mat4x3));
    view->upload_context_.Add(
        builder.Import(view->scene_->GetDeviceScene()->d_renderable_world_bases_.Raw(),
            RHIGPUAccessFlagBits::kAll, RHIPipelineStageFlagBits::kAll),
        renderable_world_bases.data(),
        renderable_world_bases.size() * sizeof(glm::ivec4));
    view->upload_context_.Add(
        builder.Import(view->scene_->GetDeviceScene()->d_renderable_inverse_transforms_.Raw(),
            RHIGPUAccessFlagBits::kAll, RHIPipelineStageFlagBits::kAll),
        renderable_inverse_transforms.data(),
        renderable_inverse_transforms.size() * sizeof(glm::mat4x3));
    view->upload_context_.Add(
        builder.Import(view->scene_->GetDeviceScene()->d_renderable_normal_transforms_.Raw(),
            RHIGPUAccessFlagBits::kAll, RHIPipelineStageFlagBits::kAll),
        renderable_normal_transforms.data(),
        renderable_normal_transforms.size() * sizeof(glm::mat3x3)
    );
    view->upload_context_.Add(
        builder.Import(view->scene_->GetDeviceScene()->d_renderable_headers_.Raw(),
            RHIGPUAccessFlagBits::kAll, RHIPipelineStageFlagBits::kAll),
        renderable_headers.data(),
        renderable_headers.size() * sizeof(RenderableHeader)
    );
    // Upload renderable hashes
    view->upload_context_.Add(
        builder.Import(device_allocator_->GetRenderableHashBuffer(),
            RHIGPUAccessFlagBits::kAll, RHIPipelineStageFlagBits::kAll),
        renderable_hashes.data(),
        renderable_hashes.size() * sizeof(uint32_t)
    );

    // Synchronize each owner's persistent RT set. Multi-BLAS renderables write
    // only their dirty instances; the table retains everything else.
    auto * scene_ds = view->scene_->GetDeviceScene();
    auto * rt_table = scene_ds->rt_instance_table_.Raw();
    {
        RendererViewCpuScope scope(view->cpu_profile_.rt_instance_sync_ms);
        for (auto * renderable : all_renderables) {
            if (!renderable) continue;
            auto & instances = renderable->GetRTInstances();
            instances.SetActive(renderable->IsVisible() && renderable->IsRayTraced()
                && !renderable->IsEmpty());
            renderable->SyncRTInstances();
            renderable->ClearTransformDirty();
            renderable->SetBLASUpdated(false);
        }
    }

    auto ptlas_plan = rt_table->PrepareBuild(view->render_base_);
    ctx.visible_renderables.reserve(all_renderables.size());
    for (auto * renderable : all_renderables) {
        if (renderable && renderable->IsVisible()) ctx.visible_renderables.push_back(renderable);
    }
    view->cpu_profile_.ptlas_dirty_partition_count += ptlas_plan.dirty_partition_count;
    view->cpu_profile_.rt_instance_reused_slot_count += ptlas_plan.reused_slot_count;
    view->cpu_profile_.ptlas_full_rebuild_count += ptlas_plan.recreate ? 1u : 0u;
    view->cpu_profile_.ptlas_full_rewrite_count += ptlas_plan.rewrite_all ? 1u : 0u;
    TRef<RDGBuffer> ptlas_write_data_buffer {};
    TRef<RDGBuffer> ptlas_update_data_buffer {};
    std::vector<uint64_t> ptlas_write_data;
    std::vector<uint64_t> ptlas_update_data;
    // Prepare only the dirty PTLAS operations. A full rewrite enumerates the
    // canonical table capacity; incremental updates enumerate just its dirty slots.
    {
        RendererViewCpuScope scope(view->cpu_profile_.ptlas_write_ms);
        if (ptlas_plan.recreate) {
            const auto sizes = RHI::Get().GetPartitionedTLASBuildSizes(ptlas_plan.input);
            scene_ds->PTLAS_ = RHI::Get().CreatePartitionedTLAS(
                sizes.acceleration_structure_size, ptlas_plan.input);
            rt_table->SetPTLAS(scene_ds->PTLAS_);
        }

        const auto make_write_instance = [&](uint32_t slot_index) {
            RHIPartitionedTLASWriteInstance result {};
            result.instance_index = slot_index;
            if (slot_index >= rt_table->GetSlotStorageCount()) {
                result.partition_index = 0;
                return result;
            }
            const auto & desc = rt_table->GetSlotDescriptor(slot_index);
            const bool trace_active = rt_table->IsSlotTraceActive(slot_index);
            result.instance_id = desc.instance_custom_index;
            result.instance_mask = desc.instance_mask;
            result.instance_contribution_to_hit_group_index =
                desc.instance_contribution_to_hit_group_index;
            result.partition_index = rt_table->GetSlotPartitionIndex(slot_index);
            result.acceleration_structure = trace_active && desc.blas
                ? desc.blas->GetDeviceAddress() : 0;
            const auto to_render = desc.transform.GetToRenderTransformMatrix(view->render_base_);
            for (int x = 0; x < 4; ++x) {
                for (int y = 0; y < 3; ++y) result.transform[y * 4 + x] = to_render[x][y];
            }
            const auto culling_flags = rt_table->GetSlotOwnerType(slot_index)
                    == RenderableType::kGigaVoxelInstance
                ? RHIPTLASInstanceFlagBits::kNone
                : RHIPTLASInstanceFlagBits::kDisableTriangleCulling;
            if (result.partition_index != kPTLASPartitionIndexGlobal && desc.explicit_aabb.IsValid()) {
                const AABB render_aabb = desc.explicit_aabb.ToRender(view->render_base_);
                result.explicit_aabb[0] = render_aabb.min.x;
                result.explicit_aabb[1] = render_aabb.min.y;
                result.explicit_aabb[2] = render_aabb.min.z;
                result.explicit_aabb[3] = render_aabb.max.x;
                result.explicit_aabb[4] = render_aabb.max.y;
                result.explicit_aabb[5] = render_aabb.max.z;
                result.instance_flags = RHIPTLASInstanceFlagBits::kEnableExplicitAABB | culling_flags;
            } else {
                result.instance_flags = culling_flags;
            }
            return result;
        };

        std::vector<RHIPartitionedTLASWriteInstance> write_instances;
        if (ptlas_plan.rewrite_all) {
            write_instances.reserve(ptlas_plan.input.instance_count);
            for (uint32_t i = 0; i < ptlas_plan.input.instance_count; ++i) {
                write_instances.push_back(make_write_instance(i));
            }
        } else {
            write_instances.reserve(ptlas_plan.write_slots.size());
            for (const uint32_t slot : ptlas_plan.write_slots) {
                write_instances.push_back(make_write_instance(slot));
            }
        }
        if (!write_instances.empty()) {
#ifndef NDEBUG
            for (const auto & instance : write_instances) {
                mi_check(instance.instance_index < ptlas_plan.input.instance_count,
                    "PTLAS instance index exceeds its configured capacity.");
                mi_check(instance.partition_index == kPTLASPartitionIndexGlobal
                        || instance.partition_index < ptlas_plan.input.partition_count,
                    "PTLAS partition index exceeds its configured capacity.");
            }
#endif
            const uint32_t count = static_cast<uint32_t>(write_instances.size());
            const auto stride = RHI::Get().GetPartitionedTLASWriteInstanceStride();
            const size_t bytes = count * stride;
            ptlas_write_data_buffer = builder.CreateBuffer(
                RHIBufferUsageFlagBits::kAccelerationStructureBuildInput, bytes);
            ptlas_write_data_buffer->SetName("PTLASWriteInstances");
            ptlas_write_data.resize((bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t));
            RHI::Get().CreatePartitionedTLASWriteInstances(
                count, write_instances.data(), ptlas_write_data.data());
            view->upload_context_.Add(ptlas_write_data_buffer.Raw(), ptlas_write_data.data(), bytes);
        }
        view->cpu_profile_.ptlas_write_instance_count += static_cast<uint32_t>(write_instances.size());

        std::vector<RHIPartitionedTLASUpdateInstance> update_instances;
        update_instances.reserve(ptlas_plan.update_slots.size());
        for (const uint32_t slot : ptlas_plan.update_slots) {
            const auto & desc = rt_table->GetSlotDescriptor(slot);
            update_instances.push_back({slot, desc.instance_contribution_to_hit_group_index,
                rt_table->IsSlotTraceActive(slot) && desc.blas ? desc.blas->GetDeviceAddress() : 0});
        }
        if (!update_instances.empty()) {
            const size_t bytes = update_instances.size() * sizeof(RHIPartitionedTLASUpdateInstance);
            ptlas_update_data_buffer = builder.CreateBuffer(
                RHIBufferUsageFlagBits::kAccelerationStructureBuildInput, bytes);
            ptlas_update_data_buffer->SetName("PTLASUpdateInstances");
            ptlas_update_data.resize((bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t));
            std::memcpy(ptlas_update_data.data(), update_instances.data(), bytes);
            view->upload_context_.Add(ptlas_update_data_buffer.Raw(), ptlas_update_data.data(), bytes);
        }
        view->cpu_profile_.ptlas_update_instance_count += static_cast<uint32_t>(update_instances.size());
    }

    // Sync persistent draw records before the legacy emitters. The emitters are
    // switched to this registry in a separate step so their outputs can be compared.
    {
        RendererViewCpuScope scope(view->cpu_profile_.draw_registry_sync_ms);
        draw_registry_adapter_->Sync(all_renderables);
    }
    {
        RendererViewCpuScope scope(view->cpu_profile_.draw_transform_upload_ms);
        Render_UploadGigaVoxelTransforms(view, builder);
    }
    if (CVar_DrawRegistryEnable.Get()) {
        if (CVar_DrawRegistryGPUCulling.Get() || CVar_SunShadowEnable.Get()
            || CVar_SunShadowDebugCulling.Get() || CVar_SunShadowDebugDepth.Get()) {
            std::vector<DrawItemCullData> item_data;
            draw_registry_.BuildItemCullData(view->render_base_, item_data);
            if (!item_data.empty()) {
                const size_t item_data_bytes = item_data.size() * sizeof(DrawItemCullData);
                ctx.d_draw_item_cull_data = RDGBuffer::Create(
                    RHIBufferUsageFlagBits::kStorage, item_data_bytes);
                ctx.d_draw_item_cull_data->SetName("DrawRegistryItemCullData");
                // Cull passes are built before the batched upload pass. Their
                // item mirror therefore needs an earlier, explicitly ordered upload.
                Helpers::UploadWithRDG(builder, ctx.d_draw_item_cull_data.Raw(),
                    item_data.data(), item_data_bytes);
            }
        }
        if (!CVar_DrawRegistryGPUCulling.Get()) {
            CullDrawItemsCPU(draw_registry_, view->main_cull_view_, DrawPassFlagBits::kMainRaster,
                ctx.main_visible_set, false);
        }
    }
    // Prepare static mesh draw commands
    Render_PrepareStaticMeshes(view, builder);
    // Prepare GigaVoxel VC per-chunk draw commands
    Render_PrepareGigaVoxel(view, builder);

    // Pre-allocate RDG resources that may be used among multiple lighting stages
    view->CreateSharedResources(builder, should_render_volume_lighting);
    // Pre-allocate shared view persistent data among multiple lighting stages
    view->MakeSurePersistentDataExists(builder);
    Render_PrepareSunShadow(view, builder);

    // Prepare light structure upload data (per-frame buffers for mesh light instances)
    Render_PrepareLightStructure(view, builder);

    // Fire batched uploads to the RDG
    view->upload_context_.Fire(builder);

    const bool ptlas_has_build = ptlas_plan.active_instance_count > 0
        && (ptlas_plan.recreate || ptlas_plan.rewrite_all
            || ptlas_write_data_buffer || ptlas_update_data_buffer);
    if (ptlas_has_build) {
        auto indirect_cmds_buffer = builder.CreateBuffer(
            RHIBufferUsageFlagBits::kAccelerationStructureBuildInput | RHIBufferUsageFlagBits::kIndirect, 256);
        auto indirect_count_buffer = builder.CreateBuffer(
            RHIBufferUsageFlagBits::kAccelerationStructureBuildInput | RHIBufferUsageFlagBits::kIndirect, 16);
        const auto scratch_sizes = RHI::Get().GetPartitionedTLASBuildSizes(ptlas_plan.input);
        auto scratch_buffer = builder.CreateBuffer(
            RHIBufferUsageFlagBits::kAccelerationStructureScratch, scratch_sizes.build_scratch_size);
        const uint32_t write_count = static_cast<uint32_t>(
            ptlas_plan.rewrite_all ? ptlas_plan.input.instance_count : ptlas_plan.write_slots.size());
        const uint32_t update_count = static_cast<uint32_t>(ptlas_plan.update_slots.size());
        auto * pass = builder.AddPass("BuildPartitionedTLAS", RDGPassType::kGeneric,
            RDGPassFlagBits::kNeverCull, {}, {}, {},
            [write_raw = ptlas_write_data_buffer.Raw(), update_raw = ptlas_update_data_buffer.Raw(),
                input = ptlas_plan.input, indirect_cmds_raw = indirect_cmds_buffer.Raw(),
                indirect_count_raw = indirect_count_buffer.Raw(), scratch_raw = scratch_buffer.Raw(),
                recreate = ptlas_plan.recreate, scene_ds, rt_table, write_count, update_count](
                    RDGPass *, RHICommandQueueGraphics & queue) {
                // The deferred RHI command retains this span until execution.
                auto * ops = queue.Allocate<RHIPartitionedTLASBuildOp[]>(2);
                uint32_t op_count = 0;
                if (write_count) {
                    auto & op = ops[op_count++];
                    op.op_type = RHIPTLASOpType::kWriteInstance;
                    op.arg_count = write_count;
                    const auto rhi = write_raw->GetRHI();
                    op.arg_data = rhi.buffer->GetDeviceAddress() + rhi.offset;
                    op.arg_stride = RHI::Get().GetPartitionedTLASWriteInstanceStride();
                }
                if (update_count) {
                    auto & op = ops[op_count++];
                    op.op_type = RHIPTLASOpType::kUpdateInstance;
                    op.arg_count = update_count;
                    const auto rhi = update_raw->GetRHI();
                    op.arg_data = rhi.buffer->GetDeviceAddress() + rhi.offset;
                    op.arg_stride = sizeof(RHIPartitionedTLASUpdateInstance);
                }
                RHIPartitionedTLAS * src_ptlas = recreate ? nullptr : rt_table->GetPTLAS().Raw();
                queue.PartitionedTLASBarrier(scene_ds->PTLAS_.Raw(),
                    RHIPipelineStageFlagBits::kAll, RHIPipelineStageFlagBits::kAccelerationStructureBuild,
                    RHIGPUAccessFlagBits::kAccelerationStructureRead | RHIGPUAccessFlagBits::kAccelerationStructureWrite,
                    RHIGPUAccessFlagBits::kAccelerationStructureRead | RHIGPUAccessFlagBits::kAccelerationStructureWrite);
                queue.BuildPartitionedTLAS(scene_ds->PTLAS_.Raw(), src_ptlas, scratch_raw->GetRHI(),
                    std::span<const RHIPartitionedTLASBuildOp>(ops, op_count),
                    indirect_cmds_raw->GetRHI(), indirect_count_raw->GetRHI(), input);
                queue.PartitionedTLASBarrier(scene_ds->PTLAS_.Raw(),
                    RHIPipelineStageFlagBits::kAccelerationStructureBuild, RHIPipelineStageFlagBits::kAll,
                    RHIGPUAccessFlagBits::kAccelerationStructureRead | RHIGPUAccessFlagBits::kAccelerationStructureWrite,
                    RHIGPUAccessFlagBits::kAccelerationStructureRead | RHIGPUAccessFlagBits::kAccelerationStructureWrite);
            });
        pass->AddPTLASH_NoAutomaticBarrier(scene_ds->PTLAS_.Raw(),
            RHIGPUAccessFlagBits::kRW, RHIPipelineStageFlagBits::kAccelerationStructureBuild);
        if (ptlas_write_data_buffer) {
            pass->AddBuffer(ptlas_write_data_buffer.Raw(), RHIGPUAccessFlagBits::kRead,
                RHIPipelineStageFlagBits::kAccelerationStructureBuild);
        }
        if (ptlas_update_data_buffer) {
            pass->AddBuffer(ptlas_update_data_buffer.Raw(), RHIGPUAccessFlagBits::kRead,
                RHIPipelineStageFlagBits::kAccelerationStructureBuild);
        }
        pass->AddBuffer(indirect_cmds_buffer.Raw(), RHIGPUAccessFlagBits::kRW,
            RHIPipelineStageFlagBits::kTransfer | RHIPipelineStageFlagBits::kAccelerationStructureBuild);
        pass->AddBuffer(indirect_count_buffer.Raw(), RHIGPUAccessFlagBits::kRW,
            RHIPipelineStageFlagBits::kTransfer | RHIPipelineStageFlagBits::kAccelerationStructureBuild);
        pass->AddBuffer(scratch_buffer.Raw(), RHIGPUAccessFlagBits::kRW,
            RHIPipelineStageFlagBits::kAccelerationStructureBuild);
    }
    if (ptlas_plan.teardown) scene_ds->PTLAS_ = nullptr;
    rt_table->FinishBuild(ptlas_plan);

    if (view->g_buffer_) {
        exports->RegisterResource("depth", view->g_buffer_->G_depth_.Raw());
        exports->RegisterResource("transmittance", view->g_buffer_->G_transmittance_.Raw());
        exports->RegisterResource("visibility", view->g_buffer_->G_visibility_.Raw());
        exports->RegisterResource("albedo", view->g_buffer_->G_albedo_.Raw());
        exports->RegisterResource("normal", view->g_buffer_->G_normal_.Raw());
        exports->RegisterResource("geometry_normal", view->g_buffer_->G_geometry_normal_.Raw());
        exports->RegisterResource("motion_vector", view->g_buffer_->G_motion_vector_.Raw());
        if (view->g_buffer_->L_layer_) {
            exports->RegisterResource("liquid_depth", view->g_buffer_->L_depth_.Raw());
            exports->RegisterResource("liquid_motion_vector", view->g_buffer_->L_motion_vector_.Raw());
            exports->RegisterResource("liquid_layer", view->g_buffer_->L_layer_.Raw());
            exports->RegisterResource("liquid_normal", view->g_buffer_->L_normal_.Raw());
            exports->RegisterResource("liquid_shaded", view->g_buffer_->L_shaded_.Raw());
            exports->RegisterResource("liquid_radiance", view->g_buffer_->L_radiance_.Raw());
            exports->RegisterResource("translucent_under", view->g_buffer_->T_under_.Raw());
            exports->RegisterResource("translucent_front", view->g_buffer_->T_front_.Raw());
        }
    }

    // Build light structure for light sampling.
    Render_BuildLightStructure(view, builder);

    // Update dynamic sky (if enabled)
    Render_UpdateTransmittanceLUT(view, builder);
    Render_UpdateMultiScatterLUTs(view, builder);
    Render_UpdateAerialPerspectiveLUT(view, builder);
    Render_UpdateDynamicSky(view, builder);

    // Clear G buffers
    builder.AddPass("ClearBuffers", {},
        [view]([[maybe_unused]] RDGPass * pass, RHICommandQueueGraphics & queue) {
        queue.ClearTexture(view->g_buffer_->G_normal_->GetRHI(), {});
        queue.ClearTexture(view->g_buffer_->G_albedo_->GetRHI(), {});
        queue.ClearTexture(view->g_buffer_->G_metallic_roughness_->GetRHI(), {});
        queue.ClearTexture(view->g_buffer_->G_emission_->GetRHI(), {});
        queue.ClearTexture(view->g_buffer_->G_flags_->GetRHI(), {});
        // G_transmittance uses multiplicative semantics. 1: no volumetric blocker.
        queue.ClearTexture(view->g_buffer_->G_transmittance_->GetRHI(), {1.f, 1.f, 1.f, 1.f});
        queue.ClearTexture(view->shadow_map_moments_->GetRHI(), {});
    })
    ->AddTextureH(view->g_buffer_->G_normal_.Raw(), RDGTextureUsageType::kTransferWrite)
    ->AddTextureH(view->g_buffer_->G_albedo_.Raw(), RDGTextureUsageType::kTransferWrite)
    ->AddTextureH(view->g_buffer_->G_metallic_roughness_.Raw(), RDGTextureUsageType::kTransferWrite)
    ->AddTextureH(view->g_buffer_->G_emission_.Raw(), RDGTextureUsageType::kTransferWrite)
    ->AddTextureH(view->g_buffer_->G_flags_.Raw(), RDGTextureUsageType::kTransferWrite)
    ->AddTextureH(view->g_buffer_->G_transmittance_.Raw(), RDGTextureUsageType::kTransferWrite)
    ->AddTextureH(view->shadow_map_moments_.Raw(), RDGTextureUsageType::kTransferWrite);

    // Shadow map
    Render_DrawShadowMap(view, builder);

    // Static meshes
    Render_DrawDeferredStaticMeshes(view, builder);
    // GigaVoxel VC chunks (layers on top of static-mesh visibility/depth).
    Render_DrawGigaVoxelVC(view, builder);
    Render_FixGigaVoxelVisibilityHoles(view, builder);
    Render_DrawSunShadow(view, builder);
    // Unified visibility decode -> G-buffer.
    Render_DecodeVisibility(view, builder);
    // The shared liquid G-buffer starts from the binary depth and motion
    // vectors. Each renderable's liquid raster pass loads and fills it.
    Render_PrepareLiquidLayer(view, builder);
    Render_DrawGigaVoxelLiquid(view, builder);
    Render_ResolveLiquidSurface(view, builder);
    Render_PrepareTranslucent(view, builder);
    Render_EmitGigaVoxelTranslucent(view, builder);
    Render_SortAndDrawTranslucent(view, builder);
    if (view->translucent_ && view->translucent_->readback) {
        exports->RegisterResource("translucent_requested_count", view->translucent_->requested_count.Raw());
        exports->RegisterResource("translucent_draw_count", view->translucent_->draw_count.Raw());
        exports->RegisterResource("translucent_readback", view->translucent_->readback.Raw());
        exports->RegisterResource("translucent_sorted_indirection", view->translucent_->values_a.Raw());
    }

    // Volume primitives
    if (should_render_volume_lighting) {
    }

    // HiZ
    Render_ComputeHiZBuffer(view, builder);

    // Diffuse direct
    Render_ComputeDiffuseDirectLighting(view, builder);
    Render_SunShadowLighting(view, builder);
    // Denoising of the sun lighting (the composition adds it to the diffuse direct lighting)
    Render_DenoiseSunShadow(view, builder);

    // Volume grid direct
    if (should_render_volume_lighting)
        Render_ComputeVolumeGridDirectLighting(view, builder);

    {
        RDGSectionGuard section(builder, "IndirectLighting");

        // Initialize & reuse the hash grid cache from the previous frame before updating.
        Render_PrepareHashGridCache(view, builder);

        // Indirect lighting
        Render_UpdateDiffuseIndirectLighting(view, builder);
        // Reflections share the world cache with the diffuse indirect lighting: their hits are
        // shaded before the cache update and read back from the cache after it.
        Render_UpdateSpecularIndirectLighting(view, builder);
        Render_UpdateLiquidReflection(view, builder);

        Render_ClearNewHashGridTileCells(view, builder);
        // Add the indirect samples before filtering the cache.
        Render_ShadeSecondaryHitsWithIndirectLighting(
            view, builder, view->diffuse_indirect_lighting_->update_ray_batch);
        Render_ShadeSecondaryHitsWithIndirectLighting(
            view, builder, view->specular_indirect_lighting_->ray_batch);
        Render_ShadeSecondaryHitsWithIndirectLighting(
            view, builder, view->liquid_reflection_->ray_batch);
        Render_FilterHashGridCache(view, builder);

        Render_FinishDiffuseIndirectLighting(view, builder);
        Render_FinishSpecularIndirectLighting(view, builder);
        Render_FinishLiquidReflection(view, builder);
        // Denoising of the reflections (the composition reads the denoised result)
        Render_DenoiseSpecularIndirectLighting(view, builder);
        Render_DenoiseLiquidReflection(view, builder);
    }

    // Stage light structure history
    Render_UpdateLightStructureHistory(view, builder);

    // Denoising
    Render_DenoiseLighting(view, builder);
    if (view->diffuse_direct_lighting_) {
        exports->RegisterResource("diffuse_direct", view->diffuse_direct_lighting_->radiance.Raw());
    }
    if (view->sun_shadow_lighting_) {
        exports->RegisterResource("sun_shadow_visibility", view->sun_shadow_lighting_->visibility.Raw());
        exports->RegisterResource("sun_direct", view->sun_shadow_lighting_->radiance.Raw());
        if (view->sun_shadow_lighting_->reference_visibility) {
            exports->RegisterResource("sun_shadow_reference_visibility",
                view->sun_shadow_lighting_->reference_visibility.Raw());
        }
        if (view->sun_shadow_lighting_->reference_radiance) {
            exports->RegisterResource("sun_direct_reference",
                view->sun_shadow_lighting_->reference_radiance.Raw());
        }
    }
    if (view->sun_shadow_denoiser_) {
        exports->RegisterResource("denoised_sun_direct", view->sun_shadow_denoiser_->denoised_radiance.Raw());
    }
    if (view->diffuse_indirect_lighting_) {
        exports->RegisterResource("diffuse_indirect", view->diffuse_indirect_lighting_->radiance.Raw());
    }
    if (view->denoiser_) {
        exports->RegisterResource("denoised_diffuse_direct", view->denoiser_->denoised_diffuse_direct_lighting.Raw());
        exports->RegisterResource("denoised_diffuse_indirect", view->denoiser_->denoised_diffuse_indirect_lighting.Raw());
    }
    if (view->specular_indirect_lighting_) {
        exports->RegisterResource("specular_indirect_raw", view->specular_indirect_lighting_->radiance.Raw());
    }
    if (view->specular_denoiser_) {
        exports->RegisterResource("specular_indirect", view->specular_denoiser_->denoised_radiance.Raw());
    }
    if (view->liquid_reflection_) {
        exports->RegisterResource("liquid_reflection_raw", view->liquid_reflection_->radiance.Raw());
        exports->RegisterResource("liquid_reflection_ray_info", view->liquid_reflection_->ray_info.Raw());
    }
    if (view->liquid_reflection_denoiser_) {
        exports->RegisterResource("liquid_reflection", view->liquid_reflection_denoiser_->denoised_radiance.Raw());
    }
    if (view->g_buffer_ && view->g_buffer_->L_shading_normal_) {
        exports->RegisterResource("liquid_shading_normal", view->g_buffer_->L_shading_normal_.Raw());
    }

    // Procedural clouds: re-bake the density field when its generation cvars changed
    // (and upload the CPU coverage map on demand), then ray-march the cloud layer into
    // an independent channel - composed by Render_LightingComposition. Cloud lighting
    // stays a separate channel so a dedicated denoiser can consume it later.
    Render_UpdateCloudDensity(view, builder);
    Render_CloudRayMarch(view, builder);
    Render_CloudTemporal(view, builder);
    Render_CloudUpscale(view, builder);
    if (view->cloud_lighting_) {
        exports->RegisterResource("cloud_radiance", view->cloud_lighting_->radiance_full.Raw());
    }

    // Final composition
    Render_LightingComposition(view, builder);

    Render_DebugView(view, builder);

    auto type = CVar_FinalOutputType.Get();
    PostProcessingFlags flags = PostProcessingFlagBits::eOverrideAlphaMaskTo1;
    if (type == 0) {
        // Composite the current binary, liquid and translucent samples first,
        // then resolve the complete frame with one temporal pass.
        RDGTexture * frame = Render_LiquidLayerOverFrame(view, builder, view->radiance_.Raw());
        if (CVar_EnableTAA.Get()) {
            frame = Render_TemporalAntiAliasing(view, builder, frame);
        }
        // The frame as the output draws it, for the exports of the application.
        exports->RegisterResource("frame_radiance", frame);
        if (auto * histogram = Render_AutoExposure(view, builder, frame)) {
            exports->RegisterResource("auto_exposure_histogram", histogram);
        }
        Render_DrawToOutput(view, builder, frame, DrawToOutputMappingType::eRadianceToSRGB,
            PostProcessingFlagBits::eOverrideAlphaMaskTo1);
    }
    else if (type == 1)
        Render_DrawToOutput(view, builder, view->g_buffer_->G_albedo_.Raw(), {}, flags);
    else if (type == 2)
        Render_DrawToOutput(view, builder, view->g_buffer_->G_depth_.Raw(), {}, flags);
    else if (type == 3)
        Render_DrawToOutput(view, builder, view->g_buffer_->G_normal_.Raw(), {}, flags);
    else if (type == 4)
        Render_DrawToOutput(view, builder, view->g_buffer_->G_motion_vector_.Raw(), {}, flags);
    else if (type == 5)
        Render_DrawToOutput(view, builder, view->diffuse_direct_lighting_->radiance.Raw(), {}, flags);
    else if (type == 6) // Deprecated.
        Render_DrawToOutput(view, builder, nullptr);
    else if (type == 7)
        Render_DrawToOutput(view, builder, view->diffuse_indirect_lighting_->radiance.Raw(), {}, flags);
    else if (type == 8) {
        Render_PathTracing(view, builder);
        // Same tone mapping as the composed output (type 0): the reference and the
        // real-time result must be compared in one space (raw linear clipped at display).
        Render_DrawToOutput(view, builder, view->debug_output_.Raw(), DrawToOutputMappingType::eRadianceToSRGB, flags);
    } else if (type == 9) {
        Render_DrawToOutput(view, builder,
            view->diffuse_indirect_lighting_->screen_probe_radiance_depth.Raw(), {}, flags);
    } else if (type == 10) {
        // Denoised specular reflection of the frame, tone mapped like the composed output
        Render_DrawToOutput(view, builder,
            view->specular_denoiser_->denoised_radiance.Raw(), DrawToOutputMappingType::eRadianceToSRGB, flags);
    } else if (type == 11) {
        // Noisy specular reflection of the frame (one sample per pixel), tone mapped like the composed output
        Render_DrawToOutput(view, builder,
            view->specular_indirect_lighting_->radiance.Raw(), DrawToOutputMappingType::eRadianceToSRGB, flags);
    } else if (type == 12 && view->sun_shadow_denoiser_) {
        // Denoised sun lighting of the frame, tone mapped like the composed output
        Render_DrawToOutput(view, builder,
            view->sun_shadow_denoiser_->denoised_radiance.Raw(), DrawToOutputMappingType::eRadianceToSRGB, flags);
    } else if (type == 13 && view->sun_shadow_lighting_) {
        // Raw sun lighting of the frame (one sample per pixel), tone mapped like the composed output
        Render_DrawToOutput(view, builder,
            view->sun_shadow_lighting_->radiance.Raw(), DrawToOutputMappingType::eRadianceToSRGB, flags);
    } else Render_DrawToOutput(view, builder, view->debug_output_.Raw(), {}, flags);

    // Clear overlay
    Helpers::Clear(builder, view->overlay_.Raw(), glm::vec4(0,0,0,0));

    // Draw gaussian radiance fields directly to overlay (color does not participate in lighting composition)

    // Extra pass for forward rendering (drawn to overlay)
    Render_DrawForwardStaticMeshes(view, builder);

    // Passes of the application, in the same stage
    Render_ForwardPasses(view, builder);

    // Composite overlay to backbuffer (sRGB conversion)
    Render_DrawToOutput(view, builder, view->overlay_.Raw(), DrawToOutputMappingType::eLinearToSRGB);

    if (view->persistent_data_ && view->persistent_data_->path_tracing_film_) {
        exports->RegisterResource("path_tracing_film", view->persistent_data_->path_tracing_film_.Raw());
    }

    // Update persistent data using current frame for next frame use
    view->persistent_data_->FinalUpdate(view);

    return exports;
}

void Renderer::Render_ForwardPasses (RendererView * view, RenderGraphBuilder & builder) {
    if (view->forward_passes_.empty()) return;
    RDGSectionGuard section_guard(builder, "ForwardPasses");
    RendererViewForwardStage stage {view->overlay_.Raw(), view->g_buffer_->G_depth_.Raw()};
    // By index: a pass that registers another pass appends to the list.
    for (size_t i = 0; i < view->forward_passes_.size(); ++i) {
        view->forward_passes_[i](*view, builder, stage);
    }
}

MI_NAMESPACE_END
