/*
 * Created: 2025/4/13
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <algorithm>
#include <ranges>

#include "shaders/shared/SharedRenderable.hlsl"

#include <barrier>
#include <xxhash.h>
#include <core/infra.h>
#include <rhi/rhi_as.h>
#include <rhi/rhi_ptlas.h>
#include <rdg/rdg_builder.h>
#include <rdg/rdg_cmd.h>

#include <renderer/mi_renderer.h>
#include <renderer/mi_static_mesh.h>
#include <renderer/mi_renderer_view.h>
#include <renderer/mi_material.h>

#include "core/util/debug_prof.h"
#include "core/util/unordered_hashing.h"
#include "rdg/rdg_helper.h"
#include "renderer/mi_cvar.h"
#include "renderer/mi_noise.h"
#include "rdg/rdg_ray_tracing_registry.h"
#include "renderer/r_denoiser.h"
#include "renderer/r_diffuse_direct_lighting.h"
#include "renderer/r_sun_shadow_lighting.h"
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

#include "dlss/ngx_context.h"
#include "dlss/dlss_rr_context.h"

// =============================================================================
// Debug toggle: PTLAS explicit AABB for partitioned instances.
// Define MI_PTLAS_DISABLE_EXPLICIT_AABB to drop the explicit AABB and let the
// driver derive bounds.
// =============================================================================
#define MI_PTLAS_DISABLE_EXPLICIT_AABB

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
    false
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
    std::vector<uint32_t> visible_renderable_indices;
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
                    visible_renderable_indices.push_back(e->GetIndex());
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

    // Prepare instance data for rebuilding TLAS.
    // Collect BLAS instances across all visible ray-traced renderables, split by
    // PTLAS partition category. A renderable contributes instances via two
    // interfaces: GetGlobalBLASInstances (single-BLAS global-partition path, e.g.
    // StaticMesh) and GetPartitionedBLASInstances (per-chunk partitioned path,
    // e.g. GigaVoxel). Legacy renderables exposing only GetBLAS() fall back to a
    // single global instance. The two vectors are kept separate so the PTLAS
    // capacity (partition_count / global instance count) can be derived directly
    // from their sizes, then merged into one flat list for TLAS build.
    struct GatheredInstance {
        Renderable * renderable;           // for transform-dirty / blas-updated flags
        // Non-owning. DeviceScene::ptlas_blas_references_ extends the BLAS
        // lifetime across PTLAS build and trace submissions after gathering.
        RHIAccelerationStructure * blas;
        const RenderableBLASInstance * desc;// points into the renderable's span (nullptr = legacy)
    };
    std::vector<GatheredInstance> global_gathered;      // global-partition instances
    std::vector<GatheredInstance> partitioned_gathered; // explicitly-partitioned instances
    bool visible_rt_renderable_transform_dirty = false;
    for (auto e : visible_renderable_indices) {
        if (auto renderable = all_renderables[e]) {
            if (!renderable->IsRayTraced() || !renderable->IsVisible() || renderable->IsEmpty())
                continue;
            if (renderable->IsTransformDirty()) {
                visible_rt_renderable_transform_dirty = true;
                renderable->ClearTransformDirty();
            }
            auto global_instances = renderable->GetGlobalBLASInstances();
            auto partitioned_instances = renderable->GetPartitionedBLASInstances();
            for (const auto & inst : global_instances) {
                if (inst.blas) global_gathered.push_back({renderable, inst.blas, &inst});
                // global_gathered.push_back({renderable, inst.blas, nullptr});
            }
            for (const auto & inst : partitioned_instances) {
                if (inst.blas) partitioned_gathered.push_back({renderable, inst.blas, &inst});
            }
            // Legacy fallback: ONLY when no multi-instance override exists.
            // (A migrated renderable keeps GetBLAS() for vrt_hash / BLAS-update
            // tracking, but must not be double-added here.)
            // TODO remove this
            if (global_instances.empty() && partitioned_instances.empty()) {
                if (auto * legacy_blas = renderable->GetBLAS()) {
                    global_gathered.push_back({renderable, legacy_blas, nullptr});
                }
            }
        }
    }
    // Merge into one flat list. Order: global first, then partitioned. This order
    // is stable across frames (given stable renderable iteration), so the vrt
    // hash below remains consistent.
    std::vector<GatheredInstance> gathered_instances;
    gathered_instances.reserve(global_gathered.size() + partitioned_gathered.size());
    gathered_instances.insert(gathered_instances.end(), global_gathered.begin(), global_gathered.end());
    gathered_instances.insert(gathered_instances.end(), partitioned_gathered.begin(), partitioned_gathered.end());

    // TODO: batched update all BLAS (they are performed in renderable->Update currently)

    // If the set of BLAS handles changes, rebuild TLAS instead of update.
    // Hash over the flat BLAS handle list (order-sensitive).
    std::vector<void*> rt_handles;
    rt_handles.reserve(gathered_instances.size());
    bool vrt_blas_updated = false;
    for (const auto & gi : gathered_instances) {
        rt_handles.push_back(gi.blas->GetAPIHandle());
        vrt_blas_updated |= gi.renderable->IsBLASUpdated() || gi.renderable->IsTransformDirty();
        gi.renderable->SetBLASUpdated(false);
    }
    uint32_t vrt_hash = XXH32(rt_handles.data(), rt_handles.size() * sizeof(void*), 0);
    bool should_rebuild_tlas = vrt_hash != view->scene_->GetDeviceScene()->TLAS_vrt_hash_;
    bool should_update_tlas = visible_rt_renderable_transform_dirty || should_rebuild_tlas || vrt_blas_updated;
    // Filter visible rendeables
    ctx.visible_renderables.reserve(all_renderables.size());
    for (auto & e : all_renderables) {
        if (e && e->IsVisible()) ctx.visible_renderables.push_back(e);
    }

    TRef<RDGBuffer> ptlas_write_data_buffer {};
    RHIPartitionedTLASInstancesInput ptlas_instances_input {};
    bool ptlas_need_rebuild {};
    // Write-instance records in the backend's layout, read when the upload
    // context fires at the end of this function.
    std::vector<uint64_t> ptlas_write_data;
    // Prepare PTLAS build
    {
        auto scene_ds = view->scene_->GetDeviceScene();
        const glm::ivec3 render_origin = view->render_base_;
        should_update_tlas |= !scene_ds->ptlas_render_origin_valid_
            || scene_ds->ptlas_render_origin_ != render_origin;
        uint32_t instance_count = (uint32_t)gathered_instances.size();
        if (instance_count == 0) {
            // Empty instance set: the last visible ray-traced renderable went
            // away (e.g. every GigaVoxel chunk evicted from device memory, or
            // the instance hidden/removed). A zero-instance PTLAS build is not
            // legal, so instead of leaving the previous PTLAS and its BLAS
            // reference set alive (rays would keep hitting retired chunks),
            // tear both down. RT passes then run exactly like they do for a
            // scene that never had a PTLAS. Checked against the state, not
            // should_update_tlas, so this also holds if a 32-bit VRT hash
            // collision hides the empty transition.
            if (scene_ds->PTLAS_ || scene_ds->ptlas_allocated_) {
                // Dropping the TRef routes the PTLAS through the RHI delayed
                // destruction queue: safe while in-flight submissions still
                // reference it.
                scene_ds->PTLAS_ = nullptr;
                scene_ds->ptlas_allocated_ = false;
                scene_ds->ptlas_partition_count_ = 0;
                scene_ds->ptlas_instance_count_ = 0;
                scene_ds->ptlas_render_origin_ = {};
                scene_ds->ptlas_render_origin_valid_ = false;
            }
            if (!scene_ds->ptlas_blas_references_.empty()) {
                std::vector<TRef<RHIAccelerationStructure>> retired_references;
                retired_references.reserve(scene_ds->ptlas_blas_references_.size());
                for (auto & entry : scene_ds->ptlas_blas_references_) {
                    retired_references.emplace_back(std::move(entry.second.reference));
                }
                scene_ds->ptlas_blas_references_.clear();
                ++scene_ds->ptlas_blas_reference_generation_;
                // Keep the retired BLAS objects alive through Scene's
                // fence-paced delayed-destruction queue (same path as partial
                // reference removal below).
                view->scene_->EnqueueForDelayedDestruction(
                    new RetiredPTLASBLASReferences(std::move(retired_references)));
            }
        } else if (should_update_tlas) {
            // Derive PTLAS capacity directly from the two gathered vectors.
            // global_gathered feeds max_instance_in_global_partition_count;
            // partitioned_gathered feeds partition_count via the max partition index.
            // (kPTLASPartitionIndexGlobal never appears in partitioned_gathered, so
            // max_partition + 1 cannot wrap — the ~4 GiB bogus-scratch bug is gone.)
            uint32_t global_instance_count = (uint32_t)global_gathered.size();
            uint32_t max_partition = 0;
            for (const auto & gi : partitioned_gathered) {
                if (gi.desc) max_partition = std::max(max_partition, gi.desc->partition_index);
            }
            // partition_count = number of non-global partitions. Clamp to a minimum of
            // 1: the driver's getPartitionedAccelerationStructuresBuildSizesNV returns
            // a corrupted buildScratchSize (upper bits set, ~4 GiB) when partitionCount
            // is 0. An unused empty partition is harmless.
            uint32_t partition_count = std::max<uint32_t>(1u, max_partition + 1);

            // Capacity descriptor.
            ptlas_instances_input.flags = RHIAccelerationStructureBuildFlagBits::kPreferFastTrace
                        | RHIAccelerationStructureBuildFlagBits::kAllowUpdate;
            ptlas_instances_input.instance_count = instance_count;
            ptlas_instances_input.max_instance_per_partition_count = instance_count; // worst case
            ptlas_instances_input.partition_count = partition_count;
            ptlas_instances_input.max_instance_in_global_partition_count = global_instance_count;

            // Any capacity change — growth OR shrink — replaces the PTLAS.
            // Growth exceeds the old capacity (the build would write out of
            // range). A shrink must also rebuild: an in-place update
            // (src == dst) only rewrites the instances covered by this frame's
            // WRITE_INSTANCE op batch; instances beyond the new smaller set
            // and members of vacated partitions survive as stale traceable
            // geometry (e.g. a GigaVoxel chunk evicted from device memory, or
            // the last member leaving a TFC partition group). Equal counts
            // (transform-only or same-size membership swaps) keep the cheap
            // in-place update path, which rewrites every instance anyway.
            ptlas_need_rebuild = !scene_ds->PTLAS_
                || !scene_ds->ptlas_allocated_
                || scene_ds->ptlas_partition_count_ != partition_count
                || scene_ds->ptlas_instance_count_ != instance_count;

            if (ptlas_need_rebuild) {
                auto sizes = RHI::Get().GetPartitionedTLASBuildSizes(ptlas_instances_input);
                scene_ds->PTLAS_ = RHI::Get().CreatePartitionedTLAS(
                    sizes.acceleration_structure_size, ptlas_instances_input);
                scene_ds->ptlas_allocated_ = true;
                scene_ds->ptlas_partition_count_ = partition_count;
                scene_ds->ptlas_instance_count_ = instance_count;
            }

            // Reconcile exact BLAS pointers only when this PTLAS write may change
            // the set. The BLAS-updated flag covers handle changes hidden by a
            // 32-bit VRT hash collision. Transform-only writes and idle frames
            // keep the existing Map without scanning or copying BLAS references.
            if (should_rebuild_tlas || vrt_blas_updated) {
                if (scene_ds->ptlas_blas_references_.empty()) {
                    scene_ds->ptlas_blas_references_.reserve(gathered_instances.size());
                }
                const uint64_t generation = ++scene_ds->ptlas_blas_reference_generation_;
                for (const auto & gi : gathered_instances) {
                    auto [it, inserted] = scene_ds->ptlas_blas_references_.try_emplace(gi.blas);
                    if (inserted) {
                        // One owning reference keeps a BLAS alive for any number
                        // of PTLAS instances that share its device address.
                        it->second.reference = gi.blas;
                    }
                    it->second.last_seen_generation = generation;
                }
                std::vector<TRef<RHIAccelerationStructure>> retired_references;
                for (auto it = scene_ds->ptlas_blas_references_.begin();
                     it != scene_ds->ptlas_blas_references_.end();) {
                    if (it->second.last_seen_generation != generation) {
                        retired_references.emplace_back(std::move(it->second.reference));
                        it = scene_ds->ptlas_blas_references_.erase(it);
                    } else {
                        ++it;
                    }
                }
                // Keep only removed BLAS objects alive through Scene's fence-paced
                // queue. Entries shared by the old and new PTLAS contents never
                // leave the current Map and need no retirement work.
                if (!retired_references.empty()) {
                    view->scene_->EnqueueForDelayedDestruction(
                        new RetiredPTLASBLASReferences(std::move(retired_references)));
                }
            }

            // Prepare WRITE_INSTANCE data for ALL instances.
            std::vector<RHIPartitionedTLASWriteInstance> write_instances(instance_count, {});
            for (uint32_t i = 0; i < instance_count; i++) {
                const auto & gi = gathered_instances[i];
                auto renderable = gi.renderable;
                auto & wi = write_instances[i];
                wi.instance_index = i;
                // TODO make RT culling mode a per-renderable property.
                // GigaVoxel only emits exterior faces; retaining back-face culling
                // prevents coarse LOD surfaces from shadowing finer surfaces from below.
                const auto culling_flags = renderable->GetType() == RenderableType::kGigaVoxelInstance
                    ? RHIPTLASInstanceFlagBits::kNone
                    : RHIPTLASInstanceFlagBits::kDisableTriangleCulling;

                if (gi.desc) {
                    // Multi-instance descriptor path (global or partitioned).
                    const auto & d = *gi.desc;
                    wi.instance_id = d.instance_custom_index;
                    wi.instance_mask = d.instance_mask;
                    // PTLAS instanceContributionToHitGroupIndex is a *hit-group INDEX*
                    // (0, 1, 2, ...), NOT a byte offset like the regular TLAS field.
                    // RenderableBLASInstance stores the raw class index, so pass it
                    // through directly. (Multiplying by handle_size_aligned here was
                    // the root cause of the GigaVoxel-only device-lost: it pushed the
                    // SBT lookup out of the valid hit-group range.)
                    wi.instance_contribution_to_hit_group_index =
                        d.instance_contribution_to_hit_group_index;
                    wi.partition_index = d.partition_index;
                    wi.acceleration_structure = gi.blas->GetDeviceAddress();
                    // Transform (row-major 3x4). Integer base subtraction happens
                    // before the float conversion, including on every re-snap.
                    const auto to_render = d.transform.GetToRenderTransformMatrix(render_origin);
                    for (int x = 0; x < 4; x++)
                        for (int y = 0; y < 3; y++) {
                            wi.transform[y * 4 + x] = to_render[x][y];
                        }

#ifdef MI_PTLAS_DISABLE_EXPLICIT_AABB
                    wi.instance_flags = culling_flags;
#else
                    if (d.partition_index != kPTLASPartitionIndexGlobal && d.explicit_aabb.IsValid()) {
                        const AABB render_aabb = d.explicit_aabb.ToRender(render_origin);
                        wi.explicit_aabb[0] = render_aabb.min.x;
                        wi.explicit_aabb[1] = render_aabb.min.y;
                        wi.explicit_aabb[2] = render_aabb.min.z;
                        wi.explicit_aabb[3] = render_aabb.max.x;
                        wi.explicit_aabb[4] = render_aabb.max.y;
                        wi.explicit_aabb[5] = render_aabb.max.z;
                        wi.instance_flags = RHIPTLASInstanceFlagBits::kEnableExplicitAABB | culling_flags;
                    } else {
                        // explicit_aabb stays zero (value-init above).
                        wi.instance_flags = culling_flags;
                    }
#endif
                } else {
                    // Legacy single-BLAS path (global partition, no explicit AABB).
                    wi.instance_id = renderable->GetInstanceCustomIndex();
                    wi.instance_mask = 0xFF;
                    // PTLAS hit-group INDEX, not byte offset (see note above).
                    uint32_t class_index = renderable->GetRayTracedClassIndex();
                    wi.instance_contribution_to_hit_group_index = class_index;
                    wi.partition_index = kPTLASPartitionIndexGlobal;
                    wi.acceleration_structure = renderable->GetBLAS()->GetDeviceAddress();
                    const auto to_render = renderable->GetBaseTransform().GetToRenderTransformMatrix(render_origin);
                    for (int x = 0; x < 4; x++)
                        for (int y = 0; y < 3; y++) {
                            wi.transform[y * 4 + x] = to_render[x][y];
                        }
                    wi.instance_flags = culling_flags;
                }
            }
            // Upload write_instances to a device buffer.
            // Translate RHI records into the backend's opaque layout before upload.
            auto write_instance_stride = RHI::Get().GetPartitionedTLASWriteInstanceStride();
            size_t write_data_size = instance_count * write_instance_stride;
            ptlas_write_data_buffer = builder.CreateBuffer(RHIBufferUsageFlagBits::kAccelerationStructureBuildInput, write_data_size);
            ptlas_write_data_buffer->SetName("PTLASWriteInstances");
            // Not the builder's allocator: it caps one allocation at the size
            // of its block, 512 KB, about five thousand records. The element
            // type keeps the 64-bit device addresses of the records aligned.
            ptlas_write_data.resize((write_data_size + sizeof(uint64_t) - 1) / sizeof(uint64_t));
            RHI::Get().CreatePartitionedTLASWriteInstances(instance_count, write_instances.data(),
                ptlas_write_data.data());
            view->upload_context_.Add(ptlas_write_data_buffer.Raw(), ptlas_write_data.data(),
                write_data_size);
            scene_ds->ptlas_render_origin_ = render_origin;
            scene_ds->ptlas_render_origin_valid_ = true;
        }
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

    // Update vrt hash for scene (PTLAS rebuild decision uses this).
    if (should_rebuild_tlas) {
        view->scene_->GetDeviceScene()->TLAS_vrt_hash_ = vrt_hash;
    }

    // Partitioned TLAS build
    // The renderer uses PTLAS exclusively for ray tracing. All gathered instances
    // (global, partitioned, legacy) are written into the PTLAS. Partitioned
    // instances (e.g. GigaVoxel per-chunk) use their assigned partition_index;
    // non-partitioned instances (StaticMesh etc.) use the GLOBAL partition.
    {
        auto scene_ds = view->scene_->GetDeviceScene();
        uint32_t instance_count = (uint32_t)gathered_instances.size();
        if (instance_count > 0 && should_update_tlas) {
            // Indirect commands buffer + count buffer (device-addressable, for vkCmdUpdateBuffer).
            auto indirect_cmds_buffer = builder.CreateBuffer(RHIBufferUsageFlagBits::kShaderDeviceAddress | RHIBufferUsageFlagBits::kIndirect, 256);
            auto indirect_count_buffer = builder.CreateBuffer(RHIBufferUsageFlagBits::kShaderDeviceAddress | RHIBufferUsageFlagBits::kIndirect, 16);

            // Scratch buffer.
            auto scratch_sizes = RHI::Get().GetPartitionedTLASBuildSizes(ptlas_instances_input);
            auto scratch_buffer = builder.CreateBuffer(RHIBufferUsageFlagBits::kAccelerationStructureScratch, scratch_sizes.build_scratch_size);

            builder.AddPass("BuildPartitionedTLAS", RDGPassType::kGeneric,
            // PTLAS is not tracked by RDG. We have to specify no culling here.
            RDGPassFlagBits::kNeverCull,
                {}, {}, {},
                [ptlas_write_data_buffer_raw = ptlas_write_data_buffer.Raw(),
                    ptlas_instances_input,
                    indirect_cmds_buffer_raw = indirect_cmds_buffer.Raw(),
                    indirect_count_buffer_raw = indirect_count_buffer.Raw(),
                    scratch_buffer_raw = scratch_buffer.Raw(),
                    ptlas_need_rebuild,
                    scene_ds, instance_count]([[maybe_unused]] RDGPass * pass, RHICommandQueueGraphics & queue) {

                    // Build op: one WRITE_INSTANCE op covering all instances.
                    auto * op = queue.Allocate<RHIPartitionedTLASBuildOp>();
                    op->op_type = RHIPTLASOpType::kWriteInstance;
                    op->arg_count = instance_count;
                    auto ptlas_write_data_buffer_rhi = ptlas_write_data_buffer_raw->GetRHI();
                    op->arg_data = ptlas_write_data_buffer_rhi.buffer->GetDeviceAddress() + ptlas_write_data_buffer_rhi.offset;
                    op->arg_stride = RHI::Get().GetPartitionedTLASWriteInstanceStride();

                    RHIPartitionedTLAS * src_ptlas = ptlas_need_rebuild ? nullptr : scene_ds->PTLAS_.Raw();

                    // Barrier previous frame PTLAS RW - RW
                    queue.PartitionedTLASBarrier(
                        scene_ds->PTLAS_.Raw(),
                        RHIPipelineStageFlagBits::kAll,
                        RHIPipelineStageFlagBits::kAccelerationStructureBuild,
                        RHIGPUAccessFlagBits::kAccelerationStructureRead | RHIGPUAccessFlagBits::kAccelerationStructureWrite,
                        RHIGPUAccessFlagBits::kAccelerationStructureRead | RHIGPUAccessFlagBits::kAccelerationStructureWrite
                    );

                    queue.BuildPartitionedTLAS(
                        scene_ds->PTLAS_.Raw(), src_ptlas,
                        scratch_buffer_raw->GetRHI(),
                        std::span<const RHIPartitionedTLASBuildOp>(op, 1),
                        indirect_cmds_buffer_raw->GetRHI(),
                        indirect_count_buffer_raw->GetRHI(),
                        ptlas_instances_input);

                    // Barrier the PTLAS backing buffer RW - RW, so that the current/next frames can safely use it.
                    queue.PartitionedTLASBarrier(
                        scene_ds->PTLAS_.Raw(),
                        RHIPipelineStageFlagBits::kAccelerationStructureBuild,
                        RHIPipelineStageFlagBits::kAll,
                        RHIGPUAccessFlagBits::kAccelerationStructureRead | RHIGPUAccessFlagBits::kAccelerationStructureWrite,
                        RHIGPUAccessFlagBits::kAccelerationStructureRead | RHIGPUAccessFlagBits::kAccelerationStructureWrite);
                })->AddPTLASH_NoAutomaticBarrier(scene_ds->PTLAS_.Raw(), RHIGPUAccessFlagBits::kRW, RHIPipelineStageFlagBits::kAccelerationStructureBuild)
            ->AddBuffer(ptlas_write_data_buffer.Raw(), RHIGPUAccessFlagBits::kRead, RHIPipelineStageFlagBits::kAccelerationStructureBuild)
            ->AddBuffer(indirect_cmds_buffer.Raw(), RHIGPUAccessFlagBits::kRW, RHIPipelineStageFlagBits::kTransfer | RHIPipelineStageFlagBits::kAccelerationStructureBuild)
            ->AddBuffer(indirect_count_buffer.Raw(), RHIGPUAccessFlagBits::kRW, RHIPipelineStageFlagBits::kTransfer | RHIPipelineStageFlagBits::kAccelerationStructureBuild)
            ->AddBuffer(scratch_buffer.Raw(), RHIGPUAccessFlagBits::kRW, RHIPipelineStageFlagBits::kAccelerationStructureBuild);
        }
    }

    if (view->g_buffer_) {
        exports->RegisterResource("depth", view->g_buffer_->G_depth_.Raw());
        exports->RegisterResource("transmittance", view->g_buffer_->G_transmittance_.Raw());
        exports->RegisterResource("visibility", view->g_buffer_->G_visibility_.Raw());
        exports->RegisterResource("albedo", view->g_buffer_->G_albedo_.Raw());
        exports->RegisterResource("normal", view->g_buffer_->G_normal_.Raw());
        exports->RegisterResource("geometry_normal", view->g_buffer_->G_geometry_normal_.Raw());
        exports->RegisterResource("motion_vector", view->g_buffer_->G_motion_vector_.Raw());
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
    Render_DrawSunShadow(view, builder);
    // Unified visibility decode -> G-buffer.
    Render_DecodeVisibility(view, builder);

    // Volume primitives
    if (should_render_volume_lighting) {
    }

    // HiZ
    Render_ComputeHiZBuffer(view, builder);

    // Diffuse direct
    Render_ComputeDiffuseDirectLighting(view, builder);
    Render_SunShadowLighting(view, builder);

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

        Render_UpdateHashGridCache(view, builder);

        Render_FinishDiffuseIndirectLighting(view, builder);
        Render_FinishSpecularIndirectLighting(view, builder);
        // Denoising of the reflections (the composition reads the denoised result)
        Render_DenoiseSpecularIndirectLighting(view, builder);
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
        flags |= CVar_EnableTAA.Get() ? PostProcessingFlagBits::eEnableTAA : PostProcessingFlagBits::eNone;
        Render_DrawToOutput(view, builder, view->radiance_.Raw(), DrawToOutputMappingType::eRadianceToSRGB, flags);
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
    } else Render_DrawToOutput(view, builder, view->debug_output_.Raw(), {}, flags);

    // Clear overlay
    Helpers::Clear(builder, view->overlay_.Raw(), glm::vec4(0,0,0,0));

    // Draw gaussian radiance fields directly to overlay (color does not participate in lighting composition)

    // Extra pass for forward rendering (drawn to overlay)
    Render_DrawForwardStaticMeshes(view, builder);

    // Composite overlay to backbuffer (sRGB conversion)
    Render_DrawToOutput(view, builder, view->overlay_.Raw(), DrawToOutputMappingType::eLinearToSRGB);

    if (view->persistent_data_ && view->persistent_data_->path_tracing_film_) {
        exports->RegisterResource("path_tracing_film", view->persistent_data_->path_tracing_film_.Raw());
    }

    // Update persistent data using current frame for next frame use
    view->persistent_data_->FinalUpdate(view);

    return exports;
}

MI_NAMESPACE_END
