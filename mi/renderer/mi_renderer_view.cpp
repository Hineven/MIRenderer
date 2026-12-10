/*
 * Created: 2025/4/19
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include <algorithm>
#include <ranges>
#include <cstring>

#include "renderer/mi_renderer_view.h"

#include "rdg/rdg_builder.h"
#include "rdg/rdg_helper.h"
#include "rdg/rdg_pool.h"
#include "rdg/rdg_resource.h"
#include "renderer/mi_buffer_heap.h"
#include "renderer/mi_cvar.h"
#include "renderer/mi_scene.h"
#include "renderer/mi_texture.h"
#include "rhi/rhi.h"
#include "rhi/rhi_buffer.h"
#include "rhi/rhi_desc.h"
#include "renderer/r_persistent.h"
#include "renderer/r_view_common.h"
#include "renderer/r_denoiser.h"
#include "renderer/r_world_radiance_cache.h"
#include "renderer/r_light_structure.h"
#include "renderer/r_geometry_buffer.h"
#include "renderer/r_debug.h"
#include "renderer/r_cloud.h"
#include "renderer/r_diffuse_direct_lighting.h"
#include "renderer/r_sun_shadow_lighting.h"
#include "renderer/r_sun_shadow_denoiser.h"
#include "renderer/r_diffuse_indirect_lighting.h"
#include "renderer/r_specular_indirect_lighting.h"
#include "renderer/r_specular_denoiser.h"
#include "renderer/r_volume_grid_direct_lighting.h"
#include "renderer/r_translucent.h"
#include "renderer/r_auto_exposure.h"
#include "renderer/mi_noise.h"

MI_NAMESPACE_BEGIN

CVar<bool> CVar_RenderOriginSnap(
    "r.render.snap_origin",
    "Use a cell-snapped render origin for PTLAS and hardware ray-tracing inputs.",
    true
);
CVar<float> CVar_RenderOriginSnapCellSize(
    "r.render.snap_origin_cell_size",
    "Cell size in meters used by the snapped render-origin experiment.",
    256.0f
);

RHIBufferSpan BatchedUploadContext::AllocateManualStagingBuffer(size_t size) {
    mi_assert(!fired_, "Allocating more staging buffer after upload.");
    bool dedicated = false;
    if (size + manual_staging_buffer_top_ > kStagingBufferDefaultSize) {
        if (size > kStagingBufferDefaultSize / 2) dedicated = true;
        else {
            manual_staging_memory_footprint_ += kStagingBufferDefaultSize;
            manual_staging_buffer_ = RHI::Get().CreateBuffer(kStagingBufferDefaultSize, RHIBufferUsageFlagBits::kStaging);
            manual_staging_buffer_top_ = 0;
        }
    }
    if (dedicated) {
        manual_staging_memory_footprint_ += size;
        return RHI::Get().CreateBuffer(size, RHIBufferUsageFlagBits::kStaging)->GetSpan();
    } else {
        auto buffer = manual_staging_buffer_;
        auto offset = manual_staging_buffer_top_;
        manual_staging_buffer_top_ += (uint32_t)size;
        return {buffer.Raw(), offset};
    }
}

void BatchedUploadContext::Init() {
    manual_staging_buffer_ = {};
    manual_staging_buffer_top_ = {};
    manual_staging_memory_footprint_ = 0;

    pending_uploads_.clear();
    pending_rdg_uploads_.clear();
    extra_barriers_.clear();

    fired_ = false;
}

void BatchedUploadContext::AddUnsafe(RHIBufferSpan buffer, const void *data, size_t size) {
    mi_assert(!fired_, "Adding uploads after BatchedUploadContext::Fire().");
    mi_assert(buffer.size >= size, "Overflowing the destination buffer in upload.");
    PendingUpload upload = {};
    upload.dst_buffer = buffer;
    upload.data = std::span((const uint8_t*)data, size);
    pending_uploads_.emplace_back(upload);
}

void BatchedUploadContext::AddWithBarrier(RHIBufferSpan buffer, const void *data, size_t size, RHIPipelineStageFlags dst_stages) {
    mi_assert(!fired_, "Adding uploads after BatchedUploadContext::Fire().");
    mi_assert(buffer.size >= size, "Overflowing the destination buffer in upload.");
    PendingUpload upload = {};
    upload.dst_buffer = buffer;
    upload.data = std::span((const uint8_t*)data, size);
    pending_uploads_.emplace_back(upload);
    extra_rhi_barriers_.push_back({buffer, dst_stages});
}

void BatchedUploadContext::Add(RDGBuffer *buffer, const void *data, size_t size, size_t dst_offset) {
    mi_assert(!fired_, "Adding uploads after upload.");
    if (!size) return ;
    if (!buffer || !data) {
        mi_assert(false, "Buffer / data is null.");
        return;
    }
    // Uploads are recorded before pool allocation, when GetAllocationSize()
    // still returns the exact requested size rather than the rounded block size.
    const size_t capacity = buffer->GetAllocationSize();
    if (dst_offset > capacity || size > capacity - dst_offset) {
        mi_assert(false, "RDG buffer upload exceeds the destination capacity.");
        return;
    }
    PendingRDGUpload upload = {};
    upload.dst_buffer = buffer;
    upload.data = std::span((const uint8_t*)data, size);
    upload.dst_offset = dst_offset;
    pending_rdg_uploads_.emplace_back(upload);
}

void BatchedUploadContext::AddExtraBarrier(RDGBuffer *buffer) {
    if (!extra_barriers_.empty() && buffer == extra_barriers_.back()) return;
    // Validation
    mi_assert(buffer != nullptr, "Buffer is null.");
    // Filter naive duplicates
    extra_barriers_.push_back(buffer);
}


void BatchedUploadContext::Fire(RenderGraphBuilder &builder) {
    mi_assert(!fired_, "Batched double fire.");
    fired_ = true;
    std::sort(pending_rdg_uploads_.begin(), pending_rdg_uploads_.end(),
        [](const PendingRDGUpload & a, const PendingRDGUpload & b) {
        return a.dst_buffer < b.dst_buffer;
    });
    std::vector<RDGBuffer*> rdg_upload_buffers;
    for (auto & upload : pending_rdg_uploads_) {
        if (rdg_upload_buffers.empty() || rdg_upload_buffers.back() != upload.dst_buffer) {
            rdg_upload_buffers.push_back(upload.dst_buffer.Raw());
        }
    }

    size_t sum_upload_size = 0;
    for (auto & upload : pending_uploads_) {
        auto rounded_size = RoundUp(upload.data.size(), 16);
        sum_upload_size += rounded_size;
    }
    for (auto & upload : pending_rdg_uploads_) {
        auto rounded_size = RoundUp(upload.data.size(), 16);
        sum_upload_size += rounded_size;
    }

    auto staging_buffer = sum_upload_size ? RHI::Get().CreateBuffer(sum_upload_size, RHIBufferUsageFlagBits::kStaging) : nullptr;
    auto staging_ptr = staging_buffer ? staging_buffer->Map() : nullptr;

    if (staging_ptr) {
        size_t offset = 0;
        for (auto & upload : pending_uploads_) {
            auto rounded_size = RoundUp(upload.data.size(), 16);
            memcpy((std::byte*)staging_ptr + offset, upload.data.data(), upload.data.size());
            offset += rounded_size;
        }
        for (auto & upload : pending_rdg_uploads_) {
            auto rounded_size = RoundUp(upload.data.size(), 16);
            memcpy((std::byte*)staging_ptr + offset, upload.data.data(), upload.data.size());
            offset += rounded_size;
        }
    }

#ifndef NDEBUG
    {
        // Validate that there are no overlapping uploads
        std::sort(pending_uploads_.begin(), pending_uploads_.end(),
            [](const PendingUpload & a, const PendingUpload & b) {
                if (a.dst_buffer.buffer == b.dst_buffer.buffer) {
                    if (a.dst_buffer.offset == b.dst_buffer.offset)
                        return a.data.size() < b.data.size();
                    return a.dst_buffer.offset < b.dst_buffer.offset;
                }
                return a.dst_buffer.buffer < b.dst_buffer.buffer;
            });
        int furthest_index = -1;
        RHIBufferSpan buffer {};
        for (auto [i, e] : std::views::enumerate(pending_uploads_)) {
            if (e.dst_buffer.buffer != buffer.buffer) {
                buffer = e.dst_buffer;
                buffer.size = e.data.size();
                furthest_index = (int)i;
            } else {
                if (e.dst_buffer.size > 0 && buffer.offset + buffer.size > e.dst_buffer.offset) {
                    // Overlapping uploads detected.

                    mi_assert(false, "Overlapping RHI buffer uploads detected at index {} vs {}: {} ({}, {}) vs {} ({}, {}).",
                        furthest_index, i,
                        e.dst_buffer.buffer->GetName(), e.dst_buffer.offset, e.dst_buffer.size,
                        buffer.buffer->GetName(), buffer.offset, buffer.size);
                }
                if (buffer.offset + buffer.size < e.dst_buffer.offset + e.data.size()) {
                    buffer = e.dst_buffer;
                    buffer.size = e.data.size();
                    furthest_index = (int)i;
                }
            }
        }
    }
    {
        // Validate that there are no overlapping uploads
        std::sort(pending_rdg_uploads_.begin(), pending_rdg_uploads_.end(),
            [](const PendingRDGUpload & a, const PendingRDGUpload & b) {
                if (a.dst_buffer == b.dst_buffer) {
                    if (a.dst_offset == b.dst_offset)
                        return a.data.size() < b.data.size();
                    return a.dst_offset < b.dst_offset;
                }
                return a.dst_buffer < b.dst_buffer;
            });
        int furthest_index = -1;
        RDGBuffer * buffer {};
        size_t offset = 0, size = 0;
        for (auto [i, e] : std::views::enumerate(pending_rdg_uploads_)) {
            if (e.dst_buffer != buffer) buffer = e.dst_buffer.Raw(), offset = e.dst_offset, size = e.data.size(), furthest_index = (int)i;
            else {
                if (e.data.size() > 0 && offset + size >= e.dst_offset) {
                    // Overlapping uploads detected.

                    mi_assert(false, "Overlapping RDG buffer uploads detected at index {} vs {}: {} ({}, {}) vs {} ({}, {}).",
                        furthest_index, i,
                        e.dst_buffer->GetName(), e.dst_offset, e.data.size(),
                        buffer->GetName(), offset, size);
                }
                if (offset + size < e.dst_offset + e.data.size()) {
                    buffer = e.dst_buffer.Raw();
                    offset = e.dst_offset;
                    size = e.data.size();
                    furthest_index = (int)i;
                }
            }
        }
    }
#endif

    auto pass = builder.AddPass("BatchedUploadBuffers", RDGPassType::kGeneric, {}, {}, nullptr, nullptr,
        // The pass keeps staging alive until recording acquires command references.
        [staging = staging_buffer, pending_rhi = std::move(pending_uploads_), pending_rdg = std::move(pending_rdg_uploads_),
            rhi_barriers = std::move(extra_rhi_barriers_)](
            [[maybe_unused]] RDGPass *pass, RHICommandQueueGraphics & queue
        ) {
            // TODO call CopyBuffers in a batched manner
            size_t offset = 0;
            for (const auto & e : pending_rhi) {
                auto size = e.data.size();
                auto rounded_size = RoundUp(size, 16);
                auto dst_span = RHIBufferSpan{e.dst_buffer.buffer, e.dst_buffer.offset, size};
                queue.CopyBuffer(RHIBufferSpan{staging.Raw(), offset, size}, dst_span);
                offset += rounded_size;
            }
            for (const auto& e : pending_rdg) {
                auto size = e.data.size();
                auto rounded_size = RoundUp(size, 16);
                auto dst_span = e.dst_buffer->GetRHI();
                dst_span.offset += e.dst_offset;
                dst_span.size   = size;
                queue.CopyBuffer(RHIBufferSpan{staging.Raw(), offset, size}, dst_span);
                offset += rounded_size;
            }
            {
                auto src_stages = queue.Allocate<RHIPipelineStageFlags[]>(rhi_barriers.size());
                auto dst_stages = queue.Allocate<RHIPipelineStageFlags[]>(rhi_barriers.size());
                auto src_access = queue.Allocate<RHIGPUAccessFlags[]>(rhi_barriers.size());
                auto dst_access = queue.Allocate<RHIGPUAccessFlags[]>(rhi_barriers.size());
                auto rhi_buffers = queue.Allocate<RHIBufferSpan[]>(rhi_barriers.size());
                for (uint32_t i = 0; i < (uint32_t)rhi_barriers.size(); i++) {
                    rhi_buffers[i] = rhi_barriers[i].first;
                    src_stages[i] = RHIPipelineStageFlagBits::kTransfer;
                    dst_stages[i] = rhi_barriers[i].second;
                    src_access[i] = RHIGPUAccessFlagBits::kTransferWrite;
                    dst_access[i] = RHIGPUAccessFlagBits::kRW;
                }
                queue.BufferBarriers((uint32_t)rhi_barriers.size(), rhi_buffers, src_stages, dst_stages, src_access, dst_access);
            }
        }
    );
    // Add RDG buffer dependencies
    for (auto e : rdg_upload_buffers) {
        pass->AddBuffer(e, RHIGPUAccessFlagBits::kTransferWrite, RHIPipelineStageFlagBits::kTransfer);
    }
    // Add extra barriers
    std::sort(extra_barriers_.begin(), extra_barriers_.end());
    extra_barriers_.erase(std::unique(extra_barriers_.begin(), extra_barriers_.end()), extra_barriers_.end());
    for (auto e : extra_barriers_) {
        pass->AddBufferH(e, RHIGPUAccessFlagBits::kTransferWrite);
    }
}

RendererViewPersistentData::RendererViewPersistentData() {

}

RendererViewPersistentData::~RendererViewPersistentData() {

}

RendererView::RendererView() {

}

RendererView::~RendererView() {
    if (persistent_data_) {
        delete persistent_data_;
    }
}

void RendererViewPersistentData::Init() {
    *this = {};

    sun_shadow_clipmap_ = TRef<SunShadowClipmap>(new SunShadowClipmap());
    sun_shadow_clipmap_->CreateResources();

    // Create the persistent sky / atmosphere LUTs exactly once. See the member comments in
    // r_persistent.h: recreating them per frame (as InitFrame does for the per-frame
    // textures) churns them through the pool's free list at nondeterministic times and
    // corrupts the multi-scatter cross-frame iteration state.
    transmittance_lut_ = RDGTexture::Create2D(
        256, 64, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransferSrc
    );
    transmittance_lut_->SetName("TransmittanceLUT");
    transmittance_lut_->SetExport();

    multi_scatter_.source_lut_ = RDGTexture::Create2D(
        64, 64, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransferSrc
    );
    multi_scatter_.source_lut_->SetName("MultiScatterSourceLUT");
    multi_scatter_.source_lut_->SetExport();

    for (int i = 0; i < 2; i++) {
        multi_scatter_.lut_[i] = RDGTexture::Create3D(
            32, 32, 32, PixelFormatType::kR16G16B16A16_FLOAT,
            RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
            | RHITextureUsageFlagBits::kTransferSrc
        );
        multi_scatter_.lut_[i]->SetName(i == 0 ? "MultiScatterLUT_0" : "MultiScatterLUT_1");
        multi_scatter_.lut_[i]->SetExport();
    }

    aerial_perspective_lut_ = RDGTexture::Create3D(
        64, 64, 32, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransferSrc | RHITextureUsageFlagBits::kTransferDst
    );
    aerial_perspective_lut_->SetName("AerialPerspectiveLUT");
    aerial_perspective_lut_->SetExport();

    aerial_perspective_transmittance_lut_ = RDGTexture::Create3D(
        64, 64, 32, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransferSrc | RHITextureUsageFlagBits::kTransferDst
    );
    aerial_perspective_transmittance_lut_->SetName("AerialPerspectiveTransmittanceLUT");
    aerial_perspective_transmittance_lut_->SetExport();

    liquid_reflection_aerial_.radiance_lut_ = RDGTexture::Create3D(
        32, 32, 32, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransferSrc | RHITextureUsageFlagBits::kTransferDst
    );
    liquid_reflection_aerial_.radiance_lut_->SetName("LiquidReflectionAerialPerspectiveLUT");
    liquid_reflection_aerial_.radiance_lut_->SetExport();

    liquid_reflection_aerial_.transmittance_lut_ = RDGTexture::Create3D(
        32, 32, 32, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransferSrc | RHITextureUsageFlagBits::kTransferDst
    );
    liquid_reflection_aerial_.transmittance_lut_->SetName("LiquidReflectionAerialPerspectiveTransmittanceLUT");
    liquid_reflection_aerial_.transmittance_lut_->SetExport();

    // Procedural cloud shape field: 128^3 RGBA8 world-tiling Worley noise texture
    // (four octave channels), created once and re-baked only when the shape cvars
    // change (see r_cloud.cpp Render_UpdateCloudDensity). Same "never recreate per
    // frame" rule as the LUTs. The optional 2D CPU weather map lives here too - it
    // is uploaded through a dedicated RDG pass (staging + CopyBufferToTexture) on demand.
    // Full mip chain: the march/light-march cone LODs sample real filtered mips
    // (structure-preserving prefilter, see BakeCloudTextureMips + ComputeDensityConeMip).
    cloud_.density_ = RDGTexture::Create3D(
        kCloudDensityRes, kCloudDensityRes, kCloudDensityRes, PixelFormatType::kR8G8B8A8_UNORM,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransferSrc,
        kCloudDensityMips
    );
    cloud_.density_->SetName("CloudDensity");
    cloud_.density_->SetExport();

    // High-frequency detail field for edge erosion (phase 3): 64^3 RGBA8 Worley noise
    // tiled at a much smaller world extent (r.cloud.detail.tile_size), baked alongside
    // the shape field.
    cloud_.detail_ = RDGTexture::Create3D(
        kCloudDetailRes, kCloudDetailRes, kCloudDetailRes, PixelFormatType::kR8G8B8A8_UNORM,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransferSrc,
        kCloudDetailMips
    );
    cloud_.detail_->SetName("CloudDetail");
    cloud_.detail_->SetExport();

    cloud_.coverage_ = RDGTexture::Create(RHITextureDesc{
        RHITextureType::k2D,
        {kCloudCoverageMapRes, kCloudCoverageMapRes, 1},
        1, 1, PixelFormatType::kR8G8B8A8_UNORM,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransferSrc
    });
    cloud_.coverage_->SetName("CloudCoverageMap");
    cloud_.coverage_->SetExport();

    // Per-position 2D fields baked alongside the coverage map (one tap replaces the
    // ~14 analytic Perlin octaves EvaluateCloudDensity used to run per sample).
    cloud_.aux_field_ = RDGTexture::Create2D(
        kCloudCoverageMapRes, kCloudCoverageMapRes, PixelFormatType::kR8G8B8A8_UNORM,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransferSrc
    );
    cloud_.aux_field_->SetName("CloudAuxField");
    cloud_.aux_field_->SetExport();

    // High-band (cirrus family) 2D slab field, baked by BakeCloudHighBand. RGBA16F: the
    // cirrocumulus cell base uses the full [0,1] range with subtractive detail, and the
    // march cone-LODs read the mip chain on grazing crossings (like the 3D fields).
    cloud_.high_band_ = RDGTexture::Create(RHITextureDesc{
        RHITextureType::k2D,
        {kCloudHighBandRes, kCloudHighBandRes, 1},
        kCloudHighBandMips, 1, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransferSrc
    });
    cloud_.high_band_->SetName("CloudHighBand");
    cloud_.high_band_->SetExport();
}

void RendererViewPersistentData::FinalUpdate(RendererView *view) {
    prev_camera = view->camera_;
    prev_unjittered_world_to_ndc_ = view->unjittered_world_to_ndc_;
    prev_world_to_ndc_ = view->world_to_ndc_;
    prev_world_to_view_ = view->world_to_view_;
    prev_world_to_ndc_reversed_z_ = view->world_to_ndc_reversed_z_;
    prev_unjittered_world_to_ndc_valid_ = true;
    prev_camera_parameters_ = view->view_common_params_->Camera;
    prev_camera_jitter_ = view->camera_jitter_;
    prev_render_origin_ = view->render_origin_;

    prev_radiance_ = view->radiance_;
    prev_taa_radiance_ = view->taa_radiance_;
    prev_shaded_radiance_no_emission_ = view->shaded_radiance_no_emission_;
    prev_shaded_surface_radiance_ = view->shaded_surface_radiance_;
    prev_shaded_volume_radiance_ = view->shaded_volume_radiance_;
    if (prev_radiance_) prev_radiance_->SetExport();
    if (prev_taa_radiance_) prev_taa_radiance_->SetExport();
    if (prev_shaded_radiance_no_emission_) prev_shaded_radiance_no_emission_->SetExport();
    if (prev_shaded_surface_radiance_) prev_shaded_surface_radiance_->SetExport();
    if (prev_shaded_volume_radiance_) prev_shaded_volume_radiance_->SetExport();

    prev_scene_ = view->scene_;

    if (g_buffer_data_)
        g_buffer_data_->FinalUpdate(view);
    if (denoiser_persistent_data_)
        denoiser_persistent_data_->FinalUpdate(view);
    if (specular_denoiser_persistent_data_)
        specular_denoiser_persistent_data_->FinalUpdate(view);
    if (sun_shadow_denoiser_persistent_data_)
        sun_shadow_denoiser_persistent_data_->FinalUpdate(view);
    if (diffuse_indirect_lighting_persistent_data_)
        diffuse_indirect_lighting_persistent_data_->FinalUpdate(view);
    if (light_structure_persistent_data_)
        light_structure_persistent_data_->FinalUpdate(view);
    if (hash_grid_persistent_data_)
        hash_grid_persistent_data_->FinalUpdate(view);

    frame_index_ ++;
}


void RendererView::ResolveRasterDepthBoundsReadback(uint64_t frame_index) {
    raster_depth_bounds_snapshot_.valid = false;
    if (frame_index < 2) return;
    const uint64_t source_frame = frame_index - 2;
    auto & slot = raster_depth_bounds_readback_slots_[source_frame % 3];
    if (slot.frame_index != source_frame || !slot.buffer) return;
    const size_t texel_count = static_cast<size_t>(slot.dimensions.x) * slot.dimensions.y;
    const size_t byte_size = texel_count * sizeof(glm::vec2);
    if (byte_size == 0 || slot.buffer->GetBufferSize() < byte_size) return;
    const auto * mapped = static_cast<const glm::vec2 *>(slot.buffer->Map());
    if (!mapped) return;
    auto & snapshot = raster_depth_bounds_snapshot_;
    snapshot.pyramid.resize(1);
    snapshot.pyramid[0].resize(texel_count);
    std::memcpy(snapshot.pyramid[0].data(), mapped, byte_size);
    slot.buffer->Unmap();
    snapshot.dimensions = slot.dimensions;
    snapshot.camera = slot.camera;
    snapshot.world_to_ndc_reversed_z = slot.world_to_ndc_reversed_z;
    snapshot.frame_index = source_frame;
    auto dimensions = slot.dimensions;
    while (dimensions.x > 1 || dimensions.y > 1) {
        const glm::uvec2 parent_dimensions = dimensions;
        dimensions = glm::uvec2((dimensions.x + 1) / 2, (dimensions.y + 1) / 2);
        auto & parent = snapshot.pyramid.emplace_back(
            static_cast<size_t>(dimensions.x) * dimensions.y);
        // Taken after emplace_back: growing the pyramid may reallocate it and invalidate references
        const auto & child = snapshot.pyramid[snapshot.pyramid.size() - 2];
        for (uint32_t y = 0; y < dimensions.y; ++y) {
            for (uint32_t x = 0; x < dimensions.x; ++x) {
                float hi_z = 0.0f;
                float low_z = 1.0f;
                bool valid = true;
                for (uint32_t dy = 0; dy < 2; ++dy) {
                    for (uint32_t dx = 0; dx < 2; ++dx) {
                        const glm::uvec2 coord(x * 2 + dx, y * 2 + dy);
                        if (coord.x >= parent_dimensions.x || coord.y >= parent_dimensions.y) {
                            valid = false;
                            continue;
                        }
                        const auto value = child[coord.y * parent_dimensions.x + coord.x];
                        hi_z = std::max(hi_z, value.x);
                        low_z = std::min(low_z, value.y);
                    }
                }
                parent[y * dimensions.x + x] = valid ? glm::vec2(hi_z, low_z) : glm::vec2(0.0f);
            }
        }
    }
    snapshot.valid = true;
}

RendererView::RasterDepthBoundsReadbackSlot & RendererView::PrepareRasterDepthBoundsReadback(
    uint64_t frame_index) {
    auto & slot = raster_depth_bounds_readback_slots_[frame_index % 3];
    slot.dimensions = glm::uvec2((film_width_ + 3) / 4, (film_height_ + 3) / 4);
    slot.camera = camera_;
    slot.world_to_ndc_reversed_z = world_to_ndc_reversed_z_;
    slot.frame_index = frame_index;
    const size_t byte_size = static_cast<size_t>(slot.dimensions.x) * slot.dimensions.y * sizeof(glm::vec2);
    if (!slot.buffer || slot.buffer->GetBufferSize() != byte_size) {
        slot.buffer = RHI::Get().CreateBuffer(byte_size, RHIBufferUsageFlagBits::kReadback);
    }
    return slot;
}

void RendererView::InitFrame () {

    // Update persistent data first
    if (persistent_data_ == nullptr) {
        // Create persistent data and initialize it.
        persistent_data_ = new RendererViewPersistentData();
        persistent_data_->Init();
    }
    // Delayed GPU feedback shares the applications' existing frame pacing.
    // No fence or wait is introduced by either consumer.
    const uint64_t readback_frame_index = RHI::Get().GetFrameIndex();
    ResolveRasterDepthBoundsReadback(readback_frame_index);
    if (!translucent_) translucent_ = Create<TranslucentViewData>();
    translucent_->BeginFrame(readback_frame_index);
    if (!auto_exposure_) auto_exposure_ = Create<AutoExposureViewData>();
    auto_exposure_->BeginFrame(readback_frame_index);

    view_common_params_ = {};
    debug_common_params_ = {};

    forward_depth_ = RDGTexture::Create2D(
        film_width_, film_height_, PixelFormatType::kD32_FLOAT,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kDepthStencil | RHITextureUsageFlagBits::kTransferDst | RHITextureUsageFlagBits::kTransferSrc);
    forward_depth_->SetName("Forward Depth");

    shadow_map_moments_ = RDGTexture::Create2D(
        Renderer::kDefaultShadowMapResolution, Renderer::kDefaultShadowMapResolution,
        PixelFormatType::kR32G32_FLOAT,
        RHITextureUsageFlagBits::kRenderTarget | RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransfer
    );
    shadow_map_moments_->SetName("Shadow Map Moments");

    radiance_ = RDGTexture::Create2D(
        film_width_, film_height_, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransfer);
    radiance_->SetName("Radiance");

    taa_radiance_ = RDGTexture::Create2D(
        film_width_, film_height_, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransfer);
    taa_radiance_->SetName("TAARadiance");

    overlay_ = RDGTexture::Create2D(
        film_width_, film_height_, PixelFormatType::kR8G8B8A8_UNORM,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kRenderTarget | RHITextureUsageFlagBits::kTransfer);
    overlay_->SetName("Overlay");

    shaded_radiance_no_emission_ = RDGTexture::Create2D(
        film_width_, film_height_, PixelFormatType::kR16G16B16A16_FLOAT
    );
    shaded_radiance_no_emission_->SetName("Shaded Radiance No Emission");

    shaded_surface_radiance_ = RDGTexture::Create2D(
        film_width_, film_height_, PixelFormatType::kR16G16B16A16_FLOAT
    );
    shaded_surface_radiance_->SetName("Shaded Surface Radiance");

    shaded_volume_radiance_ = RDGTexture::Create2D(
        film_width_, film_height_, PixelFormatType::kR16G16B16A16_FLOAT
    );
    shaded_volume_radiance_->SetName("Shaded Volume Radiance");

    // Dynamic sky cubemaps: persistent, created once (see the member comment in
    // mi_renderer_view.h — the integrate/blur passes are camera-independent and rerun
    // only on atmosphere state changes). SetExport keeps their RDG allocations and
    // contents alive during frames with no sky writer; transfer usage is part of the
    // original descriptor so a later debug export cannot move them to another pool class.
    if (!dynamic_sky_.raw_skycube_) {
        dynamic_sky_.raw_skycube_ = RDGTexture::Create(
            RHITextureDesc {
                RHITextureType::kCube, RHITextureDimensions {
                    kDynamicSkyResolution / 4, kDynamicSkyResolution / 4, 1
                }, 1, 6, PixelFormatType::kR16G16B16A16_FLOAT,
                RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
                    | RHITextureUsageFlagBits::kTransferSrc
            }
        );
        dynamic_sky_.raw_skycube_->SetName("RawDynamicSky");
        dynamic_sky_.raw_skycube_->SetExport();
        dynamic_sky_.out_skycube_ = RDGTexture::Create(
            RHITextureDesc {
                RHITextureType::kCube, RHITextureDimensions {
                    kDynamicSkyResolution / 4, kDynamicSkyResolution / 4, 1
                }, 1, 6, PixelFormatType::kR16G16B16A16_FLOAT,
                RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
                    | RHITextureUsageFlagBits::kTransferSrc
            }
        );
        dynamic_sky_.out_skycube_->SetName("DynamicSky");
        dynamic_sky_.out_skycube_->SetExport();
    }

    // The sky / atmosphere persistent LUTs (transmittance LUT, multi-scatter LUTs, aerial
    // perspective LUTs) are created once in RendererViewPersistentData::Init - they must NOT
    // be recreated here every frame (see the comments in r_persistent.h).

    debug_output_ = RDGTexture::Create2D(film_width_, film_height_, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kRenderTarget
        | RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kTransfer);
    debug_output_->SetName("Debug Output");

    // Clear hzb, this is later created
    hzb_ = {};
    far_hzb_ = {};
    or_flags_ = {};

    // Clear frame-local debug views while preserving the persistent RHI
    // backing used by traced-ray dumps.
    debug_buffers_.traced_ray_count = {};
    debug_buffers_.traced_ray_origins = {};
    debug_buffers_.traced_ray_directions = {};
    debug_buffers_.traced_ray_states = {};
    debug_buffers_.traced_ray_colors = {};
    debug_buffers_.visualize_spatial_positions_count = {};
    debug_buffers_.visualize_spatial_positions = {};
    debug_buffers_.traced_ray_count_needs_clear_ = true;
    // Also clear debug views
    debug_views_ = {};

    // bool world_changed = world_ != persistent_data_->prev_world_;
    // Initialize the upload context used for batching uploads
    upload_context_.Init();

    temp_allocator_.Reset();
    did_render_path_tracing_this_frame_ = false;
}


void RendererView::SetupViewCommonShaderParameters(RenderGraphBuilder &builder) {

    view_common_params_ = builder.Allocate<ViewCommonShaderParameters>();
    view_common_params_->PreviousCamera = persistent_data_->prev_camera_parameters_;
    render_base_ = {};
    if (CVar_RenderOriginSnap.Get()) {
        const int32_t cell_size = std::max(1, static_cast<int32_t>(CVar_RenderOriginSnapCellSize.Get()));
        // Deliberately use no hysteresis so boundary crossings exercise every update.
        render_base_ = glm::ivec3(glm::floor(camera_.position / static_cast<double>(cell_size))) * cell_size;
    }
    render_origin_ = glm::dvec3(render_base_);
    view_common_params_->SnapPosition = glm::vec3(render_origin_);
    view_common_params_->PreviousSnapOffset = glm::vec3(
        persistent_data_->prev_unjittered_world_to_ndc_valid_
            ? persistent_data_->prev_render_origin_ - render_origin_ : glm::dvec3(0.0));
    view_common_params_->RenderBase = render_base_;
    view_common_params_->RenderBasePadding = 0;

    auto & camera = view_common_params_->Camera;

    camera.Position = glm::vec3(camera_.position);
    camera.RenderPosition = glm::vec3(camera_.position - render_origin_);
    camera.PaddingRenderPosition = 0.0f;
    const double aspect_ratio = static_cast<double>(film_width_) / static_cast<double>(film_height_);
    {
        const glm::dvec3 camera_right = camera_.GetRight();
        const glm::dvec3 camera_up = glm::normalize(glm::cross(camera_right, camera_.direction));

        camera.Direction = glm::vec3(glm::normalize(camera_.direction));
        camera.Right = glm::vec3(camera_.GetScaledRight(aspect_ratio));
        camera.Up = glm::vec3(camera_.GetScaledUp());

        camera.NormalizedRight = glm::vec3(glm::normalize(camera_right));
        camera.NormalizedUp = glm::vec3(glm::normalize(camera_up));
    }

    camera.NearPlane = static_cast<float>(camera_.near_plane);
    camera.FarPlane = static_cast<float>(camera_.far_plane);
    camera.FoVY = static_cast<float>(camera_.fov_Y);
    camera.TanFoVY_2 = static_cast<float>(glm::tan(camera_.fov_Y * 0.5));
    camera.TanFoVY = camera.TanFoVY_2 * 2.f;

    camera.Type = 0;

    camera.FilmDimensions = {film_width_, film_height_};

    camera.FilmAspectRatioAndInvAspectRatio = {
        static_cast<float>(aspect_ratio), static_cast<float>(1.0 / aspect_ratio)};

    uint32_t hzb_size = 1;
    while (hzb_size < film_width_ || hzb_size < film_height_) {
        hzb_size *= 2;
    }
    hzb_size /= 2;
    camera.HZBDimensions = glm::uvec2(hzb_size);
    float FilmViewportWorldHeight = 1;
    float FilmViewportWorldWidth = FilmViewportWorldHeight * static_cast<float>(aspect_ratio);
    camera.FilmPixelWorldSize = {FilmViewportWorldWidth / float(film_width_),
        FilmViewportWorldHeight / float(film_height_)};

    camera.InvFilmDimensions = {1.0f / float(film_width_), 1.0f / float(film_height_)};
    camera.UVToHZBScale = {
        (float)film_width_ / (2 * (float)hzb_size), (float)film_height_ / (2 * (float)hzb_size)
    };

    camera.HZBBaseTexelSize = {
        1.0f / (float)hzb_size, 1.0f / (float)hzb_size
    };
    camera.HZBToUVScale = {
        2 * (float)hzb_size / (float)film_width_, 2 * (float)hzb_size / (float)film_height_
    };

    // Generate subpixel jitter using a small Halton sequence and wrap by film dimensions.
    bool taa_enabled = CVarRegistry::GetInstance().GetCVar<bool>("r.postprocessing.enable_taa")->Get(); // <-- Very freestyle coding. Fix later. (I should gather all shared CVars in one header)
    if (taa_enabled){
        // Halton bases 2,3 with frame index offset to avoid 0.
        auto halton = NoiseHelpers::GenerateHaltonSequence2D(8, 2, 3)[persistent_data_->frame_index_ % 8];
        const double jitter_x = 2.0 * (static_cast<double>(halton.x) - 0.5) / static_cast<double>(film_width_);
        const double jitter_y = 2.0 * (static_cast<double>(halton.y) - 0.5) / static_cast<double>(film_height_);
        camera_jitter_ = glm::dvec2{jitter_x, jitter_y};
    } else {
        camera_jitter_ = {};
    }

    const glm::dmat4 view_matrix = glm::lookAt(
        camera_.position, camera_.position + camera_.direction, camera_.up
    );
    world_to_view_ = view_matrix;
    const glm::dmat4 render_origin_matrix = glm::translate(glm::dmat4(1.0), render_origin_);
    const glm::dmat4 render_view_matrix = view_matrix * render_origin_matrix;
    glm::dmat4 proj_matrix = glm::perspectiveRH_ZO(
        camera_.fov_Y, aspect_ratio, camera_.near_plane, camera_.far_plane
    );
    // Retain the double-precision CPU matrix before converting any GPU parameter.
    unjittered_world_to_ndc_ = proj_matrix * view_matrix;
    // Apply jitter to projection (shift the projection center).
    proj_matrix[2][0] += -camera_jitter_.x;
    proj_matrix[2][1] += -camera_jitter_.y;
    camera.WorldToNDC = glm::mat4(proj_matrix * view_matrix);
    world_to_ndc_ = proj_matrix * view_matrix;
    camera.WorldToView = glm::mat4(view_matrix);
    camera.RenderToNDC = glm::mat4(proj_matrix * render_view_matrix);
    camera.RenderToView = glm::mat4(render_view_matrix);
    camera.ViewToNDC = glm::mat4(proj_matrix);

    {
        // Reprojection consumes the saved double-precision CPU history rather
        // than matrices read back from the previous GPU parameter block.
        const glm::dmat4 & previous = persistent_data_->prev_unjittered_world_to_ndc_valid_
            ? persistent_data_->prev_unjittered_world_to_ndc_ : unjittered_world_to_ndc_;
        // Build the reprojection matrix from UN-JITTERED matrices on both ends. Temporal
        // reprojection (lighting/denoiser history fetch) must be jitter-free, matching the
        // motion vector convention (see DrawStaticMeshes.hlsl: velocity subtracts both
        // jitters). If jitter leaks in here, a static camera produces a per-frame subpixel
        // walk of (prevJitter - currJitter); every history bilinear resample then re-filters
        // the image with a moving tent kernel and the feedback loop accumulates it into an
        // unbounded blur of the lighting buffers.
        camera.Reprojection = glm::mat4(previous * glm::inverse(unjittered_world_to_ndc_));
    }
    // Reverse the Z axis ([0, 1] -> [1, 0]) in the projection matrix
    auto proj_matrix_reversed_z = proj_matrix;
    proj_matrix_reversed_z[2][2] = camera_.near_plane / (camera_.far_plane - camera_.near_plane);
    proj_matrix_reversed_z[3][2] = camera_.far_plane * camera_.near_plane
        / (camera_.far_plane - camera_.near_plane);

    world_to_ndc_reversed_z_ = proj_matrix_reversed_z * view_matrix;
    camera.WorldToNDC_ReversedZ = glm::mat4(world_to_ndc_reversed_z_);
    camera.RenderToNDC_ReversedZ = glm::mat4(proj_matrix_reversed_z * render_view_matrix);
    camera.ViewToNDC_ReversedZ = glm::mat4(proj_matrix_reversed_z);

    auto & previous_camera = view_common_params_->PreviousCamera;
    const bool has_previous = persistent_data_->prev_unjittered_world_to_ndc_valid_;
    const glm::dmat4 & previous_world_to_ndc = has_previous
        ? persistent_data_->prev_world_to_ndc_ : world_to_ndc_;
    const glm::dmat4 & previous_world_to_view = has_previous
        ? persistent_data_->prev_world_to_view_ : world_to_view_;
    const glm::dmat4 & previous_world_to_ndc_reversed_z = has_previous
        ? persistent_data_->prev_world_to_ndc_reversed_z_ : world_to_ndc_reversed_z_;
    previous_camera.RenderToNDC = glm::mat4(previous_world_to_ndc * render_origin_matrix);
    previous_camera.RenderToView = glm::mat4(previous_world_to_view * render_origin_matrix);
    previous_camera.RenderToNDC_ReversedZ =
        glm::mat4(previous_world_to_ndc_reversed_z * render_origin_matrix);
    previous_camera.RenderPosition = glm::vec3(
        (has_previous ? persistent_data_->prev_camera.position : camera_.position) - render_origin_);
    previous_camera.PaddingRenderPosition = 0.0f;

    // Store jitter values in camera params for shaders.
    camera.Jitter = glm::vec2(camera_jitter_);
    camera.PrevJitter = glm::vec2(persistent_data_->prev_camera_jitter_);

    view_common_params_->FrameIndex = persistent_data_->frame_index_;

    CullViewState cull_state {};
    cull_state.kind = CullViewKind::kPerspective;
    cull_state.camera = camera_;
    cull_state.world_to_view = view_matrix;
    cull_state.world_to_ndc_reversed_z = world_to_ndc_reversed_z_;
    cull_state.viewport_dimensions = glm::uvec2(film_width_, film_height_);
    cull_state.hiz_dimensions = camera.HZBDimensions;
    cull_state.camera_jitter = camera_jitter_;
    cull_state.frame_index = RHI::Get().GetFrameIndex();
    main_cull_view_.BeginRaster(cull_state);
}

CVar<int> CVar_DebugCursorScreenCoordsX("r.debug.cursor_screen_coords_x", "Debug cursor X in screen coords.", 0);
CVar<int> CVar_DebugCursorScreenCoordsY("r.debug.cursor_screen_coords_y", "Debug cursor Y in screen coords.", 0);

void RendererView::SetupDebugCommonShaderParameters(RenderGraphBuilder &builder) {
    debug_common_params_ = builder.Allocate<DebugCommonShaderParameters>();
    debug_common_params_->CursorScreenCoords.x = CVar_DebugCursorScreenCoordsX.Get();
    debug_common_params_->CursorScreenCoords.y = CVar_DebugCursorScreenCoordsY.Get();
    // TODO
    debug_common_params_->CursorButtonState = 0;
}

void RendererView::DebugBuffers::CreateTracedRayBuffers(RenderGraphBuilder &builder, uint32_t max_num_rays) {
    // Lazily create the persistent RHI backing once, then import it into this
    // frame's graph. Persistent storage keeps debug dumps readable across
    // frames (the RDG pool recycles transient buffers every frame).
    if (!traced_ray_count_rhi_ || traced_ray_capacity_ < max_num_rays) {
        traced_ray_count_rhi_ = RHI::Get().CreateBuffer(sizeof(uint32_t), RHIBufferUsageFlagBits::kStorage);
        traced_ray_origins_rhi_ = RHI::Get().CreateBuffer(sizeof(glm::vec3) * max_num_rays, RHIBufferUsageFlagBits::kStorage);
        traced_ray_directions_rhi_ = RHI::Get().CreateBuffer(sizeof(glm::vec3) * max_num_rays, RHIBufferUsageFlagBits::kStorage);
        traced_ray_states_rhi_ = RHI::Get().CreateBuffer(sizeof(uint32_t) * max_num_rays, RHIBufferUsageFlagBits::kStorage);
        traced_ray_capacity_ = max_num_rays;
        traced_ray_count_needs_clear_ = true;
    }
    traced_ray_count = builder.Import(traced_ray_count_rhi_.Raw());
    traced_ray_count->SetName("Debug_TracedRaysCount");
    traced_ray_origins = builder.Import(traced_ray_origins_rhi_.Raw());
    traced_ray_origins->SetName("Debug_TracedRayOrigins");
    traced_ray_directions = builder.Import(traced_ray_directions_rhi_.Raw());
    traced_ray_directions->SetName("Debug_TracedRayDirections");
    traced_ray_states = builder.Import(traced_ray_states_rhi_.Raw());
    traced_ray_states->SetName("Debug_TracedRayStates");
    if (traced_ray_count_needs_clear_) {
        Helpers::Clear(builder, traced_ray_count.Raw(), 0);
        traced_ray_count_needs_clear_ = false;
    }
}

void RendererView::DebugBuffers::CreateVisualizeSpatialPositionsBuffers(RenderGraphBuilder &builder, uint32_t max_num_positions) {
    visualize_spatial_positions_count = builder.CreateBuffer<uint32_t>();
    visualize_spatial_positions_count->SetName("VisualizeSpatialPositionsCount");
    visualize_spatial_positions = builder.CreateBuffer<glm::vec3>(RHIBufferUsageFlagBits::kStorage, max_num_positions);
    visualize_spatial_positions->SetName("VisualizeSpatialPositions");
    visualize_spatial_positions_capacity_ = max_num_positions;
}

MI_NAMESPACE_END
