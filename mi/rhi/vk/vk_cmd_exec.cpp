/*
 * Created: 2024/6/27
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include <ranges>
#include "vk_rhi.h"
#include "vk_cmd_exec.h"
#include "vk_resource.h"
#include "vk_as.h"
#include "vk_ptlas.h"
#include "vk_buffer.h"
#include "vk_texture.h"
#include "vk_pipeline.h"
#include "vk_root_signature.h"
#include "vk_conversion.h"
#include "vk_bindless.h"
#include "core/util/debug_prof.h"
#include <core/platform.h>

MI_NAMESPACE_BEGIN

VulkanCommandExecutor::VulkanCommandExecutor() {
    auto fut = EnqueueRHIThreadTask([this](){Initialize_RHIThread();});
    fut.wait();
}

VulkanCommandExecutor::~VulkanCommandExecutor() {
    auto fut = EnqueueRHIThreadTask([this](){Destroy_RHIThread();});
    fut.wait();
}

void VulkanCommandExecutor::Initialize_RHIThread() {
    CHECK_RHI_THREAD();
    auto rhi = GetVulkanRHI();
    for (int i = 0; i < (int)RHICommandQueueType::kMax; ++i) {
        const auto type = (RHICommandQueueType)i;
        VulkanQueueSubmissionContext * context = nullptr;
        if (type == RHICommandQueueType::kTransfer && !rhi->IsTransferQueueDedicated()) {
            context = queue_submission_contexts_[(size_t)RHICommandQueueType::kGraphics];
        } else {
            auto owned_context = std::make_unique<VulkanQueueSubmissionContext>();
            owned_context->queue = rhi->GetQueue(type);
            owned_context->family_index = rhi->GetQueueFamilyIndex(type);
            vk::SemaphoreTypeCreateInfo timeline_type {
                vk::SemaphoreType::eTimeline, 0
            };
            vk::SemaphoreCreateInfo semaphore_info {};
            semaphore_info.pNext = &timeline_type;
            owned_context->timeline = rhi->GetDevice().createSemaphore(semaphore_info);
            context = owned_context.get();
            submission_contexts_.push_back(std::move(owned_context));
        }
        queue_submission_contexts_[i] = context;
        auto & chain = state_chains_[i];
        chain.submission_context = context;
        for (auto & state : chain.states) {
            state.Init(type, context);
        }
    }
}

void VulkanCommandExecutor::Destroy_RHIThread() {
    CHECK_RHI_THREAD();
    for (auto & chain : state_chains_) {
        for (auto & state : chain.states) {
            state.Destroy();
        }
    }
    for (auto & context : submission_contexts_) {
        GetVulkanRHI()->GetDevice().destroySemaphore(context->timeline);
    }
    submission_contexts_.clear();
    queue_submission_contexts_.fill(nullptr);
}

template<typename T> concept VKLayoutType = std::is_same_v<T, vk::ImageLayout>;
template<VKLayoutType...Layouts>
static void CheckImageLayout([[maybe_unused]] VulkanTexture * texture, [[maybe_unused]] Layouts...layout) {
#ifndef NDEBUG
    auto current_layout = texture->GetImageLayout();
    bool valid = ((current_layout == layout) || ...);
    auto expected = (vk::to_string(vk::ImageLayout(layout)) + ...);
    auto current = vk::to_string(current_layout);
    mi_assert(valid, "Invalid image layout. Expected: {}, Current: {}.", expected, current);
#endif
}

void VulkanCommandExecutor::RHIClearTexture(RHICommandQueueBase *cmd, RHICommandClearTexture *clear_texture) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    auto texture = static_cast<VulkanTexture*>(clear_texture->texture_);
    auto region = vk::ImageSubresourceRange()
            .setAspectMask(texture->GetImageAspect())
            .setBaseMipLevel(clear_texture->mip_level_)
            .setLevelCount(1)
            .setBaseArrayLayer(clear_texture->base_layer_)
            .setLayerCount(clear_texture->layer_count_);
    auto & color = clear_texture->clear_value_;
    CheckImageLayout(texture, vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eGeneral);
    if (texture->GetImageAspect() & vk::ImageAspectFlagBits::eColor) {
        state.cmd.clearColorImage(
            texture->GetImage(),
            texture->GetImageLayout(),
            GetVulkanClearColorValue(texture->GetFormat(), color),
            region
        );
    } else {
        // TODO support stencil clear value.
        state.cmd.clearDepthStencilImage(
            texture->GetImage(), texture->GetImageLayout(),
            vk::ClearDepthStencilValue(color[0], 0),
            region
        );
    }
}

void VulkanCommandExecutor::RHIClearBuffer(RHICommandQueueBase *cmd, RHICommandClearBuffer *clear_buffer) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    auto buffer = static_cast<VulkanBuffer*>(clear_buffer->buffer_.buffer);
    state.cmd.fillBuffer(
        buffer->GetBuffer(), clear_buffer->buffer_.offset, clear_buffer->buffer_.size,
        clear_buffer->clear_value_
    );
}


void VulkanCommandExecutor::RHICopyBufferToTexture(RHICommandQueueBase *cmd,
                                                   RHICommandCopyBufferToTexture *copy_buffer_to_texture) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    auto & cmdb = state.cmd;
    auto src_buffer = static_cast<VulkanBuffer*>(copy_buffer_to_texture->buffer_.buffer);
    auto dst_texture = static_cast<VulkanTexture*>(copy_buffer_to_texture->texture_);
    auto region = vk::BufferImageCopy()
            .setBufferOffset(copy_buffer_to_texture->buffer_.offset)
            .setBufferRowLength(copy_buffer_to_texture->src_tex_width_)
            .setBufferImageHeight(copy_buffer_to_texture->src_tex_height_)
            .setImageSubresource(vk::ImageSubresourceLayers()
                    .setAspectMask(dst_texture->GetImageAspect())
                    .setMipLevel(copy_buffer_to_texture->mip_level_)
                    .setBaseArrayLayer(copy_buffer_to_texture->base_layer_)
                    .setLayerCount(copy_buffer_to_texture->layer_count_)
            )
            .setImageOffset({copy_buffer_to_texture->dst_tex_x_, copy_buffer_to_texture->dst_tex_y_, copy_buffer_to_texture->dst_tex_z_})
            .setImageExtent({copy_buffer_to_texture->dst_tex_width_, copy_buffer_to_texture->dst_tex_height_, copy_buffer_to_texture->dst_tex_depth_});
    CheckImageLayout(dst_texture, vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eGeneral);
    cmdb.copyBufferToImage(src_buffer->GetBuffer(), dst_texture->GetImage(), dst_texture->GetImageLayout(), region);
}

void VulkanCommandExecutor::RHICopyTextureToBuffer(RHICommandQueueBase *cmd,
                                                   RHICommandCopyTextureToBuffer *copy_texture_to_buffer) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    auto & cmdb = state.cmd;
    auto src_texture = static_cast<VulkanTexture*>(copy_texture_to_buffer->texture_);
    auto dst_buffer = static_cast<VulkanBuffer*>(copy_texture_to_buffer->buffer_);
    auto region = vk::BufferImageCopy()
            .setBufferOffset(copy_texture_to_buffer->buffer_offset_)
            .setBufferRowLength(copy_texture_to_buffer->dst_tex_width_)
            .setBufferImageHeight(copy_texture_to_buffer->dst_tex_height_)
            .setImageSubresource(vk::ImageSubresourceLayers()
                    .setAspectMask(src_texture->GetImageAspect())
                    .setMipLevel(copy_texture_to_buffer->mip_level_)
                    .setBaseArrayLayer(copy_texture_to_buffer->base_layer_)
                    .setLayerCount(copy_texture_to_buffer->layer_count_)
            )
            .setImageOffset({copy_texture_to_buffer->src_tex_x_, copy_texture_to_buffer->src_tex_y_, copy_texture_to_buffer->src_tex_z_})
            .setImageExtent({copy_texture_to_buffer->src_tex_width_, copy_texture_to_buffer->src_tex_height_, copy_texture_to_buffer->src_tex_depth_});
    CheckImageLayout(src_texture, vk::ImageLayout::eTransferSrcOptimal, vk::ImageLayout::eGeneral);
    cmdb.copyImageToBuffer(src_texture->GetImage(), src_texture->GetImageLayout(), dst_buffer->GetBuffer(), region);
}

void VulkanCommandExecutor::RHICopyBuffer(RHICommandQueueBase *queue, RHICommandCopyBuffer *copy_buffer) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)queue->GetCommandQueueType()].Current();
    const uint32_t num_copies = copy_buffer->num_copies_;
    // Merge adjacent entries sharing the same buffer pair into one multi-region copy.
    uint32_t i = 0;
    while (i < num_copies) {
        RHIBuffer * src_buffer = copy_buffer->copies_[i].src.buffer;
        RHIBuffer * dst_buffer = copy_buffer->copies_[i].dst.buffer;
        uint32_t group_end = i + 1;
        while (group_end < num_copies &&
               copy_buffer->copies_[group_end].src.buffer == src_buffer &&
               copy_buffer->copies_[group_end].dst.buffer == dst_buffer) {
            ++group_end;
        }
        const uint32_t region_count = group_end - i;
        auto * regions = state.Allocate<vk::BufferCopy[]>(region_count);
        for (uint32_t r = 0; r < region_count; ++r) {
            const auto & copy = copy_buffer->copies_[i + r];
            regions[r] = vk::BufferCopy()
                .setSrcOffset(copy.src.offset)
                .setDstOffset(copy.dst.offset)
                .setSize(std::min(copy.src.size, copy.dst.size));
        }
        state.cmd.copyBuffer(
            static_cast<VulkanBuffer *>(src_buffer)->GetBuffer(),
            static_cast<VulkanBuffer *>(dst_buffer)->GetBuffer(),
            vk::ArrayProxyNoTemporaries<const vk::BufferCopy>(region_count, regions));
        i = group_end;
    }
}

void VulkanCommandExecutor::RHICopyTexture(RHICommandQueueBase *queue, RHICommandCopyTexture *copy_texture) {
    CHECK_RHI_THREAD();
    auto & cmd = state_chains_[(uint32_t)queue->GetCommandQueueType()].Current().cmd;
    auto src_texture = static_cast<VulkanTexture*>(copy_texture->src_);
    auto dst_texture = static_cast<VulkanTexture*>(copy_texture->dst_);
    auto width = copy_texture->width_ ? copy_texture->width_ : src_texture->GetMipWidth(copy_texture->src_mip_);
    auto height = copy_texture->height_ ? copy_texture->height_ : src_texture->GetMipHeight(copy_texture->src_mip_);
    auto depth = copy_texture->depth_ ? copy_texture->depth_ : src_texture->GetMipDepth(copy_texture->src_mip_);
    auto region = vk::ImageCopy2()
        .setSrcSubresource(vk::ImageSubresourceLayers()
            .setAspectMask(src_texture->GetImageAspect())
            .setMipLevel(copy_texture->src_mip_)
            .setBaseArrayLayer(copy_texture->src_base_layer_)
            .setLayerCount(copy_texture->src_layer_count_))
        .setDstSubresource(vk::ImageSubresourceLayers()
            .setAspectMask(dst_texture->GetImageAspect())
            .setMipLevel(copy_texture->dst_mip_)
            .setBaseArrayLayer(copy_texture->dst_base_layer_)
            .setLayerCount(copy_texture->dst_layer_count_))
        .setSrcOffset({copy_texture->src_x_, copy_texture->src_y_, copy_texture->src_z_})
        .setDstOffset({copy_texture->dst_x_, copy_texture->dst_y_, copy_texture->dst_z_})
        .setExtent({width, height, depth});
    auto & copy_info = vk::CopyImageInfo2()
            .setSrcImage(src_texture->GetImage())
            .setDstImage(dst_texture->GetImage())
            .setSrcImageLayout(src_texture->GetImageLayout())
            .setDstImageLayout(dst_texture->GetImageLayout())
            .setRegions(region);
    CheckImageLayout(src_texture, vk::ImageLayout::eTransferSrcOptimal, vk::ImageLayout::eGeneral);
    CheckImageLayout(dst_texture, vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eGeneral);
    cmd.copyImage2(copy_info);
}

void VulkanCommandExecutor::RHIBlitTexture(RHICommandQueueBase *queue, RHICommandBlitTexture *blit_texture) {
    CHECK_RHI_THREAD();
    auto & cmd = state_chains_[(uint32_t)queue->GetCommandQueueType()].Current().cmd;
    auto src_texture = static_cast<VulkanTexture*>(blit_texture->src_);
    auto dst_texture = static_cast<VulkanTexture*>(blit_texture->dst_);
    // auto width = blit_texture->width_ ? blit_texture->width_ : src_texture->GetMipWidth(blit_texture->src_mip_);
    // auto height = blit_texture->height_ ? blit_texture->height_ : src_texture->GetMipHeight(blit_texture->src_mip_);
    // auto depth = blit_texture->depth_ ? blit_texture->depth_ : src_texture->GetMipDepth(blit_texture->src_mip_);
    std::array src_offsets = {
        vk::Offset3D{blit_texture->src_x_, blit_texture->src_y_, blit_texture->src_z_},
        vk::Offset3D{blit_texture->src_end_x_, blit_texture->src_end_y_, blit_texture->src_end_z_}
    };
    std::array dst_offsets = {
        vk::Offset3D{blit_texture->dst_x_, blit_texture->dst_y_, blit_texture->dst_z_},
        vk::Offset3D{blit_texture->dst_end_x_, blit_texture->dst_end_y_, blit_texture->dst_end_z_}
    };
    auto region = vk::ImageBlit2()
        .setSrcSubresource(vk::ImageSubresourceLayers()
            .setAspectMask(src_texture->GetImageAspect())
            .setMipLevel(blit_texture->src_mip_)
            .setBaseArrayLayer(blit_texture->src_base_layer_)
            .setLayerCount(blit_texture->src_layer_count_))
        .setDstSubresource(vk::ImageSubresourceLayers()
            .setAspectMask(dst_texture->GetImageAspect())
            .setMipLevel(blit_texture->dst_mip_)
            .setBaseArrayLayer(blit_texture->dst_base_layer_)
            .setLayerCount(blit_texture->dst_layer_count_))
        .setSrcOffsets(src_offsets)
        .setDstOffsets(dst_offsets);
    auto & blit_info = vk::BlitImageInfo2()
            .setSrcImage(src_texture->GetImage())
            .setDstImage(dst_texture->GetImage())
            .setSrcImageLayout(src_texture->GetImageLayout())
            .setDstImageLayout(dst_texture->GetImageLayout())
            .setRegions(region)
            .setFilter(GetVulkanFilter(blit_texture->filter_));
    CheckImageLayout(src_texture, vk::ImageLayout::eTransferSrcOptimal, vk::ImageLayout::eGeneral);
    CheckImageLayout(dst_texture, vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eGeneral);
    cmd.blitImage2(blit_info);
}


void VulkanCommandExecutor::RHIBeginRendering(RHICommandQueueBase *cmd, [[maybe_unused]] RHICommandBeginRendering *begin_rendering) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    [[maybe_unused]] auto & graphics = state.points[(uint32_t)RHIBindPointType::kGraphics];

    vk::Rect2D render_area = state.GetScissorRect();
    vk::RenderingAttachmentInfo attachments_info[C::kRHIMaxNumFramebufferAttachments];
    for(int i = 0; i < (int)state.draw_state_.num_framebuffer_attachments_; i++) {
        auto tex = (VulkanTexture*)state.draw_state_.attachments[i];
        if (tex) {
            assert(state.draw_state_.layers[i] < tex->GetArrayLayers());
            attachments_info[i] = vk::RenderingAttachmentInfo{
                tex->GetImageViewForLayer(state.draw_state_.layers[i]),
                tex->GetImageLayout(),
                {}, {}, {},
                GetVulkanLoadOp(state.draw_state_.load_ops[i]),
                GetVulkanStoreOp(state.draw_state_.store_ops[i]),
                vk::ClearValue(GetVulkanClearColorValue(tex->GetFormat(), state.draw_state_.clear_values[i]))
            };
        } else {
            attachments_info[i] = vk::RenderingAttachmentInfo{};
        }
    }
    vk::RenderingAttachmentInfo depth_stencil_info {};
    if (auto ptr = state.draw_state_.depth_stencil_attachment) {
        auto vk_ptr = (VulkanTexture*)ptr;
        if (vk_ptr) {
            assert(state.draw_state_.depth_stencil_layer < vk_ptr->GetArrayLayers());
            depth_stencil_info.imageView = vk_ptr->GetImageViewForLayer(state.draw_state_.depth_stencil_layer);
            depth_stencil_info.imageLayout = vk_ptr->GetImageLayout();
            depth_stencil_info.loadOp = GetVulkanLoadOp(state.draw_state_.depth_stencil_load_op);
            depth_stencil_info.storeOp = GetVulkanStoreOp(state.draw_state_.depth_stencil_store_op);
            depth_stencil_info.clearValue = {state.draw_state_.depth_stencil_clear_value};
        }
    }
    // Sometimes, the render area can be 0-sized (e.g. rasterizationDiscard is enabled)
    // We clamp to 1x1 to avoid validation errors in such cases.
    render_area.extent.width = std::max(render_area.extent.width, 1u);
    render_area.extent.height = std::max(render_area.extent.height, 1u);
    auto rendering_info = vk::RenderingInfo {
            {}, render_area, 1, {}, state.draw_state_.num_framebuffer_attachments_, attachments_info,
            state.draw_state_.depth_stencil_attachment ? &depth_stencil_info : nullptr
    };
    state.cmd.beginRendering(rendering_info);
}

void VulkanCommandExecutor::RHIEndRendering(RHICommandQueueBase *cmd, [[maybe_unused]] RHICommandEndRendering *end_rendering) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    state.cmd.endRendering();
}

const static vk::ShaderStageFlags kBasicDrawStages =
    vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eTessellationControl
| vk::ShaderStageFlagBits::eTessellationEvaluation | vk::ShaderStageFlagBits::eGeometry
| vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eTaskEXT | vk::ShaderStageFlagBits::eMeshEXT;

void VulkanCommandExecutor::CheckDrawReadyness(RHICommandQueueBase *cmd) {

    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    auto & graphics = state.points[(uint32_t)RHIBindPointType::kGraphics];
    // Check the compatibility of the bound pipeline and the bound framebuffer
    mi_assert(graphics.bound_pipeline, "No graphics pipeline bound");
    auto graphics_pipeline = (RHIGraphicsPipeline*)graphics.bound_pipeline;
    auto depth_enabled = graphics_pipeline->IsDepthTestEnabled();
    mi_assert(graphics_pipeline->GetFragmentOutputDesc().size()
              == state.draw_state_.num_framebuffer_attachments_,
              "Mismatched number of framebuffer attachments and fragment outputs");
    if(depth_enabled) {
        mi_assert(
                state.draw_state_.depth_stencil_attachment &&
                IsDepthStencilPixelFormat(state.draw_state_.depth_stencil_attachment->GetFormat()),
                  "Depth test enabled but no depth attachment found / invalid depth attachment pixel format");
    }
}


void VulkanCommandExecutor::RHIDraw(RHICommandQueueBase *cmd,
                                             RHICommandDraw *draw_primitive) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();

    CheckDrawReadyness(cmd);

    state.InstallDrawState(state.cmd);
    FlushBindPointState(cmd, RHIBindPointType::kGraphics, kBasicDrawStages);
    state.cmd.draw(draw_primitive->vertex_count_, draw_primitive->instance_count_, draw_primitive->first_vertex_, draw_primitive->first_instance_);
}

void VulkanCommandExecutor::RHIDrawIndexed(RHICommandQueueBase *cmd,
                                                    RHICommandDrawIndexed *draw_indexed_primitive) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();

    CheckDrawReadyness(cmd);

    state.InstallDrawState(state.cmd);
    FlushBindPointState(cmd, RHIBindPointType::kGraphics, kBasicDrawStages);

    state.BindIndexBuffer(draw_indexed_primitive->index_buffer_, draw_indexed_primitive->index_type_);
    state.cmd.drawIndexed(draw_indexed_primitive->index_count_,
                          draw_indexed_primitive->instance_count_,
                          draw_indexed_primitive->first_index_,
                          draw_indexed_primitive->base_vertex_index_,
                          draw_indexed_primitive->first_instance_index_);
}

void VulkanCommandExecutor::RHIDrawIndirect(RHICommandQueueBase *cmd, RHICommandDrawIndirect *draw_indirect) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();

    CheckDrawReadyness(cmd);

    state.InstallDrawState(state.cmd);
    FlushBindPointState(cmd, RHIBindPointType::kGraphics, kBasicDrawStages);

    state.cmd.drawIndirect(
        static_cast<VulkanBuffer*>(draw_indirect->command_.buffer)->GetBuffer(),
        draw_indirect->command_.offset,
        draw_indirect->count_,
        sizeof(RHIDrawIndirectCommand)
    );
}

void VulkanCommandExecutor::RHIDrawIndexedIndirect(RHICommandQueueBase *cmd,
                                                    RHICommandDrawIndexedIndirect *draw_indexed_indirect) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();

    CheckDrawReadyness(cmd);

    state.InstallDrawState(state.cmd);
    FlushBindPointState(cmd, RHIBindPointType::kGraphics, kBasicDrawStages);

    state.BindIndexBuffer(draw_indexed_indirect->index_buffer_, draw_indexed_indirect->index_type_);
    auto vk_buffer = static_cast<VulkanBuffer*>(draw_indexed_indirect->indirect_buffer_.buffer); // NOLINT its safe
    if (draw_indexed_indirect->count_buffer_.IsValid()) {
        const auto & count_span = draw_indexed_indirect->count_buffer_;
        mi_assert(count_span.offset % sizeof(uint32_t) == 0 && count_span.size >= sizeof(uint32_t),
            "Indirect draw count must address one aligned uint32.");
        mi_assert(draw_indexed_indirect->indirect_buffer_.size
            >= static_cast<size_t>(draw_indexed_indirect->draw_count_) * sizeof(RHIDrawIndexedIndirectCommand),
            "Indirect draw count exceeds the command buffer span.");
        auto vk_count_buffer = static_cast<VulkanBuffer*>(count_span.buffer);
        state.cmd.drawIndexedIndirectCountKHR(
            vk_buffer->GetBuffer(), draw_indexed_indirect->indirect_buffer_.offset,
            vk_count_buffer->GetBuffer(), count_span.offset,
            draw_indexed_indirect->draw_count_, sizeof(RHIDrawIndexedIndirectCommand));
    } else {
        state.cmd.drawIndexedIndirect(
            vk_buffer->GetBuffer(),
            draw_indexed_indirect->indirect_buffer_.offset,
            draw_indexed_indirect->draw_count_, sizeof(RHIDrawIndexedIndirectCommand));
    }
}

void VulkanCommandExecutor::RHIDispatch(RHICommandQueueBase *cmd, RHICommandDispatch *dispatch) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    FlushBindPointState(cmd, RHIBindPointType::kCompute, vk::ShaderStageFlagBits::eCompute);
    state.cmd.dispatch(dispatch->group_count_x_, dispatch->group_count_y_, dispatch->group_count_z_);
}

void VulkanCommandExecutor::RHIDispatchIndirect(RHICommandQueueBase *cmd, RHICommandDispatchIndirect *dispatch_indirect) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    FlushBindPointState(cmd, RHIBindPointType::kCompute, vk::ShaderStageFlagBits::eCompute);
    auto vk_buffer = static_cast<VulkanBuffer*>(dispatch_indirect->dispatch_command_buffer_); // NOLINT its safe
    assert(vk_buffer && vk_buffer->GetBuffer() != nullptr);
    state.cmd.dispatchIndirect(vk_buffer->GetBuffer(), dispatch_indirect->offset_);
}

void VulkanCommandExecutor::RHIBindGraphicsPipeline(RHICommandQueueBase *cmd,
                                                    RHICommandBindGraphicsPipeline *bind_graphics_pipeline) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    assert(bind_graphics_pipeline->pipeline_->GetType() == RHIPipelineType::kGraphics);
    auto pipeline = static_cast<VulkanGraphicsPipeline*>(bind_graphics_pipeline->pipeline_); // NOLINT its safe
    auto & point = state.points[(uint32_t)RHIBindPointType::kGraphics];
    if(point.bound_pipeline != pipeline) {
        point.bound_pipeline_dirty = true;
        point.bound_pipeline = pipeline;
    }
}

void VulkanCommandExecutor::RHIUpdateDrawState(RHICommandQueueBase *cmd, RHICommandSetScissor *set_scissor) {
    CHECK_RHI_THREAD();
    state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current().draw_state_.scissor = {
        set_scissor->x_, set_scissor->y_, set_scissor->width_, set_scissor->height_
    };
}

void VulkanCommandExecutor::RHIUpdateDrawState(RHICommandQueueBase *cmd, RHICommandSetCullMode *set_cull_mode) {
    CHECK_RHI_THREAD();
    state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current().draw_state_.cull_mode = set_cull_mode->cull_mode_;
}

void VulkanCommandExecutor::RHIUpdateDrawState(RHICommandQueueBase *cmd, RHICommandSetViewport *set_viewport) {
    CHECK_RHI_THREAD();
    state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current().draw_state_.viewport = {
        set_viewport->x_, set_viewport->y_, set_viewport->width_, set_viewport->height_,
        set_viewport->min_depth_, set_viewport->max_depth_
    };
}

void
VulkanCommandExecutor::RHIUpdateDrawState(RHICommandQueueBase *cmd, RHICommandUpdateDrawState *update_draw_state) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    state.draw_state_ = update_draw_state->draw_state_;
}

void VulkanCommandExecutor::RHIBindComputePipeline(
        RHICommandQueueBase *cmd, RHICommandBindComputePipeline *bind_compute_pipeline) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    assert(bind_compute_pipeline->pipeline_->GetType() == RHIPipelineType::kCompute);
    auto pipeline = static_cast<VulkanComputePipeline*>(bind_compute_pipeline->pipeline_); // NOLINT its safe
    auto & point = state.points[(uint32_t)RHIBindPointType::kCompute];
    if(point.bound_pipeline != pipeline) {
        point.bound_pipeline_dirty = true;
        point.bound_pipeline = pipeline;
    }
}

// Build vk::WriteDescriptorSet entries for one table into `writes` starting at `write_index`.
// Descriptor buffer/image infos are allocated from `state`. Returns the new write index.
// Shared by the batch creation path; dst_set / remappings are passed in so the same logic serves
// every descriptor set in the batch.
size_t VulkanCommandExecutor::BuildDescriptorWritesForTable(
        CommandQueueState & state,
        vk::DescriptorSet dst_set,
        const VulkanPipelineBindingRemappings & remappings,
        const RHIBindPipelineParametersDesc & desc,
        vk::WriteDescriptorSet * writes, size_t write_index) {
    for(auto ubo : desc.uniforms) {
        auto& buffer_info = *state.Allocate<vk::DescriptorBufferInfo>();
        auto buffer = static_cast<VulkanBuffer*>(ubo.buffer.buffer);
        auto buffer_ptr = buffer ? buffer->GetBuffer() : nullptr;
        buffer_info.buffer = buffer_ptr;
        buffer_info.offset = buffer_ptr ? ubo.buffer.offset : 0;
        buffer_info.range = buffer_ptr ? ubo.buffer.size : VK_WHOLE_SIZE;
        auto destination = remappings.GetDestination(RHIPipelineResourceType::kUniformBuffer, ubo.slot);
        if (UINT32_MAX != destination.binding) {
            writes[write_index++] = vk::WriteDescriptorSet()
                .setDstSet(dst_set)
                .setDstBinding(destination.binding)
                .setDstArrayElement(0)
                .setDescriptorCount(1)
                .setDescriptorType(vk::DescriptorType::eUniformBuffer)
                .setPBufferInfo(&buffer_info);
        }
    }
    for(auto storage : desc.storages) {
        auto& buffer_info = *state.Allocate<vk::DescriptorBufferInfo>();
        auto buffer = static_cast<VulkanBuffer*>(storage.buffer.buffer);
        auto buffer_ptr = buffer ? buffer->GetBuffer() : nullptr;
        buffer_info.buffer = buffer_ptr;
        buffer_info.offset = buffer_ptr ? storage.buffer.offset : 0;
        buffer_info.range = buffer_ptr ? storage.buffer.size : VK_WHOLE_SIZE;
        auto destination = remappings.GetDestination(RHIPipelineResourceType::kStorageBuffer, storage.slot);
        if (UINT32_MAX != destination.binding) {
            writes[write_index++] = vk::WriteDescriptorSet()
                .setDstSet(dst_set)
                .setDstBinding(destination.binding)
                .setDstArrayElement(0)
                .setDescriptorCount(1)
                .setDescriptorType(vk::DescriptorType::eStorageBuffer)
                .setPBufferInfo(&buffer_info);
        }
    }
    for(auto uav : desc.uavs) {
        auto& image_info = *state.Allocate<vk::DescriptorImageInfo>();
        auto image = static_cast<VulkanTexture*>(uav.texture);
        if (uav.array_layer == UINT_MAX && uav.mip_level == 0)
            image_info.imageView = image ? image->GetReadWriteImageView() : nullptr;
        else image_info.imageView = image ? image->GetImageViewForLayer(
            uav.array_layer == UINT_MAX ? 0 : uav.array_layer, uav.mip_level
        ) : nullptr;
        image_info.imageLayout = GetVulkanImageLayout(uav.layout);
        auto destination = remappings.GetDestination(RHIPipelineResourceType::kUAV, uav.slot);
        if (UINT_MAX != destination.binding) {
            assert((!uav.texture || uav.layout != RHITextureLayoutType::kUndefined) && "UAV layout must be explicitly specified.");
            writes[write_index++] = vk::WriteDescriptorSet()
                .setDstSet(dst_set)
                .setDstBinding(destination.binding)
                .setDstArrayElement(0)
                .setDescriptorCount(1)
                .setDescriptorType(vk::DescriptorType::eStorageImage)
                .setPImageInfo(&image_info);
        }
    }
    for(auto srv : desc.srvs) {
        auto& image_info = *state.Allocate<vk::DescriptorImageInfo>();
        auto image = static_cast<VulkanTexture*>(srv.texture);
        if (srv.array_layer == UINT_MAX)
            image_info.imageView = image ? image->GetImageView() : nullptr;
        else image_info.imageView = image ? image->GetImageViewForLayer(srv.array_layer, srv.mip_level) : nullptr;
        image_info.imageLayout = GetVulkanImageLayout(srv.layout);
        auto destination = remappings.GetDestination(RHIPipelineResourceType::kSRV, srv.slot);
        if (UINT32_MAX != destination.binding) {
            assert((!srv.texture || srv.layout != RHITextureLayoutType::kUndefined) && "SRV layout must be explicitly specified.");
            writes[write_index++] = vk::WriteDescriptorSet()
                .setDstSet(dst_set)
                .setDstBinding(destination.binding)
                .setDstArrayElement(0)
                .setDescriptorCount(1)
                .setDescriptorType(vk::DescriptorType::eSampledImage)
                .setPImageInfo(&image_info);
        }
    }
    for(auto sampler : desc.samplers) {
        auto& image_info = *state.Allocate<vk::DescriptorImageInfo>();
        assert(sampler.resource && "Sampler must not be null.");
        image_info.sampler = static_cast<VulkanSampler*>(sampler.resource)->GetSampler();
        auto destination = remappings.GetDestination(RHIPipelineResourceType::kSampler, sampler.slot);
        if (UINT32_MAX != destination.binding) {
            writes[write_index++] = vk::WriteDescriptorSet()
                .setDstSet(dst_set)
                .setDstBinding(destination.binding)
                .setDstArrayElement(0)
                .setDescriptorCount(1)
                .setDescriptorType(vk::DescriptorType::eSampler)
                .setPImageInfo(&image_info);
        }
    }
    for(auto acc : desc.acceleration_structures) {
        auto& write_khr = *state.Allocate<vk::WriteDescriptorSetAccelerationStructureKHR>();
        auto p_ac = state.Allocate<vk::AccelerationStructureKHR>();
        auto destination = remappings.GetDestination(RHIPipelineResourceType::kAccelerationStructure, acc.slot);
        if (UINT32_MAX != destination.binding) {
            auto write = vk::WriteDescriptorSet()
                .setDstSet(dst_set)
                .setDstBinding(destination.binding)
                .setDescriptorCount(1)
                .setDescriptorType(vk::DescriptorType::eAccelerationStructureKHR)
                .setPNext(&write_khr);
            write_khr.accelerationStructureCount = 1;
            auto rhi_acc = static_cast<VulkanAccelerationStructure*>(acc.resource);
            *p_ac = rhi_acc ? rhi_acc->GetAccelerationStructure() : nullptr;
            write_khr.pAccelerationStructures = p_ac;
            writes[write_index++] = write;
        }
    }
    for(auto ptlas : desc.partitioned_acceleration_structures) {
        auto& write_nv = *state.Allocate<vk::WriteDescriptorSetPartitionedAccelerationStructureNV>();
        auto p_addr = state.Allocate<vk::DeviceAddress>();
        auto destination = remappings.GetDestination(RHIPipelineResourceType::kPartitionedAccelerationStructure, ptlas.slot);
        if (UINT32_MAX != destination.binding) {
            auto write = vk::WriteDescriptorSet()
                .setDstSet(dst_set)
                .setDstBinding(destination.binding)
                .setDescriptorCount(1)
                .setDescriptorType(vk::DescriptorType::ePartitionedAccelerationStructureNV)
                .setPNext(&write_nv);
            write_nv.accelerationStructureCount = 1;
            auto rhi_ptlas = static_cast<VulkanPartitionedTLAS*>(ptlas.resource);
            *p_addr = rhi_ptlas ? rhi_ptlas->GetDeviceAddress() : 0;
            write_nv.pAccelerationStructures = p_addr;
            writes[write_index++] = write;
        }
    }
    return write_index;
}

// Batch-create N signature parameter tables with contiguous ids [base, base+N-1].
// All descriptor sets are allocated in a single vkAllocateDescriptorSets call, and all descriptor
// writes are issued in a single vkUpdateDescriptorSets call — collapsing the previous 2N Vulkan
// calls (one alloc + one update per table) down to 2 regardless of table count.
void VulkanCommandExecutor::RHICreateSignatureParameterTables(
        RHICommandQueueBase *cmd, RHICommandCreateSignatureParameterTables *create_tables) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current(false);
    uint32_t n = create_tables->count_;
    if (n == 0) return;
    auto * tables = create_tables->tables_;

    // (1) Gather every table's descriptor set layout, then allocate all N sets in one call.
    //     vkAllocateDescriptorSets accepts a heterogeneous layout list, so different root
    //     signatures are fine as long as the pool has capacity.
    auto * layouts = state.Allocate<vk::DescriptorSetLayout[]>(n);
    for (uint32_t i = 0; i < n; i++) {
        auto * root_sig = static_cast<VulkanRootSignature*>(tables[i].root_signature);
        layouts[i] = root_sig ? root_sig->GetDescriptorSetLayout() : nullptr;
    }
    auto descriptor_sets = GetVulkanRHI()->GetDevice().allocateDescriptorSets(
        vk::DescriptorSetAllocateInfo()
            .setDescriptorPool(state.descriptor_pool)
            .setDescriptorSetCount(n)
            .setSetLayouts(vk::ArrayProxyNoTemporaries<const vk::DescriptorSetLayout>(n, layouts))
    );
    for (auto ds : descriptor_sets) state.allocated_descriptor_sets.emplace_back(ds);

    // (2) Upper-bound the total descriptor-write count and allocate one shared write array.
    size_t total_writes = 0;
    for (uint32_t i = 0; i < n; i++) {
        auto & d = tables[i].desc;
        total_writes += d.uniforms.size() + d.storages.size() + d.uavs.size()
            + d.srvs.size() + d.samplers.size() + d.acceleration_structures.size()
            + d.partitioned_acceleration_structures.size();
    }
    auto writes = state.Allocate<vk::WriteDescriptorSet[]>(total_writes);
    size_t write_index = 0;

    // (3) Fill writes for each table (each write targets its own descriptor set) and register
    //     table_id -> descriptor set so BindSignatureParameterTable can look it up later.
    for (uint32_t i = 0; i < n; i++) {
        auto * root_sig = static_cast<VulkanRootSignature*>(tables[i].root_signature);
        auto & remappings = root_sig->GetRemappings();
        write_index = BuildDescriptorWritesForTable(
            state, descriptor_sets[i], remappings, tables[i].desc, writes, write_index);
        uint32_t table_id = create_tables->base_table_id_ + i;
        mi_assert(state.slot_table_.find(table_id) == state.slot_table_.end(),
            "CreateSignatureParameterTables: table_id already used this frame");
        state.slot_table_[table_id] = descriptor_sets[i];
    }

    // (4) One vkUpdateDescriptorSets for every table.
    if (write_index > 0) {
        GetVulkanRHI()->GetDevice().updateDescriptorSets((uint32_t)write_index, writes, 0, nullptr);
    }
}

void VulkanCommandExecutor::RHIBindSignatureParameterTable(
        RHICommandQueueBase *cmd, RHICommandBindSignatureParameterTable *bind_table) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current(false);
    auto & point = state.points[(uint32_t)bind_table->point_];

    auto it = state.slot_table_.find(bind_table->table_id_);
    if (it == state.slot_table_.end()) {
        MI_LOG(MIInfraLogType::kError, "BindSignatureParameterTable: table_id {} not found", bind_table->table_id_);
        return;
    }
    if (point.bound_private_descriptor_set != it->second) {
        point.bound_private_descriptor_set = it->second;
        point.bound_descriptor_dirty = true;
    }
}

void VulkanCommandExecutor::RHIPushConstants(
        RHICommandQueueBase *cmd, RHICommandPushConstants *push_constants) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    auto & point = state.points[(uint32_t)push_constants->point_];

    mi_assert(point.bound_pipeline, "PushConstants: no pipeline bound on this bind point. "
        "BindPipeline must be called before PushConstants.");

    vk::PipelineLayout vk_pipeline_layout {};
    if (push_constants->point_ == RHIBindPointType::kGraphics) {
        vk_pipeline_layout = static_cast<VulkanGraphicsPipeline*>(point.bound_pipeline)->GetPipelineLayout();
    } else if (push_constants->point_ == RHIBindPointType::kCompute) {
        vk_pipeline_layout = static_cast<VulkanComputePipeline*>(point.bound_pipeline)->GetPipelineLayout();
    } else {
        vk_pipeline_layout = static_cast<VulkanRayTracingPipeline*>(point.bound_pipeline)->GetPipelineLayout();
    }

    if (vk_pipeline_layout && !push_constants->data_.empty()) {
        state.cmd.pushConstants(
            vk_pipeline_layout,
            GetVulkanShaderStageFlags(push_constants->stages_),
            0,
            (uint32_t)push_constants->data_.size(),
            push_constants->data_.data()
        );
    }
}

void VulkanCommandExecutor::RHIBindVertexBuffer(RHICommandQueueBase *cmd,
                                               RHICommandBindVertexBuffer *bind_vertex_buffer) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    auto & vb = bind_vertex_buffer->buffer_;
    auto * buffer = static_cast<VulkanBuffer*>(vb.buffer); // NOLINT its safe
    state.cmd.bindVertexBuffers(bind_vertex_buffer->binding_, buffer->GetBuffer(), vb.offset);
    mi_assert(std::size(state.bound_vertex_buffers) > bind_vertex_buffer->binding_, "Invalid binding");
    state.bound_vertex_buffers[bind_vertex_buffer->binding_] = vb;
}


void VulkanCommandExecutor::RHIFrameEnd(
    RHICommandQueueBase *cmd, RHISyncPoint * sync, RHIQueueCheckpoint checkpoint) {
    CHECK_RHI_THREAD();
    mi_assert(cmd->GetCommandQueueType() == RHICommandQueueType::kGraphics,
        "Frame end and present are only supported on the graphics queue.");
    auto & chain = state_chains_[(uint32_t)cmd->GetCommandQueueType()];
    auto & state = chain.Current();

    state.CheckDebugMarkerStack();
    std::string prefix;
#if MI_ENABLE_RHI_OBJECT_NAMING
    prefix = "EndOfFrame (" + std::to_string(GetFrameIndexForCurrentThread()) + ")";
#endif

    auto vk_rhi = GetVulkanRHI();
    if (!vk_rhi->IsSwapChainInitialized()) {
        // Offscreen rendering, no need for presenting, simply do a submission
        RHISubmitCommandBuffer(cmd, checkpoint, RHIQueueSubmitDesc {
            .host_sync_point = sync,
            .debug_name = prefix
        });
    } else {
        // Do present if needed
        auto queue = vk_rhi->GetQueue(cmd->GetCommandQueueType());
        auto device = vk_rhi->GetDevice();
        // 1. acquire the next swapchain image
        auto swapchain = vk_rhi->GetSwapChain();
        uint32_t swapchain_image_index;
        vk::Semaphore image_ready_sem = vk_rhi->vk_swapchain_image_available_semaphores_[
            GetCurrentFrameIndex_RHIThread() % vk_rhi->swapchain_images.size()
        ];
        auto result = device.acquireNextImageKHR(swapchain, C::kMaxFrameTimeoutNanoseconds, image_ready_sem, {}, &swapchain_image_index);
        if (result == vk::Result::eErrorOutOfDateKHR) {
            // No resize/recreation path exists yet. Returning here would skip
            // NotifySubmission and leave the render thread blocked forever in
            // VulkanSyncPoint::Wait (submission_sem_.acquire has no timeout).
            MI_LOG(MIInfraLogType::kError, "Swapchain out of date");
            PlatformFatalAbort("Swapchain out of date; swapchain recreation is not supported yet.");
        } else if (result == vk::Result::eSuboptimalKHR) {
            // Still a usable image (suboptimal is a success code); present it and
            // let the next acquire report a hard failure if the surface is gone.
            MI_LOG(MIInfraLogType::kWarning, "Acquired a suboptimal swapchain image.");
        } else if (result != vk::Result::eSuccess) {
            const std::string message =
                "Failed to acquire swapchain image: " + vk::to_string(result);
            MI_LOG(MIInfraLogType::kError, "{}", message);
            PlatformFatalAbort(message.c_str());
        }
        // 2. copy backbuffer to swapchain image
        state.BeginCmd();
        // 2.1 transit image layout
        auto backbuffer = vk_rhi->GetBackBufferForFrameIndex(GetCurrentFrameIndex_RHIThread());
        vk::Image swapchain_image = vk_rhi->swapchain_images[swapchain_image_index];
        vk::ImageMemoryBarrier image_barrier_x {
            vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
            vk::AccessFlagBits::eTransferRead,
            GetVulkanImageLayout(backbuffer->GetLayout_RHIThread()),
            vk::ImageLayout::eTransferSrcOptimal,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            ((VulkanTexture*)backbuffer)->GetImage(),
            vk::ImageSubresourceRange {
                vk::ImageAspectFlagBits::eColor,
                0, 1, 0, 1
            }
        };
        vk::ImageMemoryBarrier image_barrier_y = image_barrier_x;
        image_barrier_y.image = swapchain_image;
        image_barrier_y.oldLayout = vk::ImageLayout::eUndefined;
        image_barrier_y.newLayout = vk::ImageLayout::eTransferDstOptimal;
        image_barrier_y.dstAccessMask = vk::AccessFlagBits::eTransferWrite;
        {
            vk::ImageMemoryBarrier barriers[] = {image_barrier_x, image_barrier_y};
            state.cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer, {},
                {}, {}, barriers);
            ((VulkanTexture*)backbuffer)->vk_image_layout_ = vk::ImageLayout::eTransferSrcOptimal;
            ((VulkanTexture*)backbuffer)->layout_ = RHITextureLayoutType::kTransferSrcOptimal;
            ((VulkanTexture*)backbuffer)->using_stages = vk::PipelineStageFlagBits::eTransfer;
            // The images in the swapchain are not used by the application, so we don't need to update the layout
        }
        // 2.2 copy backbuffer to swapchain image
        auto copy_region = vk::ImageCopy {
            vk::ImageSubresourceLayers {
                vk::ImageAspectFlagBits::eColor,
                0, 0, 1
            },
            {0, 0, 0},
            vk::ImageSubresourceLayers {
                vk::ImageAspectFlagBits::eColor,
                0, 0, 1
            },
            {0, 0, 0},
            {backbuffer->GetWidth(), backbuffer->GetHeight(), backbuffer->GetDepth()}
        };
        state.cmd.copyImage(
            ((VulkanTexture*)backbuffer)->GetImage(),
            vk::ImageLayout::eTransferSrcOptimal,
            swapchain_image,
            vk::ImageLayout::eTransferDstOptimal,
            copy_region
        );
        // 2.3 transit swapchain image layout
        vk::ImageMemoryBarrier swapchain_barrier {
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eMemoryRead,
            vk::ImageLayout::eTransferDstOptimal,
            vk::ImageLayout::ePresentSrcKHR,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            swapchain_image,
            vk::ImageSubresourceRange {
                vk::ImageAspectFlagBits::eColor,
                0, 1, 0, 1
            }
        };
        state.cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eColorAttachmentOutput,
            {}, {}, {}, swapchain_barrier);
        // 2.4 Clear the queries that may be used in the next frame
#if MI_ENABLE_TIMESTAMP
        {
            auto first_query  = (GetFrameIndexForCurrentThread() + 1) * VulkanRHI::kQueriesPerFrame;
            first_query = first_query % VulkanRHI::kMaxNumTimestampQueries;
            state.cmd.resetQueryPool(vk_rhi->timestamp_query_pool_, (uint32_t)first_query, VulkanRHI::kQueriesPerFrame);
        }
#endif
        // 2.5 Execution barrier, make sure all previously submitted commands are finished before this one finishes
        // Thus the completion of this command buffer will mark the end of the whole frame.
        state.cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eNone,
            {}, {}, {}, {});
        // 3. Submit with the swapchain binary semaphores and the queue timeline.
        vk::Semaphore present_ready_sem = vk_rhi->vk_swapchain_render_finished_semaphores_[
            swapchain_image_index
        ];
        SubmitInternal(cmd, chain, checkpoint, RHIQueueSubmitDesc {
            .host_sync_point = sync,
            .debug_name = prefix
        }, image_ready_sem, vk::PipelineStageFlagBits2::eTransfer, present_ready_sem);
        // 4. present the swapchain image
        vk::Result present_result;
        auto present_info = vk::PresentInfoKHR {
            1, &present_ready_sem, 1, &swapchain,
            &swapchain_image_index, &present_result
        };
        result = queue.presentKHR(present_info);
        if (result != vk::Result::eSuccess) {
            MI_LOG(MIInfraLogType::kError, "Failed to present swapchain image: {}", vk::to_string(result));
        }
    }

    // Switch double buffered states
    {
        // Release resources allocated for the frame before current frame
        int prev_state_index = (chain.state_index - 1 + (int) std::size(chain.states)) % (int) std::size(chain.states);
        auto &prev_state = chain.states[prev_state_index];
        prev_state.Clear(false);
        // Switch to the next state
        chain.state_index = (chain.state_index + 1) % (int) std::size(chain.states);
    }
    if (vk_rhi->IsSwapChainInitialized() && sync) {
        static_cast<VulkanSyncPoint *>(sync)->NotifySubmission();
    }


}

// Helpers

vk::Rect2D VulkanCommandExecutor::CommandQueueState::GetScissorRect() {
    CHECK_RHI_THREAD();
    vk::Rect2D rect = {
        {draw_state_.scissor.x, draw_state_.scissor.y},
        {draw_state_.scissor.width, draw_state_.scissor.height}
    };
    if(rect.extent.width == 0 && rect.extent.height == 0
       && rect.offset.x == 0 && rect.offset.y == 0) {
        // Default to the size of the bound framebuffer if not set
        if(draw_state_.attachments[0]) {
            rect.extent.width = draw_state_.attachments[0]->GetWidth();
            rect.extent.height = draw_state_.attachments[0]->GetHeight();
        } else if (draw_state_.depth_stencil_attachment) {
            rect.extent.width = draw_state_.depth_stencil_attachment->GetWidth();
            rect.extent.height = draw_state_.depth_stencil_attachment->GetHeight();
        } else {
            auto pipeline = points[(uint32_t)RHIBindPointType::kGraphics].bound_pipeline;
            if (pipeline) {
                auto graphics_pipeline = (RHIGraphicsPipeline*)pipeline;
                if (graphics_pipeline->GetFragmentOutputDesc().size() == 0) {
                    // No outputs, scissor does not matter
                    rect = vk::Rect2D{
                        vk::Offset2D{0,0},
                        vk::Extent2D{0u,0u}
                };
                } else {
                    MI_LOG(MIInfraLogType::kWarning, "Scissor not set and no framebuffer bound,"
                                                     "while the bound graphics pipeline has outputs.");
                }
            }
        }
    }
    return rect;
}

vk::Viewport VulkanCommandExecutor::CommandQueueState::GetViewport() {
    CHECK_RHI_THREAD();
    vk::Viewport viewport = {
        draw_state_.viewport.x, draw_state_.viewport.y,
        draw_state_.viewport.width, draw_state_.viewport.height,
        draw_state_.viewport.min_depth, draw_state_.viewport.max_depth
    };
    if(viewport.width == 0 && viewport.height == 0
       && viewport.x == 0 && viewport.y == 0) {
        // Default to the size of the bound framebuffer if not set
        if(draw_state_.attachments[0]) {
            viewport.width = (float)draw_state_.attachments[0]->GetWidth();
            viewport.height = (float)draw_state_.attachments[0]->GetHeight();
        } else if (draw_state_.depth_stencil_attachment) {
            viewport.width = (float)draw_state_.depth_stencil_attachment->GetWidth();
            viewport.height = (float)draw_state_.depth_stencil_attachment->GetHeight();
        } else {
            auto pipeline = points[(uint32_t)RHIBindPointType::kGraphics].bound_pipeline;
            if (pipeline) {
                auto graphics_pipeline = (RHIGraphicsPipeline*)pipeline;
                if (graphics_pipeline->GetFragmentOutputDesc().size() == 0) {
                    // No outputs, viewport does not matter
                    viewport = vk::Viewport{
                        0.0f, 0.0f,
                        0.0f, 0.0f,
                        0.0f, 1.0f
                    };
                } else {
                    MI_LOG(MIInfraLogType::kWarning, "Viewport not set and no framebuffer bound,"
                                                     "while the bound graphics pipeline has outputs.");
                }
            }
        }
    }
    // Invert y-axis to match D3D12 and OpenGL conventions of the NDC
    // Note: In Vulkan, NDC y is positive downwards (rhs consistency), but in D3D12 and OpenGL, it is positive upwards (lhs).
    vk::Viewport vk_viewport = viewport;
    vk_viewport.y += viewport.height;
    vk_viewport.height = -viewport.height;
    return vk_viewport;
}


void VulkanCommandExecutor::CommandQueueState::InstallDrawState(vk::CommandBuffer cmdb) {
    // TODO lazy install
    auto rect = GetScissorRect();
    auto viewport = GetViewport();
    // Bypass validation errors. (no viewport usually means no rasterization, so it does not matter)
    if (viewport.width == 0) viewport.width = 1.0f;
    if (viewport.height == 0) viewport.height = 1.0f;
    cmdb.setViewportWithCount(viewport);
    cmdb.setScissorWithCount(rect);
    cmdb.setCullMode(GetVulkanCullMode(draw_state_.cull_mode));
    cmdb.setPolygonModeEXT(GetVulkanPolygonMode(draw_state_.polygon_mode));
    cmdb.setLineWidth(draw_state_.line_width);
}


void VulkanCommandExecutor::FlushBindPointState(
        RHICommandQueueBase * cmd, RHIBindPointType point_t, vk::ShaderStageFlags use_shaders) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    auto & point = state.points[(uint32_t)point_t];

    vk::PipelineBindPoint vk_point {};
    vk::PipelineLayout vk_pipeline_layout {};
    vk::Pipeline vk_pipeline {};

    if (point_t == RHIBindPointType::kGraphics) {
        auto g_pipeline = (VulkanGraphicsPipeline*)point.bound_pipeline;
        vk_pipeline_layout = g_pipeline->GetPipelineLayout();
        vk_pipeline = g_pipeline->GetPipeline();
        vk_point = vk::PipelineBindPoint::eGraphics;
    } else if (point_t == RHIBindPointType::kCompute) {
        auto c_pipeline = (VulkanComputePipeline*)point.bound_pipeline;
        vk_pipeline_layout = c_pipeline->GetPipelineLayout();
        vk_pipeline = c_pipeline->GetPipeline();
        vk_point = vk::PipelineBindPoint::eCompute;
    } else {
        auto rt_pipeline = (VulkanRayTracingPipeline*)point.bound_pipeline;
        vk_point = vk::PipelineBindPoint::eRayTracingKHR;
        vk_pipeline_layout = rt_pipeline->GetPipelineLayout();
        vk_pipeline = rt_pipeline->GetPipeline();
    }

    // Flush bound pipeline state
    if (point.bound_pipeline_dirty) {
        state.cmd.bindPipeline(vk_point, vk_pipeline);
        point.bound_pipeline_dirty = false;
    }

    if (point.bound_descriptor_dirty) {
        mi_assert(point.bound_private_descriptor_set,
            "BindSignatureParameterTable must be called before any draw/dispatch command");
        if (point.bound_private_descriptor_set) {
            auto bindless_set = GetVulkanRHI()->GetVulkanBindlessManager()->GetBindlessDescriptorSet();
            state.cmd.bindDescriptorSets(vk_point, vk_pipeline_layout, 0,
                                            {point.bound_private_descriptor_set, bindless_set}, {});
        }
        point.bound_descriptor_dirty = false;
    }
}

void VulkanCommandExecutor::RHITextureBarrier(RHICommandQueueBase *cmd,
                                              RHICommandTextureBarrier *barrier) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    auto barriers = state.Allocate<vk::ImageMemoryBarrier2[]>(barrier->num_textures_);
    for (int i = 0; i < (int)barrier->num_textures_; i++) {
        auto texture = static_cast<VulkanTexture*>(barrier->textures_[i]);
        auto dst_vk_layout = GetVulkanImageLayout(barrier->layouts_[i]);
        barriers[i] = vk::ImageMemoryBarrier2()
                .setSrcStageMask(GetVulkanPipelineStageFlags(barrier->src_stages_[i]))
                .setDstStageMask(GetVulkanPipelineStageFlags(barrier->dst_stages_[i]))
                .setSrcAccessMask(GetVulkanAccessFlags(barrier->src_accesses_[i]))
                .setDstAccessMask(GetVulkanAccessFlags(barrier->dst_accesses_[i]))
                .setOldLayout(texture->vk_image_layout_)
                .setNewLayout(dst_vk_layout)
                .setSrcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .setDstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .setImage(texture->GetImage())
                .setSubresourceRange(vk::ImageSubresourceRange()
                        .setAspectMask(texture->GetImageAspect())
                        .setBaseMipLevel(0)
                        .setLevelCount(texture->GetMipLevels())
                        .setBaseArrayLayer(0)
                        .setLayerCount(texture->GetArrayLayers())
                );
        texture->layout_ = barrier->layouts_[i];
        texture->vk_image_layout_ = dst_vk_layout;
    }
    state.cmd.pipelineBarrier2(vk::DependencyInfo{
        {}, 0, {}, 0, {},
        barrier->num_textures_, barriers
    });
}

void
VulkanCommandExecutor::RHIMemoryBarrier(RHICommandQueueBase *cmd, RHICommandMemoryBarrier *barrier) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();
    auto memory_barrier = vk::MemoryBarrier2 {
        GetVulkanPipelineStageFlags(barrier->src_stages_),
        GetVulkanAccessFlags(barrier->src_accesses_),
        GetVulkanPipelineStageFlags(barrier->dst_stages_),
        GetVulkanAccessFlags(barrier->dst_accesses_)
    };
    state.cmd.pipelineBarrier2(
        vk::DependencyInfo {{},
            memory_barrier, {}, {}
        }
    );
}

void
VulkanCommandExecutor::RHIBufferBarriers(RHICommandQueueBase *cmd, RHICommandBufferBarrier *barrier) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();

    auto buffers = barrier->buffers_;
    auto vk_barriers = state.Allocate<vk::BufferMemoryBarrier2[]>(barrier->num_buffers_);
    for (const auto& [i, e] : std::views::enumerate(std::span(buffers, barrier->num_buffers_))) {
        vk_barriers[i].srcStageMask = GetVulkanPipelineStageFlags(barrier->src_stages_[i]);
        vk_barriers[i].dstStageMask = GetVulkanPipelineStageFlags(barrier->dst_stages_[i]);
        vk_barriers[i].srcAccessMask = (barrier->src_stages_[i] == RHIPipelineStageFlagBits::kNone)
            ? vk::AccessFlags2{} : GetVulkanAccessFlags(barrier->src_accesses_[i]);
        vk_barriers[i].dstAccessMask = (barrier->dst_stages_[i] == RHIPipelineStageFlagBits::kNone)
            ? vk::AccessFlags2{} : GetVulkanAccessFlags(barrier->dst_accesses_[i]);
        vk_barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        vk_barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        vk_barriers[i].buffer = ((VulkanBuffer*)buffers[i].buffer)->GetBuffer();
        vk_barriers[i].offset = buffers[i].offset;
        vk_barriers[i].size = buffers[i].size;
    }
    state.cmd.pipelineBarrier2(vk::DependencyInfo{
        {}, 0, nullptr, barrier->num_buffers_,
        vk_barriers, 0, nullptr
    });
}

void VulkanCommandExecutor::RHICombinedBarriers(RHICommandQueueBase *cmd, RHICommandBarriers *barrier) {
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)cmd->GetCommandQueueType()].Current();

    auto image_barriers = state.Allocate<vk::ImageMemoryBarrier2[]>(barrier->num_textures_);
    for (uint32_t i = 0; i < barrier->num_textures_; i++) {
        auto texture = static_cast<VulkanTexture*>(barrier->textures_[i]);
        auto dst_vk_layout = GetVulkanImageLayout(barrier->layouts_[i]);
        image_barriers[i] = vk::ImageMemoryBarrier2()
                .setSrcStageMask(GetVulkanPipelineStageFlags(barrier->tex_src_stages_[i]))
                .setDstStageMask(GetVulkanPipelineStageFlags(barrier->tex_dst_stages_[i]))
                .setSrcAccessMask(GetVulkanAccessFlags(barrier->tex_src_accesses_[i]))
                .setDstAccessMask(GetVulkanAccessFlags(barrier->tex_dst_accesses_[i]))
                .setOldLayout(texture->vk_image_layout_)
                .setNewLayout(dst_vk_layout)
                .setSrcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .setDstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .setImage(texture->GetImage())
                .setSubresourceRange(vk::ImageSubresourceRange()
                        .setAspectMask(texture->GetImageAspect())
                        .setBaseMipLevel(0)
                        .setLevelCount(texture->GetMipLevels())
                        .setBaseArrayLayer(0)
                        .setLayerCount(texture->GetArrayLayers())
                );
        texture->layout_ = barrier->layouts_[i];
        texture->vk_image_layout_ = dst_vk_layout;
    }

    auto buffer_barriers = state.Allocate<vk::BufferMemoryBarrier2[]>(barrier->num_buffers_);
    for (uint32_t i = 0; i < barrier->num_buffers_; i++) {
        buffer_barriers[i].srcStageMask = GetVulkanPipelineStageFlags(barrier->buf_src_stages_[i]);
        buffer_barriers[i].dstStageMask = GetVulkanPipelineStageFlags(barrier->buf_dst_stages_[i]);
        buffer_barriers[i].srcAccessMask = (barrier->buf_src_stages_[i] == RHIPipelineStageFlagBits::kNone)
            ? vk::AccessFlags2{} : GetVulkanAccessFlags(barrier->buf_src_accesses_[i]);
        buffer_barriers[i].dstAccessMask = (barrier->buf_dst_stages_[i] == RHIPipelineStageFlagBits::kNone)
            ? vk::AccessFlags2{} : GetVulkanAccessFlags(barrier->buf_dst_accesses_[i]);
        buffer_barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        buffer_barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        buffer_barriers[i].buffer = ((VulkanBuffer*)barrier->buffers_[i].buffer)->GetBuffer();
        buffer_barriers[i].offset = barrier->buffers_[i].offset;
        buffer_barriers[i].size = barrier->buffers_[i].size;
    }

    state.cmd.pipelineBarrier2(vk::DependencyInfo{
        {}, 0, nullptr,
        barrier->num_buffers_, buffer_barriers,
        barrier->num_textures_, image_barriers
    });
}

void VulkanCommandExecutor::RHIDebugMarkerBegin(RHICommandQueueBase *buffer, RHICommandDebugMarkerBegin *cmd) {
    // Insert debug marker
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)buffer->GetCommandQueueType()].Current();
    state.BeginCmd();
    state.cmd.beginDebugUtilsLabelEXT(
        vk::DebugUtilsLabelEXT()
            .setPLabelName(cmd->marker_name_)
            .setColor(cmd->color_)
    );
#if MI_ENABLE_RHI_OBJECT_NAMING
    state.debug_marker_stack.push(cmd->marker_name_);
#endif
}

void VulkanCommandExecutor::RHIDebugMarkerEnd(RHICommandQueueBase *buffer, [[maybe_unused]] RHICommandDebugMarkerEnd *cmd) {
    // Insert debug marker
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)buffer->GetCommandQueueType()].Current();
    state.BeginCmd();
    state.cmd.endDebugUtilsLabelEXT();
    mi_assert(!state.debug_marker_stack.empty(), "Potential mismatch between begin and end debug markers");
#if MI_ENABLE_RHI_OBJECT_NAMING
    state.debug_marker_stack.pop();
#endif
}

void VulkanCommandExecutor::RHIDebugMarkerInsert(RHICommandQueueBase *buffer, RHICommandDebugMarkerInsert *cmd) {
    // Insert debug marker
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)buffer->GetCommandQueueType()].Current();
    state.BeginCmd();
    state.cmd.insertDebugUtilsLabelEXT(
        vk::DebugUtilsLabelEXT()
            .setPLabelName(cmd->marker_name_)
            .setColor(cmd->color_)
    );
#if MI_ENABLE_RHI_OBJECT_NAMING
    state.last_inserted_debug_marker = cmd->marker_name_;
#endif
}

void VulkanCommandExecutor::RHIInsertTimestamp(RHICommandQueueBase * buffer, RHICommandInsertTimestamp *cmd) {
#if MI_ENABLE_TIMESTAMP
    CHECK_RHI_THREAD();
    auto & state = state_chains_[(uint32_t)buffer->GetCommandQueueType()].Current();
    auto vk_rhi = GetVulkanRHI();
    auto vk_timestamp = (VulkanTimestamp*)cmd->timestamp_;
    auto query = vk_timestamp->GetQueryIndex();
    state.BeginCmd();
    mi_assert(cmd->stage_ == RHIPipelineStageFlagBits::kAll, "Not implemented");
    auto pool = vk_rhi->GetTimestampQueryPool();
    state.cmd.writeTimestamp(
        vk::PipelineStageFlagBits::eBottomOfPipe,
        pool, query
    );
#else
    (void)buffer; (void)cmd;
#endif
}

RHIQueueSubmissionContext * VulkanCommandExecutor::GetQueueSubmissionContext(RHICommandQueueType type) {
    return queue_submission_contexts_[(size_t)type];
}

uint64_t VulkanCommandExecutor::PollSubmissionContext(VulkanQueueSubmissionContext * context) {
    CHECK_RHI_THREAD();
    uint64_t completed_value = 0;
    auto counter_result = static_cast<vk::Result>(vkGetSemaphoreCounterValue(
        static_cast<VkDevice>(GetVulkanRHI()->GetDevice()),
        static_cast<VkSemaphore>(context->timeline), &completed_value));
    if (counter_result != vk::Result::eSuccess || completed_value == UINT64_MAX) {
        MI_LOG(MIInfraLogType::kError,
            "Failed to query queue checkpoint timeline: previous={} completed={} result={}",
            context->completed_value, completed_value, vk::to_string(counter_result));
        return context->completed_value;
    }
    if (completed_value > context->completed_value) {
        context->PublishCompleted(completed_value);
    }
    return context->completed_value;
}

void VulkanCommandExecutor::SubmitInternal(
    RHICommandQueueBase * buffer, CommandQueueChain & chain,
    RHIQueueCheckpoint checkpoint, const RHIQueueSubmitDesc & desc,
    vk::Semaphore binary_wait, vk::PipelineStageFlags2 binary_wait_stages,
    vk::Semaphore binary_signal) {
    CHECK_RHI_THREAD();
    auto * context = chain.submission_context;
    mi_assert(checkpoint.submission_context == context, "Checkpoint belongs to a different submission context.");
    mi_assert(checkpoint.value == context->last_submitted_value + 1,
        "Checkpoint reservation order diverged from native submission order.");

    auto & state = chain.Current(false);
    if (desc.host_sync_point) {
        state.BeginCmd();
        state.cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eAllCommands,
            vk::PipelineStageFlagBits::eNone,
            {}, {}, {}, {});
    }

    auto cmd = state.cmd;
    bool dirty = false;
    if (cmd) {
        dirty = state.CloseCmd();
    }
#if MI_ENABLE_RHI_OBJECT_NAMING
    if (cmd && !desc.debug_name.empty()) {
        GetVulkanRHI()->GetDevice().setDebugUtilsObjectNameEXT(
            vk::DebugUtilsObjectNameInfoEXT {
                vk::ObjectType::eCommandBuffer, reinterpret_cast<uint64_t>((VkCommandBuffer)cmd),
                desc.debug_name.c_str()
            });
    }
#endif

    std::vector<vk::SemaphoreSubmitInfo> wait_infos;
    wait_infos.reserve(desc.waits.size() + (binary_wait ? 1 : 0));
    for (const auto & wait : desc.waits) {
        auto * wait_context = static_cast<VulkanQueueSubmissionContext *>(wait.checkpoint.submission_context);
        wait_infos.emplace_back()
            .setSemaphore(wait_context->timeline)
            .setValue(wait.checkpoint.value)
            .setStageMask(GetVulkanPipelineStageFlags(wait.wait_stages));
    }
    if (binary_wait) {
        wait_infos.emplace_back()
            .setSemaphore(binary_wait)
            .setValue(0)
            .setStageMask(binary_wait_stages);
    }

    std::vector<vk::CommandBufferSubmitInfo> command_infos;
    if (dirty) {
        command_infos.emplace_back().setCommandBuffer(cmd);
    }

    std::vector<vk::SemaphoreSubmitInfo> signal_infos;
    signal_infos.reserve(binary_signal ? 2 : 1);
    signal_infos.emplace_back()
        .setSemaphore(context->timeline)
        .setValue(checkpoint.value)
        .setStageMask(vk::PipelineStageFlagBits2::eAllCommands);
    if (binary_signal) {
        signal_infos.emplace_back()
            .setSemaphore(binary_signal)
            .setValue(0)
            .setStageMask(vk::PipelineStageFlagBits2::eAllCommands);
    }

    vk::SubmitInfo2 submit_info;
    submit_info.setWaitSemaphoreInfos(wait_infos)
        .setCommandBufferInfos(command_infos)
        .setSignalSemaphoreInfos(signal_infos);
    auto * sync = static_cast<VulkanSyncPoint *>(desc.host_sync_point);
    context->queue.submit2(submit_info, sync ? sync->GetFence() : nullptr);
    context->last_submitted_value = checkpoint.value;

    if (dirty) {
        state.last_submission_id = checkpoint.value;
        if (buffer->GetCommandQueueType() == RHICommandQueueType::kTransfer) {
            chain.pending_transfer_cmd_buffers.push_back({state.cmd_pool, cmd, checkpoint.value});
        }
        buffer->OnCommandBufferSubmitted_RHIThread(checkpoint.value);
    } else {
        buffer->DiscardTranslatedResources_RHIThread();
    }
    state.cmd = nullptr;
    state.ResetStates();
    if (buffer->GetCommandQueueType() == RHICommandQueueType::kTransfer) {
        // Translation temporaries have been consumed by command recording.
        state.allocator.Reset();
    }
}

void VulkanCommandExecutor::RHISubmitCommandBuffer(
    RHICommandQueueBase * buffer, RHIQueueCheckpoint checkpoint,
    const RHIQueueSubmitDesc & desc) {
    auto & chain = state_chains_[(uint32_t)buffer->GetCommandQueueType()];
    SubmitInternal(buffer, chain, checkpoint, desc);
    if (desc.recycle_resources) {
        RHIPollCommandQueueRetirement(buffer);
    }
    if (desc.host_sync_point) {
        static_cast<VulkanSyncPoint *>(desc.host_sync_point)->NotifySubmission();
    }
}

void VulkanCommandExecutor::RHIPollQueueCheckpoint(RHIQueueCheckpoint checkpoint) {
    PollSubmissionContext(static_cast<VulkanQueueSubmissionContext *>(checkpoint.submission_context));
}

void VulkanCommandExecutor::RHIWaitQueueCheckpoint(RHIQueueCheckpoint checkpoint) {
    CHECK_RHI_THREAD();
    auto * context = static_cast<VulkanQueueSubmissionContext *>(checkpoint.submission_context);
    vk::SemaphoreWaitInfo wait_info {};
    wait_info.setSemaphoreCount(1)
        .setPSemaphores(&context->timeline)
        .setPValues(&checkpoint.value);
    auto wait_result = GetVulkanRHI()->GetDevice().waitSemaphores(
        wait_info, C::kMaxFrameTimeoutNanoseconds);
    mi_check(wait_result == vk::Result::eSuccess, "Failed to wait for queue checkpoint.");
    PollSubmissionContext(context);
}

void VulkanCommandExecutor::RHIPollCommandQueueRetirement(RHICommandQueueBase * buffer) {
    CHECK_RHI_THREAD();
    auto & chain = state_chains_[(uint32_t)buffer->GetCommandQueueType()];
    auto completed_value = PollSubmissionContext(chain.submission_context);
    if (buffer->GetCommandQueueType() == RHICommandQueueType::kTransfer) {
        auto device = GetVulkanRHI()->GetDevice();
        auto & pending = chain.pending_transfer_cmd_buffers;
        for (auto & entry : pending) {
            if (entry.checkpoint_value <= completed_value) {
                device.freeCommandBuffers(entry.pool, 1, &entry.cmd);
                entry.cmd = nullptr;
            }
        }
        std::erase_if(pending, [](const auto & entry) { return !entry.cmd; });
    }
    buffer->RetireCompletedSubmissions_RHIThread(completed_value);
}

MI_NAMESPACE_END
