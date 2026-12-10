/*
 * Created: 2024/7/7
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "rhi/rhi.h"
#include "rhi/rhi_cmd_exec.h"
#include "rhi/rhi_cmd.h"
#include "include/rhi/rhi_bindless.h"
#include "rhi/rhi_texture.h"
#include "rhi/rhi_buffer.h"
#include "rhi/rhi_thread.h"

// Import different kinds of RHI implementations
#include "vk/vk_rhi_export.h"

MI_NAMESPACE_BEGIN
size_t GetFrameIndexForCurrentThread() {
    if (GetCurrentThreadType() == ThreadType::kRHIThread) {
        return GetCurrentFrameIndex_RHIThread();
    } else {
        return RHI::Get().GetFrameIndex();
    }
}

RHITextureRef RHI::CreateTexture(RHITextureType type, RHITextureDimensions dimensions,
    PixelFormatType format, RHITextureUsageFlags usage, uint32_t mip_levels, uint32_t array_layers) {
    return CreateTexture({type, dimensions, mip_levels, array_layers, format, usage});
}

RHIBufferRef RHI::CreateBuffer(size_t size, RHIBufferUsageFlags type) {
    return CreateBuffer({size, type});
}

RHISamplerRef RHI::CreateSampler(RHISamplerFilterType filter, RHISamplerAddressModeType address_mode) {
    auto desc = RHISamplerDesc {};
    desc.min_filter = filter;
    desc.mag_filter = filter;
    desc.mipmap_mode = filter;
    desc.address_mode_u = address_mode;
    desc.address_mode_v = address_mode;
    desc.address_mode_w = address_mode;
    return CreateSampler(desc);
}


bool RHI::InitializeSwapChain(const void *surface_handle_ptr, uint32_t width, uint32_t height) {
    assert(!is_swapchain_initialized_ && "Double initialization of swapchain");
    if (InitializeSwapChain_RHI(surface_handle_ptr, width, height, &swapchain_size_)) {
        is_swapchain_initialized_ = true;
    }
    return is_swapchain_initialized_;
}

// This can not be called if the frame before the current frame (which is ending) is not finished yet.
std::future<void> RHI::AdvanceFrame(RHISyncPoint * sync_point) {
    auto & queue = GetGraphicsCommandQueue();

    // Translate and submit all commands, present the backbuffer, step to the next frame.
    auto submission = queue.FrameEnd(sync_point);
    graphics_frame_checkpoints_.push_back({frame_index_, submission.checkpoint});
    for (const auto & frame : graphics_frame_checkpoints_) {
        if (IsRHIQueueCheckpointComplete(frame.checkpoint)) {
            last_completed_graphics_frame_ = last_completed_graphics_frame_ == SIZE_MAX
                ? frame.frame_index : std::max(last_completed_graphics_frame_, frame.frame_index);
        }
    }
    std::erase_if(graphics_frame_checkpoints_, [](const GraphicsFrameCheckpoint & frame) {
        return IsRHIQueueCheckpointComplete(frame.checkpoint);
    });
    // Swap allocators after the termination of this frame. No new commands shall be allocated with the old allocators.
    // The swapped out memory will last for about 1 frame more and silently be recycled
    queue.SwapAllocators();
    transfer_command_queue_.EnqueueTranslateAndSubmit(RHIQueueSubmitDesc {
        .debug_name = "Transfer frame flush"
    });
    transfer_command_queue_.SwapAllocators();
    auto slots_to_free = RHI::Get().GetBindlessManager().PrepareDelayedSlotsForRHIFree();
    auto lambda = [slots_to_free]() {
        // Swap the bindless descriptor set after the command buffer is submitted
        RHI::Get().GetBindlessManager().AdvanceFrame_RHIThread(slots_to_free);
        // Recycle resources that are pending for deletion
        RHI::Get().RecycleRHIResourcesPendingForDeletion_RHIThread();
        // Increment the frame index kept by RHI thread. This marks the end of the frame for RHI thread.
        AdvanceFrame_RHIThread();
    };
    // This marks the end of the frame for render thread
    frame_index_ ++;
    return EnqueueRHIThreadTask(std::move(lambda));
}

bool RHI::IsGraphicsFrameComplete(size_t frame_index) const {
    if (last_completed_graphics_frame_ != SIZE_MAX && frame_index <= last_completed_graphics_frame_) {
        return true;
    }
    const auto it = std::ranges::find_if(graphics_frame_checkpoints_, [&](const GraphicsFrameCheckpoint & frame) {
        return frame.frame_index == frame_index;
    });
    return it != graphics_frame_checkpoints_.end() && IsRHIQueueCheckpointComplete(it->checkpoint);
}

void RHI::RecycleRHIResourcesPendingForDeletion_RHIThread(bool force) {
    if (force) {
        // The caller has already idled the device during shutdown.
        graphics_command_queue_.ReleaseAllCommandReferences_RHIThread();
        transfer_command_queue_.ReleaseAllCommandReferences_RHIThread();
    } else {
        GetCommandExecutor()->RHIPollCommandQueueRetirement(&graphics_command_queue_);
        GetCommandExecutor()->RHIPollCommandQueueRetirement(&transfer_command_queue_);
    }

    RHIResource * resource = nullptr;
    while (resources_pending_for_deletion_.Pop(resource)) {
        resources_waiting_for_cmd_completion_.push_back(resource);
    }
    {
        std::lock_guard lock(resources_pending_for_deletion_mutex_);
        for (RHIResource * pending : resources_pending_for_deletion_overflow_) {
            resources_waiting_for_cmd_completion_.push_back(pending);
        }
        resources_pending_for_deletion_overflow_.clear();
    }
    size_t write_index = 0;
    for (size_t read_index = 0; read_index < resources_waiting_for_cmd_completion_.size(); ++read_index) {
        resource = resources_waiting_for_cmd_completion_[read_index];
        if (force || resource->GetCmdRefCount() == 0) {
            resources_waiting_for_cmd_completion_[read_index] = nullptr;
            delete resource;
            resources_pending_for_deletion_count_.fetch_sub(1, std::memory_order_relaxed);
        } else {
            resources_waiting_for_cmd_completion_[write_index++] = resource;
        }
    }
    resources_waiting_for_cmd_completion_.resize(write_index);
}

static RHI * GDynamicRHI = nullptr;

RHI & RHI::Get () {
    if(!GDynamicRHI) {
        mi_assert(false, "RHI instance not created");
    }
    return *GDynamicRHI;
}

void RHI::InitializeSingleton (RHIType type, const void * extra) {
    if(GDynamicRHI) {
        mi_assert(false, "RHI instance already created");
    }
    switch (type) {
        case RHIType::kVulkan:
            GDynamicRHI = reinterpret_cast<RHI *>(CreateVulkanRHI((const VulkanRHICreateInfo*)extra));
            break;
        // ...
        default:
            mi_assert(false, "Unknown RHI type");
    }
    // Wait for the RHI thread to start
    auto fut = EnqueueRHIThreadTask([] {
        MI_INFO("First task from the RHI thread.");
    });
    fut.wait();
    GDynamicRHI->PostInitialize();
}

void RHI::PostInitialize() {
    // Create global samplers
    {
        auto linear_wrap = CreateSampler(RHISamplerFilterType::kLinear, RHISamplerAddressModeType::kRepeat);
        linear_wrap->IncRef();
        global_samplers_.linear_wrap = linear_wrap.Raw();
        auto linear_edge = CreateSampler(RHISamplerFilterType::kLinear, RHISamplerAddressModeType::kClampToEdge);
        linear_edge->IncRef();
        global_samplers_.linear_edge = linear_edge.Raw();
        auto point_wrap = CreateSampler(RHISamplerFilterType::kPoint, RHISamplerAddressModeType::kRepeat);
        point_wrap->IncRef();
        global_samplers_.point_wrap = point_wrap.Raw();
        auto point_edge = CreateSampler(RHISamplerFilterType::kPoint, RHISamplerAddressModeType::kClampToEdge);
        point_edge->IncRef();
        global_samplers_.point_edge = point_edge.Raw();
        {
            auto desc = RHISamplerDesc {};
            desc.min_filter = RHISamplerFilterType::kPoint;
            desc.mag_filter = RHISamplerFilterType::kPoint;
            desc.mipmap_mode = RHISamplerFilterType::kPoint;
            desc.address_mode_u = RHISamplerAddressModeType::kClampToBorder;
            desc.address_mode_v = RHISamplerAddressModeType::kClampToBorder;
            desc.address_mode_w = RHISamplerAddressModeType::kClampToBorder;
            desc.border_color[0] = 1.0f;
            desc.border_color[1] = 1.0f;
            desc.border_color[2] = 1.0f;
            desc.border_color[3] = 1.0f;
            auto point_border_1 = CreateSampler(desc);
            point_border_1->IncRef();
            global_samplers_.point_border_1 = point_border_1.Raw();
        }
        {
            auto desc = RHISamplerDesc {};
            desc.min_filter = RHISamplerFilterType::kPoint;
            desc.mag_filter = RHISamplerFilterType::kPoint;
            desc.mipmap_mode = RHISamplerFilterType::kPoint;
            desc.address_mode_u = RHISamplerAddressModeType::kClampToBorder;
            desc.address_mode_v = RHISamplerAddressModeType::kClampToBorder;
            desc.address_mode_w = RHISamplerAddressModeType::kClampToBorder;
            desc.border_color[0] = 0.0f;
            desc.border_color[1] = 0.0f;
            desc.border_color[2] = 0.0f;
            desc.border_color[3] = 0.0f;
            auto point_border_0 = CreateSampler(desc);
            point_border_0->IncRef();
            global_samplers_.point_border_0 = point_border_0.Raw();
        }
    }
}


void RHI::DestroySingleton () {
    if(GDynamicRHI) {
        GDynamicRHI->WaitForIdle();
        GDynamicRHI->PreDestruction();
        // Recycle all pending resources before the real destruction of RHI.
        EnqueueRHIThreadTask([](){
            RHI::Get().RecycleRHIResourcesPendingForDeletion_RHIThread(true);
        }).wait();
        delete GDynamicRHI;
        GDynamicRHI = nullptr;
    }
}

bool RHI::HasSingleton() {
    return GDynamicRHI != nullptr;
}

void RHI::PreDestruction () {
    // Release samplers
    global_samplers_.linear_wrap->DecRef();
    global_samplers_.linear_edge->DecRef();
    global_samplers_.point_wrap->DecRef();
    global_samplers_.point_edge->DecRef();
    global_samplers_.point_border_1->DecRef();
    global_samplers_.point_border_0->DecRef();
    global_samplers_ = {};
    // Release command queues
    graphics_command_queue_.PreDestruction();
    transfer_command_queue_.PreDestruction();
    // Tell the bindless manager to release all resource handles it holds
    bindless_manager_->PreDestruction();
}

RHI::RHI() {
    auto res = GetInfra().LaunchThread(ThreadPerformanceType::kHigh, [this](){
        StartAndRunRHIWorkerThread();
    });
    mi_assert(res, "Failed to start RHI thread");
    rhi_thread_ = std::move(res.value());
}

RHI::~RHI() {
    // Stop RHI thread
    SignalStopRHIWorkerThreads();
    rhi_thread_->join();
    // Make unique_ptr on incomplete types work
}

MI_NAMESPACE_END
