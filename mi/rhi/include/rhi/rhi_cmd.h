/*
 * Created: 2024/7/4
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MIRENDERERDEV_RHI_CMD_H
#define MIRENDERERDEV_RHI_CMD_H

#include <format>
#include <array>
#include <cstring>
#include <stack>
#include <vector>
#include <map>
#include <ranges>

#include "rhi_desc.h"
#include "rhi_as_types.h"
#include "rhi_ptlas.h"
#include "rhi_texture.h"
#include "rhi_pipeline.h"
#include "rhi_root_signature.h"
#include "rhi_as.h"
#include "core/base.h"
#include "core/util/alloc.h"
#include "rhi/rhi_types.h"
#include "rhi/rhi_fwd.h"
#include "rhi_thread.h"
#include "core/util/debug_prof.h"
#include "rhi/rhi_cmd_stats.h"

MI_NAMESPACE_BEGIN

class RHICommandBase {
public:
    virtual ~RHICommandBase() ;
    // Append every RHI resource directly referenced by this command. Called on
    // the render thread for retain acquisition and again before translation.
    virtual void GetRetainedResources (std::vector<RHIResource *> & resources) = 0;
    // Only called once per object
    virtual void ExecuteAndDestruct ([[maybe_unused]] RHICommandQueueBase & cmd) = 0;
    // Give direct access to the rhi translation thread.
    friend class RHIWorkerThread;
protected:
    RHICommandBase * next_command_ {};
    friend class RHICommandQueueBase;
};

class RHIEmptyCommand : public RHICommandBase {
public:
    void GetRetainedResources (std::vector<RHIResource *> &) override {}
    void ExecuteAndDestruct (RHICommandQueueBase & cmd) override ;
};

FORCEINLINE void RHIAppendCommandResource (
    std::vector<RHIResource *> & resources, RHIResource * resource) {
    if (resource) resources.push_back(resource);
}

FORCEINLINE void RHIAppendCommandResource (
    std::vector<RHIResource *> & resources, const RHIBufferSpan & buffer) {
    RHIAppendCommandResource(resources, buffer.buffer);
}

template<typename T>
class TRHILambdaCommand : public RHICommandBase {
public:
    TRHILambdaCommand(
        T func, std::span<RHIResource * const> retained_resources)
        : func_(std::move(func)) {
        this->retained_resources_.reserve(retained_resources.size());
        for (auto * resource : retained_resources) {
            RHIAppendCommandResource(this->retained_resources_, resource);
        }
    }
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        resources.insert(
            resources.end(), retained_resources_.begin(), retained_resources_.end());
    }
    void ExecuteAndDestruct (RHICommandQueueBase & cmd) override {
        MI_RHI_CMD_STAT_INC(RHICmdStatId::kLambda);
        func_(cmd);
        this->~TRHILambdaCommand();
    }
private:
    T func_;
    // Own the pointer list because the second collection runs on the RHI thread
    // after the caller's span and its backing storage may have expired.
    std::vector<RHIResource *> retained_resources_ {};
};

template<typename T>
concept CRHIValidCommand = std::derived_from<T, RHICommandBase>;

// RHICommandQueue is a queue of GPU commands. It keeps states about bound pipeline / parameters / resources...
// Commands submitted to the queue go through 3 stages:
// 1. Translation: RHI thread running asynchronously translate the commands into driver commands ready for submission
// 2. Submission: Translated commands are submitted by the RHI thread to device for execution.
// 3. Finished: The command finished execution and is destroyed.
class RHICommandQueueBase : public NonCopyable, public NonMovable {
protected:
    inline auto & GetBufferAllocator () {
        return buffer_allocator_[allocator_index_];
    }
    inline auto & GetCommandAllocator () {
        return command_allocator_[allocator_index_];
    }
public:
    RHICommandQueueBase() ;
    virtual ~RHICommandQueueBase() ;

    // Queue a lambda function to be executed on the RHI thread. Declare every
    // RHI resource the lambda directly accesses through retained_resources;
    // their command references are released after this submission completes.
    // Persistent indirect dependencies such as PTLAS instance BLAS addresses
    // remain the caller's responsibility.
    template<typename T>
    void RHIExecute (
        T func,
        std::span<RHIResource * const> retained_resources = {}) {
        auto cmd = AllocateCommand<TRHILambdaCommand<T>>(
            std::move(func), retained_resources);
        AddCommand(cmd);
    }

    // Flush existing commands, and send to RHI thread for translation
    // @return a future that will be ready when the translation is completed.
    FORCEINLINE std::future<void> EnqueueTranslation () {
        auto tmp = first_command_;
        first_command_ = last_command_ = nullptr;
        return EnqueueRHICommandTranslationTask(this, tmp);
    }

    // Flush existing commands and submit them on the RHI thread. The returned
    // checkpoint is reserved before this function returns.
    FORCEINLINE RHIQueueSubmission SubmitTranslatedCommands (
            const RHIQueueSubmitDesc & desc) {
        return EnqueueRHICommandBufferSubmitTask(this, desc);
    }

    FORCEINLINE RHIQueueSubmission SubmitTranslatedCommands (
            RHISyncPoint * in_sync_point = nullptr,
            const std::string & submit_prefix = "",
            bool recycle_resources = false) {
        return SubmitTranslatedCommands(RHIQueueSubmitDesc {
            .host_sync_point = in_sync_point,
            .debug_name = submit_prefix,
            .recycle_resources = recycle_resources
        });
    }

    // Translate and submit existing commands without waiting for host submission.
    FORCEINLINE RHIQueueSubmission EnqueueTranslateAndSubmit (
            const RHIQueueSubmitDesc & desc) {
        EnqueueTranslation();
        return SubmitTranslatedCommands(desc);
    }

    FORCEINLINE RHIQueueSubmission EnqueueTranslateAndSubmit (
            RHISyncPoint * in_sync_point = nullptr,
            const std::string & submit_prefix = "",
            bool recycle_resources = false) {
        EnqueueTranslation();
        return SubmitTranslatedCommands(in_sync_point, submit_prefix, recycle_resources);
    }

    // Shortcut.
    // Flush the queue and wait for all commands to finish execution on the device.
    void WaitForIdle (const std::string & submit_prefix = "", bool host_only = false) ;

    // End the frame, enqueue a present command, and return resources to the system if requested.
    // The command is special, it does not require submission to execute. Translation will be enough.
    // @param sync_point: the fence to set when the frame finished presenting.
    FORCEINLINE RHIQueueSubmission FrameEnd (RHISyncPoint * sync_point) {
        EnqueueTranslation();
        return EnqueueRHIFrameEndTask(this, sync_point);
    }

    // Internal RHI-thread handoffs for command resource retirement.
    void OnCommandsTranslated_RHIThread (std::vector<RHIResource *> && resources) ;
    void OnCommandBufferSubmitted_RHIThread (uint64_t submission_id) ;
    void DiscardTranslatedResources_RHIThread () ;
    void RetireCompletedSubmissions_RHIThread (uint64_t completed_submission_id) ;
    void ReleaseAllCommandReferences_RHIThread () ;

    // Allocate raw memory
    FORCEINLINE void * AllocateRaw (size_t size) {
        assert(IsRenderThread());
        return GetBufferAllocator().Allocate(size);
    }

    // Allocate a piece of frame local host buffer memory. Very fast linear allocation. Use this
    // function to allocate frame temporaries. The memory will be automatically freed when the command buffer is reset.
    // (That is, when the frame ends.)
    template<CMemTrivial T>
    T * Allocate (auto...args) {
        assert(IsRenderThread());
        auto ptr = GetBufferAllocator().Allocate(sizeof(T));
        return new(ptr) T(args...);
    }

    // Allocate a piece of frame local host buffer memory. Very fast linear allocation. Use this
    // function to allocate frame temporaries. The memory will be automatically freed when the command buffer is reset.
    // (That is, when the frame ends.)
    template<CAOUB T>
    std::remove_all_extents_t<T> * Allocate (size_t count) {
        assert(IsRenderThread());
        using TElem = std::remove_all_extents_t<T>;
        auto ptr = GetBufferAllocator().Allocate(sizeof(TElem) * count);
        return new(ptr) TElem[count];
    }

    FORCEINLINE RHICommandQueueType GetCommandQueueType () const {return queue_type_;}

    FORCEINLINE bool HasRecordedCommands () const {
        assert(IsRenderThread());
        return first_command_ != nullptr;
    }

    // Clear and swap allocators. Move on to the next frame.
    FORCEINLINE void SwapAllocators () {
        allocator_index_ = 1 - allocator_index_;
        buffer_allocator_[allocator_index_].Reset();
        command_allocator_[allocator_index_].Reset();
        // Vulkan descriptor tables are frame-scoped as well. Bind commands own
        // a copy of their dependencies, so clearing this record-side index
        // does not affect commands awaiting translation.
        signature_parameter_table_resources_.clear();
    }

protected:
    // Called before the destruction of RHI.
    void PreDestruction ();

    // Allocate a segment of memory on the command buffer allocator for temporary use.
    // Manually managed command destruction, used internally.
    template<CRHIValidCommand T>
    T * AllocateCommand (auto...args) {
        assert(IsRenderThread());
        auto ptr = GetCommandAllocator().Allocate(sizeof(T));
        return new(ptr) T(args...);
    }

    void AddCommand (RHICommandBase * cmd) {
        command_resources_scratch_.clear();
        cmd->GetRetainedResources(command_resources_scratch_);
        for (auto * resource : command_resources_scratch_) {
            resource->IncCmdRef();
        }
        if constexpr (MI_BYPASS_RHI_THREAD) {
            DEBUG_PROFILE_SECTION(AddCommand);
            // Preserve the outer command's list before execution. A lambda may
            // record nested commands, which reuse command_resources_scratch_.
            translated_resources_.insert(
                translated_resources_.end(),
                command_resources_scratch_.begin(), command_resources_scratch_.end());
            command_resources_scratch_.clear();
            // If we are bypassing the RHI thread, execute the command immediately.
            cmd->ExecuteAndDestruct(*this);
        } else {
            command_resources_scratch_.clear();
            if (!first_command_) {
                first_command_ = last_command_ = AllocateCommand<RHIEmptyCommand>();
            }
            last_command_->next_command_ = cmd;
            last_command_ = cmd;
        }
    }

    int allocator_index_ {0};
    // Used for temporary memory allocation
    TOneTimeLinearAllocator<512 * 1024> buffer_allocator_[2];
    // Used for command allocation
    TOneTimeLinearAllocator<32  * 1024> command_allocator_[2];


    RHICommandBase * first_command_ {};
    RHICommandBase * last_command_ {};

    // Reused on the render thread to acquire references at command recording.
    std::vector<RHIResource *> command_resources_scratch_ {};
    // Collected again during translation. These vectors have independent
    // lifetimes from the frame-local command allocators.
    std::vector<RHIResource *> translated_resources_ {};
    std::map<uint64_t, std::vector<RHIResource *>> submissions_pending_retirement_ {};

    // Render-thread table dependency index. Entries mirror the frame-scoped
    // Vulkan table ids and let a later submission retain resources at bind.
    std::map<uint32_t, std::vector<RHIResource *>> signature_parameter_table_resources_ {};

    RHICommandQueueType queue_type_ {RHICommandQueueType::kGraphics};

    // Resources used by WaitForIdle().
    std::mutex sync_point_mutex_;
    TRef<RHISyncPoint> sync_point_;
};

template<typename TCmd>
class TRHICommand : public RHICommandBase
{
public:
    TRHICommand() = default;
    ~TRHICommand() override = default;
    virtual void Execute(RHICommandQueueBase & cmd) = 0;
protected:
    void ExecuteAndDestruct(RHICommandQueueBase & cmd) override {
        TCmd* me = static_cast<TCmd*>(this);
        me->Execute(cmd);
        me->~TCmd();
    }
};

// Command definitions
class RHICommandClearTexture : public TRHICommand<RHICommandClearTexture> {
public:
    RHICommandClearTexture(RHITexture * texture, const std::array<float, 4> & clear_value,
                           uint32_t mip_level, uint32_t base_layer, uint32_t layer_count)
    : texture_(texture), clear_value_(clear_value), mip_level_(mip_level),
          base_layer_(base_layer), layer_count_(layer_count) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, texture_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHITexture * texture_;
    std::array<float, 4> clear_value_;
    uint32_t mip_level_;
    uint32_t base_layer_;
    uint32_t layer_count_;
};

class RHICommandClearBuffer : public TRHICommand<RHICommandClearBuffer> {
public:
    RHICommandClearBuffer(RHIBufferSpan buffer, uint32_t clear_value)
        : buffer_(buffer), clear_value_(clear_value) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, buffer_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;
    RHIBufferSpan buffer_;
    uint32_t clear_value_;
};

class RHICommandCopyBufferToTexture : public TRHICommand<RHICommandCopyBufferToTexture> {
public:
    RHICommandCopyBufferToTexture(RHIBufferSpan buffer, RHITexture * texture,
                                  uint32_t mip_level, uint32_t base_layer, uint32_t layer_count,
                                  uint32_t src_tex_width, uint32_t src_tex_height,
                                  int dst_tex_x, int dst_tex_y, int dst_tex_z,
                                  uint32_t dst_tex_width, uint32_t dst_tex_height, uint32_t dst_tex_depth)
        : buffer_(buffer), texture_(texture), mip_level_(mip_level),
          base_layer_(base_layer), layer_count_(layer_count),
          src_tex_width_(src_tex_width), src_tex_height_(src_tex_height),
          dst_tex_x_(dst_tex_x), dst_tex_y_(dst_tex_y), dst_tex_z_(dst_tex_z),
          dst_tex_width_(dst_tex_width), dst_tex_height_(dst_tex_height), dst_tex_depth_(dst_tex_depth){}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, buffer_);
        RHIAppendCommandResource(resources, texture_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIBufferSpan buffer_;
    RHITexture * texture_;
    uint32_t mip_level_;
    uint32_t base_layer_;
    uint32_t layer_count_;
    uint32_t src_tex_width_; // texels
    uint32_t src_tex_height_; // texels
    int      dst_tex_x_;
    int      dst_tex_y_;
    int      dst_tex_z_;
    uint32_t dst_tex_width_;
    uint32_t dst_tex_height_;
    uint32_t dst_tex_depth_;
};

class RHICommandCopyTextureToBuffer : public TRHICommand<RHICommandCopyTextureToBuffer> {
public:
    RHICommandCopyTextureToBuffer(RHITexture * texture, RHIBuffer * buffer, size_t buffer_offset,
                                  uint32_t mip_level, uint32_t base_layer, uint32_t layer_count,
                                  uint32_t dst_tex_width, uint32_t dst_tex_height,
                                  int src_tex_x, int src_tex_y, int src_tex_z,
                                  uint32_t src_tex_width, uint32_t src_tex_height, uint32_t src_tex_depth)
        : texture_(texture), buffer_(buffer), buffer_offset_(buffer_offset), mip_level_(mip_level),
          base_layer_(base_layer), layer_count_(layer_count),
          dst_tex_width_(dst_tex_width), dst_tex_height_(dst_tex_height),
          src_tex_x_(src_tex_x), src_tex_y_(src_tex_y), src_tex_z_(src_tex_z),
          src_tex_width_(src_tex_width), src_tex_height_(src_tex_height), src_tex_depth_(src_tex_depth) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, texture_);
        RHIAppendCommandResource(resources, buffer_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHITexture * texture_;
    RHIBuffer * buffer_;
    size_t buffer_offset_;
    uint32_t mip_level_;
    uint32_t base_layer_;
    uint32_t layer_count_;
    uint32_t dst_tex_width_; // texels
    uint32_t dst_tex_height_; // texels
    int      src_tex_x_;
    int      src_tex_y_;
    int      src_tex_z_;
    uint32_t src_tex_width_;
    uint32_t src_tex_height_;
    uint32_t src_tex_depth_;
};

struct RHIBufferCopy {
    RHIBufferSpan src;
    RHIBufferSpan dst;
};

class RHICommandCopyBuffer : public TRHICommand<RHICommandCopyBuffer> {
public:
    RHICommandCopyBuffer(uint32_t num_copies, RHIBufferCopy * copies)
        : num_copies_(num_copies), copies_(copies) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        for (uint32_t i = 0; i < num_copies_; ++i) {
            RHIAppendCommandResource(resources, copies_[i].src);
            RHIAppendCommandResource(resources, copies_[i].dst);
        }
    }
    void Execute (RHICommandQueueBase & cmd) override ;

    uint32_t num_copies_;
    RHIBufferCopy * copies_;
};

class RHICommandCopyTexture : public TRHICommand<RHICommandCopyTexture> {
public:
    FORCEINLINE RHICommandCopyTexture(
            RHITexture * src, RHITexture * dst,
            int src_x, int src_y, int src_z,
            int dst_x, int dst_y, int dst_z,
            uint32_t width, uint32_t height, uint32_t depth,
            uint32_t src_mip, uint32_t dst_mip,
            uint32_t src_base_layer, uint32_t src_layer_count,
            uint32_t dst_base_layer, uint32_t dst_layer_count)
        : src_(src), dst_(dst),
          src_x_(src_x), src_y_(src_y), src_z_(src_z),
          dst_x_(dst_x), dst_y_(dst_y), dst_z_(dst_z),
          width_(width), height_(height), depth_(depth), // 0 means full size
          src_mip_(src_mip), dst_mip_(dst_mip),
          src_base_layer_(src_base_layer), src_layer_count_(src_layer_count),
          dst_base_layer_(dst_base_layer), dst_layer_count_(dst_layer_count) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, src_);
        RHIAppendCommandResource(resources, dst_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHITexture * src_;
    RHITexture * dst_;
    int src_x_, src_y_, src_z_;
    int dst_x_, dst_y_, dst_z_;
    uint32_t width_, height_, depth_;
    uint32_t src_mip_, dst_mip_;
    uint32_t src_base_layer_, src_layer_count_;
    uint32_t dst_base_layer_, dst_layer_count_;
};

class RHICommandBlitTexture : public TRHICommand<RHICommandBlitTexture> {
public:
    FORCEINLINE RHICommandBlitTexture(
            RHITexture * src, RHITexture * dst,
            int src_x, int src_y, int src_z,
            int src_end_x, int src_end_y, int src_end_z, // Exclusive
            int dst_x, int dst_y, int dst_z,
            int dst_end_x, int dst_end_y, int dst_end_z, // Exclusive
            uint32_t src_mip, uint32_t dst_mip,
            uint32_t src_base_layer, uint32_t src_layer_count,
            uint32_t dst_base_layer, uint32_t dst_layer_count,
            RHISamplerFilterType filter)
        : src_(src), dst_(dst),
          src_x_(src_x), src_y_(src_y), src_z_(src_z),
            src_end_x_(src_end_x), src_end_y_(src_end_y), src_end_z_(src_end_z),
          dst_x_(dst_x), dst_y_(dst_y), dst_z_(dst_z),
            dst_end_x_(dst_end_x), dst_end_y_(dst_end_y), dst_end_z_(dst_end_z),
          src_mip_(src_mip), dst_mip_(dst_mip),
          src_base_layer_(src_base_layer), src_layer_count_(src_layer_count),
          dst_base_layer_(dst_base_layer), dst_layer_count_(dst_layer_count),
            filter_(filter) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, src_);
        RHIAppendCommandResource(resources, dst_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHITexture * src_;
    RHITexture * dst_;
    int src_x_, src_y_, src_z_;
    int src_end_x_, src_end_y_, src_end_z_;
    int dst_x_, dst_y_, dst_z_;
    int dst_end_x_, dst_end_y_, dst_end_z_;
    uint32_t src_mip_, dst_mip_;
    uint32_t src_base_layer_, src_layer_count_;
    uint32_t dst_base_layer_, dst_layer_count_;
    RHISamplerFilterType filter_;
};

class RHICommandBeginRendering : public TRHICommand<RHICommandBeginRendering> {
public:
    RHICommandBeginRendering() {}
    void GetRetainedResources (std::vector<RHIResource *> &) override {}
    void Execute(RHICommandQueueBase & cmd) override ;
};

class RHICommandEndRendering : public TRHICommand<RHICommandEndRendering> {
public:
    RHICommandEndRendering() {}
    void GetRetainedResources (std::vector<RHIResource *> &) override {}
    void Execute(RHICommandQueueBase & cmd) override ;
};

class RHICommandUpdateDrawState : public TRHICommand<RHICommandUpdateDrawState> {
public:
    RHICommandUpdateDrawState(const RHIDrawStateDesc & draw_state)
        : draw_state_(draw_state) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        for (uint32_t i = 0; i < draw_state_.num_framebuffer_attachments_; ++i) {
            RHIAppendCommandResource(resources, draw_state_.attachments[i]);
        }
        RHIAppendCommandResource(resources, draw_state_.depth_stencil_attachment);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIDrawStateDesc draw_state_;
};

class RHICommandDraw : public TRHICommand<RHICommandDraw> {
public:
    RHICommandDraw(uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex, uint32_t first_instance)
        : vertex_count_(vertex_count), instance_count_(instance_count), first_vertex_(first_vertex), first_instance_(first_instance) {}
    void GetRetainedResources (std::vector<RHIResource *> &) override {}
    void Execute(RHICommandQueueBase & cmd) override ;

    uint32_t vertex_count_;
    uint32_t instance_count_;
    uint32_t first_vertex_;
    uint32_t first_instance_;
};

class RHICommandSetScissor : public TRHICommand<RHICommandSetScissor> {
public:
    RHICommandSetScissor(int x, int y, uint32_t width, uint32_t height)
        : x_(x), y_(y), width_(width), height_(height) {}
    void GetRetainedResources (std::vector<RHIResource *> &) override {}
    void Execute(RHICommandQueueBase & cmd) override ;

    int x_;
    int y_;
    uint32_t width_;
    uint32_t height_;
};

class RHICommandSetViewport : public TRHICommand<RHICommandSetViewport> {
public:
    RHICommandSetViewport(float x, float y, float width, float height, float min_depth, float max_depth)
        : x_(x), y_(y), width_(width), height_(height), min_depth_(min_depth), max_depth_(max_depth) {}
    void GetRetainedResources (std::vector<RHIResource *> &) override {}
    void Execute(RHICommandQueueBase & cmd) override ;

    float x_;
    float y_;
    float width_;
    float height_;
    float min_depth_;
    float max_depth_;
};

class RHICommandSetCullMode : public TRHICommand<RHICommandSetCullMode> {
public:
    RHICommandSetCullMode(RHICullModeType cull_mode): cull_mode_(cull_mode) {}
    void GetRetainedResources (std::vector<RHIResource *> &) override {}
    void Execute(RHICommandQueueBase & cmd) override ;

    RHICullModeType cull_mode_;
};

class RHICommandDrawIndexed : public TRHICommand<RHICommandDrawIndexed> {
public:
    RHICommandDrawIndexed(RHIBufferSpan index_buffer, uint32_t index_count_,
                                     uint32_t instance_count, uint32_t first_index, int base_vertex_index,
                                      uint32_t first_instance_index, RHIIndexType index_type)
          : index_buffer_(index_buffer), index_count_(index_count_),
             instance_count_(instance_count), first_index_(first_index),
             base_vertex_index_(base_vertex_index), first_instance_index_(first_instance_index),
             index_type_(index_type) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, index_buffer_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIBufferSpan index_buffer_;
    uint32_t index_count_;
    uint32_t instance_count_;
    uint32_t first_index_;
    int      base_vertex_index_;
    uint32_t first_instance_index_;
    RHIIndexType index_type_;
};

class RHICommandDrawIndirect : public TRHICommand<RHICommandDrawIndirect> {
public:
    RHICommandDrawIndirect(RHIBufferSpan command, uint32_t count)
        : command_(command), count_(count) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, command_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIBufferSpan command_;
    uint32_t count_;
};

class RHICommandDrawIndexedIndirect : public TRHICommand<RHICommandDrawIndexedIndirect> {
public:
    RHICommandDrawIndexedIndirect(RHIBufferSpan index_buffer, RHIBufferSpan indirect_buffer, uint32_t draw_count, RHIIndexType index_type):
        index_buffer_(index_buffer), indirect_buffer_(indirect_buffer), draw_count_(draw_count), index_type_(index_type) {}
    RHICommandDrawIndexedIndirect(RHIBufferSpan index_buffer, RHIBufferSpan indirect_buffer,
        RHIBufferSpan count_buffer, uint32_t max_draw_count, RHIIndexType index_type):
        index_buffer_(index_buffer), indirect_buffer_(indirect_buffer), count_buffer_(count_buffer),
        draw_count_(max_draw_count), index_type_(index_type) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, index_buffer_);
        RHIAppendCommandResource(resources, indirect_buffer_);
        if (count_buffer_.IsValid()) RHIAppendCommandResource(resources, count_buffer_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIBufferSpan index_buffer_;
    RHIBufferSpan indirect_buffer_;
    // A valid span selects indirect-count drawing; draw_count_ is then the maximum count.
    RHIBufferSpan count_buffer_ {};
    uint32_t draw_count_;
    RHIIndexType index_type_;
};

class RHICommandDispatch : public TRHICommand<RHICommandDispatch> {
public:
    RHICommandDispatch(uint32_t group_count_x, uint32_t group_count_y, uint32_t group_count_z)
        : group_count_x_(group_count_x), group_count_y_(group_count_y), group_count_z_(group_count_z) {}
    void GetRetainedResources (std::vector<RHIResource *> &) override {}
    void Execute(RHICommandQueueBase & cmd) override ;

    uint32_t group_count_x_;
    uint32_t group_count_y_;
    uint32_t group_count_z_;
};

class RHICommandDispatchIndirect : public TRHICommand<RHICommandDispatchIndirect> {
public:
    RHICommandDispatchIndirect(RHIBuffer * dispatch_command_buffer, uint32_t offset)
        : dispatch_command_buffer_(dispatch_command_buffer), offset_(offset) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, dispatch_command_buffer_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIBuffer * dispatch_command_buffer_;
    uint32_t offset_;
};

class RHICommandBindGraphicsPipeline : public TRHICommand<RHICommandBindGraphicsPipeline> {
public:
    RHICommandBindGraphicsPipeline(RHIGraphicsPipeline * pipeline, RHIPipelineRootSignature * root_signature)
        : pipeline_(pipeline), root_signature_(root_signature) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, pipeline_);
        RHIAppendCommandResource(resources, root_signature_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIGraphicsPipeline * pipeline_;
    RHIPipelineRootSignature * root_signature_;
};

class RHICommandBindComputePipeline : public TRHICommand<RHICommandBindComputePipeline> {
public:
    RHICommandBindComputePipeline(RHIComputePipeline * pipeline, RHIPipelineRootSignature * root_signature)
        : pipeline_(pipeline), root_signature_(root_signature) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, pipeline_);
        RHIAppendCommandResource(resources, root_signature_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIComputePipeline * pipeline_;
    RHIPipelineRootSignature * root_signature_;
};

// Create-info for one signature parameter table. The descriptor arrays inside `desc` point into
// frame-local storage allocated by the command buffer; this struct is trivially copyable.
struct RHISignatureParameterTableCreateInfo {
    RHIPipelineRootSignature * root_signature;
    RHIBindPipelineParametersDesc desc;
};

FORCEINLINE void RHIAppendSignatureParameterTableResources(
    std::vector<RHIResource *> & resources,
    const RHISignatureParameterTableCreateInfo & table) {
    RHIAppendCommandResource(resources, table.root_signature);
    for (auto & buffer : table.desc.uniforms) {
        RHIAppendCommandResource(resources, buffer.buffer);
    }
    for (auto & buffer : table.desc.storages) {
        RHIAppendCommandResource(resources, buffer.buffer);
    }
    for (auto & texture : table.desc.uavs) {
        RHIAppendCommandResource(resources, texture.texture);
    }
    for (auto & texture : table.desc.srvs) {
        RHIAppendCommandResource(resources, texture.texture);
    }
    for (auto & sampler : table.desc.samplers) {
        RHIAppendCommandResource(resources, sampler.resource);
    }
    for (auto & acceleration_structure : table.desc.acceleration_structures) {
        RHIAppendCommandResource(resources, acceleration_structure.resource);
    }
    for (auto & ptlas : table.desc.partitioned_acceleration_structures) {
        RHIAppendCommandResource(resources, ptlas.resource);
    }
}

// Batch-create N signature parameter tables whose ids are contiguous: base, base+1, ..., base+N-1.
// Mirrors the barrier batch command idiom (RHICommandBufferBarrier): count + raw pointer to a
// frame-local array of create-infos. On the Vulkan backend the per-table descriptor set allocations
// and descriptor writes are amortized into a single vkAllocateDescriptorSets + vkUpdateDescriptorSets.
class RHICommandCreateSignatureParameterTables : public TRHICommand<RHICommandCreateSignatureParameterTables> {
public:
    RHICommandCreateSignatureParameterTables(
        uint32_t base_table_id, uint32_t count, RHISignatureParameterTableCreateInfo * tables)
        : base_table_id_(base_table_id), count_(count), tables_(tables) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        for (uint32_t i = 0; i < count_; ++i) {
            RHIAppendSignatureParameterTableResources(resources, tables_[i]);
        }
    }
    void Execute(RHICommandQueueBase & cmd) override;
    uint32_t base_table_id_;
    uint32_t count_;
    RHISignatureParameterTableCreateInfo * tables_;
};

class RHICommandBindSignatureParameterTable : public TRHICommand<RHICommandBindSignatureParameterTable> {
public:
    RHICommandBindSignatureParameterTable(
        uint32_t table_id,
        RHIBindPointType point,
        std::vector<RHIResource *> table_resources)
        : table_id_(table_id), point_(point),
          table_resources_(std::move(table_resources)) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        resources.insert(resources.end(), table_resources_.begin(), table_resources_.end());
    }
    void Execute(RHICommandQueueBase & cmd) override;

    uint32_t table_id_;
    RHIBindPointType point_;
    // A table can be created by an earlier submission than the bind that uses
    // it. Keep an owning command-local copy so later submissions retain the
    // resources referenced by the descriptor set.
    std::vector<RHIResource *> table_resources_;
};

class RHICommandBindVertexBuffer : public TRHICommand<RHICommandBindVertexBuffer> {
public:
    RHICommandBindVertexBuffer(uint32_t binding, RHIBufferSpan buffer)
        : binding_(binding), buffer_(buffer) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, buffer_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIBufferSpan buffer_;
    uint32_t binding_;
};

// Push a block of push constant data to the currently bound pipeline on the given bind point.
// BindPipeline must have been called for that bind point before this command executes.
// The data span backing memory is owned by the command (copied at recording time).
// stages narrows which shader stages receive the data (avoids the cost of pushing to all stages).
// It must be a subset of the stages declared in the pipeline layout's push constant range.
class RHICommandPushConstants : public TRHICommand<RHICommandPushConstants> {
public:
    RHICommandPushConstants(std::span<std::byte> data, RHIBindPointType point, RHIShaderFrequencyFlags stages)
        : data_(data), point_(point), stages_(stages) {}
    void GetRetainedResources (std::vector<RHIResource *> &) override {}
    void Execute(RHICommandQueueBase & cmd) override;

    std::span<std::byte> data_;
    RHIBindPointType point_;
    RHIShaderFrequencyFlags stages_;
};

class RHICommandMemoryBarrier : public TRHICommand<RHICommandMemoryBarrier> {
public:
    RHICommandMemoryBarrier(RHIPipelineStageFlags src_stages, RHIPipelineStageFlags dst_stages,
                            RHIGPUAccessFlags src_accesses, RHIGPUAccessFlags dst_accesses)
        : src_stages_(src_stages), dst_stages_(dst_stages),
          src_accesses_(src_accesses), dst_accesses_(dst_accesses) {}
    void GetRetainedResources (std::vector<RHIResource *> &) override {}
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIPipelineStageFlags src_stages_;
    RHIPipelineStageFlags dst_stages_;
    RHIGPUAccessFlags src_accesses_;
    RHIGPUAccessFlags dst_accesses_;
};

class RHICommandTextureBarrier : public TRHICommand<RHICommandTextureBarrier> {
public:
    RHICommandTextureBarrier(
            uint32_t num_textures,
            RHITexture ** textures, RHITextureLayoutType * layouts,
            RHIPipelineStageFlags * src_stages, RHIPipelineStageFlags * dst_stages,
            RHIGPUAccessFlags * src_accesses, RHIGPUAccessFlags * dst_accesses
    ): num_textures_(num_textures),
    textures_(textures), layouts_(layouts), src_stages_(src_stages), dst_stages_(dst_stages),
    src_accesses_(src_accesses), dst_accesses_(dst_accesses) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        for (uint32_t i = 0; i < num_textures_; ++i) {
            RHIAppendCommandResource(resources, textures_[i]);
        }
    }
    void Execute(RHICommandQueueBase & cmd) override ;
    uint32_t num_textures_;
    RHITexture ** textures_;
    RHITextureLayoutType * layouts_;
    RHIPipelineStageFlags * src_stages_;
    RHIPipelineStageFlags * dst_stages_;
    RHIGPUAccessFlags * src_accesses_;
    RHIGPUAccessFlags * dst_accesses_;
};

class RHICommandBufferBarrier : public TRHICommand<RHICommandBufferBarrier> {
public:
    RHICommandBufferBarrier(
            uint32_t num_buffers,
            RHIBufferSpan * buffers,
            RHIPipelineStageFlags * src_stages, RHIPipelineStageFlags * dst_stages,
            RHIGPUAccessFlags * src_accesses, RHIGPUAccessFlags * dst_accesses
    ): num_buffers_(num_buffers),
        buffers_(buffers), src_stages_(src_stages), dst_stages_(dst_stages),
        src_accesses_(src_accesses), dst_accesses_(dst_accesses) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        for (uint32_t i = 0; i < num_buffers_; ++i) {
            RHIAppendCommandResource(resources, buffers_[i]);
        }
    }
    void Execute(RHICommandQueueBase & cmd) override ;
    uint32_t num_buffers_;
    RHIBufferSpan * buffers_;
    RHIPipelineStageFlags * src_stages_;
    RHIPipelineStageFlags * dst_stages_;
    RHIGPUAccessFlags * src_accesses_;
    RHIGPUAccessFlags * dst_accesses_;
};

class RHICommandBarriers : public TRHICommand<RHICommandBarriers> {
public:
    RHICommandBarriers(
        uint32_t num_textures,
        RHITexture ** textures, RHITextureLayoutType * layouts,
        RHIPipelineStageFlags * tex_src_stages, RHIPipelineStageFlags * tex_dst_stages,
        RHIGPUAccessFlags * tex_src_accesses, RHIGPUAccessFlags * tex_dst_accesses,
        uint32_t num_buffers,
        RHIBufferSpan * buffers,
        RHIPipelineStageFlags * buf_src_stages, RHIPipelineStageFlags * buf_dst_stages,
        RHIGPUAccessFlags * buf_src_accesses, RHIGPUAccessFlags * buf_dst_accesses
    ): num_textures_(num_textures),
        textures_(textures), layouts_(layouts),
        tex_src_stages_(tex_src_stages), tex_dst_stages_(tex_dst_stages),
        tex_src_accesses_(tex_src_accesses), tex_dst_accesses_(tex_dst_accesses),
        num_buffers_(num_buffers), buffers_(buffers),
        buf_src_stages_(buf_src_stages), buf_dst_stages_(buf_dst_stages),
        buf_src_accesses_(buf_src_accesses), buf_dst_accesses_(buf_dst_accesses) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        for (uint32_t i = 0; i < num_textures_; ++i) {
            RHIAppendCommandResource(resources, textures_[i]);
        }
        for (uint32_t i = 0; i < num_buffers_; ++i) {
            RHIAppendCommandResource(resources, buffers_[i]);
        }
    }
    void Execute(RHICommandQueueBase & cmd) override ;
    uint32_t num_textures_;
    RHITexture ** textures_;
    RHITextureLayoutType * layouts_;
    RHIPipelineStageFlags * tex_src_stages_;
    RHIPipelineStageFlags * tex_dst_stages_;
    RHIGPUAccessFlags * tex_src_accesses_;
    RHIGPUAccessFlags * tex_dst_accesses_;
    uint32_t num_buffers_;
    RHIBufferSpan * buffers_;
    RHIPipelineStageFlags * buf_src_stages_;
    RHIPipelineStageFlags * buf_dst_stages_;
    RHIGPUAccessFlags * buf_src_accesses_;
    RHIGPUAccessFlags * buf_dst_accesses_;
};

class RHICommandAccelerationStructureBarrier : public TRHICommand<RHICommandAccelerationStructureBarrier> {
public:
    RHICommandAccelerationStructureBarrier(
        uint32_t num_barriers,
        RHIAccelerationStructure ** acceleration_structures,
        RHIPipelineStageFlags * src_stages, RHIPipelineStageFlags * dst_stages,
        RHIGPUAccessFlags * src_accesses, RHIGPUAccessFlags * dst_accesses
    ): num_barriers_(num_barriers),
        acceleration_structures_(acceleration_structures), src_stages_(src_stages), dst_stages_(dst_stages),
        src_accesses_(src_accesses), dst_accesses_(dst_accesses) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        for (uint32_t i = 0; i < num_barriers_; ++i) {
            RHIAppendCommandResource(resources, acceleration_structures_[i]);
        }
    }
    void Execute(RHICommandQueueBase & cmd) override ;
    uint32_t num_barriers_;
    RHIAccelerationStructure ** acceleration_structures_;
    RHIPipelineStageFlags * src_stages_;
    RHIPipelineStageFlags * dst_stages_;
    RHIGPUAccessFlags * src_accesses_;
    RHIGPUAccessFlags * dst_accesses_;
};

// Barrier over one or more Partitioned TLAS backing buffers. Mirrors
// RHICommandAccelerationStructureBarrier but for RHIPartitionedTLAS (which, like
// a KHR AS, is backed by a device buffer whose layout transitions between an AS
// build write and a ray-tracing read). Used to order a PTLAS build against the
// RT passes that trace against it without a full WaitForIdle.
class RHICommandPartitionedTLASBarrier : public TRHICommand<RHICommandPartitionedTLASBarrier> {
public:
    RHICommandPartitionedTLASBarrier(
        uint32_t num_barriers,
        RHIPartitionedTLAS ** ptlas,
        RHIPipelineStageFlags * src_stages, RHIPipelineStageFlags * dst_stages,
        RHIGPUAccessFlags * src_accesses, RHIGPUAccessFlags * dst_accesses
    ): num_barriers_(num_barriers),
        ptlas_(ptlas), src_stages_(src_stages), dst_stages_(dst_stages),
        src_accesses_(src_accesses), dst_accesses_(dst_accesses) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        for (uint32_t i = 0; i < num_barriers_; ++i) {
            RHIAppendCommandResource(resources, ptlas_[i]);
        }
    }
    void Execute(RHICommandQueueBase & cmd) override ;
    uint32_t num_barriers_;
    RHIPartitionedTLAS ** ptlas_;
    RHIPipelineStageFlags * src_stages_;
    RHIPipelineStageFlags * dst_stages_;
    RHIGPUAccessFlags * src_accesses_;
    RHIGPUAccessFlags * dst_accesses_;
};

class RHICommandDebugMarkerBegin : public TRHICommand<RHICommandDebugMarkerBegin> {
public:
    RHICommandDebugMarkerBegin(const char* marker_name, const std::array<float, 4>& color = {1.0f, 1.0f, 1.0f, 1.0f})
            : marker_name_(marker_name), color_(color) {}
    void GetRetainedResources (std::vector<RHIResource *> &) override {}
    void Execute(RHICommandQueueBase & cmd) override;

    const char* marker_name_;
    std::array<float, 4> color_;
};

class RHICommandDebugMarkerEnd : public TRHICommand<RHICommandDebugMarkerEnd> {
public:
    RHICommandDebugMarkerEnd() = default;
    void GetRetainedResources (std::vector<RHIResource *> &) override {}
    void Execute(RHICommandQueueBase & cmd) override;
};

class RHICommandDebugMarkerInsert : public TRHICommand<RHICommandDebugMarkerInsert> {
public:
    RHICommandDebugMarkerInsert(const char* marker_name, const std::array<float, 4>& color = {1.0f, 1.0f, 1.0f, 1.0f})
            : marker_name_(marker_name), color_(color) {}
    void GetRetainedResources (std::vector<RHIResource *> &) override {}
    void Execute(RHICommandQueueBase & cmd) override;

    const char* marker_name_;
    std::array<float, 4> color_;
};

// Insert a GPU timestamp into the global query pool for later readback.
class RHICommandInsertTimestamp : public TRHICommand<RHICommandInsertTimestamp> {
public:
    RHICommandInsertTimestamp(RHITimestamp* timestamp, RHIPipelineStageFlagBits stage)
        : timestamp_(timestamp), stage_(stage) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, timestamp_);
    }
    void Execute(RHICommandQueueBase & cmd) override;

    RHITimestamp* timestamp_;
    RHIPipelineStageFlagBits stage_;
};

// Ray tracing commands
class RHICommandBuildAccelerationStructure : public TRHICommand<RHICommandBuildAccelerationStructure> {
public:
    RHICommandBuildAccelerationStructure(
        const RHIAccelerationStructureBuildGeometryInfo& build_info,
        RHIBufferSpan scratch_buffer)
        : build_info_(build_info), scratch_buffer_(scratch_buffer) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, build_info_.src_acceleration_structure);
        RHIAppendCommandResource(resources, build_info_.dst_acceleration_structure);
        RHIAppendCommandResource(resources, scratch_buffer_);
        if (build_info_.type == RHIAccelerationStructureType::kBottomLevel) {
            for (auto & geometry : build_info_.geometries) {
                if (geometry.type == RHIASGeometryType::kTriangles) {
                    RHIAppendCommandResource(resources, geometry.triangles.vertex_data);
                    RHIAppendCommandResource(resources, geometry.triangles.index_data);
                    RHIAppendCommandResource(resources, geometry.triangles.transform_data);
                } else if (geometry.type == RHIASGeometryType::kAABBs) {
                    RHIAppendCommandResource(resources, geometry.aabbs.aabb_data);
                }
            }
        } else if (build_info_.type == RHIAccelerationStructureType::kTopLevel) {
            RHIAppendCommandResource(resources, build_info_.instance_data);
        }
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIAccelerationStructureBuildGeometryInfo build_info_;
    RHIBufferSpan scratch_buffer_;
};

class RHICommandQueryAccelerationStructureSerializationSizes : public TRHICommand<RHICommandQueryAccelerationStructureSerializationSizes> {
public:
    RHICommandQueryAccelerationStructureSerializationSizes(
        RHIAccelerationStructureSerializationQuery * query, uint32_t count,
        RHIAccelerationStructure ** acceleration_structures, RHIBufferSpan destination)
        : query_(query), count_(count), acceleration_structures_(acceleration_structures), destination_(destination) {}
    void GetRetainedResources(std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, query_);
        RHIAppendCommandResource(resources, destination_);
        for (uint32_t i = 0; i < count_; ++i) RHIAppendCommandResource(resources, acceleration_structures_[i]);
    }
    void Execute(RHICommandQueueBase & cmd) override;
    RHIAccelerationStructureSerializationQuery * query_;
    uint32_t count_;
    RHIAccelerationStructure ** acceleration_structures_;
    RHIBufferSpan destination_;
};

class RHICommandSerializeAccelerationStructures : public TRHICommand<RHICommandSerializeAccelerationStructures> {
public:
    RHICommandSerializeAccelerationStructures(uint32_t count,
        RHIAccelerationStructure ** acceleration_structures, RHIBufferSpan * destinations)
        : count_(count), acceleration_structures_(acceleration_structures), destinations_(destinations) {}
    void GetRetainedResources(std::vector<RHIResource *> & resources) override {
        for (uint32_t i = 0; i < count_; ++i) {
            RHIAppendCommandResource(resources, acceleration_structures_[i]);
            RHIAppendCommandResource(resources, destinations_[i]);
        }
    }
    void Execute(RHICommandQueueBase & cmd) override;
    uint32_t count_;
    RHIAccelerationStructure ** acceleration_structures_;
    RHIBufferSpan * destinations_;
};

class RHICommandDeserializeAccelerationStructures : public TRHICommand<RHICommandDeserializeAccelerationStructures> {
public:
    RHICommandDeserializeAccelerationStructures(uint32_t count,
        RHIAccelerationStructure ** acceleration_structures, RHIBufferSpan * sources)
        : count_(count), acceleration_structures_(acceleration_structures), sources_(sources) {}
    void GetRetainedResources(std::vector<RHIResource *> & resources) override {
        for (uint32_t i = 0; i < count_; ++i) {
            RHIAppendCommandResource(resources, acceleration_structures_[i]);
            RHIAppendCommandResource(resources, sources_[i]);
        }
    }
    void Execute(RHICommandQueueBase & cmd) override;
    uint32_t count_;
    RHIAccelerationStructure ** acceleration_structures_;
    RHIBufferSpan * sources_;
};

// Build / update a Partitioned TLAS (VK_NV_partitioned_acceleration_structure).
// ops contains one entry per build operation; each op references already-uploaded
// device data (arg_data = device address, arg_stride = element stride).
// indirect_commands_buffer is a device buffer provided by the caller where the
// backend will write the translated VkBuildPartitionedAccelerationStructureIndirectCommandNV
// array (via vkCmdUpdateBuffer). indirect_commands_count_buffer is a 4-byte device
// buffer where the backend writes the op count. Both must be large enough and
// device-addressable. The caller is responsible for barriers after the build.
class RHICommandBuildPartitionedTLAS : public TRHICommand<RHICommandBuildPartitionedTLAS> {
public:
    RHICommandBuildPartitionedTLAS(
        RHIPartitionedTLAS* dst_ptlas,
        RHIPartitionedTLAS* src_ptlas,
        RHIBufferSpan scratch_buffer,
        std::span<const RHIPartitionedTLASBuildOp> ops,
        RHIBufferSpan indirect_commands_buffer,
        RHIBufferSpan indirect_commands_count_buffer,
        const RHIPartitionedTLASInstancesInput& input)
        : dst_ptlas_(dst_ptlas), src_ptlas_(src_ptlas),
          scratch_buffer_(scratch_buffer),
          ops_(ops),
          indirect_commands_buffer_(indirect_commands_buffer),
          indirect_commands_count_buffer_(indirect_commands_count_buffer),
          input_(input) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, dst_ptlas_);
        RHIAppendCommandResource(resources, src_ptlas_);
        RHIAppendCommandResource(resources, scratch_buffer_);
        RHIAppendCommandResource(resources, indirect_commands_buffer_);
        RHIAppendCommandResource(resources, indirect_commands_count_buffer_);
    }
    void Execute(RHICommandQueueBase & cmd) override;

    RHIPartitionedTLAS* dst_ptlas_;
    RHIPartitionedTLAS* src_ptlas_;   // Source for update mode; nullptr for initial build
    RHIBufferSpan scratch_buffer_;
    std::span<const RHIPartitionedTLASBuildOp> ops_;
    RHIBufferSpan indirect_commands_buffer_;        // Device buffer for translated indirect commands
    RHIBufferSpan indirect_commands_count_buffer_;  // Device buffer (4 bytes) for op count
    RHIPartitionedTLASInstancesInput input_;
};

class RHICommandBindRayTracingPipeline : public TRHICommand<RHICommandBindRayTracingPipeline> {
public:
    RHICommandBindRayTracingPipeline(RHIRayTracingPipeline * pipeline, RHIPipelineRootSignature * root_signature)
        : pipeline_(pipeline), root_signature_(root_signature) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, pipeline_);
        RHIAppendCommandResource(resources, root_signature_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIRayTracingPipeline * pipeline_;
    RHIPipelineRootSignature * root_signature_;
};

class RHICommandBindShaderBindingTable : public TRHICommand<RHICommandBindShaderBindingTable> {
public:
    RHICommandBindShaderBindingTable(
        RHIBufferSpan raygen_sbt,
        RHIBufferSpan miss_sbt,
        RHIBufferSpan hit_sbt,
        RHIBufferSpan callable_sbt)
        : raygen_sbt_(raygen_sbt), miss_sbt_(miss_sbt),
          hit_sbt_(hit_sbt), callable_sbt_(callable_sbt) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, raygen_sbt_);
        RHIAppendCommandResource(resources, miss_sbt_);
        RHIAppendCommandResource(resources, hit_sbt_);
        RHIAppendCommandResource(resources, callable_sbt_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIBufferSpan raygen_sbt_;
    RHIBufferSpan miss_sbt_;
    RHIBufferSpan hit_sbt_;
    RHIBufferSpan callable_sbt_;
};

class RHICommandDispatchRays : public TRHICommand<RHICommandDispatchRays> {
public:
    RHICommandDispatchRays(uint32_t width, uint32_t height, uint32_t depth)
        : width_(width), height_(height), depth_(depth) {}
    void GetRetainedResources (std::vector<RHIResource *> &) override {}
    void Execute(RHICommandQueueBase & cmd) override ;

    uint32_t width_;
    uint32_t height_;
    uint32_t depth_;
};

class RHICommandDispatchRaysIndirect : public TRHICommand<RHICommandDispatchRaysIndirect> {
public:
    RHICommandDispatchRaysIndirect(
        RHIBufferSpan raygen,
        RHIBufferSpan miss, uint64_t miss_stride,
        RHIBufferSpan hit, uint64_t hit_stride,
        RHIBufferSpan indirect_buffer
    ): raygen_(raygen), miss_(miss), miss_stride_(miss_stride), hit_(hit), hit_stride_(hit_stride),
        indirect_buffer_(indirect_buffer) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, raygen_);
        RHIAppendCommandResource(resources, miss_);
        RHIAppendCommandResource(resources, hit_);
        RHIAppendCommandResource(resources, indirect_buffer_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIBufferSpan raygen_;
    RHIBufferSpan miss_;
    uint64_t miss_stride_;
    RHIBufferSpan hit_;
    uint64_t hit_stride_;
    RHIBufferSpan indirect_buffer_;
};

class RHICommandDispatchRaysIndirect2 : public TRHICommand<RHICommandDispatchRaysIndirect2> {
public:
    RHICommandDispatchRaysIndirect2(RHIBufferSpan indirect_buffer)
        : indirect_buffer_(indirect_buffer) {}
    void GetRetainedResources (std::vector<RHIResource *> & resources) override {
        RHIAppendCommandResource(resources, indirect_buffer_);
    }
    void Execute(RHICommandQueueBase & cmd) override ;

    RHIBufferSpan indirect_buffer_;
};

// Buffer copy and barrier operations shared by graphics and transfer queues.
class RHICommandQueueCopy : public RHICommandQueueBase {
public:
    FORCEINLINE void CopyBuffer (RHIBufferSpan src, RHIBufferSpan dst) {
        RHIBufferCopy copy {src, dst};
        CopyBuffers(std::span<const RHIBufferCopy>(&copy, 1));
    }

    // Descriptions are copied into frame-local storage; entries carry no ordering guarantee.
    FORCEINLINE void CopyBuffers (std::span<const RHIBufferCopy> copies) {
        if (copies.empty()) return;
        auto * copy_array = Allocate<RHIBufferCopy[]>(copies.size());
        memcpy(copy_array, copies.data(), sizeof(RHIBufferCopy) * copies.size());
        AddCommand(AllocateCommand<RHICommandCopyBuffer>(
            (uint32_t)copies.size(), copy_array));
    }

    FORCEINLINE void MemoryBarrier (
            RHIPipelineStageFlags src_stages = RHIPipelineStageFlagBits::kAll,
            RHIPipelineStageFlags dst_stages = RHIPipelineStageFlagBits::kAll,
            RHIGPUAccessFlags src_access = RHIGPUAccessFlagBits::kAll,
            RHIGPUAccessFlags dst_access = RHIGPUAccessFlagBits::kAll
    ) {
        AddCommand(AllocateCommand<RHICommandMemoryBarrier>(src_stages, dst_stages, src_access, dst_access));
    }

    FORCEINLINE void BufferBarrier (
            RHIBufferSpan buffer,
            RHIPipelineStageFlags src_stages, RHIPipelineStageFlags dst_stages,
            RHIGPUAccessFlags src_access, RHIGPUAccessFlags dst_access
    ) {
        auto * desc = Allocate<RHIBufferSpan[]>(1);
        desc[0] = buffer;
        auto src_stages_ptr = Allocate<RHIPipelineStageFlags>();
        src_stages_ptr[0] = src_stages;
        auto dst_stages_ptr = Allocate<RHIPipelineStageFlags>();
        dst_stages_ptr[0] = dst_stages;
        auto src_access_ptr = Allocate<RHIGPUAccessFlags>();
        src_access_ptr[0] = src_access;
        auto dst_access_ptr = Allocate<RHIGPUAccessFlags>();
        dst_access_ptr[0] = dst_access;
        AddCommand(AllocateCommand<RHICommandBufferBarrier>(1, desc, src_stages_ptr, dst_stages_ptr, src_access_ptr, dst_access_ptr));
    }

    FORCEINLINE void BufferBarriers (
            uint32_t buffer_count, RHIBufferSpan * buffers,
            RHIPipelineStageFlags * src_stages, RHIPipelineStageFlags * dst_stages,
            RHIGPUAccessFlags * src_accesses, RHIGPUAccessFlags * dst_accesses
    ) {
        AddCommand(AllocateCommand<RHICommandBufferBarrier>(buffer_count, buffers, src_stages, dst_stages, src_accesses, dst_accesses));
    }
};

// The first command queue takes care of graphics commands.
class RHICommandQueueGraphics : public RHICommandQueueCopy {
protected:
    FORCEINLINE RHICommandQueueGraphics(): RHICommandQueueCopy() {
        queue_type_ = RHICommandQueueType::kGraphics;
    }
public:
    friend class RHI;
    // For uint textures, use std::bit_cast<float> to convert uint values to float clear values
    FORCEINLINE void ClearTexture (RHITexture * texture, std::array<float, 4> clear_value = {0, 0, 0, 1},
                                   uint32_t mip_level = 0, uint32_t base_layer = 0, uint32_t layer_count = 1) {
        AddCommand(AllocateCommand<RHICommandClearTexture>(texture, clear_value, mip_level, base_layer, layer_count));
    }
    FORCEINLINE void ClearBuffer (RHIBufferSpan buffer, uint32_t clear_value = 0) {
        AddCommand(AllocateCommand<RHICommandClearBuffer>(buffer, clear_value));
    }

    FORCEINLINE void CopyTexture (RHITexture * src, RHITexture * dst,
                             int src_x = 0, int src_y = 0, int src_z = 0,
                             int dst_x = 0, int dst_y = 0, int dst_z = 0,
                             uint32_t width = 0, uint32_t height = 0, uint32_t depth = 1, // 0 means full size
                             uint32_t src_mip = 0, uint32_t dst_mip = 0,
                             uint32_t src_base_layer = 0, uint32_t src_layer_count = 1,
                             uint32_t dst_base_layer = 0, uint32_t dst_layer_count = 1) {
        AddCommand(AllocateCommand<RHICommandCopyTexture>(
                src, dst,
                src_x, src_y, src_z,
                dst_x, dst_y, dst_z,
                width, height, depth,
                src_mip, dst_mip,
                src_base_layer, src_layer_count,
                dst_base_layer, dst_layer_count));
    }

    FORCEINLINE void BlitTexture (RHITexture * src, RHITexture * dst,
                             int src_x, int src_y, int src_z,
                             int src_end_x, int src_end_y, int src_end_z, // Exclusive
                             int dst_x, int dst_y, int dst_z,
                             int dst_end_x, int dst_end_y, int dst_end_z, // Exclusive
                             uint32_t src_mip = 0, uint32_t dst_mip = 0,
                             uint32_t src_base_layer = 0, uint32_t src_layer_count = 1,
                             uint32_t dst_base_layer = 0, uint32_t dst_layer_count = 1,
                             RHISamplerFilterType filter = RHISamplerFilterType::kLinear) {
        AddCommand(AllocateCommand<RHICommandBlitTexture>(
                src, dst,
                src_x, src_y, src_z,
                src_end_x, src_end_y, src_end_z,
                dst_x, dst_y, dst_z,
                dst_end_x, dst_end_y, dst_end_z,
                src_mip, dst_mip,
                src_base_layer, src_layer_count,
                dst_base_layer, dst_layer_count,
                filter));
    }

    // Unspecified src_image_width and src_image_height assumes that the texels are tightly packed
    // in the buffer
    // Unspecified dst_tex_width, dst_tex_height, dst_tex_depth is the same as the texture's dimensions
    FORCEINLINE void CopyBufferToTexture (RHIBufferSpan buffer, RHITexture * texture,
                                    uint32_t mip_level = 0, uint32_t base_layer = 0, uint32_t layer_count = 1,
                                    uint32_t src_tex_width = 0, uint32_t src_tex_height = 0,
                                    int dst_tex_x = 0, int dst_tex_y = 0, int dst_tex_z = 0,
                                    uint32_t dst_tex_width = 0, uint32_t dst_tex_height = 0, uint32_t dst_tex_depth = 0) {
        AddCommand(AllocateCommand<RHICommandCopyBufferToTexture>(
                buffer, texture, mip_level, base_layer, layer_count,
                src_tex_width, src_tex_height,
                dst_tex_x, dst_tex_y, dst_tex_z,
                dst_tex_width, dst_tex_height, dst_tex_depth));
    }
    // Unspecified src_image_width and src_image_height assumes that the texels are tightly packed
    // in the buffer
    // Unspecified src_tex_width, src_tex_height, src_tex_depth is the same as the texture's dimensions
    FORCEINLINE void CopyTextureToBuffer (RHITexture * texture, RHIBuffer * buffer, size_t buffer_offset = 0,
                                    uint32_t mip_level = 0, uint32_t base_layer = 0, uint32_t layer_count = 1,
                                    uint32_t dst_tex_width = 0, uint32_t dst_tex_height = 0,
                                    int src_tex_x = 0, int src_tex_y = 0, int src_tex_z = 0,
                                    uint32_t src_tex_width = 0, uint32_t src_tex_height = 0, uint32_t src_tex_depth = 0) {
        AddCommand(AllocateCommand<RHICommandCopyTextureToBuffer>(
                texture, buffer, buffer_offset,
                mip_level, base_layer, layer_count,
                dst_tex_width, dst_tex_height,
                src_tex_x, src_tex_y, src_tex_z,
                src_tex_width, src_tex_height, src_tex_depth));
    }
    FORCEINLINE void UpdateDrawState (const RHIDrawStateDesc & draw_state) {
        AddCommand(AllocateCommand<RHICommandUpdateDrawState>(draw_state));
    }

    FORCEINLINE void BeginRendering () {
        AddCommand(AllocateCommand<RHICommandBeginRendering>());
    }
    FORCEINLINE void EndRendering () {
        AddCommand(AllocateCommand<RHICommandEndRendering>());
    }

    FORCEINLINE void Draw (uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex = 0, uint32_t first_instance = 0) {
        AddCommand(AllocateCommand<RHICommandDraw>(vertex_count, instance_count, first_vertex, first_instance));
    }
    FORCEINLINE void DrawIndexed (RHIBufferSpan index_buffer, uint32_t index_count,
                                          uint32_t instance_count, uint32_t first_index, int base_vertex_index,
                                          uint32_t first_instance_index, RHIIndexType index_type) {
        AddCommand(AllocateCommand<RHICommandDrawIndexed>(index_buffer, index_count, instance_count, first_index, base_vertex_index, first_instance_index, index_type));
    }
    FORCEINLINE void DrawIndirect (RHIBufferSpan commands, uint32_t count = 1) {
        AddCommand(AllocateCommand<RHICommandDrawIndirect>(commands, count));
    }
    FORCEINLINE void DrawIndexedIndirect (RHIBufferSpan index_buffer, RHIBufferSpan commands, uint32_t count = 1, RHIIndexType type = RHIIndexType::kUint32) {
        AddCommand(AllocateCommand<RHICommandDrawIndexedIndirect>(index_buffer, commands, count, type));
    }
    FORCEINLINE void DrawIndexedIndirectCount (RHIBufferSpan index_buffer, RHIBufferSpan commands,
        RHIBufferSpan count_buffer, uint32_t max_count, RHIIndexType type = RHIIndexType::kUint32) {
        AddCommand(AllocateCommand<RHICommandDrawIndexedIndirect>(index_buffer, commands, count_buffer, max_count, type));
    }
    FORCEINLINE void SetScissor (int x, int y, uint32_t width, uint32_t height) {
        AddCommand(AllocateCommand<RHICommandSetScissor>(x, y, width, height));
    }
    FORCEINLINE void SetViewport (float x, float y, float width, float height, float min_depth = 0.f, float max_depth = 1.f) {
        AddCommand(AllocateCommand<RHICommandSetViewport>(x, y, width, height, min_depth, max_depth));
    }
    FORCEINLINE void SetCullMode (RHICullModeType cull_mode) {
        AddCommand(AllocateCommand<RHICommandSetCullMode>(cull_mode));
    }

    FORCEINLINE void Dispatch (uint32_t group_count_x, uint32_t group_count_y, uint32_t group_count_z) {
        AddCommand(AllocateCommand<RHICommandDispatch>(group_count_x, group_count_y, group_count_z));
    }
    FORCEINLINE void DispatchIndirect (RHIBuffer * dispatch_command_buffer, uint32_t offset) {
        AddCommand(AllocateCommand<RHICommandDispatchIndirect>(dispatch_command_buffer, offset));
    }
    // Create a single signature parameter table. This is a batch-of-1 shortcut around the batch
    // command below (mirrors BufferBarrier vs BufferBarriers). Signature unchanged for callers.
    FORCEINLINE void CreateSignatureParameterTable(
        uint32_t table_id,
        RHIPipelineRootSignature * root_signature,
        RHIBindPipelineParametersDesc desc) {
        auto * entry = Allocate<RHISignatureParameterTableCreateInfo[]>(1);
        entry[0] = { root_signature, desc };
        CreateSignatureParameterTables(table_id, 1, entry);
    }
    // Batch-create `count` signature parameter tables with contiguous ids
    // [base_table_id, base_table_id + count). `tables` points to frame-local storage the caller
    // allocated via the command buffer and must remain valid until the command executes.
    FORCEINLINE void CreateSignatureParameterTables(
        uint32_t base_table_id, uint32_t count, RHISignatureParameterTableCreateInfo * tables) {
        for (uint32_t i = 0; i < count; ++i) {
            auto & resources = signature_parameter_table_resources_[base_table_id + i];
            resources.clear();
            RHIAppendSignatureParameterTableResources(resources, tables[i]);
        }
        AddCommand(AllocateCommand<RHICommandCreateSignatureParameterTables>(base_table_id, count, tables));
    }
    FORCEINLINE void BindSignatureParameterTable(uint32_t table_id, RHIBindPointType point) {
        std::vector<RHIResource *> table_resources;
        if (auto iterator = signature_parameter_table_resources_.find(table_id);
            iterator != signature_parameter_table_resources_.end()) {
            table_resources = iterator->second;
        }
        AddCommand(AllocateCommand<RHICommandBindSignatureParameterTable>(
            table_id, point, std::move(table_resources)));
    }

    // Push a block of push constant data to the pipeline currently bound on the given bind point.
    // BindPipeline must be called for that bind point before the dispatch/draw that consumes it.
    // @param data push constant bytes. A copy is made into frame-local memory, so the caller may pass a stack struct.
    // @param point which bind point (graphics/compute/ray tracing) the pipeline is bound on.
    // @param stages which shader stages receive the data. Narrow this to the stages that actually
    //               read the push constant (e.g. kCompute for a compute pipeline) to avoid pushing
    //               to unused stages. Must be a subset of the pipeline layout's push constant range.
    FORCEINLINE void PushConstants(std::span<std::byte> data, RHIBindPointType point,
                                   RHIShaderFrequencyFlags stages = RHIShaderFrequencyFlagBits::kAll) {
        if (data.empty()) return;
        auto * copy = static_cast<std::byte*>(AllocateRaw(data.size()));
        memcpy(copy, data.data(), data.size());
        AddCommand(AllocateCommand<RHICommandPushConstants>(
            std::span<std::byte>(copy, data.size()), point, stages));
    }

    FORCEINLINE void BindVertexBuffer (uint32_t binding, RHIBufferSpan buffer) {
        // TODO switch to batched binding (bind vertex buffers)
        AddCommand(AllocateCommand<RHICommandBindVertexBuffer>(binding, buffer));
    }

    FORCEINLINE void TextureBarrier (
            RHITexture * texture, RHITextureLayoutType layout,
            RHIPipelineStageFlags src_stages, RHIPipelineStageFlags dst_stages,
            RHIGPUAccessFlags src_access, RHIGPUAccessFlags dst_access
    ) {
        auto * layouts_ptr = Allocate<RHITextureLayoutType>();
        layouts_ptr[0] = layout;
        auto src_stages_ptr = Allocate<RHIPipelineStageFlags>();
        src_stages_ptr[0] = src_stages;
        auto dst_stages_ptr = Allocate<RHIPipelineStageFlags>();
        dst_stages_ptr[0] = dst_stages;
        auto src_access_ptr = Allocate<RHIGPUAccessFlags>();
        src_access_ptr[0] = src_access;
        auto dst_access_ptr = Allocate<RHIGPUAccessFlags>();
        dst_access_ptr[0] = dst_access;
        auto * texture_ptr = Allocate<RHITexture*>();
        texture_ptr[0] = texture;
        AddCommand(AllocateCommand<RHICommandTextureBarrier>(1, texture_ptr, layouts_ptr, src_stages_ptr, dst_stages_ptr, src_access_ptr, dst_access_ptr));
    }

    FORCEINLINE void TextureBarriers (
        uint32_t texture_count, RHITexture ** textures, RHITextureLayoutType * layouts,
        RHIPipelineStageFlags * src_stages, RHIPipelineStageFlags * dst_stages,
        RHIGPUAccessFlags * src_accesses, RHIGPUAccessFlags * dst_accesses
    ) {
        AddCommand(AllocateCommand<RHICommandTextureBarrier>(texture_count, textures, layouts, src_stages, dst_stages, src_accesses, dst_accesses));
    }

    FORCEINLINE void Barriers (
            uint32_t texture_count, RHITexture ** textures, RHITextureLayoutType * layouts,
            RHIPipelineStageFlags * tex_src_stages, RHIPipelineStageFlags * tex_dst_stages,
            RHIGPUAccessFlags * tex_src_accesses, RHIGPUAccessFlags * tex_dst_accesses,
            uint32_t buffer_count, RHIBufferSpan * buffers,
            RHIPipelineStageFlags * buf_src_stages, RHIPipelineStageFlags * buf_dst_stages,
            RHIGPUAccessFlags * buf_src_accesses, RHIGPUAccessFlags * buf_dst_accesses
    ) {
        AddCommand(AllocateCommand<RHICommandBarriers>(
            texture_count, textures, layouts, tex_src_stages, tex_dst_stages, tex_src_accesses, tex_dst_accesses,
            buffer_count, buffers, buf_src_stages, buf_dst_stages, buf_src_accesses, buf_dst_accesses
        ));
    }

    FORCEINLINE void AccelerationStructureBarrier (
            RHIAccelerationStructure * acceleration_structure,
            RHIPipelineStageFlags src_stages, RHIPipelineStageFlags dst_stages,
            RHIGPUAccessFlags src_access, RHIGPUAccessFlags dst_access
    ) {
        auto * desc = Allocate<RHIAccelerationStructure*>();
        desc[0] = acceleration_structure;
        auto src_stages_ptr = Allocate<RHIPipelineStageFlags>();
        src_stages_ptr[0] = src_stages;
        auto dst_stages_ptr = Allocate<RHIPipelineStageFlags>();
        dst_stages_ptr[0] = dst_stages;
        auto src_access_ptr = Allocate<RHIGPUAccessFlags>();
        src_access_ptr[0] = src_access;
        auto dst_access_ptr = Allocate<RHIGPUAccessFlags>();
        dst_access_ptr[0] = dst_access;
        AddCommand(AllocateCommand<RHICommandAccelerationStructureBarrier>(1, desc, src_stages_ptr, dst_stages_ptr, src_access_ptr, dst_access_ptr));
    }

    FORCEINLINE void AccelerationStructureBarriers (
            uint32_t acceleration_structure_count, RHIAccelerationStructure ** acceleration_structures,
            RHIPipelineStageFlags * src_stages, RHIPipelineStageFlags * dst_stages,
            RHIGPUAccessFlags * src_accesses, RHIGPUAccessFlags * dst_accesses
    ) {
        AddCommand(AllocateCommand<RHICommandAccelerationStructureBarrier>(acceleration_structure_count, acceleration_structures, src_stages, dst_stages, src_accesses, dst_accesses));
    }

    // Insert a layout/access barrier over a Partitioned TLAS backing buffer.
    // Use after BuildPartitionedTLAS (WRITE) and before the RT passes that trace
    // against it (READ) to avoid a full WaitForIdle — mirrors the KHR-TLAS
    // AccelerationStructureBarrier usage.
    FORCEINLINE void PartitionedTLASBarrier (
            RHIPartitionedTLAS * ptlas,
            RHIPipelineStageFlags src_stages, RHIPipelineStageFlags dst_stages,
            RHIGPUAccessFlags src_access, RHIGPUAccessFlags dst_access
    ) {
        auto * desc = Allocate<RHIPartitionedTLAS*>();
        desc[0] = ptlas;
        auto src_stages_ptr = Allocate<RHIPipelineStageFlags>();
        src_stages_ptr[0] = src_stages;
        auto dst_stages_ptr = Allocate<RHIPipelineStageFlags>();
        dst_stages_ptr[0] = dst_stages;
        auto src_access_ptr = Allocate<RHIGPUAccessFlags>();
        src_access_ptr[0] = src_access;
        auto dst_access_ptr = Allocate<RHIGPUAccessFlags>();
        dst_access_ptr[0] = dst_access;
        AddCommand(AllocateCommand<RHICommandPartitionedTLASBarrier>(1, desc, src_stages_ptr, dst_stages_ptr, src_access_ptr, dst_access_ptr));
    }
    FORCEINLINE void PartitionedTLASBarriers (
            uint32_t ptlas_count, RHIPartitionedTLAS ** ptlas,
            RHIPipelineStageFlags * src_stages, RHIPipelineStageFlags * dst_stages,
            RHIGPUAccessFlags * src_accesses, RHIGPUAccessFlags * dst_accesses
    ) {
        AddCommand(AllocateCommand<RHICommandPartitionedTLASBarrier>(ptlas_count, ptlas, src_stages, dst_stages, src_accesses, dst_accesses));
    }

    FORCEINLINE void BindPipeline(RHIGraphicsPipeline * pipeline, RHIPipelineRootSignature * root_signature) {
        AddCommand(AllocateCommand<RHICommandBindGraphicsPipeline>(pipeline, root_signature));
    }
    FORCEINLINE void BindPipeline(RHIComputePipeline * pipeline, RHIPipelineRootSignature * root_signature) {
        AddCommand(AllocateCommand<RHICommandBindComputePipeline>(pipeline, root_signature));
    }
    FORCEINLINE void BindPipeline(RHIRayTracingPipeline * pipeline, RHIPipelineRootSignature * root_signature) {
        AddCommand(AllocateCommand<RHICommandBindRayTracingPipeline>(pipeline, root_signature));
    }

    // Ray tracing commands
    FORCEINLINE void BuildAccelerationStructure(
        const RHIAccelerationStructureBuildGeometryInfo& build_info,
        RHIBufferSpan scratch_buffer) {
        AddCommand(AllocateCommand<RHICommandBuildAccelerationStructure>(build_info, scratch_buffer));
    }

    FORCEINLINE void QueryAccelerationStructureSerializationSizes(
        RHIAccelerationStructureSerializationQuery * query,
        std::span<RHIAccelerationStructure * const> acceleration_structures,
        RHIBufferSpan destination) {
        const auto count = static_cast<uint32_t>(acceleration_structures.size());
        assert(query && query->GetCount() == count && destination.offset % sizeof(uint64_t) == 0
            && destination.size >= count * sizeof(uint64_t));
        auto * structures = Allocate<RHIAccelerationStructure * []>(count);
        std::ranges::copy(acceleration_structures, structures);
        AddCommand(AllocateCommand<RHICommandQueryAccelerationStructureSerializationSizes>(
            query, count, structures, destination));
    }

    FORCEINLINE void SerializeAccelerationStructures(
        std::span<RHIAccelerationStructure * const> acceleration_structures,
        std::span<const RHIBufferSpan> destinations) {
        const auto count = static_cast<uint32_t>(acceleration_structures.size());
        assert(count == destinations.size());
        auto * structures = Allocate<RHIAccelerationStructure * []>(count);
        auto * spans = Allocate<RHIBufferSpan[]>(count);
        std::ranges::copy(acceleration_structures, structures);
        std::ranges::copy(destinations, spans);
        for (uint32_t i = 0; i < count; ++i) {
            assert(((spans[i].buffer->GetDeviceAddress() + spans[i].offset) & 255u) == 0);
        }
        AddCommand(AllocateCommand<RHICommandSerializeAccelerationStructures>(count, structures, spans));
    }

    FORCEINLINE void DeserializeAccelerationStructures(
        std::span<RHIAccelerationStructure * const> acceleration_structures,
        std::span<const RHIBufferSpan> sources) {
        const auto count = static_cast<uint32_t>(acceleration_structures.size());
        assert(count == sources.size());
        auto * structures = Allocate<RHIAccelerationStructure * []>(count);
        auto * spans = Allocate<RHIBufferSpan[]>(count);
        std::ranges::copy(acceleration_structures, structures);
        std::ranges::copy(sources, spans);
        for (uint32_t i = 0; i < count; ++i) {
            assert(((spans[i].buffer->GetDeviceAddress() + spans[i].offset) & 255u) == 0);
        }
        AddCommand(AllocateCommand<RHICommandDeserializeAccelerationStructures>(count, structures, spans));
    }

    // Build or update a Partitioned TLAS. Each op references already-uploaded device
    // data (arg_data = device address). The backend writes translated indirect commands
    // into indirect_commands_buffer and the op count into indirect_commands_count_buffer
    // (both device buffers, provided by the caller) via vkCmdUpdateBuffer.
    FORCEINLINE void BuildPartitionedTLAS(
        RHIPartitionedTLAS* dst_ptlas,
        RHIPartitionedTLAS* src_ptlas,
        RHIBufferSpan scratch_buffer,
        std::span<const RHIPartitionedTLASBuildOp> ops,
        RHIBufferSpan indirect_commands_buffer,
        RHIBufferSpan indirect_commands_count_buffer,
        const RHIPartitionedTLASInstancesInput& input) {
        AddCommand(AllocateCommand<RHICommandBuildPartitionedTLAS>(
            dst_ptlas, src_ptlas, scratch_buffer, ops,
            indirect_commands_buffer, indirect_commands_count_buffer, input));
    }

    FORCEINLINE void BindShaderBindingTable(
        RHIBufferSpan raygen_sbt,
        RHIBufferSpan miss_sbt = {},
        RHIBufferSpan hit_sbt = {},
        RHIBufferSpan callable_sbt = {}) {
        AddCommand(AllocateCommand<RHICommandBindShaderBindingTable>(raygen_sbt, miss_sbt, hit_sbt, callable_sbt));
    }

    FORCEINLINE void DispatchRays(uint32_t width, uint32_t height, uint32_t depth = 1) {
        AddCommand(AllocateCommand<RHICommandDispatchRays>(width, height, depth));
    }

    FORCEINLINE void DispatchRaysIndirect(RHIBufferSpan raygen, RHIBufferSpan miss, uint64_t miss_stride, RHIBufferSpan hit, uint64_t hit_stride, RHIBufferSpan indirect_buffer) {
        AddCommand(AllocateCommand<RHICommandDispatchRaysIndirect>(raygen, miss, miss_stride, hit, hit_stride, indirect_buffer));
    }

    FORCEINLINE void DispatchRaysIndirect2(RHIBufferSpan indirect_buffer) {
        AddCommand(AllocateCommand<RHICommandDispatchRaysIndirect2>(indirect_buffer));
    }

    FORCEINLINE void BeginDebugMarker(
        [[maybe_unused]] const char* marker_name,
        [[maybe_unused]] const std::array<float, 4>& color = {1.0f, 1.0f, 1.0f, 1.0f}) {
#if MI_ENABLE_RHI_OBJECT_NAMING
        auto len = strlen(marker_name);
        auto name_copy = Allocate<char[]>(len + 1);
        memcpy(name_copy, marker_name, len + 1);
        AddCommand(AllocateCommand<RHICommandDebugMarkerBegin>(name_copy, color));
#endif
    }

    FORCEINLINE void EndDebugMarker() {
#if MI_ENABLE_RHI_OBJECT_NAMING
        AddCommand(AllocateCommand<RHICommandDebugMarkerEnd>());
#endif
    }

    FORCEINLINE void InsertDebugMarker(
        [[maybe_unused]] const char* marker_name,
        [[maybe_unused]] const std::array<float, 4>& color = {1.0f, 1.0f, 1.0f, 1.0f}) {
#if MI_ENABLE_RHI_OBJECT_NAMING
        auto len = strlen(marker_name);
        auto name_copy = Allocate<char[]>(len + 1);
        memcpy(name_copy, marker_name, len + 1);
        AddCommand(AllocateCommand<RHICommandDebugMarkerInsert>(name_copy, color));
#endif
    }

    // Insert a GPU timestamp at the specified pipeline stages. Default is all commands.
    FORCEINLINE void InsertTimestamp(RHITimestamp* timestamp,
                                     RHIPipelineStageFlagBits stage = RHIPipelineStageFlagBits::kAll) {
        AddCommand(AllocateCommand<RHICommandInsertTimestamp>(timestamp, stage));
    }

};

// Transfer queues expose buffer copies and synchronization only. When no
// dedicated family exists, this role shares the graphics submission context.
class RHICommandQueueTransfer : public RHICommandQueueCopy {
protected:
    FORCEINLINE RHICommandQueueTransfer(): RHICommandQueueCopy() {
        queue_type_ = RHICommandQueueType::kTransfer;
    }
private:
    using RHICommandQueueBase::FrameEnd;
public:
    friend class RHI;
};

class RHIScopedDebugMarker {
public:
    RHIScopedDebugMarker(RHICommandQueueGraphics& queue, const char* marker_name,
                         const std::array<float, 4>& color = {1.0f, 1.0f, 1.0f, 1.0f})
            : queue_(queue) {
        queue_.BeginDebugMarker(marker_name, color);
    }

    ~RHIScopedDebugMarker() {
        queue_.EndDebugMarker();
    }

private:
    RHICommandQueueGraphics& queue_;
};

#ifdef RHI_ENABLE_DEBUG_MARKERS

#define RHI_BEGIN_DEBUG_MARKER(queue, name) queue.BeginDebugMarker(name)
#define RHI_END_DEBUG_MARKER(queue) queue.EndDebugMarker()
#define RHI_INSERT_DEBUG_MARKER(queue, name) queue.InsertDebugMarker(name)
#define RHI_SCOPED_DEBUG_MARKER(queue, name) RHIScopedDebugMarker _scoped_marker_##__LINE__(queue, name)
#define RHI_SCOPED_DEBUG_MARKER_COLOR(queue, name, color) RHIScopedDebugMarker _scoped_marker_##__LINE__(queue, name, color)

#else

#define RHI_BEGIN_DEBUG_MARKER(queue, name)
#define RHI_END_DEBUG_MARKER(queue)
#define RHI_INSERT_DEBUG_MARKER(queue, name)
#define RHI_SCOPED_DEBUG_MARKER(queue, name)
#define RHI_SCOPED_DEBUG_MARKER_COLOR(queue, name, color)

#endif

MI_NAMESPACE_END

#endif //MIRENDERERDEV_RHI_CMD_H
