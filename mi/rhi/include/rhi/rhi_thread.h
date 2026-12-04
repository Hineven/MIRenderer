/*
 * Author:  hineven
 * See LICENSE for licensing.
 * Created: 2024/7/5
 */

#ifndef MI_RHI_THREAD_H
#define MI_RHI_THREAD_H

#include <atomic>
#include <functional>
#include <future>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include "rhi/rhi_common.h"
#include "rhi/rhi_fwd.h"
#include "rhi/rhi_types.h"
#include "core/thr.h"

 MI_NAMESPACE_BEGIN

struct RHIQueueCheckpoint {
    RHIQueueSubmissionContext * submission_context = nullptr;
    uint64_t value = 0;

    FORCEINLINE bool IsValid() const {
        return submission_context != nullptr && value != 0;
    }
};

// A submission context represents one native queue submission sequence. Logical
// queue roles falling back to the same native queue share this object and its timeline.
class RHIQueueSubmissionContext {
public:
    RHIQueueSubmissionContext() = default;
    RHIQueueSubmissionContext(const RHIQueueSubmissionContext &) = delete;
    RHIQueueSubmissionContext & operator=(const RHIQueueSubmissionContext &) = delete;
    virtual ~RHIQueueSubmissionContext() = default;

    // Reserve a value before enqueueing the corresponding RHI submit task so
    // dependent queues can record their waits without blocking on host submission.
    RHIQueueCheckpoint ReserveCheckpoint() {
        assert(IsRenderThread());
        return {this, ++next_reserved_value_};
    }

    FORCEINLINE bool IsComplete(uint64_t value) const {
        return value != 0 && completed_value_.load(std::memory_order_acquire) >= value;
    }

protected:
    FORCEINLINE void PublishCompletedValue(uint64_t value) {
        auto observed = completed_value_.load(std::memory_order_relaxed);
        while (observed < value && !completed_value_.compare_exchange_weak(
            observed, value, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }

private:
    uint64_t next_reserved_value_ = 0;
    std::atomic<uint64_t> completed_value_ {0};
};

struct RHIQueueWait {
    RHIQueueCheckpoint checkpoint;
    RHIPipelineStageFlags wait_stages {RHIPipelineStageFlagBits::kAll};
};

struct RHIQueueSubmitDesc {
    std::span<const RHIQueueWait> waits = {};
    RHISyncPoint * host_sync_point = nullptr;
    std::string debug_name;
    bool recycle_resources = false;
};

struct RHIQueueSubmission {
    RHIQueueCheckpoint checkpoint;
    // Becomes ready after the RHI thread submits the work, not after GPU completion.
    std::future<void> submitted;
};

FORCEINLINE bool IsRHIQueueCheckpointComplete(const RHIQueueCheckpoint & checkpoint) {
    return checkpoint.IsValid() && checkpoint.submission_context->IsComplete(checkpoint.value);
}

// Refresh the context's completed value on the RHI thread and return the result.
std::future<bool> EnqueueRHIQueueCheckpointQueryTask(RHIQueueCheckpoint checkpoint);
// Wait for the timeline value on the RHI thread. The returned future becomes ready
// after the GPU reaches the checkpoint and the completed value has been published.
std::future<void> EnqueueRHIQueueCheckpointWaitTask(RHIQueueCheckpoint checkpoint);

class RHIWorkerThread : public ThreadRunnable {
public:
    void Run () ;
    FORCEINLINE void SignalStop () {
        stop_signal_ = true;
    }
    FORCEINLINE size_t GetFrameIndex () const {
        return frame_index_;
    }
    FORCEINLINE void AdvanceFrame () {
        frame_index_++;
    }
    FORCEINLINE bool IsRunning () const {
        return is_running_;
    }
    ~RHIWorkerThread() ;
protected:
    std::atomic<size_t> frame_index_ {0};
    volatile bool stop_signal_ {false};
    volatile bool is_running_ {false};
};

// Call to transit current thread to RHI worker thread
void StartAndRunRHIWorkerThread ();
// Signals all (currently only one) RHI worker threads to stop
void SignalStopRHIWorkerThreads ();

// If there is an active RHI thread
bool IsRHIThreadActive () ;


// Enqueue a command chain to the RHI threads for translation
// @return a future that will be ready when the translation is completed.
std::future<void> EnqueueRHICommandTranslationTask (RHICommandQueueBase * command_buffer, RHICommandBase * command_chain_head) ;
// Send flushed commands to the RHI thread for translation and submission.
// The checkpoint is reserved synchronously. The submitted future becomes ready
// after host-side submission, while checkpoint queries report GPU completion.
RHIQueueSubmission EnqueueRHICommandBufferSubmitTask (
    RHICommandQueueBase * command_buffer, const RHIQueueSubmitDesc & desc);

// Enqueue a task to the RHI thread for execution.
// @return a future that will be ready when the task is completed on RHI thread.
std::future<void> EnqueueRHIThreadTask (std::function<void()> && task) ;

// Enqueue a task to the RHI thread and deliver its result through the future.
template<typename F>
auto EnqueueRHIThreadResultTask (F && task) -> std::future<std::invoke_result_t<F &>> {
    using T = std::invoke_result_t<F &>;
    auto promise = std::make_shared<std::promise<T>>();
    auto future = promise->get_future();
    EnqueueRHIThreadTask([promise, task = std::forward<F>(task)]() { promise->set_value(task()); });
    return future;
}

// Submit all translated commands, present the back buffer. Called once per frame.
RHIQueueSubmission EnqueueRHIFrameEndTask (
    RHICommandQueueBase * command_buffer, RHISyncPoint * sync);

// Invoke the RHI thread to do 1 loop.
void EnqueueRHIThreadIdleTask ();

// Increment the frame counter kept by the RHI thread.
void AdvanceFrame_RHIThread () ;

// Get the frame index of RHI thread (may lagging behind RHI::Get().FrameIndex(), used by the RHI thread)
size_t GetCurrentFrameIndex_RHIThread () ;

MI_NAMESPACE_END
#endif //MI_RHI_THREAD_H
