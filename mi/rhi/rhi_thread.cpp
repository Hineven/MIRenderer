/*
 * Created: 2024/7/6
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include <semaphore>
#include "rhi/rhi_thread.h"
#include "rhi/rhi_cmd.h"
#include "rhi/rhi_cmd_exec.h"
#include "rhi/rhi.h"
#include "rhi/rhi_cmd_stats.h"

#include "core/util/debug_prof.h"

MI_NAMESPACE_BEGIN

enum class RHIThreadTaskType {
    kLambda,
    kTranslate,
    kSubmit,
    kFrameEnd,
};

struct RHIThreadTask {
    void * ptr = nullptr;
    struct {
        RHISyncPoint * sync_point = nullptr;
        bool recycle = false;
        RHIQueueCheckpoint checkpoint;
        std::vector<RHIQueueWait> waits;
    } submit;
    struct {
        RHISyncPoint * sync_point = nullptr;
        RHIQueueCheckpoint checkpoint;
    } frame_end;
    std::string name;
    std::function<void()> lambda;
    RHIThreadTaskType type;
    RHICommandQueueBase * queue;
    std::promise<void> promise;
};

// Task queue and relating semaphore
static TLockFreeQueue<RHIThreadTask, LockFreeQueueUserType::kMultiple, LockFreeQueueUserType::kOne> task_queue_ {};
static std::counting_semaphore<> task_queue_sem_ {0};

// The thread
static std::unique_ptr<RHIWorkerThread> rhi_worker_thread_;

std::future<void> EnqueueRHICommandTranslationTask (RHICommandQueueBase * command_buffer, RHICommandBase * command_chain_head) {
    if (MI_BYPASS_RHI_THREAD) {
        assert(IsRenderThread());
        // Do nothing actually
        auto promise = std::promise<void>();
        // Set the promise value to indicate the task is done
        promise.set_value();
        return promise.get_future();
    } else {
        RHIThreadTask task;
        task.type = RHIThreadTaskType::kTranslate;
        task.queue = command_buffer;
        task.ptr = command_chain_head;
        auto future = task.promise.get_future();
        task_queue_.Push(std::move(task));
        task_queue_sem_.release();
        return future;
    }
}

RHIQueueSubmission EnqueueRHICommandBufferSubmitTask (
    RHICommandQueueBase * command_buffer, const RHIQueueSubmitDesc & desc
) {
    assert(IsRenderThread());
    auto * submission_context = RHI::Get().GetCommandExecutor()->GetQueueSubmissionContext(
        command_buffer->GetCommandQueueType());
    mi_assert(submission_context, "Missing submission context for command queue.");
    auto checkpoint = submission_context->ReserveCheckpoint();
    for (const auto & wait : desc.waits) {
        mi_assert(wait.checkpoint.IsValid(), "Invalid queue checkpoint wait.");
        mi_assert(wait.wait_stages != RHIPipelineStageFlagBits::kNone,
            "A checkpoint wait requires at least one destination stage.");
        if (wait.checkpoint.submission_context == submission_context) {
            mi_assert(wait.checkpoint.value < checkpoint.value,
                "A submission cannot wait on itself or a future checkpoint on the same queue.");
        }
    }

    if (MI_BYPASS_RHI_THREAD) {
        RHI::Get().GetCommandExecutor()->RHISubmitCommandBuffer(command_buffer, checkpoint, desc);
        auto promise = std::promise<void>();
        auto future = promise.get_future();
        promise.set_value();
        return {checkpoint, std::move(future)};
    }

    RHIThreadTask task;
    task.type = RHIThreadTaskType::kSubmit;
    task.queue = command_buffer;
    task.submit.sync_point = desc.host_sync_point;
    task.submit.recycle = desc.recycle_resources;
    task.submit.checkpoint = checkpoint;
    task.submit.waits.assign(desc.waits.begin(), desc.waits.end());
    task.name = desc.debug_name;
    auto future = task.promise.get_future();
    task_queue_.Push(std::move(task));
    task_queue_sem_.release();
    return {checkpoint, std::move(future)};
}

RHIQueueSubmission EnqueueRHIFrameEndTask (
    RHICommandQueueBase * command_buffer, RHISyncPoint * sync) {
    assert(IsRenderThread());
    auto * submission_context = RHI::Get().GetCommandExecutor()->GetQueueSubmissionContext(
        command_buffer->GetCommandQueueType());
    auto checkpoint = submission_context->ReserveCheckpoint();
    if (MI_BYPASS_RHI_THREAD) {
        RHI::Get().GetCommandExecutor()->RHIFrameEnd(command_buffer, sync, checkpoint);
        auto promise = std::promise<void>();
        auto future = promise.get_future();
        promise.set_value();
        return {checkpoint, std::move(future)};
    }

    RHIThreadTask task;
    task.type = RHIThreadTaskType::kFrameEnd;
    task.queue = command_buffer;
    task.frame_end.sync_point = sync;
    task.frame_end.checkpoint = checkpoint;
    auto future = task.promise.get_future();
    task_queue_.Push(std::move(task));
    task_queue_sem_.release();
    return {checkpoint, std::move(future)};
}

void EnqueueRHIThreadIdleTask () {
    task_queue_sem_.release();
}

void StartAndRunRHIWorkerThread() {
    rhi_worker_thread_.reset(new RHIWorkerThread());
    RenameThread(L"RHI Thread");
    rhi_worker_thread_->Run();
}

void SignalStopRHIWorkerThreads() {
    if(rhi_worker_thread_) {
        rhi_worker_thread_->SignalStop();
        EnqueueRHIThreadIdleTask();
    }
}

bool IsRHIThreadActive() {
    return rhi_worker_thread_ && rhi_worker_thread_->IsRunning();
}

std::future<bool> EnqueueRHIQueueCheckpointQueryTask(RHIQueueCheckpoint checkpoint) {
    mi_assert(checkpoint.IsValid(), "Cannot query an invalid queue checkpoint.");
    auto promise = std::make_shared<std::promise<bool>>();
    auto future = promise->get_future();
    EnqueueRHIThreadTask([checkpoint, promise]() {
        RHI::Get().GetCommandExecutor()->RHIPollQueueCheckpoint(checkpoint);
        promise->set_value(IsRHIQueueCheckpointComplete(checkpoint));
    });
    return future;
}

std::future<void> EnqueueRHIQueueCheckpointWaitTask(RHIQueueCheckpoint checkpoint) {
    mi_assert(checkpoint.IsValid(), "Cannot wait on an invalid queue checkpoint.");
    return EnqueueRHIThreadTask([checkpoint]() {
        RHI::Get().GetCommandExecutor()->RHIWaitQueueCheckpoint(checkpoint);
    });
}

std::future<void> EnqueueRHIThreadTask(std::function<void()> && task) {
    if (MI_BYPASS_RHI_THREAD) {
        task();
        auto promise = std::promise<void>();
        // Set the promise value to indicate the task is done
        promise.set_value();
        return promise.get_future();
    } else {
        RHIThreadTask rhi_task;
        rhi_task.type = RHIThreadTaskType::kLambda;
        rhi_task.queue = nullptr;
        rhi_task.lambda = std::move(task);
        auto future = rhi_task.promise.get_future();
        task_queue_.Push(std::move(rhi_task));
        task_queue_sem_.release();
        return future;
    }
}

void AdvanceFrame_RHIThread() {
    mi_assert(IsRHIThread() || MI_BYPASS_RHI_THREAD, "AdvanceFrame_RHIThread must be called in RHI thread.");
    rhi_worker_thread_->AdvanceFrame();
}

void RHIWorkerThread::Run() {

    if (MI_BYPASS_RHI_THREAD) {
        MI_LOG(MIInfraLogType::kWarning, "Bypassing RHI thread for debugging purposes. RHI thread exits upon its launch.");
        MI_LOG(MIInfraLogType::kWarning, "Set MI_BYPASS_RHI_THREAD to false to silent this warning.");
        return ;
    }

    if(GetCurrentThreadType() != ThreadType::kUnknown) {
        MI_LOG(MIInfraLogType::kError, "RHI thread is not created by an unknown thread.");
        return ;
    }
    SetCurrentThreadType(ThreadType::kRHIThread);
    InitializePlatformBackgroundThreadContext_Worker();


    static std::atomic<bool> rhi_thread_started {false};
    // Check if the thread has been started
    bool expected = false;
    rhi_thread_started.compare_exchange_strong(expected, true);
    if(expected) {
        MI_LOG(MIInfraLogType::kWarning, "There are more than one started RHI threads. Exiting.");
        return ;    
    }
    is_running_ = true;
    MI_LOG(MIInfraLogType::kInfo, "RHI thread started.");
    while(!stop_signal_) {
        RHIThreadTask task;
        // Wait for at least one task
        task_queue_sem_.acquire();
        // Pop the task from the queue
        if(task_queue_.Pop(task)) {
            if(task.type == RHIThreadTaskType::kTranslate) {
                RHICommandBase *command = static_cast<RHICommandBase *>(task.ptr);
                std::vector<RHIResource *> retained_resources;
                // Collect the complete chain before executing any command. The
                // recording thread acquired the matching references at AddCommand.
                while (command) {
                    command->GetRetainedResources(retained_resources);
                    command = command->next_command_;
                }
                command = static_cast<RHICommandBase *>(task.ptr);
                while (command) {
                    auto * next_command = command->next_command_;
                    command->ExecuteAndDestruct(*task.queue);
                    command = next_command;
                }
                task.queue->OnCommandsTranslated_RHIThread(std::move(retained_resources));
                // Notify the task is finished
                task.promise.set_value();
            } else if(task.type == RHIThreadTaskType::kSubmit) {
                RHIQueueSubmitDesc desc {
                    .waits = task.submit.waits,
                    .host_sync_point = task.submit.sync_point,
                    .debug_name = task.name,
                    .recycle_resources = task.submit.recycle
                };
                RHI::Get().GetCommandExecutor()->RHISubmitCommandBuffer(
                    task.queue, task.submit.checkpoint, desc);
                task.promise.set_value();
            } else if(task.type == RHIThreadTaskType::kLambda) {
                task.lambda();
                task.promise.set_value();
            } else if (task.type == RHIThreadTaskType::kFrameEnd) {
                // Frame end
                RHI::Get().GetCommandExecutor()->RHIFrameEnd(
                    task.queue, task.frame_end.sync_point, task.frame_end.checkpoint);
                // Advance command stats for the frame that just ended.
                RHICmdStats::Get().AdvanceFrame(GetFrameIndexForCurrentThread());
                // Notify the task is finished
                task.promise.set_value();
            } else {
                MI_LOG(MIInfraLogType::kError, "Unknown task type");
            }
        }
    }
    MI_LOG(MIInfraLogType::kInfo, "RHI thread stopping.");
    is_running_ = false;
    // Reset the flag
    rhi_thread_started.store(false);
    DestroyPlatformBackgroundThreadContext_Worker();
    SetCurrentThreadType(ThreadType::kUnknown);
}

RHIWorkerThread::~RHIWorkerThread () {
    stop_signal_ = true;
    task_queue_sem_.release();
    // The thread may be running even after the destructor is called.
    // but we've set the stop signal, so it will exit soon.
}

size_t GetCurrentFrameIndex_RHIThread() {
    return rhi_worker_thread_->GetFrameIndex();
}


MI_NAMESPACE_END

