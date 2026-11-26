/*
 * Created: 2026/11/21
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_ASYNC_STREAMER_H
#define MI_ASYNC_STREAMER_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <core/base.h>
#include <core/refcounted.h>
#include <rhi/rhi_desc.h>

MI_NAMESPACE_BEGIN

struct AsyncUploadDesc {
    RHIBufferSpan dst;
    std::span<const std::byte> source;
};

enum class AsyncStreamCachePolicy : uint8_t {
    kCache,
    kNoCache,
};

class AsyncStreamRequest : public RefCounted<> {
public:
    ~AsyncStreamRequest() override;

    // Ready is published by AsyncStreamer::Tick after every slice has completed.
    bool IsReady() const { return ready_; }

    // Keep renderer-side payload allocations alive until the transfer is ready.
    void AddLifetimeGuard(TRef<RefCounted<>> guard) {
        if (!ready_) lifetime_guards_.emplace_back(std::move(guard));
    }

private:
    friend class AsyncStreamer;
    struct State;

    void ReleaseResources();

    std::unique_ptr<State> state_;
    std::vector<TRef<RefCounted<>>> lifetime_guards_;
    bool ready_ {false};
};

struct AsyncStreamerDesc {
    size_t staging_page_size {8 * 1024 * 1024};
    uint32_t staging_page_count {4};
    size_t cpu_cache_capacity {256 * 1024 * 1024};
};

// Render-thread-owned buffer upload service. Source data is copied during TryUpload;
// destination ranges stay stable while the streamer retains their buffers until ready.
// Consumers publish uploaded contents only after their request becomes ready.
class AsyncStreamer : public NonCopyable, public NonMovable {
public:
    AsyncStreamer();
    ~AsyncStreamer();

    void Init(const AsyncStreamerDesc & desc = {});
    void Tick();
    // Submit the open batch and retain its checkpoint. Call before RHI::AdvanceFrame.
    void Flush();

    // Returns null without side effects when the request violates the input contract,
    // exceeds the CPU cache budget, or cannot be staged under kNoCache.
    TRef<AsyncStreamRequest> TryUpload(
        std::span<const AsyncUploadDesc> uploads,
        AsyncStreamCachePolicy cache_policy = AsyncStreamCachePolicy::kCache);

    // Queue occupancy, for diagnostics (render thread).
    size_t GetInFlightBatchCount() const;
    size_t GetCachedRequestCount() const;
    size_t GetFreeStagingPageCount() const;

private:
    struct State;

    size_t GetImmediateCapacity() const;
    bool StageRequest(AsyncStreamRequest & request);
    void SubmitCurrentBatch();
    void PumpCachedRequests();

    std::unique_ptr<State> state_;
};

MI_NAMESPACE_END

#endif // MI_ASYNC_STREAMER_H
