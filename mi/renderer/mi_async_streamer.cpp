/*
 * Created: 2026/11/21
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_async_streamer.h>

#include <algorithm>
#include <cstring>
#include <deque>
#include <optional>
#include <vector>

#include <core/thr.h>
#include <rhi/rhi.h>
#include <rhi/rhi_buffer.h>
#include <rhi/rhi_cmd.h>
#include <rhi/rhi_thread.h>

MI_NAMESPACE_BEGIN

struct AsyncStreamRequest::State {
    struct Segment {
        RHIBufferSpan dst;
        TRef<RHIBuffer> dst_owner;
        const std::byte * transient_source {};
        size_t source_offset {};
        size_t staged_size {};
    };

    std::vector<Segment> segments;
    size_t next_segment {};
    std::vector<std::byte> cpu_cache;
    size_t total_size {};
    size_t active_batch_count {};

    bool AllStaged() const { return next_segment == segments.size(); }
    void ReleaseDestinations() {
        for (auto & segment : segments) segment.dst_owner.SafeRelease();
    }
};

AsyncStreamRequest::~AsyncStreamRequest() = default;

void AsyncStreamRequest::ReleaseResources() {
    state_->ReleaseDestinations();
    lifetime_guards_.clear();
}

struct AsyncStreamer::State {
    struct StagingPage {
        TRef<RHIBuffer> buffer;
        std::byte * mapped {};
    };

    struct Batch {
        uint32_t page_index {};
        size_t used_bytes {};
        RHIQueueCheckpoint checkpoint;
        std::vector<RHIBufferCopy> copies;
        std::vector<TRef<AsyncStreamRequest>> requests;
    };

    AsyncStreamerDesc desc;
    bool initialized {};
    std::vector<StagingPage> pages;
    std::deque<uint32_t> free_pages;
    std::optional<Batch> current_batch;
    std::deque<std::unique_ptr<Batch>> in_flight_batches;
    std::deque<TRef<AsyncStreamRequest>> cached_requests;
    size_t cached_bytes {};
};

AsyncStreamer::AsyncStreamer() : state_(std::make_unique<State>()) {}
AsyncStreamer::~AsyncStreamer() {
    if (state_->current_batch) {
        for (auto & request : state_->current_batch->requests)
            request->ReleaseResources();
    }
    for (auto & batch : state_->in_flight_batches) {
        for (auto & request : batch->requests)
            request->ReleaseResources();
    }
    for (auto & request : state_->cached_requests)
        request->ReleaseResources();
}

void AsyncStreamer::Init(const AsyncStreamerDesc & desc) {
    assert(IsRenderThread());
    mi_check(desc.staging_page_size > 0 && desc.staging_page_count > 0,
             "AsyncStreamer requires non-empty staging pages.");
    mi_check(!state_->initialized, "AsyncStreamer initialized twice.");
    state_->desc = desc;
    state_->pages.reserve(desc.staging_page_count);
    for (uint32_t i = 0; i < desc.staging_page_count; ++i) {
        auto buffer = RHI::Get().CreateBuffer(desc.staging_page_size, RHIBufferUsageFlagBits::kStaging);
        buffer->SetName("AsyncStreamerStaging" + std::to_string(i));
        auto * mapped = static_cast<std::byte *>(buffer->Map());
        mi_check(mapped, "Failed to map an AsyncStreamer staging page.");
        state_->pages.push_back({std::move(buffer), mapped});
        state_->free_pages.push_back(i);
    }
    state_->initialized = true;
}

size_t AsyncStreamer::GetImmediateCapacity() const {
    size_t capacity = state_->free_pages.size() * state_->desc.staging_page_size;
    if (state_->current_batch)
        capacity += state_->desc.staging_page_size - state_->current_batch->used_bytes;
    return capacity;
}

bool AsyncStreamer::StageRequest(AsyncStreamRequest & request) {
    auto & request_state = *request.state_;
    bool made_progress = false;
    while (!request_state.AllStaged()) {
        if (!state_->current_batch) {
            if (state_->free_pages.empty()) break;
            State::Batch batch {};
            batch.page_index = state_->free_pages.front();
            state_->free_pages.pop_front();
            state_->current_batch.emplace(std::move(batch));
        }

        auto & batch = *state_->current_batch;
        const size_t page_free = state_->desc.staging_page_size - batch.used_bytes;
        if (page_free == 0) {
            SubmitCurrentBatch();
            continue;
        }

        auto & segment = request_state.segments[request_state.next_segment];
        const size_t slice_size = std::min(page_free, segment.dst.size - segment.staged_size);
        const std::byte * source = request_state.cpu_cache.empty()
            ? segment.transient_source + segment.staged_size
            : request_state.cpu_cache.data() + segment.source_offset + segment.staged_size;
        auto & page = state_->pages[batch.page_index];
        std::memcpy(page.mapped + batch.used_bytes, source, slice_size);

        RHIBufferSpan dst {
            segment.dst.buffer,
            segment.dst.offset + segment.staged_size,
            slice_size
        };
        batch.copies.push_back({page.buffer->GetSpan(batch.used_bytes, slice_size), dst});
        if (std::find(batch.requests.begin(), batch.requests.end(), &request) == batch.requests.end()) {
            batch.requests.emplace_back(&request);
            ++request_state.active_batch_count;
        }

        batch.used_bytes += slice_size;
        segment.staged_size += slice_size;
        made_progress = true;
        if (segment.staged_size == segment.dst.size) {
            segment.transient_source = nullptr;
            ++request_state.next_segment;
        }
        if (batch.used_bytes == state_->desc.staging_page_size)
            SubmitCurrentBatch();
    }
    return made_progress;
}

void AsyncStreamer::SubmitCurrentBatch() {
    mi_assert(state_->current_batch && state_->current_batch->used_bytes > 0,
              "Cannot submit an empty AsyncStreamer batch.");
    auto & transfer = RHI::Get().GetTransferCommandQueue();
    transfer.CopyBuffers(state_->current_batch->copies);
    auto submission = transfer.EnqueueTranslateAndSubmit(RHIQueueSubmitDesc {
        .debug_name = "AsyncStreamer upload",
        .recycle_resources = true
    });
    state_->current_batch->checkpoint = submission.checkpoint;
    state_->in_flight_batches.push_back(
        std::make_unique<State::Batch>(std::move(*state_->current_batch)));
    state_->current_batch.reset();
}

void AsyncStreamer::PumpCachedRequests() {
    while (!state_->cached_requests.empty()) {
        auto & request = *state_->cached_requests.front();
        const bool made_progress = StageRequest(request);
        if (request.state_->AllStaged()) {
            mi_assert(state_->cached_bytes >= request.state_->total_size,
                      "AsyncStreamer CPU cache accounting underflow.");
            state_->cached_bytes -= request.state_->total_size;
            std::vector<std::byte> {}.swap(request.state_->cpu_cache);
            state_->cached_requests.pop_front();
            continue;
        }
        if (!made_progress) break;
    }
}

void AsyncStreamer::Tick() {
    assert(IsRenderThread());
    mi_assert(state_->initialized, "AsyncStreamer is not initialized.");
    while (!state_->in_flight_batches.empty()) {
        auto & batch = *state_->in_flight_batches.front();
        if (!IsRHIQueueCheckpointComplete(batch.checkpoint)) break;
        for (auto & request_ref : batch.requests) {
            auto & request = *request_ref;
            mi_assert(request.state_->active_batch_count > 0,
                      "AsyncStreamer batch completion accounting underflow.");
            if (--request.state_->active_batch_count == 0 && request.state_->AllStaged()) {
                request.ready_ = true;
                request.ReleaseResources();
            }
        }
        state_->free_pages.push_back(batch.page_index);
        state_->in_flight_batches.pop_front();
    }
    PumpCachedRequests();
}

void AsyncStreamer::Flush() {
    assert(IsRenderThread());
    mi_assert(state_->initialized, "AsyncStreamer is not initialized.");
    if (state_->current_batch) SubmitCurrentBatch();
}

size_t AsyncStreamer::GetInFlightBatchCount() const {
    return state_->in_flight_batches.size();
}

size_t AsyncStreamer::GetCachedRequestCount() const {
    return state_->cached_requests.size();
}

size_t AsyncStreamer::GetFreeStagingPageCount() const {
    return state_->free_pages.size();
}

TRef<AsyncStreamRequest> AsyncStreamer::TryUpload(
    std::span<const AsyncUploadDesc> uploads, AsyncStreamCachePolicy cache_policy) {
    assert(IsRenderThread());
    mi_assert(state_->initialized, "AsyncStreamer is not initialized.");
    if (uploads.empty()) return nullptr;

    size_t total_size = 0;
    for (const auto & upload : uploads) {
        const auto & dst = upload.dst;
        const bool valid = dst.buffer && upload.source.data() && dst.size > 0
            && dst.size == upload.source.size()
            && dst.offset <= dst.buffer->GetBufferSize()
            && dst.size <= dst.buffer->GetBufferSize() - dst.offset;
        if (!valid) {
            mi_assert(false, "Invalid AsyncStreamer upload range.");
            return nullptr;
        }
        if (RHI::Get().IsTransferQueueDedicated()
            && dst.buffer->GetDesc().queue_sharing != RHIBufferQueueSharingMode::kConcurrent) {
            mi_assert(false, "AsyncStreamer destinations must use concurrent queue sharing.");
            return nullptr;
        }
        if (upload.source.size() > SIZE_MAX - total_size) return nullptr;
        total_size += upload.source.size();
    }

    const size_t immediate_capacity = GetImmediateCapacity();
    if (total_size > immediate_capacity && cache_policy == AsyncStreamCachePolicy::kNoCache)
        return nullptr;
    if (total_size > immediate_capacity) {
        mi_assert(state_->cached_bytes <= state_->desc.cpu_cache_capacity,
                  "AsyncStreamer CPU cache accounting overflow.");
        if (total_size > state_->desc.cpu_cache_capacity - state_->cached_bytes)
            return nullptr;
    }

    TRef<AsyncStreamRequest> request(new AsyncStreamRequest());
    request->state_ = std::make_unique<AsyncStreamRequest::State>();
    request->state_->total_size = total_size;
    request->state_->segments.reserve(uploads.size());
    size_t source_offset = 0;
    for (const auto & upload : uploads) {
        request->state_->segments.push_back({
            upload.dst, upload.dst.buffer, upload.source.data(), source_offset, 0
        });
        source_offset += upload.source.size();
    }

    if (total_size <= immediate_capacity) {
        StageRequest(*request);
        mi_assert(request->state_->AllStaged(),
                  "AsyncStreamer immediate staging preflight failed.");
        return request;
    }

    request->state_->cpu_cache.resize(total_size);
    for (auto & segment : request->state_->segments) {
        std::memcpy(request->state_->cpu_cache.data() + segment.source_offset,
                    segment.transient_source, segment.dst.size);
        segment.transient_source = nullptr;
    }
    state_->cached_bytes += total_size;
    state_->cached_requests.emplace_back(request);
    PumpCachedRequests();
    return request;
}

MI_NAMESPACE_END
