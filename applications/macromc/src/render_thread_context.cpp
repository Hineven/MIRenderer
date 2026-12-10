/*
 * Created: 2026/06/18
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "render_thread_context.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

#include "core/thr.h"
#include "core/platform.h"
#include "macromc/frame_pacer.h"
#include "rdg/rdg.h"
#include "renderer/mi_buffer_heap.h"
#include "renderer/mi_renderer.h"
#include "renderer/mi_resource_allocator.h"
#include "renderer/mi_scene.h"

MACROMC_NAMESPACE_BEGIN

namespace {

// The frame averages follow a change of the frame time over about this long.
constexpr float kFrameTimingTimeConstant = 0.25f;

float Seconds(std::chrono::steady_clock::time_point begin,
              std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<float>(end - begin).count();
}

// The periods of a resolved graph as GPU sections, longest first. A section
// is the run of passes between two consecutive timestamps.
std::vector<RenderGpuSection> SortGpuSections(const std::vector<mi::RDGTimePeriod> & periods) {
    std::vector<RenderGpuSection> sections;
    sections.reserve(periods.size());
    for (const auto & period : periods) {
        RenderGpuSection section;
        for (const auto & name : period.class_names) section.name += name + "/";
        section.name += period.pass_name;
        section.ms = period.duration * 1000.0f;
        sections.push_back(std::move(section));
    }
    std::sort(sections.begin(), sections.end(),
              [](const RenderGpuSection & a, const RenderGpuSection & b) { return a.ms > b.ms; });
    return sections;
}

} // namespace

RenderThreadContext::~RenderThreadContext() {
    Stop();
}

void RenderThreadContext::Initialize(mi::RHI& rhi, mi::Scene * scene,
                                     std::function<bool()> render_frame_fn,
                                     std::function<bool()> render_suspended_fn,
                                     double suspended_frame_rate_hz, bool bypass) {
    rhi_ = &rhi;
    scene_ = scene;
    render_frame_fn_ = std::move(render_frame_fn);
    render_suspended_fn_ = std::move(render_suspended_fn);
    suspended_frame_rate_hz_ = suspended_frame_rate_hz;
    bypass_ = bypass;
    frame_samples_.resize(kFrameSampleHistory);
    if (rhi_) {
        previous_frame_sync_point_ = rhi_->CreateSyncPoint();
    }
    // The shell registry owns the GigaVoxel assets on the render side. It is
    // driven by command dispatch from ApplyCommand (shell-level commands route
    // here; the view is published separately via PublishView).
    shell_registry_ = std::make_unique<GigaVoxelShellRegistry>(scene);
}

void RenderThreadContext::Start() {
    if (!bypass_ && !running_.load()) {
        stop_requested_.store(false);
        running_.store(true);
        render_thread_ = std::thread([this] { RenderThreadLoop(); });
    }
    // bypass: no thread; TickRender/DrainCommands are called inline by the app.
}

void RenderThreadContext::Stop() {
    if (!running_.load()) return;
    stop_requested_.store(true);
    if (render_thread_.joinable()) render_thread_.join();
    running_.store(false);
}

bool RenderThreadContext::EnqueueCommand(RenderCommand cmd) {
    if (bypass_) {
        // Single-threaded: apply immediately, no queue hop.
        ApplyCommand(cmd);
        return true;
    }
    return command_queue_.Push(std::move(cmd));
}

void RenderThreadContext::DrainCommands() {
    RenderCommand cmd;
    while (command_queue_.Pop(cmd)) {
        ApplyCommand(cmd);
    }

    // Retry each deferred command at most once per frame. New commands above
    // have already cancelled stale versions or commands for destroyed shells.
    const size_t attempts = std::min(deferred_chunk_uploads_.size(), size_t(32));
    for (size_t i = 0; i < attempts; ++i) {
        auto upload = std::move(deferred_chunk_uploads_.front());
        deferred_chunk_uploads_.pop_front();
        if (!shell_registry_->HandleCommand(upload, false)) {
            deferred_chunk_uploads_.push_back(std::move(upload));
        }
    }
}

void RenderThreadContext::PublishView(const RenderCameraSnapshot& view) {
    std::lock_guard<std::mutex> lock(view_mutex_);
    view_ = view;
}

RenderCameraSnapshot RenderThreadContext::GetView() const {
    std::lock_guard<std::mutex> lock(view_mutex_);
    return view_;
}

void RenderThreadContext::PublishEnvironment(const RenderEnvironmentSnapshot& environment) {
    std::lock_guard<std::mutex> lock(view_mutex_);
    environment_ = environment;
}

RenderEnvironmentSnapshot RenderThreadContext::GetEnvironment() const {
    std::lock_guard<std::mutex> lock(view_mutex_);
    return environment_;
}

bool RenderThreadContext::ExecuteOnRenderThread(ThreadCommandQueue::Command command) {
    if (bypass_) {
        if (command) command();
        return true;
    }
    return function_queue_.Push(std::move(command));
}

RenderDebugSnapshot RenderThreadContext::GetDebugSnapshot() const {
    std::lock_guard lock(debug_snapshot_mutex_);
    return debug_snapshot_;
}

std::vector<GigaVoxelLFCRequestEnvelope> RenderThreadContext::ConsumeLFCRequests() {
    std::vector<GigaVoxelLFCRequestEnvelope> result;
    GigaVoxelLFCRequestEnvelope request;
    while (lfc_request_queue_.Pop(request)) result.push_back(std::move(request));
    return result;
}

void RenderThreadContext::PublishLFCRequests() {
    while (!deferred_lfc_requests_.empty()) {
        if (!lfc_request_queue_.Push(std::move(deferred_lfc_requests_.front()))) break;
        deferred_lfc_requests_.pop_front();
    }
    if (!shell_registry_) return;
    std::vector<GigaVoxelLFCRequestEnvelope> requests;
    shell_registry_->ConsumeLFCRequests(requests);
    for (auto & request : requests) {
        if (!lfc_request_queue_.Push(std::move(request))) {
            deferred_lfc_requests_.push_back(std::move(request));
        }
    }
}

void RenderThreadContext::CancelDeferredChunkUpload(ShellId shell, ChunkCoord coord) {
    std::erase_if(deferred_chunk_uploads_, [&](const UploadChunkMeshCmd& cmd) {
        return cmd.shell == shell && cmd.coord == coord;
    });
}

void RenderThreadContext::CancelDeferredShellUploads(ShellId shell) {
    std::erase_if(deferred_chunk_uploads_, [&](const UploadChunkMeshCmd& cmd) {
        return cmd.shell == shell;
    });
}

void RenderThreadContext::ApplyCommand(RenderCommand& cmd) {
    std::visit([this](auto& c) {
        using T = std::decay_t<decltype(c)>;
        if constexpr (std::is_same_v<T, CreateGigaVoxelShellCmd>) {
            CancelDeferredShellUploads(c.shell);
            if (shell_registry_) shell_registry_->HandleCommand(c);
        } else if constexpr (std::is_same_v<T, DestroyGigaVoxelShellCmd>) {
            CancelDeferredShellUploads(c.shell);
            if (shell_registry_) shell_registry_->HandleCommand(c);
        } else if constexpr (std::is_same_v<T, UploadChunkMeshCmd>) {
            CancelDeferredChunkUpload(c.shell, c.coord);
            if (shell_registry_ && !shell_registry_->HandleCommand(c)) {
                deferred_chunk_uploads_.push_back(std::move(c));
            }
        } else if constexpr (std::is_same_v<T, UpdateSubchunkMeshCmd>) {
            if (shell_registry_) shell_registry_->HandleCommand(c);
        } else if constexpr (std::is_same_v<T, DestroyChunkMeshCmd>) {
            CancelDeferredChunkUpload(c.shell, c.coord);
            if (shell_registry_) shell_registry_->HandleCommand(c);
        } else if constexpr (std::is_same_v<T, RegisterLFCNodeCmd>
            || std::is_same_v<T, UploadLFCHostCmd>) {
            if (shell_registry_) shell_registry_->HandleCommand(c);
        }
    }, cmd);
}

void RenderThreadContext::DumpDebugInfo() {
    const RenderCameraSnapshot camera = GetView();
    MI_LOG(mi::MIInfraLogType::kInfo,
           "MacroMC render camera=({:.3f}, {:.3f}, {:.3f}) forward=({:.3f}, {:.3f}, {:.3f}) "
           "deferred_uploads={}",
           camera.position.x, camera.position.y, camera.position.z,
           camera.forward.x, camera.forward.y, camera.forward.z,
           deferred_chunk_uploads_.size());
    if (shell_registry_) shell_registry_->DumpDebugInfo();
    // The two gates of the streaming upload path: open upload sessions and
    // unfinished buffer growths block growth, and unfinished growth blocks
    // new uploads. A backlog of host-only nodes with nothing uploading points
    // here. The per-chunk arrays grow under the same gates; their numbers are
    // the highest allocated element and the capacity, in elements.
    if (auto * alloc = mi::Renderer::Get().GetDeviceAllocator()) {
        size_t vertex_top = 0, vertex_end = 0, index_top = 0, index_end = 0;
        if (auto * heap = mi::GigaVoxel::GetGlobalGeometryHeap()) {
            heap->GetColdUsage(vertex_top, vertex_end, index_top, index_end);
        }
        auto & streamer = mi::Renderer::Get().GetAsyncStreamer();
        const auto array_usage = [alloc](const mi::DeviceUberBufferArrayInterface * array) {
            const uint32_t element_size = array->GetElementSize(0);
            return std::pair{array->GetAllocationLimitElementOffset(),
                             static_cast<uint32_t>(array->GetRHI(0)->GetBufferSize() / element_size)};
        };
        const auto [subchunk_used, subchunk_capacity] =
            array_usage(alloc->GetGigaVoxelChunkNonEmptySubchunkMetadataBuffer());
        const auto [material_used, material_capacity] =
            array_usage(alloc->GetGigaVoxelChunkMaterialBuffer());
        MI_LOG(mi::MIInfraLogType::kInfo,
               "MacroMC streaming gates: upload_sessions={} growth_checkpoints={} "
               "in_flight_batches={} cached_requests={} free_staging_pages={} "
               "cold_vertex={}/{} cold_index={}/{} subchunk_entries={}/{} material_entries={}/{}",
               alloc->GetGigaVoxelStreamingUploadsActive(),
               alloc->GetGigaVoxelGrowthCheckpointCount(),
               streamer.GetInFlightBatchCount(), streamer.GetCachedRequestCount(),
               streamer.GetFreeStagingPageCount(), vertex_top, vertex_end, index_top, index_end,
               subchunk_used, subchunk_capacity, material_used, material_capacity);
    }
    // GPU time per graph section, longest first. One line per pass segment
    // between consecutive timestamps of the last resolved frame.
    const std::vector<RenderGpuSection> sections = SortGpuSections(last_gpu_periods_);
    MI_LOG(mi::MIInfraLogType::kInfo, "MacroMC GPU sections (ms), {} in the last frame:",
           sections.size());
    for (size_t i = 0; i < sections.size() && i < 24; ++i) {
        MI_LOG(mi::MIInfraLogType::kInfo, "  {:8.3f} {}", sections[i].ms, sections[i].name);
    }
}

void RenderThreadContext::TickRender() {
    const auto frame_start = FrameClock::now();
    ++render_tick_;
    function_queue_.Drain();
    mi::Renderer::Get().GetAsyncStreamer().Tick();
    // 1. Apply queued gameplay commands (chunk uploads, shell lifecycle).
    //    Bypass mode drains the same queue on the main thread.
    const auto command_start = FrameClock::now();
    DrainCommands();
    const float command_drain_ms = Seconds(command_start, FrameClock::now()) * 1000.0f;
    if (debug_dump_requested_.exchange(false, std::memory_order_acq_rel)) {
        DumpDebugInfo();
    }

    // 2. Paint. The callback is bound by the app to its RendererView/Renderer.
    const auto callback_start = FrameClock::now();
    const bool scene_rendered = render_frame_fn_ ? render_frame_fn_() : false;
    const float render_callback_ms = Seconds(callback_start, FrameClock::now()) * 1000.0f;
    {
        RenderDebugSnapshot snapshot;
        snapshot.deferred_chunk_uploads = static_cast<uint32_t>(deferred_chunk_uploads_.size());
        if (shell_registry_) snapshot.shells = shell_registry_->GetDebugStats();
        mi::Renderer::Get().GetGigaVoxelVCDrawCounts(snapshot.giga_voxel_opaque_draws,
                                                     snapshot.giga_voxel_masked_draws);
        snapshot.auto_exposure = frame_auto_exposure_;
        std::lock_guard lock(debug_snapshot_mutex_);
        debug_snapshot_ = std::move(snapshot);
    }
    PublishLFCRequests();

    // 3. Frame-overlap sync + advance. Mirrors the ViewerApp pattern: wait for
    //    the frame-before-last to finish (host future + GPU fence), then submit
    //    this frame. See THREAD_MODEL.md and viewer_app.cpp.
    if (!rhi_) return;
    // The first frame has no previous frame to wait for and no interval.
    bool timed = false;
    if (first_frame_) {
        first_frame_ = false;
    } else {
        const auto wait_start = FrameClock::now();
        if (previous_frame_future_.valid()) previous_frame_future_.wait();
        const auto submitted = FrameClock::now();
        if (previous_frame_sync_point_) {
            previous_frame_sync_point_->Wait();
            previous_frame_sync_point_->Reset();
        }
        // The frame-overlap waits end at the fence. The profiling readback and
        // the frame bookkeeping below belong to the render thread's own work.
        const auto finished = FrameClock::now();
        if (scene_rendered) {
            NoteFrameTiming(frame_start, wait_start, submitted, finished,
                            previous_tick_rendered_, command_drain_ms, render_callback_ms);
            ResolveFrameProfiling();
        }
        timed = true;
    }
    previous_tick_rendered_ = scene_rendered && timed;
    // Drain delayed frees; must happen between the frame wait and AdvanceFrame.
    if (scene_) scene_->AdvanceFrameForDelayedDestruction();
    if (auto *alloc = mi::Renderer::Get().GetDeviceAllocator())
        alloc->AdvanceFrameForDelayedDestruction();

    mi::Renderer::Get().GetAsyncStreamer().Flush();
    previous_frame_future_ = rhi_->AdvanceFrame(previous_frame_sync_point_.Raw());
}

void RenderThreadContext::RenderThreadLoop() {
    // The render thread marks itself as the render thread (the RHI layer
    // requires this: RenderGraph::Execute / AdvanceFrame / SyncPoint::Wait all
    // assert IsRenderThread()). See mi/rdg/rdg.cpp:108, mi/rhi/vk/vk_resource.cpp.
    mi::SetCurrentThreadType(mi::ThreadType::kRenderThread);
    InitializePlatformBackgroundThreadContext_Worker();

    FramePacer pacer(0.0);
    bool was_suspended = false;
    while (!stop_requested_.load(std::memory_order_relaxed)) {
        const bool suspended = render_suspended_fn_ && render_suspended_fn_();
        if (suspended != was_suspended) {
            pacer.SetTargetHz(suspended ? suspended_frame_rate_hz_ : 0.0);
            was_suspended = suspended;
        }
        pacer.BeginFrame();
        TickRender();
        pacer.EndFrame();
        // Suspended rendering is capped to the display rate; normal rendering
        // remains free-running and is limited only by frame-overlap sync.
    }

    mi::SetCurrentThreadType(mi::ThreadType::kUnknown);
}

void RenderThreadContext::SetFrameProfiling(mi::TRef<mi::RDGProfilingContext> context) {
    // Called while the frame is being recorded, so the current tick is its own.
    frame_profiling_tick_ = render_tick_;
    frame_profiling_ = std::move(context);
}

RenderFrameTiming RenderThreadContext::GetFrameTiming() const {
    std::lock_guard lock(frame_timing_mutex_);
    return frame_timing_;
}

std::vector<RenderFrameSample> RenderThreadContext::GetFrameHistory() const {
    std::lock_guard lock(frame_timing_mutex_);
    std::vector<RenderFrameSample> result;
    result.reserve(frame_sample_count_);
    for (size_t i = 0; i < frame_sample_count_; ++i) {
        result.push_back(frame_samples_[(frame_sample_begin_ + i) % kFrameSampleHistory]);
    }
    return result;
}

std::shared_ptr<const std::vector<RenderGpuSection>> RenderThreadContext::GetGpuSections() const {
    std::lock_guard lock(frame_timing_mutex_);
    return gpu_sections_;
}

void RenderThreadContext::NoteFrameTiming(
    std::chrono::steady_clock::time_point frame_start, std::chrono::steady_clock::time_point wait_start,
    std::chrono::steady_clock::time_point submitted, std::chrono::steady_clock::time_point finished,
    bool previous_tick_rendered, float command_drain_ms, float render_callback_ms) {
    const float interval = previous_tick_rendered
        ? std::chrono::duration<float>(frame_start - last_scene_frame_start_).count() : 0.0f;
    last_scene_frame_start_ = frame_start;
    const float work = Seconds(frame_start, wait_start);
    const float rhi_wait = Seconds(wait_start, submitted);
    const float gpu_wait = Seconds(submitted, finished);
    const uint64_t tick = render_tick_;
    std::lock_guard lock(frame_timing_mutex_);
    // The weight of a sample follows the time it represents. The first frame
    // takes its parts as they are.
    const float reference = interval > 0.0f ? interval : frame_timing_.frame;
    const float alpha = reference > 0.0f
        ? 1.0f - std::exp(-reference / kFrameTimingTimeConstant) : 1.0f;
    const auto smooth = [alpha](float & value, float sample) { value += (sample - value) * alpha; };
    if (interval > 0.0f) smooth(frame_timing_.frame, interval);
    smooth(frame_timing_.work, work);
    smooth(frame_timing_.submit_wait, rhi_wait);
    smooth(frame_timing_.gpu_wait, gpu_wait);
    // The start-to-start interval that just ended belongs to the previous frame.
    if (interval > 0.0f && frame_sample_count_ > 0) {
        RenderFrameSample & previous =
            frame_samples_[(frame_sample_begin_ + frame_sample_count_ - 1) % kFrameSampleHistory];
        if (previous.index + 1 == tick) previous.frame_ms = interval * 1000.0f;
    }
    // Keep every rendered scene frame. Its start-to-start interval is known only
    // once the next frame starts, so the busy time stands in until then, which is
    // also the frame time of an isolated frame after a pause.
    const float sample_frame = work + rhi_wait + gpu_wait;
    if (frame_sample_count_ == kFrameSampleHistory) {
        frame_sample_begin_ = (frame_sample_begin_ + 1) % kFrameSampleHistory;
        --frame_sample_count_;
    }
    RenderFrameSample & sample =
        frame_samples_[(frame_sample_begin_ + frame_sample_count_) % kFrameSampleHistory];
    ++frame_sample_count_;
    sample = RenderFrameSample{tick, sample_frame * 1000.0f, work * 1000.0f, rhi_wait * 1000.0f,
                               gpu_wait * 1000.0f, -1.0f};
    sample.command_drain_ms = command_drain_ms;
    sample.render_callback_ms = render_callback_ms;
    sample.renderer_cpu = frame_renderer_cpu_;
}

void RenderThreadContext::NoteSampleGpuTime(uint64_t tick, float gpu_ms) {
    // The samples are ordered by tick, so the search stops at the older ones.
    for (size_t i = frame_sample_count_; i > 0; --i) {
        RenderFrameSample & sample =
            frame_samples_[(frame_sample_begin_ + i - 1) % kFrameSampleHistory];
        if (sample.index < tick) break;
        if (sample.index == tick) {
            sample.gpu_ms = gpu_ms;
            break;
        }
    }
}

void RenderThreadContext::ResolveFrameProfiling() {
    // Harvest the query issued last time. It was queued ahead of the frame-end
    // task whose future the frame-overlap wait has already seen, so the RHI
    // thread has run it and the readback does not wait on the host.
    if (pending_profiling_) {
        std::vector<mi::RDGTimePeriod> periods;
        if (!pending_profiling_->FinishResolveTimestamps(periods, *rhi_)) return;
        pending_profiling_.SafeRelease();
        float total = 0.0f;
        for (const auto & period : periods) total += period.duration;
        // Building the sections copies strings, so it stays out of the lock.
        std::vector<RenderGpuSection> sections;
        if (++resolved_frame_count_ % kGpuSectionPeriod == 0) sections = SortGpuSections(periods);
        last_gpu_periods_ = std::move(periods);
        std::lock_guard lock(frame_timing_mutex_);
        const float alpha = frame_timing_.frame > 0.0f
            ? 1.0f - std::exp(-frame_timing_.frame / kFrameTimingTimeConstant) : 1.0f;
        frame_timing_.gpu += (total - frame_timing_.gpu) * alpha;
        NoteSampleGpuTime(pending_profiling_tick_, total * 1000.0f);
        if (!sections.empty()) {
            gpu_sections_ = std::make_shared<const std::vector<RenderGpuSection>>(
                std::move(sections));
        }
    }
    if (!frame_profiling_) return;
    // The GPU finished the frame of `previous_profiling_`: the sync point waited
    // for above is the one its frame ended with. Its query is queued ahead of
    // the frame end about to be submitted, which recycles its query slots.
    if (previous_profiling_) {
        previous_profiling_->BeginResolveTimestamps(*rhi_);
        pending_profiling_tick_ = previous_profiling_tick_;
        pending_profiling_ = std::move(previous_profiling_);
    }
    previous_profiling_tick_ = frame_profiling_tick_;
    previous_profiling_ = std::move(frame_profiling_);
}

MACROMC_NAMESPACE_END
