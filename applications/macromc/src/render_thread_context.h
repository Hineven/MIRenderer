/*
 * Created: 2026/06/18
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_RENDER_THREAD_CONTEXT_H
#define MACROMC_RENDER_THREAD_CONTEXT_H

#include <atomic>
#include <chrono>
#include <deque>
#include <future>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <glm/glm.hpp>

#include "core/thr.h"
#include "core/refcounted.h"
#include "macromc/thread_command_queue.h"
#include "rhi/rhi.h"
#include "render_command.h"
#include "gigavoxel_shell_registry.h"
#include "renderer/mi_renderer_view.h"
#include "renderer/mi_lights.h"

namespace mi {
class RDGProfilingContext;
struct RDGTimePeriod;
}

MACROMC_NAMESPACE_BEGIN

// =============================================================================
// RenderThreadContext — owns the render-thread side of the gameplay/render
// split (THREAD_MODEL.md).
//
// Responsibilities:
//   - Own the SPSC render-command queue (RenderCommandQueue). The gameplay
//     thread is the single producer (EnqueueCommand); the render thread is the
//     single consumer (drained each frame in the render loop).
//   - Own the frame-overlap sync primitives (previous_frame_future_ /
//     previous_frame_sync_point_); the render thread is their sole owner.
//   - Own a render-side view snapshot published by the frame thread
//     (latest-wins, mutex-protected). The render thread paints from it; a slow
//     tick leaves the previous pose in place.
//   - Run the render loop (its own std::thread when not in bypass mode).
//
// Bypass mode (MACROMC_BYPASS_RENDER_THREAD): EnqueueCommand executes the
// command inline on the calling thread, no render thread is spawned, and
// the frame-advance is driven synchronously by the caller via TickRender().
// This collapses the three-thread model back to single-threaded for debugging.
// =============================================================================

// A render-side camera snapshot published from the frame thread.
// RenderFrame reads this copy.
inline constexpr float kDefaultViewFovYDegrees = 60.0f;

struct RenderCameraSnapshot {
    glm::dvec3 position {0.0};
    glm::dvec3 forward  {0.0, 0.0, -1.0};
    glm::dvec3 up       {0.0, 1.0, 0.0};
    double fov_y_rad = glm::radians(static_cast<double>(kDefaultViewFovYDegrees));
    double near_plane = 0.1;
    double far_plane = 1000.0;
};

// Gameplay-owned continuous environment state. The direct light and the sky
// travel together; there is still only one active directional light.
struct RenderEnvironmentSnapshot {
    mi::DirectionalLight directional_light {};
    mi::CelestialEnvironment celestial_environment {};
};

struct RenderAutoExposureDebug {
    bool valid = false;
    float delta_time_seconds = 0.0f;
    float current_exposure = 0.0f;
    float target_exposure = 0.0f;
    float metered_luminance = 0.0f;
    uint64_t last_histogram_frame = UINT64_MAX;
};

struct RenderDebugSnapshot {
    uint32_t deferred_chunk_uploads = 0;
    GigaVoxelShellDebugStats shells {};
    // Subchunk draws of the GigaVoxel raster pass: the opaque ones, and the
    // ones that test an alpha mask.
    uint32_t giga_voxel_opaque_draws = 0;
    uint32_t giga_voxel_masked_draws = 0;
    RenderAutoExposureDebug auto_exposure {};
};

// Frame timing of the render loop, in seconds. Each value is an exponential
// average over the recent frames that rendered the scene.
struct RenderFrameTiming {
    // From the start of one TickRender to the start of the next one.
    float frame = 0.0f;
    // TickRender up to the frame-overlap wait: command dispatch, the render
    // graph and its recording.
    float work = 0.0f;
    // The frame-overlap wait for the RHI thread to finish the previous frame.
    float submit_wait = 0.0f;
    // The frame-overlap wait for the GPU to finish the previous frame.
    float gpu_wait = 0.0f;
    // GPU time from the first to the last timestamp of the frame's graph.
    float gpu = 0.0f;
};

// One scene frame of the render loop, with its own times instead of averages,
// for the frame-time plot of the debug UI. `frame_ms` is the start-to-start
// interval of the frame, which the next frame finalizes; until then, and for an
// isolated frame after a pause, the busy time stands in.
// `gpu_ms` stays negative until the GPU time is resolved after a later
// frame-overlap wait.
struct RenderFrameSample {
    // The render tick that recorded the frame.
    uint64_t index = 0;
    float frame_ms = 0.0f;
    float work_ms = 0.0f;
    float rhi_wait_ms = 0.0f;
    float gpu_wait_ms = 0.0f;
    float gpu_ms = -1.0f;
    float command_drain_ms = 0.0f;
    float render_callback_ms = 0.0f;
    mi::RendererViewCpuProfile renderer_cpu {};
};

// GPU time of the passes between two consecutive timestamps of a frame's
// render graph. `name` is the section path down to the pass.
struct RenderGpuSection {
    std::string name;
    float ms = 0.0f;
};

class RenderThreadContext {
public:
    RenderThreadContext() = default;
    ~RenderThreadContext();

    RenderThreadContext(const RenderThreadContext&) = delete;
    RenderThreadContext& operator=(const RenderThreadContext&) = delete;

    // Set up: create the sync point, install the render-frame callback (called
    // by the render loop to actually paint — the app binds it to its
    // RendererView/Renderer/scene), and create the GigaVoxelShellRegistry bound
    // to the given scene. The callback returns whether it rendered the scene.
    // `bypass` controls whether a real render thread is spawned (false) or
    // commands run inline (true).
    void Initialize(mi::RHI& rhi, mi::Scene * scene,
                    std::function<bool()> render_frame_fn,
                    std::function<bool()> render_suspended_fn,
                    double suspended_frame_rate_hz, bool bypass);

    // Access the shell registry for render-thread diagnostics and upload dispatch.
    GigaVoxelShellRegistry& ShellRegistry() { return *shell_registry_; }

    // Start the render thread (no-op in bypass mode). Call after Initialize.
    void Start();
    // Signal the render thread to stop and join it. Safe to call from main.
    void Stop();

    // --- Producer side (gameplay thread) ---
    // Enqueue a command for the render thread. In bypass mode, executes the
    // command immediately inline (single-threaded). Returns false only if the
    // SPSC ring is full (non-bypass) — the caller should retry next tick;
    // commands must not be dropped (a lost UploadChunkMesh leaks a chunk).
    bool EnqueueCommand(RenderCommand cmd);

    // --- Consumer side (render thread, or main in bypass) ---
    // Drain all queued commands, applying them to the render-side state
    // (chunk uploads, shell lifecycle). Called at the top of each rendered
    // frame. The view is not a command; see PublishView.
    void DrainCommands();

    // --- Frame advance (render thread, or main in bypass) ---
    // Renders one frame via the installed callback, then does the frame-overlap
    // wait + AdvanceFrame. In bypass this is called directly by the app's
    // single-threaded Run loop; otherwise it's called by the render thread loop.
    void TickRender();

    // --- View snapshot (frame thread → render thread) ---
    // Latest-wins: the render thread paints from the most recent pose. Safe to
    // call PublishView from the frame thread while the render thread runs.
    void PublishView(const RenderCameraSnapshot& view);
    RenderCameraSnapshot GetView() const;

    // Gameplay thread → render thread, latest-wins like the camera snapshot.
    void PublishEnvironment(const RenderEnvironmentSnapshot& environment);
    RenderEnvironmentSnapshot GetEnvironment() const;

    bool ExecuteOnRenderThread(ThreadCommandQueue::Command command);
    RenderDebugSnapshot GetDebugSnapshot() const;

    // --- Frame timing ---
    // The timestamps of the frame that was just recorded. Its GPU time is read
    // after the next frame-overlap wait, when the GPU has finished the frame.
    void SetFrameProfiling(mi::TRef<mi::RDGProfilingContext> context);
    void SetFrameCpuProfile(const mi::RendererViewCpuProfile & profile) { frame_renderer_cpu_ = profile; }
    void SetFrameAutoExposure(const RenderAutoExposureDebug & state) { frame_auto_exposure_ = state; }
    RenderFrameTiming GetFrameTiming() const;
    // The newest rendered frames, oldest first. The newest can still miss its
    // GPU time and comes back with it on a later call.
    std::vector<RenderFrameSample> GetFrameHistory() const;
    // The GPU sections of a recent frame, longest first. Replaced every few
    // frames; the caller may keep the list.
    std::shared_ptr<const std::vector<RenderGpuSection>> GetGpuSections() const;

    RenderCommandQueue& Queue() { return command_queue_; }
    std::vector<GigaVoxelLFCRequestEnvelope> ConsumeLFCRequests();
    size_t GetDeferredChunkUploadCount() const { return deferred_chunk_uploads_.size(); }
    void RequestDebugDump() { debug_dump_requested_.store(true, std::memory_order_release); }

private:
    using FrameClock = std::chrono::steady_clock;

    void RenderThreadLoop();
    void DumpDebugInfo();
    void ApplyCommand(RenderCommand& cmd);
    void PublishLFCRequests();
    void CancelDeferredChunkUpload(ShellId shell, ChunkCoord coord);
    void CancelDeferredShellUploads(ShellId shell);
    // Folds one rendered frame into the averages. The frame interval counts
    // only when the previous tick rendered the scene as well, so a pause leaves
    // no spike.
    void NoteFrameTiming(FrameClock::time_point frame_start, FrameClock::time_point wait_start,
                         FrameClock::time_point submitted, FrameClock::time_point finished,
                         bool previous_tick_rendered, float command_drain_ms, float render_callback_ms);
    // Reads the timestamps handed over by SetFrameProfiling.
    void ResolveFrameProfiling();
    // Fills the GPU time of the sample of a resolved frame. Called with
    // frame_timing_mutex_ held.
    void NoteSampleGpuTime(uint64_t tick, float gpu_ms);

    // Length of the frame history, in frames.
    static constexpr size_t kFrameSampleHistory = 600;
    // The GPU sections are republished every this many resolved frames.
    static constexpr uint32_t kGpuSectionPeriod = 15;

    mi::RHI* rhi_ = nullptr;
    mi::Scene* scene_ = nullptr;
    std::function<bool()> render_frame_fn_;
    std::function<bool()> render_suspended_fn_;
    double suspended_frame_rate_hz_ = 60.0;
    bool bypass_ = true;

    RenderCommandQueue command_queue_;
    using LFCRequestQueue = mi::TLockFreeQueue<
        GigaVoxelLFCRequestEnvelope, mi::LockFreeQueueUserType::kOne,
        mi::LockFreeQueueUserType::kOne, 4096>;
    LFCRequestQueue lfc_request_queue_;
    std::deque<GigaVoxelLFCRequestEnvelope> deferred_lfc_requests_;
    // Latest view pose published by the frame thread. The tiny critical
    // section is a struct copy; this is not a per-command queue.
    mutable std::mutex view_mutex_;
    RenderCameraSnapshot view_;
    RenderEnvironmentSnapshot environment_;
    ThreadCommandQueue function_queue_;
    mutable std::mutex debug_snapshot_mutex_;
    RenderDebugSnapshot debug_snapshot_ {};
    // Render-thread-side GigaVoxel asset owner. Driven by RenderCommand dispatch
    // (ApplyCommand routes shell-level commands here; camera is handled inline).
    std::unique_ptr<GigaVoxelShellRegistry> shell_registry_;
    // Render-side retry queue for transient GigaVoxel allocation pressure. Newer
    // uploads and shell/chunk destruction cancel matching entries.
    std::deque<UploadChunkMeshCmd> deferred_chunk_uploads_;
    std::atomic<bool> debug_dump_requested_{false};

    // Frame overlap (owned exclusively by the render side).
    std::future<void> previous_frame_future_;
    mi::TRef<mi::RHISyncPoint> previous_frame_sync_point_;
    // The sync point stays unsignaled until the first frame is submitted.
    bool first_frame_ = true;

    // Frame timing. The history and the GPU sections are read from the UI
    // thread; the rest is owned by the render side.
    mutable std::mutex frame_timing_mutex_;
    RenderFrameTiming frame_timing_;
    FrameClock::time_point last_scene_frame_start_ {};
    bool previous_tick_rendered_ = false;
    // The timestamps of the frame just recorded; those of the frame before it,
    // whose GPU work the next frame-overlap wait completes; and those whose
    // query is in flight on the RHI thread, harvested one frame later.
    mi::TRef<mi::RDGProfilingContext> frame_profiling_;
    mi::TRef<mi::RDGProfilingContext> previous_profiling_;
    mi::TRef<mi::RDGProfilingContext> pending_profiling_;
    // GPU time between consecutive timestamps of the last resolved graph.
    std::vector<mi::RDGTimePeriod> last_gpu_periods_;
    // The render tick (see render_tick_) each profiling context belongs to.
    uint64_t frame_profiling_tick_ = 0;
    uint64_t previous_profiling_tick_ = 0;
    uint64_t pending_profiling_tick_ = 0;
    mi::RendererViewCpuProfile frame_renderer_cpu_ {};
    RenderAutoExposureDebug frame_auto_exposure_ {};
    // Counts the calls of TickRender. It indexes the frame history.
    uint64_t render_tick_ = 0;
    // Ring of the rendered frames. Entry i, oldest first, is at
    // (frame_sample_begin_ + i) % kFrameSampleHistory.
    std::vector<RenderFrameSample> frame_samples_;
    size_t frame_sample_begin_ = 0;
    size_t frame_sample_count_ = 0;
    // Guarded by frame_timing_mutex_.
    std::shared_ptr<const std::vector<RenderGpuSection>> gpu_sections_;
    uint32_t resolved_frame_count_ = 0;

    // Render thread (non-bypass only).
    std::thread render_thread_;
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> running_{false};
};

MACROMC_NAMESPACE_END

#endif // MACROMC_RENDER_THREAD_CONTEXT_H
