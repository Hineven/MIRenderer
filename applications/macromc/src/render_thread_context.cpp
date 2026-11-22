/*
 * Created: 2026/06/18
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "render_thread_context.h"

#include <algorithm>
#include <chrono>
#include <utility>

#include "core/thr.h"
#include "core/platform.h"
#include "renderer/mi_renderer.h"
#include "renderer/mi_scene.h"

MACROMC_NAMESPACE_BEGIN

RenderThreadContext::~RenderThreadContext() {
    Stop();
}

void RenderThreadContext::Initialize(mi::RHI& rhi, mi::Scene * scene,
                                     std::function<void()> render_frame_fn,
                                     bool bypass) {
    rhi_ = &rhi;
    scene_ = scene;
    render_frame_fn_ = std::move(render_frame_fn);
    bypass_ = bypass;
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
}

void RenderThreadContext::TickRender() {
    mi::Renderer::Get().GetAsyncStreamer().Tick();
    // 1. Apply queued gameplay commands (chunk uploads, shell lifecycle).
    //    Bypass mode drains the same queue on the main thread.
    DrainCommands();
    if (debug_dump_requested_.exchange(false, std::memory_order_acq_rel)) {
        DumpDebugInfo();
    }

    // 2. Paint. The callback is bound by the app to its RendererView/Renderer.
    if (render_frame_fn_) render_frame_fn_();

    // 3. Frame-overlap sync + advance. Mirrors the ViewerApp pattern: wait for
    //    the frame-before-last to finish (host future + GPU fence), then submit
    //    this frame. See THREAD_MODEL.md and viewer_app.cpp.
    if (!rhi_) return;
    // The sync point stays unsignaled until the first frame is submitted.
    if (first_frame_) {
        first_frame_ = false;
    } else {
        if (previous_frame_future_.valid()) previous_frame_future_.wait();
        if (previous_frame_sync_point_) {
            previous_frame_sync_point_->Wait();
            previous_frame_sync_point_->Reset();
        }
    }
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

    while (!stop_requested_.load(std::memory_order_relaxed)) {
        TickRender();
        // Free-running: no vsync / FPS cap yet. AdvanceFrame blocks on the
        // overlap sync, so this runs as fast as the GPU allows.
    }

    mi::SetCurrentThreadType(mi::ThreadType::kUnknown);
}

MACROMC_NAMESPACE_END
