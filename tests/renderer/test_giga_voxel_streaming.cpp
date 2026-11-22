/*
 * Created: 2026/11/22
 * Author:  hineven
 * See LICENSE for licensing.
 */

// Headless GPU test for the GigaVoxel streaming path (mi_giga_voxel_streaming).
// Drives the public GigaVoxelInstance::Update loop with a minimal
// Scene / RendererView / RenderGraphBuilder setup (no swapchain, no renderer
// Render() call) and covers:
//   - cold bring-in of a small nondegenerate chunk (upload -> resident + BLAS),
//     verified by reading back the vertex range from the geometry heap
//   - camera-based VC -> TFC representation switch without eviction,
//     including hot-edit demotion and zero-budget eviction/restoration
//   - camera-based TFC eviction to an empty resident set and host restoration
//   - whole-chunk replacement of a resident chunk
//   - stale pending upload discarded after a host re-upload
//   - RemoveChunk while a streaming upload is still in flight
//   - empty chunks never start a device upload
// Runs against the dedicated transfer queue and its forced fallback variant.

#include <gtest/gtest.h>

#include <cstring>
#include <functional>
#include <memory>
#include <vector>

// NOTE: project headers are included with angle brackets. The renderer headers
// reach their shared HLSL definitions via relative quoted includes
// ("../../shaders/..."), which MSVC fails to resolve when the outer renderer
// header itself is included with quoted syntax from this directory.
#include <renderer/mi_giga_voxel.h>

#include <core/infra.h>
#include <infra_impl/infra.h>
#include <rdg/rdg_builder.h>
#include <rdg/rdg_helper.h>
#include <rdg/rdg_pool.h>
#include <renderer/mi_renderer.h>
#include <renderer/mi_resource_allocator.h>
#include <renderer/mi_scene.h>
#include <rhi/rhi.h>
#include <rhi/rhi_buffer.h>
#include <rhi/rhi_thread.h>
#include <rhi/vk/vk_export.h>

namespace {

using namespace mi;

// =============================================================================
// Tiny chunk mesh: two non-empty subchunks (one quad each) with an empty
// metadata entry in between plus a trailing empty entry, so the non-empty
// subchunk compaction in StartChunkUpload is exercised. `x_bias` shifts the
// quads so replacement payloads are distinguishable via readback.
// =============================================================================
struct TestChunkMesh {
    std::vector<uint32_t> subchunk_vertex_offsets;
    std::vector<uint32_t> subchunk_index_offsets;
    std::vector<GigaVoxelSubchunkMetadata> subchunk_metadata;
    std::vector<GigaVoxelVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> triangle_materials;
};

TestChunkMesh MakeQuadChunk(float x_bias, uint32_t material_base) {
    TestChunkMesh mesh;
    // Entry 0 (subchunk 0) and entry 1 (subchunk 5) hold one quad each; the
    // trailing entry (subchunk 7) is empty.
    mesh.subchunk_vertex_offsets = {0, 4, 8};
    mesh.subchunk_index_offsets = {0, 6, 12};
    mesh.subchunk_metadata = {{0u, 1u}, {5u, 1u}, {7u, 1u}};

    const float x0 = 1.0f + x_bias;
    const float x1 = 3.0f + x_bias;
    const float y0 = 1.0f;
    const float y1 = 3.0f;
    // Subchunk 0 quad at z = 2 (indices are subchunk-local).
    mesh.vertices.push_back({glm::vec3(x0, y0, 2.0f)});
    mesh.vertices.push_back({glm::vec3(x1, y0, 2.0f)});
    mesh.vertices.push_back({glm::vec3(x1, y1, 2.0f)});
    mesh.vertices.push_back({glm::vec3(x0, y1, 2.0f)});
    const uint32_t quad_indices[6] = {0, 1, 2, 0, 2, 3};
    mesh.indices.insert(mesh.indices.end(), quad_indices, quad_indices + 6);
    // Subchunk 5 quad at z = 10.
    mesh.vertices.push_back({glm::vec3(x0, y0, 10.0f)});
    mesh.vertices.push_back({glm::vec3(x1, y0, 10.0f)});
    mesh.vertices.push_back({glm::vec3(x1, y1, 10.0f)});
    mesh.vertices.push_back({glm::vec3(x0, y1, 10.0f)});
    mesh.indices.insert(mesh.indices.end(), quad_indices, quad_indices + 6);

    mesh.triangle_materials = {
        material_base, material_base, material_base + 1u, material_base + 1u};
    return mesh;
}

// Camera anchors relative to the chunk at coord {0,0,0} (center (16,32,16)),
// tuned against the streaming config below:
//   near: distance 0  -> VC resident
//   mid:  distance 100 -> TFC (beyond vc+hysteresis) but still resident
//   far:  distance 512 -> beyond tfc_distance + margin -> evicted
constexpr glm::vec3 kChunkCenter(16.0f, 32.0f, 16.0f);
constexpr glm::vec3 kCameraNear = kChunkCenter;
constexpr glm::vec3 kCameraMid(116.0f, 32.0f, 16.0f);
constexpr glm::vec3 kCameraFar(16.0f, 32.0f, 528.0f);

constexpr uint32_t kMaxWaitFrames = 96;

// =============================================================================
// Headless harness: RHI + renderer + allocator + scene + one GigaVoxel asset
// and instance. Mirrors the init/teardown order of macromc_app (no window,
// no swapchain, no task system).
// =============================================================================
class GigaVoxelStreamingHarness {
public:
    explicit GigaVoxelStreamingHarness(bool force_transfer_queue_fallback) {
        TransferInfra(std::make_unique<MyInfra>());
        GetInfra().Init();
        SetCurrentThreadType(ThreadType::kRenderThread);
        VulkanRHICreateInfo create_info {};
        create_info.force_transfer_queue_fallback = force_transfer_queue_fallback;
        RHI::InitializeSingleton(RHIType::kVulkan, &create_info);
        // Queue WaitForIdle lazily creates a persistent graphics sync point.
        // Create it before the baseline rather than counting it as a test leak.
        auto & graphics_queue = RHI::Get().GetGraphicsCommandQueue();
        graphics_queue.EnqueueTranslateAndSubmit(RHIQueueSubmitDesc {
            .debug_name = "GigaVoxel streaming test queue warm-up",
            .recycle_resources = true
        });
        graphics_queue.WaitForIdle("GigaVoxel streaming test queue warm-up");
        if (force_transfer_queue_fallback)
            EXPECT_FALSE(RHI::Get().IsTransferQueueDedicated());
        baseline_resource_count_ = RHIResource::GetLivingRHIResourceCount();

        pool_ = RDGResourcePool::Create();
        allocator_ = Create<DeviceBindlessResourceAllocator>();
        scene_ = std::make_unique<Scene>();
        view_ = std::make_unique<RendererView>();
        view_->scene_ = scene_.get();
        Renderer::Get().Init(allocator_.Raw(), pool_.Raw());

        asset_ = GigaVoxel::Create();
        valid_ = static_cast<bool>(asset_);
        GigaVoxelStreamingConfig config {};
        config.enable_lod = true;
        config.vc_distance = 64.0f;
        config.tfc_distance = 128.0f;
        config.representation_hysteresis = 8.0f;
        config.residency_margin = 32.0f;
        config.tfc_device_budget_bytes = 1u << 20;
        config.max_upload_bytes_per_frame = 1u << 20;
        config.max_uploads_per_frame = 4;
        config.max_blas_builds_per_frame = 4;
        asset_->SetStreamingConfig(config);
        instance_ = GigaVoxelInstance::Create(scene_.get(), asset_);
        valid_ = valid_ && instance_ && instance_->IsValid();
        view_->camera_.position = kCameraNear;
    }

    bool IsValid() const { return valid_; }

    ~GigaVoxelStreamingHarness() {
        // Teardown order mirrors MacroMCApp::Destroy: GPU idle, drop renderables
        // while the scene is alive, flush scene delayed destruction, destroy the
        // renderer (its async streamer must outlive in-flight upload sessions
        // that still reference the allocator), then release the allocator and
        // let the RHI recycle everything before destroying the singleton.
        RHI::Get().WaitForIdle();
        instance_.SafeRelease();
        asset_.SafeRelease();
        view_.reset();
        scene_->ForceFlushDelayedDestruction();
        scene_.reset();
        Renderer::DestroySingleton();
        allocator_->ForceFlushDelayedDestruction();
        allocator_.SafeRelease();
        pool_.SafeRelease();
        for (uint32_t frame = 0; frame < 8; ++frame)
            RHI::Get().AdvanceFrame().wait();
#ifndef NDEBUG
        EXPECT_EQ(baseline_resource_count_, RHIResource::GetLivingRHIResourceCount());
#endif
        RHI::DestroySingleton();
        GetInfra().Shutdown();
        DestroyInfra();
    }

    // One headless frame: instance Update (streaming decisions + BLAS build
    // recording), streamer flush, frame advance, streamer publish, allocator
    // delayed-destruction tick.
    void StepFrame() {
        instance_->Update(view_.get(), builder_);
        Renderer::Get().GetAsyncStreamer().Flush();
        RHI::Get().AdvanceFrame().wait();
        Renderer::Get().GetAsyncStreamer().Tick();
        allocator_->AdvanceFrame();
    }

    // Step frames until `predicate` holds (checked before each step). Returns
    // false when `max_frames` were exhausted without the predicate turning true.
    bool PumpUntil(uint32_t max_frames, const std::function<bool()> & predicate) {
        for (uint32_t frame = 0; frame < max_frames; ++frame) {
            if (predicate()) return true;
            StepFrame();
        }
        return predicate();
    }

    // Read back the resident vertex range of a chunk and compare it against the
    // expected host vertices.
    void ExpectChunkVerticesMatch(GigaVoxelChunkId id, const TestChunkMesh & mesh) {
        const auto handle_it = asset_->GetChunkHandles().find(id);
        ASSERT_NE(asset_->GetChunkHandles().end(), handle_it);
        const GigaVoxelChunkHandle & handle = handle_it->second;
        ASSERT_GE(handle.vertex_count, mesh.vertices.size());
        auto * heap = GigaVoxel::GetGlobalGeometryHeap();
        std::vector<GigaVoxelVertex> gpu_vertices(mesh.vertices.size());
        Helpers::Readback(RHI::Get().GetGraphicsCommandQueue(),
            RHIBufferSpan{heap->GetGPUVertexBuffer(),
                          size_t(handle.vertex_offset) * sizeof(GigaVoxelVertex),
                          gpu_vertices.size() * sizeof(GigaVoxelVertex)},
            gpu_vertices.data());
        EXPECT_EQ(0, std::memcmp(gpu_vertices.data(), mesh.vertices.data(),
                                 gpu_vertices.size() * sizeof(GigaVoxelVertex)));
    }

    GigaVoxel & asset() { return *asset_; }
    GigaVoxelInstance & instance() { return *instance_; }
    RendererView & view() { return *view_; }

private:
    bool valid_ {true};
    uint64_t baseline_resource_count_ {};
    TRef<RDGResourcePool> pool_;
    TRef<DeviceBindlessResourceAllocator> allocator_;
    std::unique_ptr<Scene> scene_;
    std::unique_ptr<RendererView> view_;
    RenderGraphBuilder builder_;
    TRef<GigaVoxel> asset_;
    TRef<GigaVoxelInstance> instance_;
};

void RunStreamingScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();

    constexpr GigaVoxelChunkId kLifecycleChunk = 100;
    constexpr GigaVoxelChunkId kStalePendingChunk = 200;
    constexpr GigaVoxelChunkId kRemovedChunk = 300;
    constexpr GigaVoxelChunkId kEmptyChunk = 400;
    const auto original_mesh = MakeQuadChunk(0.0f, 0x11u);
    const auto replacement_mesh = MakeQuadChunk(4.0f, 0x22u);
    const auto stale_original_mesh = MakeQuadChunk(8.0f, 0x33u);
    const auto stale_replacement_mesh = MakeQuadChunk(12.0f, 0x44u);
    const auto removed_mesh = MakeQuadChunk(16.0f, 0x55u);

    auto is_resident = [&](GigaVoxelChunkId id) {
        return asset.GetChunkDebugInfo(id).stream_state
            == GigaVoxelDeviceStreamState::kResident;
    };

    // ---- Cold bring-in: host-only record until Update drives the upload ----
    ASSERT_EQ(GigaVoxelUpdateResult::kSuccess, asset.UploadChunk_Async(
        kLifecycleChunk, {0, 0, 0},
        original_mesh.subchunk_vertex_offsets, original_mesh.subchunk_index_offsets,
        original_mesh.subchunk_metadata, original_mesh.vertices,
        original_mesh.indices, original_mesh.triangle_materials));
    {
        const auto info = asset.GetChunkDebugInfo(kLifecycleChunk);
        EXPECT_TRUE(info.valid);
        EXPECT_FALSE(info.device_valid);
        EXPECT_EQ(GigaVoxelDeviceStreamState::kHostOnly, info.stream_state);
        EXPECT_TRUE(asset.HasPendingStreaming());
        // NOTE: streaming stats are only recomputed inside Update's streaming
        // tick, so they are not yet valid here.
    }
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return is_resident(kLifecycleChunk);
    })) << "chunk never became resident";
    {
        const auto info = asset.GetChunkDebugInfo(kLifecycleChunk);
        EXPECT_TRUE(info.device_valid);
        EXPECT_EQ(GigaVoxelChunkResidency::kCold, info.residency);
        EXPECT_EQ(GigaVoxelChunkRepresentation::kVC, info.representation);
        EXPECT_EQ(1u, asset.GetStreamingStats().resident_chunks);
        EXPECT_EQ(1u, asset.GetStreamingStats().resident_vc_chunks);
        EXPECT_EQ(1u, asset.GetChunkHandles().size());
        EXPECT_FALSE(asset.HasPendingStreaming());
        ASSERT_EQ(1u, harness.instance().GetPartitionedBLASInstances().size());
        const auto & blas_instance = harness.instance().GetPartitionedBLASInstances()[0];
        EXPECT_NE(nullptr, blas_instance.blas);
    }
    harness.ExpectChunkVerticesMatch(kLifecycleChunk, original_mesh);

    // A cold VC edit promotes the chunk to hot and refreshes the host mirror.
    // Moving into the TFC band must demote it before changing the partition.
    ASSERT_EQ(GigaVoxelUpdateResult::kSuccess, asset.UpdateSubchunk_Async(
        kLifecycleChunk, 0, true,
        std::vector<GigaVoxelVertex>(original_mesh.vertices.begin(), original_mesh.vertices.begin() + 4),
        std::vector<uint32_t>(original_mesh.indices.begin(), original_mesh.indices.begin() + 6),
        std::vector<uint32_t>(original_mesh.triangle_materials.begin(), original_mesh.triangle_materials.begin() + 2)));
    EXPECT_EQ(GigaVoxelChunkResidency::kHot,
              asset.GetChunkDebugInfo(kLifecycleChunk).residency);

    // ---- Camera at mid distance: VC -> TFC switch without eviction ----
    harness.view().camera_.position = kCameraMid;
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return asset.GetChunkDebugInfo(kLifecycleChunk).representation
            == GigaVoxelChunkRepresentation::kTFC;
    })) << "chunk never switched to TFC";
    {
        const auto info = asset.GetChunkDebugInfo(kLifecycleChunk);
        EXPECT_TRUE(info.device_valid);
        EXPECT_EQ(GigaVoxelChunkResidency::kCold, info.residency);
        EXPECT_EQ(GigaVoxelDeviceStreamState::kResident, info.stream_state);
        EXPECT_EQ(1u, asset.GetStreamingStats().resident_tfc_chunks);
        EXPECT_EQ(0u, asset.GetStreamingStats().resident_vc_chunks);
    }

    // ---- Camera far: TFC eviction to an empty resident set ----
    harness.view().camera_.position = kCameraFar;
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return !asset.GetChunkDebugInfo(kLifecycleChunk).device_valid;
    })) << "chunk was never evicted";
    {
        const auto info = asset.GetChunkDebugInfo(kLifecycleChunk);
        EXPECT_TRUE(info.valid);            // host mesh retained
        EXPECT_FALSE(info.device_valid);
        EXPECT_EQ(GigaVoxelDeviceStreamState::kHostOnly, info.stream_state);
        EXPECT_EQ(0u, asset.GetStreamingStats().resident_chunks);
        EXPECT_EQ(1u, asset.GetStreamingStats().host_only_chunks);
        EXPECT_TRUE(asset.GetChunkHandles().empty());
        EXPECT_TRUE(harness.instance().GetPartitionedBLASInstances().empty());
        EXPECT_GE(asset.GetStreamingStats().chunks_evicted, 1u);
    }

    // ---- Camera back near: host restoration re-uploads the same mesh ----
    harness.view().camera_.position = kCameraNear;
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return is_resident(kLifecycleChunk);
    })) << "chunk was never restored";
    EXPECT_TRUE(asset.GetChunkDebugInfo(kLifecycleChunk).device_valid);
    harness.ExpectChunkVerticesMatch(kLifecycleChunk, original_mesh);

    // ---- Whole-chunk replacement of a resident chunk ----
    ASSERT_EQ(GigaVoxelUpdateResult::kSuccess, asset.UploadChunk_Async(
        kLifecycleChunk, {0, 0, 0},
        replacement_mesh.subchunk_vertex_offsets, replacement_mesh.subchunk_index_offsets,
        replacement_mesh.subchunk_metadata, replacement_mesh.vertices,
        replacement_mesh.indices, replacement_mesh.triangle_materials));
    {
        const auto info = asset.GetChunkDebugInfo(kLifecycleChunk);
        EXPECT_EQ(3u, info.host_revision);
        EXPECT_TRUE(asset.HasPendingStreaming());
    }
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames * 2, [&] {
        return is_resident(kLifecycleChunk)
            && !asset.HasPendingStreaming();
    })) << "replacement chunk never settled";
    harness.ExpectChunkVerticesMatch(kLifecycleChunk, replacement_mesh);

    // ---- Stale pending: re-upload while the first upload is in flight ----
    ASSERT_EQ(GigaVoxelUpdateResult::kSuccess, asset.UploadChunk_Async(
        kStalePendingChunk, {1, 0, 0},
        stale_original_mesh.subchunk_vertex_offsets, stale_original_mesh.subchunk_index_offsets,
        stale_original_mesh.subchunk_metadata, stale_original_mesh.vertices,
        stale_original_mesh.indices, stale_original_mesh.triangle_materials));
    harness.StepFrame();    // starts the first upload
    EXPECT_EQ(GigaVoxelDeviceStreamState::kUploading,
              asset.GetChunkDebugInfo(kStalePendingChunk).stream_state);
    ASSERT_EQ(GigaVoxelUpdateResult::kSuccess, asset.UploadChunk_Async(
        kStalePendingChunk, {1, 0, 0},
        stale_replacement_mesh.subchunk_vertex_offsets, stale_replacement_mesh.subchunk_index_offsets,
        stale_replacement_mesh.subchunk_metadata, stale_replacement_mesh.vertices,
        stale_replacement_mesh.indices, stale_replacement_mesh.triangle_materials));
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames * 2, [&] {
        return is_resident(kStalePendingChunk)
            && !asset.HasPendingStreaming();
    })) << "stale-pending chunk never settled on the newest payload";
    harness.ExpectChunkVerticesMatch(kStalePendingChunk, stale_replacement_mesh);

    // ---- RemoveChunk while the upload is still in flight ----
    ASSERT_EQ(GigaVoxelUpdateResult::kSuccess, asset.UploadChunk_Async(
        kRemovedChunk, {2, 0, 0},
        removed_mesh.subchunk_vertex_offsets, removed_mesh.subchunk_index_offsets,
        removed_mesh.subchunk_metadata, removed_mesh.vertices,
        removed_mesh.indices, removed_mesh.triangle_materials));
    harness.StepFrame();    // starts the upload
    EXPECT_EQ(GigaVoxelDeviceStreamState::kUploading,
              asset.GetChunkDebugInfo(kRemovedChunk).stream_state);
    asset.RemoveChunk(kRemovedChunk);
    {
        const auto info = asset.GetChunkDebugInfo(kRemovedChunk);
        EXPECT_FALSE(info.valid);
        EXPECT_FALSE(asset.GetChunkHandles().contains(kRemovedChunk));
        EXPECT_FALSE(asset.HasPendingStreaming());
    }
    // Keep frames flowing so the orphaned transfer batch completes and its
    // lifetime guards release (delayed destruction ticks inside StepFrame).
    for (uint32_t frame = 0; frame < 8; ++frame) harness.StepFrame();
    EXPECT_FALSE(asset.GetChunkDebugInfo(kRemovedChunk).valid);
    EXPECT_TRUE(is_resident(kLifecycleChunk));
    EXPECT_TRUE(is_resident(kStalePendingChunk));

    // ---- Empty chunk: never starts a device upload ----
    ASSERT_EQ(GigaVoxelUpdateResult::kSuccess, asset.UploadChunk_Async(
        kEmptyChunk, {3, 0, 0}, {}, {}, {}, {}, {}, {}));
    for (uint32_t frame = 0; frame < 4; ++frame) harness.StepFrame();
    {
        const auto info = asset.GetChunkDebugInfo(kEmptyChunk);
        EXPECT_TRUE(info.valid);
        EXPECT_FALSE(info.device_valid);
        EXPECT_EQ(GigaVoxelDeviceStreamState::kHostOnly, info.stream_state);
        EXPECT_FALSE(asset.GetChunkHandles().contains(kEmptyChunk));
    }

    // ---- Device budget pressure: evict TFC, then restore it from the host ----
    {
        auto config = asset.GetStreamingConfig();
        config.tfc_device_budget_bytes = 0;
        asset.SetStreamingConfig(config);
    }
    harness.view().camera_.position = kCameraMid;
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return !asset.GetChunkDebugInfo(kLifecycleChunk).device_valid;
    })) << "zero TFC budget never evicted the resident payload";
    EXPECT_EQ(0u, asset.GetStreamingStats().resident_tfc_chunks);
    {
        auto config = asset.GetStreamingConfig();
        config.tfc_device_budget_bytes = 1u << 20;
        asset.SetStreamingConfig(config);
    }
    harness.view().camera_.position = kCameraNear;
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return is_resident(kLifecycleChunk);
    })) << "chunk never recovered after restoring the TFC budget";
    harness.ExpectChunkVerticesMatch(kLifecycleChunk, replacement_mesh);

    // ---- Camera far again: the whole resident set drains to empty ----
    harness.view().camera_.position = kCameraFar;
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return asset.GetStreamingStats().resident_chunks == 0;
    })) << "resident set never drained";
    EXPECT_EQ(0u, asset.GetStreamingStats().resident_chunks);
    EXPECT_TRUE(asset.GetChunkHandles().empty());
    EXPECT_TRUE(harness.instance().GetPartitionedBLASInstances().empty());
}

} // namespace

TEST(RendererGigaVoxelStreamingTest, StreamingLifecycleDedicatedTransferQueue) {
    RunStreamingScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, StreamingLifecycleForcedTransferFallback) {
    RunStreamingScenario(true);
}

int main(int argc, char ** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
