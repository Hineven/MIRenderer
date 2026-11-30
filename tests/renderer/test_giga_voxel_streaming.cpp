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

#include <algorithm>
#include <cstring>
#include <functional>
#include <memory>
#include <set>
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
#include <renderer/mi_rt_instances.h>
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

GigaVoxelHostMesh MakeLFCHostMesh(const TestChunkMesh & source, uint32_t rgb) {
    GigaVoxelHostMesh mesh;
    mesh.subchunk_vertex_offsets = source.subchunk_vertex_offsets;
    mesh.subchunk_index_offsets = source.subchunk_index_offsets;
    mesh.subchunk_metadata = source.subchunk_metadata;
    mesh.vertices = source.vertices;
    mesh.indices = source.indices;
    const uint32_t color = PackGigaVoxelLFCDirectColor(
        (rgb >> 16) & 0xFFu, (rgb >> 8) & 0xFFu, rgb & 0xFFu);
    mesh.triangle_materials.assign(source.triangle_materials.size(), color);
    return mesh;
}

bool ContainsLFCKey(const std::vector<GigaVoxelLFCNodeKey> & keys, GigaVoxelLFCNodeKey key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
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
    void StepFrame(GigaVoxelInstance * additional_instance = nullptr) {
        instance_->Update(view_.get(), builder_);
        if (additional_instance) additional_instance->Update(view_.get(), builder_);
        Renderer::Get().GetAsyncStreamer().Flush();
        RHI::Get().AdvanceFrame().wait();
        Renderer::Get().GetAsyncStreamer().Tick();
        allocator_->AdvanceFrameForDelayedDestruction();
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
        if (!gpu_vertices.empty() && !mesh.vertices.empty()) {
            EXPECT_EQ(gpu_vertices[0].position.x, mesh.vertices[0].position.x);
            EXPECT_EQ(gpu_vertices[0].position.y, mesh.vertices[0].position.y);
            EXPECT_EQ(gpu_vertices[0].position.z, mesh.vertices[0].position.z);
        }
    }

    void ExpectChunkMaterialMode(GigaVoxelChunkId id, uint32_t expected_mode) {
        const auto handle_it = asset_->GetChunkHandles().find(id);
        ASSERT_NE(asset_->GetChunkHandles().end(), handle_it);
        GigaVoxelChunkHeader header {};
        auto * heap = GigaVoxel::GetGlobalGeometryHeap();
        Helpers::Readback(RHI::Get().GetGraphicsCommandQueue(),
            RHIBufferSpan{heap->GetGPUChunkHeaderBuffer(),
                          size_t(handle_it->second.chunk_header_index) * sizeof(GigaVoxelChunkHeader),
                          sizeof(GigaVoxelChunkHeader)}, &header);
        EXPECT_EQ(expected_mode, header.MaterialMode);
    }

    GigaVoxel & asset() { return *asset_; }
    GigaVoxelInstance & instance() { return *instance_; }
    Scene & scene() { return *scene_; }
    RendererView & view() { return *view_; }
    DeviceBindlessResourceAllocator & allocator() { return *allocator_; }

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

void RunLFCScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();
    GigaVoxelLFCStreamingConfig config;
    config.raster_split_distances.fill(1000.0f);
    config.raster_split_distances[0] = 0.0f;
    config.rt_split_distances.fill(0.0f);
    config.raster_node_screen_size = config.rt_node_screen_size = 0.0f;
    config.raster_hysteresis = config.rt_hysteresis = 0.0f;
    config.residency_margin = 0.0f;
    config.host_budget_bytes = 4u << 20;
    config.device_budget_bytes = 4u << 20;
    config.max_uploads_per_frame = 8;
    config.max_blas_builds_per_frame = 8;
    asset.SetLFCStreamingConfig(config);
    harness.view().camera_.position = {16.0f, 16.0f, 16.0f};
    harness.view().camera_.direction = {1.0f, 0.0f, 0.0f};
    harness.view().camera_.far_plane = 10000.0f;
    harness.view().film_width_ = 1920;
    harness.view().film_height_ = 1080;

    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    const std::array<GigaVoxelLFCNodeKey, 4> children {
        GetGigaVoxelLFCChildKey(root, 0), GetGigaVoxelLFCChildKey(root, 1),
        GetGigaVoxelLFCChildKey(root, 2), GetGigaVoxelLFCChildKey(root, 3)
    };
    const GigaVoxelLFCNodeKey positive {{8, 0, 0}, 0};
    const GigaVoxelLFCNodeKey negative {{-8, 0, 0}, 0};
    GigaVoxelLFCNodeDesc root_desc;
    root_desc.child_mask = 0x0F;
    root_desc.source_revision = 1;
    GigaVoxelLFCNodeDesc leaf_desc;
    leaf_desc.source_revision = 1;
    ASSERT_TRUE(asset.RegisterLFCNode(root, root_desc));
    for (const auto & child : children) ASSERT_TRUE(asset.RegisterLFCNode(child, leaf_desc));
    ASSERT_TRUE(asset.RegisterLFCNode(positive, leaf_desc));
    ASSERT_TRUE(asset.RegisterLFCNode(negative, leaf_desc));

    harness.StepFrame();
    const auto initial_requests = asset.ConsumeLFCRequests();
    EXPECT_EQ(initial_requests.size(), 7u);
    const auto find_request = [](const std::vector<GigaVoxelLFCRequest> & requests,
                                 GigaVoxelLFCNodeKey key) -> const GigaVoxelLFCRequest * {
        const auto it = std::find_if(requests.begin(), requests.end(),
            [&](const auto & request) { return request.key == key; });
        return it != requests.end() ? &*it : nullptr;
    };
    const auto * root_request = find_request(initial_requests, root);
    ASSERT_NE(root_request, nullptr);
    EXPECT_EQ(root_request->reason_mask.flags & static_cast<uint32_t>(GigaVoxelLFCRequestReasonFlagBits::kRaster), 0u);
    EXPECT_NE(root_request->reason_mask.flags & static_cast<uint32_t>(GigaVoxelLFCRequestReasonFlagBits::kFallback), 0u);
    EXPECT_NE(root_request->reason_mask.flags & static_cast<uint32_t>(GigaVoxelLFCRequestReasonFlagBits::kRT), 0u);
    EXPECT_TRUE(root_request->needs_payload);
    for (const auto & child : children) {
        const auto * child_request = find_request(initial_requests, child);
        ASSERT_NE(child_request, nullptr);
        EXPECT_NE(child_request->reason_mask.flags & static_cast<uint32_t>(GigaVoxelLFCRequestReasonFlagBits::kRaster), 0u);
        EXPECT_EQ(child_request->reason_mask.flags & static_cast<uint32_t>(GigaVoxelLFCRequestReasonFlagBits::kRT), 0u);
        EXPECT_TRUE(child_request->needs_payload);
    }

    const auto root_quad = MakeQuadChunk(0.0f, 0);
    const auto side_quad = MakeQuadChunk(2.0f, 0);
    const auto root_mesh = MakeLFCHostMesh(root_quad, 0x804020);
    const auto side_mesh = MakeLFCHostMesh(side_quad, 0x2080C0);
    ASSERT_EQ(asset.UploadLFC_Async(root, root_mesh), GigaVoxelUpdateResult::kSuccess);
    ASSERT_EQ(asset.UploadLFC_Async(positive, side_mesh), GigaVoxelUpdateResult::kSuccess);
    ASSERT_EQ(asset.UploadLFC_Async(negative, side_mesh), GigaVoxelUpdateResult::kSuccess);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return asset.GetLFCStreamingStats().resident_nodes == 3
            && harness.instance().GetPartitionedBLASInstances().size() == 3;
    })) << "LFC parent and off-axis nodes never became RT-ready";
    EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRasterSelection(), root));
    EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRTSelection(), negative));
    EXPECT_EQ(asset.GetLFCStreamingStats().raster_fallback_nodes, 1u);
    const auto root_id = asset.GetLFCChunkId(root);
    ASSERT_NE(root_id, kInvalidGigaVoxelChunkId);
    harness.ExpectChunkMaterialMode(root_id, GIGA_VOXEL_MATERIAL_MODE_DIRECT_RGB8);

    // A ready sibling withheld by parent fallback must not be evicted before
    // the remaining siblings arrive, even when its own keep distance is zero.
    ASSERT_EQ(asset.UploadLFC_Async(children[0], side_mesh), GigaVoxelUpdateResult::kSuccess);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return asset.GetLFCStreamingStats().resident_nodes == 4;
    }));
    harness.StepFrame();
    harness.StepFrame();
    EXPECT_TRUE(asset.GetChunkDebugInfo(asset.GetLFCChunkId(children[0])).device_valid);
    EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRasterSelection(), root));

    harness.StepFrame();
    const auto rt_before = asset.GetLFCRTSelection();
    const auto rt_revision_before = asset.GetLFCStreamingStats().rt_instances_revision;
    const auto regular_revision_before = asset.GetInstancesRevision();
    std::vector<uint32_t> instance_ids_before;
    for (const auto & instance : harness.instance().GetPartitionedBLASInstances())
        instance_ids_before.push_back(instance.instance_custom_index);

    harness.view().camera_.direction = {-1.0f, 0.0f, 0.0f};
    harness.StepFrame();
    EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRasterSelection(), negative));
    EXPECT_FALSE(ContainsLFCKey(asset.GetLFCRasterSelection(), positive));
    EXPECT_EQ(asset.GetLFCRTSelection(), rt_before);
    EXPECT_EQ(asset.GetLFCStreamingStats().rt_instances_revision, rt_revision_before);
    EXPECT_EQ(asset.GetInstancesRevision(), regular_revision_before);
    std::vector<uint32_t> instance_ids_after;
    for (const auto & instance : harness.instance().GetPartitionedBLASInstances())
        instance_ids_after.push_back(instance.instance_custom_index);
    EXPECT_EQ(instance_ids_after, instance_ids_before);

    harness.view().camera_.position = {16.0f, 64.0f, -200.0f};
    harness.view().camera_.direction = {0.0f, 0.0f, 1.0f};
    for (size_t i = 0; i < children.size(); ++i) {
        const auto mesh = MakeLFCHostMesh(MakeQuadChunk(float(i + 1), 0), 0x40C040 + uint32_t(i));
        ASSERT_EQ(asset.UploadLFC_Async(children[i], mesh), GigaVoxelUpdateResult::kSuccess);
    }
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return !ContainsLFCKey(asset.GetLFCRasterSelection(), root)
            && std::ranges::all_of(children, [&](const auto & key) {
                return ContainsLFCKey(asset.GetLFCRasterSelection(), key);
            });
    })) << "raster never refined the ready sibling group";
    EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRTSelection(), root));
    EXPECT_EQ(harness.instance().GetPartitionedBLASInstances().size(), 3u);
    EXPECT_EQ(asset.GetLFCStreamingStats().pending_requests, 0u);
    // Ready nodes keep their activity reasons so the producer does not evict
    // them after its inactivity grace period. No new work is emitted meanwhile.
    asset.ConsumeLFCRequests();
    harness.StepFrame();
    EXPECT_TRUE(asset.ConsumeLFCRequests().empty());
    harness.ExpectChunkMaterialMode(asset.GetLFCChunkId(children[0]),
        GIGA_VOXEL_MATERIAL_MODE_DIRECT_RGB8);

    const GigaVoxelLFCNodeKey far_parent {{128, 0, 0}, 1};
    auto far_parent_desc = root_desc;
    far_parent_desc.child_mask = 1;
    ASSERT_TRUE(asset.RegisterLFCNode(far_parent, far_parent_desc));
    const GigaVoxelLFCNodeKey far {{128, 0, 0}, 0};
    ASSERT_TRUE(asset.RegisterLFCNode(far, leaf_desc));
    ASSERT_EQ(asset.UploadLFC_Async(far, side_mesh), GigaVoxelUpdateResult::kSuccess);
    EXPECT_TRUE(asset.HasPendingStreaming());
    asset.UpdateOnDevice(&harness.allocator());
    EXPECT_FALSE(asset.HasPendingStreaming());
    EXPECT_EQ(asset.GetLFCStreamingStats().resident_nodes, 8u);
    const auto far_info = asset.GetChunkDebugInfo(asset.GetLFCChunkId(far));
    EXPECT_EQ(far_info.device_revision, far_info.host_revision);

    auto pressured_config = asset.GetLFCStreamingConfig();
    pressured_config.device_budget_bytes = 0;
    asset.SetLFCStreamingConfig(pressured_config);
    harness.StepFrame();
    harness.StepFrame();
    // Budget pressure retains the current coverage set; dropping these nodes
    // would create holes in both raster and RT instead of enforcing a cap.
    EXPECT_EQ(asset.GetLFCStreamingStats().resident_nodes, 7u);
    EXPECT_EQ(harness.instance().GetPartitionedBLASInstances().size(), 3u);
    asset.SetLFCStreamingConfig(config);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames * 2, [&] {
        return asset.GetLFCStreamingStats().resident_nodes == 7
            && harness.instance().GetPartitionedBLASInstances().size() == 3;
    })) << "LFC device payloads never recovered from the host meshes";

    asset.ConsumeLFCRequests();
    asset.EvictLFCHost(root);
    harness.StepFrame();
    const auto host_requests = asset.ConsumeLFCRequests();
    root_request = find_request(host_requests, root);
    ASSERT_NE(root_request, nullptr);
    EXPECT_NE(root_request->reason_mask.flags & static_cast<uint32_t>(GigaVoxelLFCRequestReasonFlagBits::kRT), 0u);
    EXPECT_TRUE(root_request->needs_payload);
    ASSERT_EQ(asset.UploadLFC_Async(root, root_mesh), GigaVoxelUpdateResult::kSuccess);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return harness.instance().GetPartitionedBLASInstances().size() == 3;
    }));

    const auto stale_quad = MakeQuadChunk(10.0f, 0);
    const auto replacement_quad = MakeQuadChunk(20.0f, 0);
    ASSERT_EQ(asset.UploadLFC_Async(root, MakeLFCHostMesh(stale_quad, 0xFFFFFF)),
        GigaVoxelUpdateResult::kSuccess);
    harness.StepFrame();
    ASSERT_EQ(asset.UploadLFC_Async(root, MakeLFCHostMesh(replacement_quad, 0xC0C0C0)),
        GigaVoxelUpdateResult::kSuccess);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames * 2, [&] {
        return !asset.HasPendingLFCStreaming();
    })) << "stale LFC upload never settled";
    const auto replacement_info = asset.GetChunkDebugInfo(root_id);
    EXPECT_EQ(replacement_info.device_revision, replacement_info.host_revision);
    EXPECT_EQ(replacement_info.host_revision, 4u);
    harness.ExpectChunkVerticesMatch(root_id, replacement_quad);

    asset.ConsumeLFCRequests();
    root_desc.source_revision = 2;
    ASSERT_TRUE(asset.RegisterLFCNode(root, root_desc));
    harness.StepFrame();
    const auto revision_requests = asset.ConsumeLFCRequests();
    root_request = find_request(revision_requests, root);
    ASSERT_NE(root_request, nullptr);
    EXPECT_EQ(root_request->minimum_revision, 2u);
    EXPECT_TRUE(root_request->needs_payload);
    ASSERT_EQ(asset.UploadLFC_Async(root, MakeLFCHostMesh(replacement_quad, 0xC0C0C0)),
        GigaVoxelUpdateResult::kSuccess);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] { return !asset.HasPendingLFCStreaming(); }));

    const auto negative_id = asset.GetLFCChunkId(negative);
    asset.RemoveLFCNode(negative);
    harness.StepFrame();
    const auto removal_requests = asset.ConsumeLFCRequests();
    const auto * removal = find_request(removal_requests, negative);
    ASSERT_NE(removal, nullptr);
    EXPECT_EQ(removal->reason_mask.flags, 0u);
    EXPECT_FALSE(removal->needs_payload);
    ASSERT_TRUE(asset.RegisterLFCNode(negative, leaf_desc));
    EXPECT_EQ(asset.GetLFCChunkId(negative), negative_id);
    ASSERT_EQ(asset.UploadLFC_Async(negative, side_mesh), GigaVoxelUpdateResult::kSuccess);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return harness.instance().GetPartitionedBLASInstances().size() == 3;
    }));
}

void RunLFCExactCoverageWithoutLeafScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();
    GigaVoxelLFCStreamingConfig config;
    config.raster_split_distances.fill(0.0f);
    config.rt_split_distances.fill(0.0f);
    config.raster_node_screen_size = config.rt_node_screen_size = 0.0f;
    config.raster_hysteresis = config.rt_hysteresis = 0.0f;
    config.residency_margin = 0.0f;
    asset.SetLFCStreamingConfig(config);
    harness.view().camera_.position = {140.0f, 32.0f, 16.0f};
    harness.view().camera_.direction = {-1.0f, 0.0f, 0.0f};
    harness.view().camera_.far_plane = 10000.0f;
    harness.view().film_width_ = 1280;
    harness.view().film_height_ = 720;

    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    GigaVoxelLFCNodeDesc root_desc;
    root_desc.child_mask = 1;
    root_desc.source_revision = 1;
    ASSERT_TRUE(asset.RegisterLFCNode(root, root_desc));
    const auto root_mesh = MakeLFCHostMesh(MakeQuadChunk(0.0f, 0), 0x804020);
    ASSERT_EQ(asset.UploadLFC_Async(root, root_mesh), GigaVoxelUpdateResult::kSuccess);

    constexpr GigaVoxelChunkId exact_id = 900;
    const auto exact_mesh = MakeQuadChunk(0.0f, 0x11u);
    ASSERT_EQ(asset.UploadChunk_Async(exact_id, {0, 0, 0},
        exact_mesh.subchunk_vertex_offsets, exact_mesh.subchunk_index_offsets,
        exact_mesh.subchunk_metadata, exact_mesh.vertices,
        exact_mesh.indices, exact_mesh.triangle_materials), GigaVoxelUpdateResult::kSuccess);

    // No L0 LFC node is registered. The exact TFC leaf must still suppress the
    // parent in both coverage sets instead of requiring an LFC registration.
    EXPECT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        const auto exact_info = asset.GetChunkDebugInfo(exact_id);
        const auto root_info = asset.GetChunkDebugInfo(asset.GetLFCChunkId(root));
        return exact_info.device_valid && root_info.device_valid
            && exact_info.representation == GigaVoxelChunkRepresentation::kTFC
            && !ContainsLFCKey(asset.GetLFCRasterSelection(), root)
            && !ContainsLFCKey(asset.GetLFCRTSelection(), root);
    })) << "exact TFC without an LFC leaf did not suppress its LFC parent";
}

void RunLFCEmptyVersionScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();
    GigaVoxelLFCStreamingConfig config;
    config.raster_split_distances.fill(0.0f);
    config.rt_split_distances.fill(0.0f);
    config.raster_node_screen_size = config.rt_node_screen_size = 0.0f;
    asset.SetLFCStreamingConfig(config);
    harness.view().camera_.position = {-32.0f, 16.0f, 16.0f};
    harness.view().camera_.direction = {1.0f, 0.0f, 0.0f};
    harness.view().camera_.far_plane = 10000.0f;

    const GigaVoxelLFCNodeKey leaf {{0, 0, 0}, 0};
    GigaVoxelLFCNodeDesc desc;
    desc.source_revision = 1;
    ASSERT_TRUE(asset.RegisterLFCNode(leaf, desc));
    const auto id = asset.GetLFCChunkId(leaf);
    const auto mesh = MakeLFCHostMesh(MakeQuadChunk(0.0f, 0), 0x804020);
    ASSERT_EQ(asset.UploadLFC_Async(leaf, mesh), GigaVoxelUpdateResult::kSuccess);
    harness.StepFrame();

    const GigaVoxelHostMesh empty;
    ASSERT_EQ(asset.UploadLFC_Async(leaf, empty), GigaVoxelUpdateResult::kSuccess);
    const auto empty_info = asset.GetChunkDebugInfo(id);
    EXPECT_TRUE(empty_info.host_valid);
    EXPECT_TRUE(empty_info.device_valid);
    EXPECT_TRUE(empty_info.device_empty);
    EXPECT_EQ(empty_info.device_revision, empty_info.host_revision);
    EXPECT_EQ(empty_info.stream_state, GigaVoxelDeviceStreamState::kResident);
    EXPECT_FALSE(asset.HasPendingLFCStreaming());
    EXPECT_FALSE(asset.GetChunkHandles().contains(id));

    harness.StepFrame();
    EXPECT_EQ(asset.GetLFCStreamingStats().host_nodes, 1u);
    EXPECT_EQ(asset.GetLFCStreamingStats().resident_nodes, 1u);
    EXPECT_EQ(asset.GetLFCStreamingStats().empty_nodes, 1u);
    EXPECT_FALSE(ContainsLFCKey(asset.GetLFCRasterSelection(), leaf));
    EXPECT_FALSE(ContainsLFCKey(asset.GetLFCRTSelection(), leaf));
    ASSERT_EQ(asset.UploadLFC_Async(leaf, mesh), GigaVoxelUpdateResult::kSuccess);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        const auto info = asset.GetChunkDebugInfo(id);
        return info.device_valid && !info.device_empty
            && info.device_revision == info.host_revision;
    }));
    harness.StepFrame();
    EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRasterSelection(), leaf));

    const auto before_stale = asset.GetChunkDebugInfo(id);
    auto stale_desc = desc;
    stale_desc.source_revision = 0;
    stale_desc.non_empty = false;
    EXPECT_EQ(asset.UploadLFC_Async(leaf, stale_desc, GigaVoxelHostMesh{}),
        GigaVoxelUpdateResult::kSuccess);
    const auto after_stale = asset.GetChunkDebugInfo(id);
    EXPECT_EQ(after_stale.host_revision, before_stale.host_revision);
    EXPECT_EQ(after_stale.device_revision, before_stale.device_revision);
    EXPECT_FALSE(after_stale.device_empty);

    desc.source_revision = 2;
    ASSERT_EQ(asset.UploadLFC_Async(leaf, desc, GigaVoxelHostMesh{}),
        GigaVoxelUpdateResult::kSuccess);
    const auto latest = asset.GetChunkDebugInfo(id);
    EXPECT_TRUE(latest.device_valid);
    EXPECT_TRUE(latest.device_empty);
    EXPECT_EQ(latest.host_revision, before_stale.host_revision + 1);
    EXPECT_EQ(latest.device_revision, latest.host_revision);
}

void RunLFCDependencyRetentionScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();
    GigaVoxelLFCStreamingConfig config;
    config.raster_split_distances.fill(1000.0f);
    config.raster_split_distances[0] = 0.0f;
    config.rt_split_distances = config.raster_split_distances;
    config.raster_node_screen_size = config.rt_node_screen_size = 0.0f;
    config.raster_hysteresis = config.rt_hysteresis = 0.0f;
    config.registration_grace_frames = 0;
    config.residency_margin = 0.0f;
    asset.SetLFCStreamingConfig(config);
    harness.view().camera_.position = {-32.0f, 16.0f, 16.0f};
    harness.view().camera_.direction = {1.0f, 0.0f, 0.0f};
    harness.view().camera_.far_plane = 10000.0f;

    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    GigaVoxelLFCNodeDesc root_desc;
    root_desc.child_mask = 0x0F;
    root_desc.source_revision = 1;
    ASSERT_TRUE(asset.RegisterLFCNode(root, root_desc));
    GigaVoxelLFCNodeDesc child_desc;
    child_desc.source_revision = 1;
    for (uint32_t index = 0; index < 4; ++index) {
        const auto child = GetGigaVoxelLFCChildKey(root, index);
        child_desc.non_empty = index == 0;
        ASSERT_TRUE(asset.RegisterLFCNode(child, child_desc));
        if (index == 0) {
            ASSERT_EQ(asset.UploadLFC_Async(child, GigaVoxelHostMesh{}),
                GigaVoxelUpdateResult::kSuccess);
        }
    }
    for (uint32_t frame = 0; frame < 4; ++frame) harness.StepFrame();

    EXPECT_EQ(asset.GetLFCStreamingStats().registered_nodes, 5u);
    EXPECT_EQ(asset.GetLFCStreamingStats().resident_nodes, 1u);
    EXPECT_EQ(asset.GetLFCRasterTargetSelection().size(), 4u);
    EXPECT_EQ(asset.GetLFCRTTargetSelection().size(), 4u);
    EXPECT_TRUE(asset.GetLFCRasterSelection().empty());
    EXPECT_TRUE(asset.GetLFCRTSelection().empty());
    EXPECT_TRUE(asset.GetChunkDebugInfo(asset.GetLFCChunkId(root)).valid);
    EXPECT_EQ(asset.GetLFCDeviceWorkingChunkSet().size(), 1u);
    for (uint32_t index = 0; index < 4; ++index) {
        const auto child = GetGigaVoxelLFCChildKey(root, index);
        const auto info = asset.GetChunkDebugInfo(asset.GetLFCChunkId(child));
        ASSERT_TRUE(info.valid);
        EXPECT_EQ(info.device_valid, index == 0);
        EXPECT_EQ(info.device_empty, index == 0);
    }
}

// A node of the ideal cut is requested while it is unknown and registers
// later. The tick after the registration is the node pass's request under the
// same key; the sweep of the requests sent to unknown nodes must leave it.
void RunLFCRequestAfterRegistrationScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();
    GigaVoxelLFCStreamingConfig config;
    config.raster_split_distances.fill(1000.0f);
    config.raster_split_distances[0] = 0.0f;
    config.rt_split_distances.fill(0.0f);
    config.raster_node_screen_size = config.rt_node_screen_size = 0.0f;
    config.raster_hysteresis = config.rt_hysteresis = 0.0f;
    config.residency_margin = 0.0f;
    asset.SetLFCStreamingConfig(config);
    harness.view().camera_.position = {-32.0f, 16.0f, 16.0f};
    harness.view().camera_.direction = {1.0f, 0.0f, 0.0f};
    harness.view().camera_.far_plane = 10000.0f;

    const auto find_request = [](const std::vector<GigaVoxelLFCRequest> & requests,
                                 GigaVoxelLFCNodeKey key) -> const GigaVoxelLFCRequest * {
        const auto it = std::find_if(requests.begin(), requests.end(),
            [&](const auto & request) { return request.key == key; });
        return it != requests.end() ? &*it : nullptr;
    };
    const auto has_reason = [](const GigaVoxelLFCRequest & request,
                               GigaVoxelLFCRequestReasonFlagBits bit) {
        return (request.reason_mask.flags & static_cast<uint32_t>(bit)) != 0u;
    };

    // Only the root is known. Its children are requested as unknown nodes.
    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    GigaVoxelLFCNodeDesc root_desc;
    root_desc.child_mask = 0x0F;
    root_desc.source_revision = 1;
    ASSERT_TRUE(asset.RegisterLFCNode(root, root_desc));
    std::array<GigaVoxelLFCNodeKey, 4> children {
        GetGigaVoxelLFCChildKey(root, 0), GetGigaVoxelLFCChildKey(root, 1),
        GetGigaVoxelLFCChildKey(root, 2), GetGigaVoxelLFCChildKey(root, 3)
    };
    harness.StepFrame();
    const auto unknown_requests = asset.ConsumeLFCRequests();
    for (const auto & child : children) {
        const auto * request = find_request(unknown_requests, child);
        ASSERT_NE(request, nullptr);
        EXPECT_TRUE(has_reason(*request, GigaVoxelLFCRequestReasonFlagBits::kRaster));
        EXPECT_TRUE(request->needs_payload);
    }

    // One child registers with content but without a mesh; another registers
    // empty and leaves the ideal cut.
    GigaVoxelLFCNodeDesc content_desc;
    content_desc.source_revision = 1;
    ASSERT_TRUE(asset.RegisterLFCNode(children[0], content_desc));
    auto empty_desc = content_desc;
    empty_desc.non_empty = false;
    ASSERT_TRUE(asset.RegisterLFCNode(children[1], empty_desc));
    harness.StepFrame();
    const auto registered_requests = asset.ConsumeLFCRequests();
    const auto * content = find_request(registered_requests, children[0]);
    ASSERT_NE(content, nullptr);
    EXPECT_TRUE(has_reason(*content, GigaVoxelLFCRequestReasonFlagBits::kRaster));
    EXPECT_TRUE(content->needs_payload);
    EXPECT_EQ(content->minimum_revision, 1u);
    const auto * empty = find_request(registered_requests, children[1]);
    ASSERT_NE(empty, nullptr);
    EXPECT_EQ(empty->reason_mask.flags, 0u);
    EXPECT_FALSE(empty->needs_payload);
    EXPECT_EQ(find_request(registered_requests, children[2]), nullptr);
    EXPECT_EQ(find_request(registered_requests, children[3]), nullptr);

    // The mesh arrives. The request stays and drops its payload flag.
    ASSERT_EQ(asset.UploadLFC_Async(children[0],
        MakeLFCHostMesh(MakeQuadChunk(0.0f, 0), 0x804020)), GigaVoxelUpdateResult::kSuccess);
    harness.StepFrame();
    const auto * uploaded = find_request(asset.ConsumeLFCRequests(), children[0]);
    ASSERT_NE(uploaded, nullptr);
    EXPECT_TRUE(has_reason(*uploaded, GigaVoxelLFCRequestReasonFlagBits::kRaster));
    EXPECT_FALSE(uploaded->needs_payload);
}

void RunRTInstanceLifecycleScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();
    auto & table = harness.instance().GetRTInstances().GetTable();
    const auto mesh = MakeQuadChunk(0.0f, 0x11u);
    constexpr GigaVoxelChunkId first_id = 1100;
    constexpr GigaVoxelChunkId second_id = 1101;
    const auto upload = [&](GigaVoxelChunkId id, GigaVoxelChunkCoord coord) {
        ASSERT_EQ(GigaVoxelUpdateResult::kSuccess, asset.UploadChunk_Async(id, coord,
            mesh.subchunk_vertex_offsets, mesh.subchunk_index_offsets,
            mesh.subchunk_metadata, mesh.vertices, mesh.indices, mesh.triangle_materials));
    };
    struct ObservedBuild {
        bool recreate = false;
        bool rewrite_all = false;
        uint32_t reused_slots = 0;
        std::vector<uint32_t> writes;
        std::vector<uint32_t> updates;
    };
    const auto consume_build = [&] {
        const auto plan = table.PrepareBuild(harness.view().render_base_);
        ObservedBuild result {plan.recreate, plan.rewrite_all, plan.reused_slot_count,
            std::vector<uint32_t>(plan.write_slots.begin(), plan.write_slots.end()),
            std::vector<uint32_t>(plan.update_slots.begin(), plan.update_slots.end())};
        if (plan.recreate && !table.GetPTLAS()) {
            const auto sizes = RHI::Get().GetPartitionedTLASBuildSizes(plan.input);
            table.SetPTLAS(RHI::Get().CreatePartitionedTLAS(
                sizes.acceleration_structure_size, plan.input));
        }
        table.FinishBuild(plan);
        return result;
    };

    upload(first_id, {0, 0, 0});
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return harness.instance().GetPartitionedBLASInstances().size() == 1;
    }));
    ASSERT_EQ(1u, table.GetSlotStorageCount());
    constexpr uint32_t first_slot = 0;
    const uint32_t first_generation = table.GetSlotGeneration(first_slot);
    const auto initial = consume_build();
    EXPECT_TRUE(initial.recreate);
    EXPECT_TRUE(initial.rewrite_all);

    upload(second_id, {1, 0, 0});
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return harness.instance().GetPartitionedBLASInstances().size() == 2;
    }));
    ASSERT_EQ(2u, table.GetSlotStorageCount());
    EXPECT_TRUE(table.IsSlotPresent(first_slot));
    EXPECT_EQ(first_generation, table.GetSlotGeneration(first_slot));
    const auto addition = consume_build();
    EXPECT_FALSE(addition.recreate);
    EXPECT_FALSE(addition.rewrite_all);
    EXPECT_EQ(std::vector<uint32_t>({1}), addition.writes);
    EXPECT_TRUE(addition.updates.empty());

    const auto original_desc = table.GetSlotDescriptor(first_slot);
    auto replacement_desc = original_desc;
    replacement_desc.blas = table.GetSlotDescriptor(1).blas;
    const RTInstanceHandle current_first {first_slot, table.GetSlotGeneration(first_slot)};
    harness.instance().GetRTInstances().UpdateInstance(current_first, replacement_desc);
    harness.instance().GetRTInstances().UpdateInstance(current_first, original_desc);
    const auto blas_update = consume_build();
    EXPECT_FALSE(blas_update.recreate);
    EXPECT_TRUE(blas_update.writes.empty());
    EXPECT_EQ(std::vector<uint32_t>({first_slot}), blas_update.updates);

    harness.view().camera_.position = kCameraMid + glm::vec3(32.0f, 0.0f, 0.0f);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return asset.GetChunkDebugInfo(first_id).representation == GigaVoxelChunkRepresentation::kTFC
            && asset.GetChunkDebugInfo(second_id).representation == GigaVoxelChunkRepresentation::kTFC;
    }));
    auto partitions = harness.instance().GetPartitionedBLASInstances();
    ASSERT_EQ(2u, partitions.size());
    EXPECT_EQ(partitions[0].partition_index, partitions[1].partition_index);
    EXPECT_EQ(first_generation, table.GetSlotGeneration(first_slot));
    consume_build();

    harness.view().camera_.position = kCameraNear;
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return asset.GetChunkDebugInfo(first_id).representation == GigaVoxelChunkRepresentation::kVC
            && asset.GetChunkDebugInfo(second_id).representation == GigaVoxelChunkRepresentation::kVC;
    }));
    consume_build();

    asset.RemoveChunk(first_id);
    harness.StepFrame();
    EXPECT_FALSE(table.IsSlotPresent(first_slot));
    EXPECT_FALSE(table.IsSlotTraceActive(first_slot));
    EXPECT_EQ(nullptr, table.GetSlotDescriptor(first_slot).blas);
    const auto removal = consume_build();
    EXPECT_EQ(std::vector<uint32_t>({first_slot}), removal.writes);
    EXPECT_TRUE(removal.updates.empty());

    upload(first_id, {0, 0, 0});
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return harness.instance().GetPartitionedBLASInstances().size() == 2;
    }));
    EXPECT_TRUE(table.IsSlotPresent(first_slot));
    EXPECT_NE(first_generation, table.GetSlotGeneration(first_slot));
    const auto restoration = consume_build();
    EXPECT_EQ(1u, restoration.reused_slots);
    EXPECT_EQ(std::vector<uint32_t>({first_slot}), restoration.writes);
    harness.instance().GetRTInstances().RemoveInstance({first_slot, first_generation});
    EXPECT_TRUE(table.IsSlotPresent(first_slot));

    auto second_instance = GigaVoxelInstance::Create(&harness.scene(), harness.instance().GetGigaVoxel());
    ASSERT_TRUE(second_instance);
    harness.StepFrame(second_instance.Raw());
    consume_build();
    std::set<uint32_t> first_partitions;
    std::set<uint32_t> second_partitions;
    for (const auto & desc : harness.instance().GetPartitionedBLASInstances())
        first_partitions.insert(desc.partition_index);
    for (const auto & desc : second_instance->GetPartitionedBLASInstances())
        second_partitions.insert(desc.partition_index);
    EXPECT_EQ(2u, first_partitions.size());
    EXPECT_EQ(2u, second_partitions.size());
    for (const uint32_t partition : first_partitions)
        EXPECT_FALSE(second_partitions.contains(partition));
    second_instance.SafeRelease();
}

} // namespace

TEST(RendererGigaVoxelStreamingTest, RTInstanceLifecycleDedicatedTransferQueue) {
    RunRTInstanceLifecycleScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, RTInstanceLifecycleForcedTransferFallback) {
    RunRTInstanceLifecycleScenario(true);
}

TEST(RendererGigaVoxelStreamingTest, StreamingLifecycleDedicatedTransferQueue) {
    RunStreamingScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, StreamingLifecycleForcedTransferFallback) {
    RunStreamingScenario(true);
}

TEST(RendererGigaVoxelStreamingTest, LFCLifecycleDedicatedTransferQueue) {
    RunLFCScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, LFCLifecycleForcedTransferFallback) {
    RunLFCScenario(true);
}

TEST(RendererGigaVoxelStreamingTest, LFCExactCoverageWithoutLeafDedicatedTransferQueue) {
    RunLFCExactCoverageWithoutLeafScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, LFCExactCoverageWithoutLeafForcedTransferFallback) {
    RunLFCExactCoverageWithoutLeafScenario(true);
}

TEST(RendererGigaVoxelStreamingTest, LFCEmptyVersionDedicatedTransferQueue) {
    RunLFCEmptyVersionScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, LFCEmptyVersionForcedTransferFallback) {
    RunLFCEmptyVersionScenario(true);
}

TEST(RendererGigaVoxelStreamingTest, LFCDependencyRetentionDedicatedTransferQueue) {
    RunLFCDependencyRetentionScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, LFCDependencyRetentionForcedTransferFallback) {
    RunLFCDependencyRetentionScenario(true);
}

TEST(RendererGigaVoxelStreamingTest, LFCRequestAfterRegistrationDedicatedTransferQueue) {
    RunLFCRequestAfterRegistrationScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, LFCRequestAfterRegistrationForcedTransferFallback) {
    RunLFCRequestAfterRegistrationScenario(true);
}

int main(int argc, char ** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
