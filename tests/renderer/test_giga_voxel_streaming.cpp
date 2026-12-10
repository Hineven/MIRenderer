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

bool SameBounds(const AABB & a, const AABB & b) {
    return a.min == b.min && a.max == b.max;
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

TEST(GigaVoxelHostCacheTest, LRUSkipsPinnedEntries) {
    GigaVoxelHostCache cache;
    const auto fill = [&](GigaVoxelChunkId id) {
        auto entry = cache.Acquire(GigaVoxelHostCacheKey::Exact(id));
        entry->mesh.vertices.resize(1);
        entry->mesh.indices.resize(3);
        entry->mesh.triangle_materials.resize(1);
        cache.RefreshAccounting(*entry);
        return entry;
    };
    auto a = fill(1);
    auto b = fill(2);
    auto c = fill(3);
    const size_t entry_bytes = a->mesh.GetSourceBytes();
    auto config = cache.GetConfig();
    config.budget_bytes = entry_bytes * 2;
    cache.SetConfig(config);
    b = {};
    cache.TrimToBudget();
    EXPECT_TRUE(cache.Find(GigaVoxelHostCacheKey::Exact(1)));
    EXPECT_FALSE(cache.Find(GigaVoxelHostCacheKey::Exact(2)));
    EXPECT_TRUE(cache.Find(GigaVoxelHostCacheKey::Exact(3)));

    config.budget_bytes = entry_bytes;
    cache.SetConfig(config);
    c = {};
    cache.TrimToBudget();
    EXPECT_TRUE(cache.Find(GigaVoxelHostCacheKey::Exact(1)));
    EXPECT_FALSE(cache.Find(GigaVoxelHostCacheKey::Exact(3)));
}

TEST(GigaVoxelHostCacheTest, InvalidatedPinnedEntryDoesNotPolluteAccounting) {
    GigaVoxelHostCache cache;
    const auto key = GigaVoxelHostCacheKey::Exact(7);
    auto old = cache.Acquire(key);
    old->mesh.vertices.resize(1);
    old->mesh.indices.resize(3);
    old->mesh.triangle_materials.resize(1);
    cache.RefreshAccounting(*old);
    cache.Invalidate(key);
    EXPECT_EQ(cache.GetStats().geometry_bytes, 0u);

    auto replacement = cache.Acquire(key);
    replacement->mesh.vertices.resize(1);
    replacement->mesh.indices.resize(3);
    replacement->mesh.triangle_materials.resize(1);
    cache.RefreshAccounting(*replacement);
    const size_t replacement_bytes = replacement->mesh.GetSourceBytes();
    old->mesh.vertices.resize(100);
    cache.RefreshAccounting(*old);
    EXPECT_EQ(cache.GetStats().geometry_bytes, replacement_bytes);
}

TEST(GigaVoxelHostCacheTest, RetainedCapacityAndEntryCountAreBounded) {
    GigaVoxelHostCache cache;
    auto config = cache.GetConfig();
    config.max_entry_count = 1;
    cache.SetConfig(config);

    const auto first_key = GigaVoxelHostCacheKey::Exact(1);
    auto first = cache.Acquire(first_key);
    first->serialized_blas.resize(4096);
    cache.RefreshAccounting(*first);
    const size_t retained_bytes = first->serialized_blas.capacity();
    first->serialized_blas.resize(1);
    cache.RefreshAccounting(*first);
    EXPECT_EQ(cache.GetStats().blas_bytes, retained_bytes);
    first = {};

    auto second = cache.Acquire(GigaVoxelHostCacheKey::Exact(2));
    cache.TrimToBudget();
    EXPECT_EQ(cache.GetStats().entry_count, 1u);
    EXPECT_FALSE(cache.Find(first_key));
    EXPECT_EQ(cache.GetStats().blas_bytes, 0u);

    second = {};
    second = cache.Acquire(GigaVoxelHostCacheKey::Exact(3));
    EXPECT_EQ(cache.GetStats().entry_count, 1u);
    second->serialized_blas.resize(32);
    cache.RefreshAccounting(*second);
    EXPECT_GT(cache.GetStats().blas_bytes, 0u);
    config.enabled = false;
    cache.SetConfig(config);
    EXPECT_EQ(second->serialized_blas.capacity(), 0u);
    EXPECT_EQ(cache.GetStats().entry_count, 0u);
    EXPECT_EQ(cache.GetStats().blas_bytes, 0u);
}

TEST(GigaVoxelHostCacheTest, FullyPinnedCapacityRejectsRetentionAndRecovers) {
    GigaVoxelHostCache cache;
    auto config = cache.GetConfig();
    config.max_entry_count = 1;
    cache.SetConfig(config);

    const auto first_key = GigaVoxelHostCacheKey::Exact(1);
    const auto second_key = GigaVoxelHostCacheKey::Exact(2);
    const auto third_key = GigaVoxelHostCacheKey::Exact(3);
    auto first = cache.Acquire(first_key);
    auto second = cache.Acquire(second_key);
    EXPECT_EQ(cache.GetStats().entry_count, 1u);
    EXPECT_TRUE(cache.Find(first_key));
    EXPECT_FALSE(cache.Find(second_key));

    // Admission follows the same capacity rule and leaves the caller's entry
    // usable when every retained entry is pinned.
    cache.Admit(second);
    EXPECT_EQ(cache.GetStats().entry_count, 1u);
    EXPECT_FALSE(cache.Find(second_key));

    first = {};
    auto third = cache.Acquire(third_key);
    EXPECT_EQ(cache.GetStats().entry_count, 1u);
    EXPECT_FALSE(cache.Find(first_key));
    EXPECT_TRUE(cache.Find(third_key));
    EXPECT_FALSE(cache.Find(second_key));
}

TEST(GigaVoxelHostCacheTest, BoundedEvictionScansRotatePinnedEntries) {
    GigaVoxelHostCache cache;
    auto config = cache.GetConfig();
    config.max_entry_count = 300;
    config.budget_bytes = 0;
    cache.SetConfig(config);

    std::vector<TRef<GigaVoxelHostCacheEntry>> entries;
    for (uint32_t i = 0; i < 300; ++i) {
        auto entry = cache.Acquire(GigaVoxelHostCacheKey::Exact(i));
        entry->serialized_blas.resize(1);
        cache.RefreshAccounting(*entry);
        entries.push_back(std::move(entry));
    }
    // Entry 299 begins at MRU, beyond the 256 entries visited from the tail.
    // The first bounded scan rotates the pinned prefix and leaves it for the
    // next call instead of scanning the whole list at once.
    entries[299] = {};
    cache.TrimToBudget();
    EXPECT_EQ(cache.GetStats().entry_count, 300u);
    cache.TrimToBudget();
    EXPECT_EQ(cache.GetStats().entry_count, 299u);
    EXPECT_FALSE(cache.Find(GigaVoxelHostCacheKey::Exact(299)));
}

// =============================================================================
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
        kLifecycleChunk, 0, true, {},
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
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames * 2, [&] {
        const auto & cache_stats = asset.GetHostCacheStats();
        return cache_stats.blas_downloads != 0 && cache_stats.pending_downloads == 0;
    })) << "initial exact-chunk BLAS download never completed";
    const auto blas_builds_before_restore = harness.view().cpu_profile_.giga_voxel_blas_build_count;
    const auto blas_restores_before = asset.GetHostCacheStats().blas_restores;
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
    EXPECT_GT(asset.GetHostCacheStats().blas_restores, blas_restores_before);
    EXPECT_EQ(harness.view().cpu_profile_.giga_voxel_blas_build_count, blas_builds_before_restore);
    harness.ExpectChunkVerticesMatch(kLifecycleChunk, original_mesh);

    auto disabled_cache = asset.GetHostCacheConfig();
    disabled_cache.enabled = false;
    asset.SetHostCacheConfig(disabled_cache);
    const auto builds_without_cache = harness.view().cpu_profile_.giga_voxel_blas_build_count;
    const auto restores_without_cache = asset.GetHostCacheStats().blas_restores;
    harness.view().camera_.position = kCameraFar;
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return !asset.GetChunkDebugInfo(kLifecycleChunk).device_valid;
    }));
    harness.view().camera_.position = kCameraNear;
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return is_resident(kLifecycleChunk);
    })) << "chunk was never restored with the host cache disabled";
    EXPECT_GT(harness.view().cpu_profile_.giga_voxel_blas_build_count, builds_without_cache);
    EXPECT_EQ(asset.GetHostCacheStats().blas_restores, restores_without_cache);
    disabled_cache.enabled = true;
    asset.SetHostCacheConfig(disabled_cache);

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
    EXPECT_EQ(asset.GetLFCRasterCut(), asset.GetLFCRTCut());
    const auto initial_requests = asset.ConsumeLFCRequests();
    EXPECT_EQ(initial_requests.size(), 7u);
    const auto find_request = [](const std::vector<GigaVoxelLFCRequest> & requests,
                                 GigaVoxelLFCNodeKey key) -> const GigaVoxelLFCRequest * {
        const auto it = std::find_if(requests.begin(), requests.end(),
            [&](const auto & request) { return request.key == key; });
        return it != requests.end() ? &*it : nullptr;
    };
    const auto * request = find_request(initial_requests, root);
    ASSERT_NE(request, nullptr);
    EXPECT_NE(request->reason_mask.flags & static_cast<uint32_t>(GigaVoxelLFCRequestReasonFlagBits::kRaster), 0u);
    EXPECT_NE(request->reason_mask.flags & static_cast<uint32_t>(GigaVoxelLFCRequestReasonFlagBits::kRT), 0u);
    EXPECT_TRUE(request->needs_payload);
    for (const auto & child : children) {
        const auto * child_request = find_request(initial_requests, child);
        ASSERT_NE(child_request, nullptr);
        EXPECT_NE(child_request->reason_mask.flags & static_cast<uint32_t>(GigaVoxelLFCRequestReasonFlagBits::kRaster), 0u);
        EXPECT_NE(child_request->reason_mask.flags & static_cast<uint32_t>(GigaVoxelLFCRequestReasonFlagBits::kRT), 0u);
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
    })) << "LFC parent and off-axis nodes never became jointly ready";
    EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRasterVisible(), root));
    EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRTVisible(), negative));
    EXPECT_EQ(asset.GetLFCStreamingStats().raster_unresolved_nodes, 0u);
    const auto root_id = asset.GetLFCChunkId(root);
    ASSERT_NE(root_id, kInvalidGigaVoxelChunkId);
    harness.ExpectChunkMaterialMode(root_id, GIGA_VOXEL_MATERIAL_MODE_DIRECT_RGB8);

    // A ready child waits for its siblings until the parent splits. Its
    // payload stays until then: the parent's request keeps the child required.
    ASSERT_EQ(asset.UploadLFC_Async(children[0], side_mesh), GigaVoxelUpdateResult::kSuccess);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return asset.GetLFCStreamingStats().resident_nodes == 4;
    }));
    harness.StepFrame();
    harness.StepFrame();
    EXPECT_TRUE(asset.GetChunkDebugInfo(asset.GetLFCChunkId(children[0])).device_valid);
    EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRasterVisible(), root));

    harness.StepFrame();
    const auto rt_before = asset.GetLFCRTVisible();
    const auto rt_revision_before = asset.GetLFCStreamingStats().rt_instances_revision;
    const auto regular_revision_before = asset.GetInstancesRevision();
    std::vector<uint32_t> instance_ids_before;
    for (const auto & instance : harness.instance().GetPartitionedBLASInstances())
        instance_ids_before.push_back(instance.instance_custom_index);

    harness.view().camera_.direction = {-1.0f, 0.0f, 0.0f};
    harness.StepFrame();
    EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRasterVisible(), negative));
    EXPECT_FALSE(ContainsLFCKey(asset.GetLFCRasterVisible(), positive));
    EXPECT_EQ(asset.GetLFCRTVisible(), rt_before);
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
        return !ContainsLFCKey(asset.GetLFCRasterVisible(), root)
            && std::ranges::all_of(children, [&](const auto & key) {
                return ContainsLFCKey(asset.GetLFCRasterVisible(), key);
            });
    })) << "raster never refined the ready sibling group";
    EXPECT_FALSE(ContainsLFCKey(asset.GetLFCRTVisible(), root));
    for (const auto & child : children) {
        EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRTVisible(), child));
    }
    EXPECT_EQ(asset.GetLFCRasterCut(), asset.GetLFCRTCut());
    EXPECT_EQ(harness.instance().GetPartitionedBLASInstances().size(), 6u);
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
    EXPECT_EQ(asset.GetLFCStreamingStats().resident_nodes, 6u);
    EXPECT_EQ(harness.instance().GetPartitionedBLASInstances().size(), 6u);
    asset.SetLFCStreamingConfig(config);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames * 2, [&] {
        return asset.GetLFCStreamingStats().resident_nodes == 6
            && harness.instance().GetPartitionedBLASInstances().size() == 6;
    })) << "shared-cut LFC device payloads never recovered from the host meshes";

    asset.ConsumeLFCRequests();
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames * 2, [&] {
        const auto & cache_stats = asset.GetHostCacheStats();
        return cache_stats.blas_downloads != 0 && cache_stats.pending_downloads == 0;
    })) << "initial LFC BLAS downloads never completed";
    const auto blas_builds_before_restore = harness.view().cpu_profile_.giga_voxel_blas_build_count;
    // The root left the shared cut when its siblings published. Exercise host
    // eviction and replacement on a child that remains selected by both consumers.
    const auto active_key = children[0];
    const auto active_id = asset.GetLFCChunkId(active_key);
    auto active_desc = leaf_desc;
    asset.EvictLFCHost(active_key);
    harness.StepFrame();
    const auto host_requests = asset.ConsumeLFCRequests();
    request = find_request(host_requests, active_key);
    ASSERT_NE(request, nullptr);
    EXPECT_TRUE(request->needs_payload);
    // Host eviction requests a replacement host copy but does not remove the
    // device version that is already published.
    EXPECT_TRUE(asset.GetChunkDebugInfo(active_id).device_valid);
    EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRTVisible(), active_key));
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        const auto info = asset.GetChunkDebugInfo(active_id);
        return info.device_valid && info.device_revision == info.host_revision
            && asset.GetHostCacheStats().geometry_cache_hits != 0;
    })) << "LFC host cache restore did not preserve the published payload";
    EXPECT_EQ(harness.view().cpu_profile_.giga_voxel_blas_build_count, blas_builds_before_restore);
    EXPECT_GE(asset.GetHostCacheStats().geometry_cache_hits, 1u);

    const auto stale_quad = MakeQuadChunk(10.0f, 0);
    const auto replacement_quad = MakeQuadChunk(20.0f, 0);
    ASSERT_EQ(asset.UploadLFC_Async(active_key, MakeLFCHostMesh(stale_quad, 0xFFFFFF)),
        GigaVoxelUpdateResult::kSuccess);
    harness.StepFrame();
    ASSERT_EQ(asset.UploadLFC_Async(active_key, MakeLFCHostMesh(replacement_quad, 0xC0C0C0)),
        GigaVoxelUpdateResult::kSuccess);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames * 2, [&] {
        return !asset.HasPendingLFCStreaming();
    })) << "stale LFC upload never settled";
    const auto replacement_info = asset.GetChunkDebugInfo(active_id);
    EXPECT_EQ(replacement_info.device_revision, replacement_info.host_revision);
    EXPECT_EQ(replacement_info.host_revision, 4u);
    harness.ExpectChunkVerticesMatch(active_id, replacement_quad);

    asset.ConsumeLFCRequests();
    active_desc.source_revision = 2;
    ASSERT_TRUE(asset.RegisterLFCNode(active_key, active_desc));
    harness.StepFrame();
    EXPECT_TRUE(asset.GetChunkDebugInfo(active_id).device_valid);
    EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRTVisible(), active_key));
    const auto revision_requests = asset.ConsumeLFCRequests();
    request = find_request(revision_requests, active_key);
    ASSERT_NE(request, nullptr);
    EXPECT_EQ(request->minimum_revision, 2u);
    EXPECT_TRUE(request->needs_payload);
    ASSERT_EQ(asset.UploadLFC_Async(active_key, MakeLFCHostMesh(replacement_quad, 0xC0C0C0)),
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
        return harness.instance().GetPartitionedBLASInstances().size() == 6;
    }));
    EXPECT_EQ(asset.GetLFCRasterCut(), asset.GetLFCRTCut());
}

// Children a cut parent waits for keep uploading across later ticks when the
// per-frame budget runs out, without any further host event.
void RunLFCUploadBacklogScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();
    GigaVoxelLFCStreamingConfig config;
    config.raster_split_distances.fill(1000.0f);
    config.raster_split_distances[0] = 0.0f;
    config.rt_split_distances.fill(0.0f);
    config.raster_node_screen_size = config.rt_node_screen_size = 0.0f;
    config.raster_hysteresis = config.rt_hysteresis = 0.0f;
    config.host_budget_bytes = 4u << 20;
    config.device_budget_bytes = 4u << 20;
    config.max_uploads_per_frame = 1;
    config.max_blas_builds_per_frame = 1;
    asset.SetLFCStreamingConfig(config);
    // The whole quad stays in the frustum, as in the lifecycle scenario.
    harness.view().camera_.position = {16.0f, 64.0f, -200.0f};
    harness.view().camera_.direction = {0.0f, 0.0f, 1.0f};
    harness.view().camera_.far_plane = 10000.0f;
    harness.view().film_width_ = 1920;
    harness.view().film_height_ = 1080;

    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    std::array<GigaVoxelLFCNodeKey, 4> children {
        GetGigaVoxelLFCChildKey(root, 0), GetGigaVoxelLFCChildKey(root, 1),
        GetGigaVoxelLFCChildKey(root, 2), GetGigaVoxelLFCChildKey(root, 3)
    };
    GigaVoxelLFCNodeDesc root_desc;
    root_desc.child_mask = 0x0F;
    root_desc.source_revision = 1;
    GigaVoxelLFCNodeDesc leaf_desc;
    leaf_desc.source_revision = 1;
    ASSERT_TRUE(asset.RegisterLFCNode(root, root_desc));
    for (const auto & child : children) ASSERT_TRUE(asset.RegisterLFCNode(child, leaf_desc));

    // Every host version arrives in the same frame: five uploads behind a
    // budget of one per frame.
    ASSERT_EQ(asset.UploadLFC_Async(root, MakeLFCHostMesh(MakeQuadChunk(0.0f, 0), 0x804020)),
        GigaVoxelUpdateResult::kSuccess);
    for (size_t i = 0; i < children.size(); ++i) {
        const auto mesh = MakeLFCHostMesh(MakeQuadChunk(float(i + 1), 0), 0x40C040 + uint32_t(i));
        ASSERT_EQ(asset.UploadLFC_Async(children[i], mesh), GigaVoxelUpdateResult::kSuccess);
    }

    // The backlog never bypasses the budget: at most one upload starts a frame.
    uint32_t max_starts_per_frame = 0;
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        max_starts_per_frame = std::max(max_starts_per_frame,
            asset.GetStreamingStats().uploads_started);
        return std::ranges::all_of(children, [&](const auto & key) {
            return ContainsLFCKey(asset.GetLFCRasterVisible(), key);
        });
    })) << "raster never refined into the backlogged children";
    EXPECT_EQ(max_starts_per_frame, 1u);
    EXPECT_FALSE(ContainsLFCKey(asset.GetLFCRasterVisible(), root));
    for (const auto & child : children) {
        EXPECT_TRUE(asset.GetChunkDebugInfo(asset.GetLFCChunkId(child)).device_valid);
    }
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] { return !asset.HasPendingLFCStreaming(); }))
        << "backlogged uploads never settled";
    EXPECT_EQ(asset.GetLFCStreamingStats().uploading_nodes, 0u);
}

// A request raised while a node is unregistered binds the residency of the
// node once it registers, even when the ring does not revisit the parent in
// the tick that first evaluates the new node.
void RunLFCRequestBeforeRegistrationScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();
    GigaVoxelLFCStreamingConfig config;
    config.raster_split_distances.fill(1000.0f);
    config.raster_split_distances[0] = 0.0f;
    config.rt_split_distances.fill(0.0f);
    config.raster_node_screen_size = config.rt_node_screen_size = 0.0f;
    config.raster_hysteresis = config.rt_hysteresis = 0.0f;
    config.host_budget_bytes = 4u << 20;
    config.device_budget_bytes = 4u << 20;
    // One cut visit a frame: the parent visited in a tick is the one whose
    // children are requested again, the other is not.
    config.max_cut_visits_per_frame = 1;
    config.max_uploads_per_frame = 8;
    config.max_blas_builds_per_frame = 8;
    asset.SetLFCStreamingConfig(config);
    harness.view().camera_.position = {96.0f, 64.0f, -200.0f};
    harness.view().camera_.direction = {0.0f, 0.0f, 1.0f};
    harness.view().camera_.far_plane = 10000.0f;
    harness.view().film_width_ = 1920;
    harness.view().film_height_ = 1080;

    const GigaVoxelLFCNodeKey west {{0, 0, 0}, 1};
    const GigaVoxelLFCNodeKey east {{2, 0, 0}, 1};
    const std::array<GigaVoxelLFCNodeKey, 2> parents {west, east};
    std::array<std::array<GigaVoxelLFCNodeKey, 4>, 2> children {};
    GigaVoxelLFCNodeDesc parent_desc;
    parent_desc.child_mask = 0x0F;
    parent_desc.source_revision = 1;
    GigaVoxelLFCNodeDesc leaf_desc;
    leaf_desc.source_revision = 1;
    for (uint32_t p = 0; p < parents.size(); ++p) {
        ASSERT_TRUE(asset.RegisterLFCNode(parents[p], parent_desc));
        for (uint32_t c = 0; c < 4; ++c) children[p][c] = GetGigaVoxelLFCChildKey(parents[p], c);
    }

    // Both parents request their still unregistered children.
    for (uint32_t frame = 0; frame < 4; ++frame) harness.StepFrame();
    asset.ConsumeLFCRequests();
    for (uint32_t p = 0; p < parents.size(); ++p) {
        for (uint32_t c = 0; c < 4; ++c) {
            const auto mesh = MakeLFCHostMesh(MakeQuadChunk(float(p * 4 + c + 1), 0), 0x40C040 + c);
            ASSERT_EQ(asset.UploadLFC_Async(children[p][c], leaf_desc, mesh), GigaVoxelUpdateResult::kSuccess);
        }
    }

    const auto all_children_selected = [&] {
        for (const auto & group : children) {
            for (const auto & child : group) {
                if (!ContainsLFCKey(asset.GetLFCRasterVisible(), child)) return false;
            }
        }
        return true;
    };
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, all_children_selected))
        << "a parent never refined into children requested before their registration";
    for (const auto & parent : parents) {
        EXPECT_FALSE(ContainsLFCKey(asset.GetLFCRasterVisible(), parent));
    }
}

// Cut nodes are maintained by the ring visits, one per frame here. The view
// turning changes at most one node a tick, every node is right again within
// one round, and the statistics follow the visits exactly.
void RunLFCRollingMaintenanceScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();
    GigaVoxelLFCStreamingConfig config;
    config.raster_split_distances.fill(0.0f);
    config.rt_split_distances.fill(0.0f);
    config.raster_node_screen_size = config.rt_node_screen_size = 0.0f;
    config.max_cut_visits_per_frame = 1;
    asset.SetLFCStreamingConfig(config);
    harness.view().camera_.position = {-96.0f, 32.0f, 16.0f};
    harness.view().camera_.direction = {1.0f, 0.0f, 0.0f};
    harness.view().camera_.far_plane = 10000.0f;
    harness.view().film_width_ = 1920;
    harness.view().film_height_ = 1080;

    // Three leaves in a row along z, each the root of its own tree.
    std::array<GigaVoxelLFCNodeKey, 3> leaves {};
    for (uint32_t i = 0; i < leaves.size(); ++i) leaves[i] = GigaVoxelLFCNodeKey {{0, 0, int32_t(i) * 8}, 0};
    GigaVoxelLFCNodeDesc leaf_desc;
    leaf_desc.source_revision = 1;
    for (uint32_t i = 0; i < leaves.size(); ++i) {
        const auto mesh = MakeLFCHostMesh(MakeQuadChunk(float(i), 0), 0x40C040 + i);
        ASSERT_EQ(asset.UploadLFC_Async(leaves[i], leaf_desc, mesh), GigaVoxelUpdateResult::kSuccess);
    }

    const auto sum = [](const auto & by_level) {
        uint32_t total = 0;
        for (const auto count : by_level) total += count;
        return total;
    };
    const auto stats_consistent = [&] {
        const auto & stats = asset.GetLFCStreamingStats();
        return stats.raster_nodes == asset.GetLFCRasterVisible().size()
            && stats.rt_nodes == asset.GetLFCRTVisible().size()
            && stats.raster_nodes == sum(stats.raster_by_level)
            && stats.rt_nodes == sum(stats.rt_by_level)
            && stats.raster_unresolved_nodes == asset.GetLFCRasterUnresolved().size()
            && stats.rt_unresolved_nodes == asset.GetLFCRTUnresolved().size()
            && stats.raster_unresolved_nodes == sum(stats.raster_unresolved_by_level);
    };
    // The frustum test of the renderer decides what the selection has to hold.
    // Both sides become one digit per leaf, in leaf order.
    const auto expected_visible = [&] {
        const auto & camera = harness.view().camera_;
        GigaVoxelLFCView lfc_view;
        lfc_view.position = camera.position;
        lfc_view.forward = glm::vec3(camera.direction);
        lfc_view.up = glm::vec3(camera.up);
        lfc_view.tan_half_fov_y = static_cast<float>(std::tan(camera.fov_Y * 0.5));
        lfc_view.aspect_ratio = float(harness.view().film_width_) / float(harness.view().film_height_);
        lfc_view.near_plane = static_cast<float>(camera.near_plane);
        lfc_view.far_plane = static_cast<float>(camera.far_plane);
        lfc_view.enable_frustum = true;
        lfc_view = PrepareGigaVoxelLFCView(lfc_view);
        std::string result;
        for (const auto & leaf : leaves) {
            result.push_back(IsGigaVoxelLFCAABBVisible(GetGigaVoxelLFCNodeLocalAABB(leaf), lfc_view) ? '1' : '0');
        }
        return result;
    };
    const auto visible_now = [&] {
        const auto & selection = asset.GetLFCRasterVisible();
        std::string result;
        for (const auto & leaf : leaves) result.push_back(ContainsLFCKey(selection, leaf) ? '1' : '0');
        return result;
    };

    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return asset.GetStreamingStats().uploads_published >= leaves.size();
    })) << "leaf uploads never published";
    for (uint32_t frame = 0; frame < leaves.size(); ++frame) {
        harness.StepFrame();
        ASSERT_TRUE(stats_consistent()) << "inconsistent statistics at frame " << frame;
    }
    ASSERT_EQ(expected_visible(), "100") << "the initial view is expected to see the first leaf only";
    EXPECT_EQ(visible_now(), expected_visible());

    // The view turns to the far leaves.
    harness.view().camera_.direction = glm::normalize(glm::dvec3(112.0, 0.0, 512.0));
    const auto before = visible_now();
    ASSERT_EQ(expected_visible(), "011") << "the turned view is expected to see the last two leaves";
    harness.StepFrame();
    ASSERT_TRUE(stats_consistent());
    const auto first = visible_now();
    size_t changed = 0;
    for (size_t i = 0; i < leaves.size(); ++i) changed += first[i] != before[i];
    EXPECT_LE(changed, 1u) << "more cut nodes were maintained than the ring budget allows";
    // A round over the three cut nodes makes every node right.
    for (uint32_t frame = 1; frame < leaves.size(); ++frame) {
        harness.StepFrame();
        ASSERT_TRUE(stats_consistent()) << "inconsistent statistics after the turn, frame " << frame;
    }
    EXPECT_EQ(visible_now(), "011");
    EXPECT_EQ(asset.GetLFCStreamingStats().raster_nodes, 2u);
}

// A child that registered without content stays out of the cut when its
// parent refines, and joins the cut by itself once content appears under the
// refined parent, which no longer asks for it.
void RunLFCKnownEmptyChildScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();
    GigaVoxelLFCStreamingConfig config;
    config.raster_split_distances.fill(1000.0f);
    config.raster_split_distances[0] = 0.0f;
    config.rt_split_distances.fill(0.0f);
    config.raster_node_screen_size = config.rt_node_screen_size = 0.0f;
    config.raster_hysteresis = config.rt_hysteresis = 0.0f;
    asset.SetLFCStreamingConfig(config);
    harness.view().camera_.position = {16.0f, 64.0f, -200.0f};
    harness.view().camera_.direction = {0.0f, 0.0f, 1.0f};
    harness.view().camera_.far_plane = 10000.0f;
    harness.view().film_width_ = 1920;
    harness.view().film_height_ = 1080;

    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 1};
    GigaVoxelLFCNodeDesc root_desc;
    root_desc.child_mask = 0x3;
    root_desc.source_revision = 1;
    ASSERT_TRUE(asset.RegisterLFCNode(root, root_desc));
    ASSERT_EQ(asset.UploadLFC_Async(root, MakeLFCHostMesh(MakeQuadChunk(0.0f, 0), 0x804020)),
        GigaVoxelUpdateResult::kSuccess);
    const GigaVoxelLFCNodeKey content = GetGigaVoxelLFCChildKey(root, 0);
    const GigaVoxelLFCNodeKey known_empty = GetGigaVoxelLFCChildKey(root, 1);
    GigaVoxelLFCNodeDesc leaf_desc;
    leaf_desc.source_revision = 1;
    ASSERT_EQ(asset.UploadLFC_Async(content, leaf_desc, MakeLFCHostMesh(MakeQuadChunk(1.0f, 0), 0x40C040)),
        GigaVoxelUpdateResult::kSuccess);
    auto empty_desc = leaf_desc;
    empty_desc.non_empty = false;
    ASSERT_TRUE(asset.RegisterLFCNode(known_empty, empty_desc));

    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return ContainsLFCKey(asset.GetLFCRasterVisible(), content);
    })) << "the parent never refined into its child with content";
    EXPECT_EQ(asset.GetLFCRasterCut().size(), 1u);
    EXPECT_FALSE(ContainsLFCKey(asset.GetLFCRasterVisible(), root));
    EXPECT_FALSE(asset.GetChunkDebugInfo(asset.GetLFCChunkId(known_empty)).device_valid);

    leaf_desc.non_empty = true;
    ASSERT_EQ(asset.UploadLFC_Async(known_empty, leaf_desc, MakeLFCHostMesh(MakeQuadChunk(2.0f, 0), 0x40C0C0)),
        GigaVoxelUpdateResult::kSuccess);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return ContainsLFCKey(asset.GetLFCRasterVisible(), known_empty);
    })) << "a child that gained content under a refined parent never joined the cut";
    EXPECT_EQ(asset.GetLFCRasterCut().size(), 2u);
    EXPECT_FALSE(ContainsLFCKey(asset.GetLFCRasterVisible(), root));
}

// A parent whose mesh is empty and whose listed children all registered empty
// shows nothing at all. It leaves the cut under its refined parent, and the
// whole line joins again when content appears below.
void RunLFCEmptySubtreeScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();
    GigaVoxelLFCStreamingConfig config;
    config.raster_split_distances.fill(1000.0f);
    config.raster_split_distances[0] = 0.0f;
    config.rt_split_distances.fill(0.0f);
    config.raster_node_screen_size = config.rt_node_screen_size = 0.0f;
    config.raster_hysteresis = config.rt_hysteresis = 0.0f;
    asset.SetLFCStreamingConfig(config);
    harness.view().camera_.position = {16.0f, 64.0f, -200.0f};
    harness.view().camera_.direction = {0.0f, 0.0f, 1.0f};
    harness.view().camera_.far_plane = 10000.0f;
    harness.view().film_width_ = 1920;
    harness.view().film_height_ = 1080;

    const GigaVoxelLFCNodeKey root {{0, 0, 0}, 2};
    GigaVoxelLFCNodeDesc root_desc;
    root_desc.child_mask = 0x1;
    root_desc.source_revision = 1;
    ASSERT_TRUE(asset.RegisterLFCNode(root, root_desc));
    ASSERT_EQ(asset.UploadLFC_Async(root, MakeLFCHostMesh(MakeQuadChunk(0.0f, 0), 0x804020)),
        GigaVoxelUpdateResult::kSuccess);
    // The middle node still lists both leaves, although they registered empty.
    const GigaVoxelLFCNodeKey middle {{0, 0, 0}, 1};
    GigaVoxelLFCNodeDesc middle_desc;
    middle_desc.child_mask = 0x3;
    middle_desc.source_revision = 1;
    ASSERT_EQ(asset.UploadLFC_Async(middle, middle_desc, GigaVoxelHostMesh{}),
        GigaVoxelUpdateResult::kSuccess);
    const GigaVoxelLFCNodeKey content = GetGigaVoxelLFCChildKey(middle, 0);
    const GigaVoxelLFCNodeKey other = GetGigaVoxelLFCChildKey(middle, 1);
    GigaVoxelLFCNodeDesc leaf_desc;
    leaf_desc.source_revision = 1;
    leaf_desc.non_empty = false;
    ASSERT_TRUE(asset.RegisterLFCNode(content, leaf_desc));
    ASSERT_TRUE(asset.RegisterLFCNode(other, leaf_desc));

    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] { return asset.GetLFCRasterCut().empty(); }))
        << "a parent without any content below itself never left the cut";

    leaf_desc.non_empty = true;
    ASSERT_EQ(asset.UploadLFC_Async(content, leaf_desc, MakeLFCHostMesh(MakeQuadChunk(1.0f, 0), 0x40C040)),
        GigaVoxelUpdateResult::kSuccess);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return ContainsLFCKey(asset.GetLFCRasterVisible(), content);
    })) << "content below an empty line never brought the line back into the cut";
    EXPECT_FALSE(ContainsLFCKey(asset.GetLFCRasterVisible(), root));
    EXPECT_EQ(asset.GetLFCRasterCut().size(), 1u);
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

    // No L0 LFC node is registered. Joint exact readiness must still suppress
    // the parent in the shared cut instead of requiring an LFC registration.
    EXPECT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        const auto exact_info = asset.GetChunkDebugInfo(exact_id);
        const auto root_info = asset.GetChunkDebugInfo(asset.GetLFCChunkId(root));
        return exact_info.device_valid && root_info.device_valid
            && exact_info.representation == GigaVoxelChunkRepresentation::kTFC
            && !ContainsLFCKey(asset.GetLFCRasterVisible(), root)
            && !ContainsLFCKey(asset.GetLFCRTVisible(), root);
    })) << "exact TFC without an LFC leaf did not suppress its LFC parent";

    auto liquid_exact = exact_mesh;
    for (uint32_t index = 0; index < 2; ++index) {
        auto & metadata = liquid_exact.subchunk_metadata[index];
        metadata.opaque = false;
        metadata.triangle_groups.liquid = 2;
    }
    ASSERT_EQ(asset.UploadChunk_Async(exact_id, {0, 0, 0},
        liquid_exact.subchunk_vertex_offsets, liquid_exact.subchunk_index_offsets,
        liquid_exact.subchunk_metadata, liquid_exact.vertices,
        liquid_exact.indices, liquid_exact.triangle_materials), GigaVoxelUpdateResult::kSuccess);
    // Replacing a traced exact payload with non-traced geometry preserves joint
    // exact coverage. The shared cut must not wait for a BLAS that is not needed.
    EXPECT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return asset.GetChunkDebugInfo(exact_id).device_valid
            && !ContainsLFCKey(asset.GetLFCRasterVisible(), root)
            && !ContainsLFCKey(asset.GetLFCRTVisible(), root)
            && harness.instance().GetPartitionedBLASInstances().empty();
    })) << "non-traced exact coverage reopened the shared LFC parent";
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
    EXPECT_FALSE(ContainsLFCKey(asset.GetLFCRasterVisible(), leaf));
    EXPECT_FALSE(ContainsLFCKey(asset.GetLFCRTVisible(), leaf));
    ASSERT_EQ(asset.UploadLFC_Async(leaf, mesh), GigaVoxelUpdateResult::kSuccess);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        const auto info = asset.GetChunkDebugInfo(id);
        return info.device_valid && !info.device_empty
            && info.device_revision == info.host_revision;
    }));
    harness.StepFrame();
    EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRasterVisible(), leaf));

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

    const auto cache_hits_before = asset.GetHostCacheStats().geometry_cache_hits;
    asset.RemoveLFCNode(leaf);
    auto registered_empty_desc = desc;
    registered_empty_desc.non_empty = false;
    ASSERT_TRUE(asset.RegisterLFCNode(leaf, registered_empty_desc));
    const auto restored_id = asset.GetLFCChunkId(leaf);
    const auto restored = asset.GetChunkDebugInfo(restored_id);
    EXPECT_TRUE(restored.host_valid);
    EXPECT_TRUE(restored.device_valid);
    EXPECT_TRUE(restored.device_empty);
    EXPECT_EQ(restored.device_revision, latest.host_revision);
    EXPECT_GT(asset.GetHostCacheStats().geometry_cache_hits, cache_hits_before);

    // Geometry that rays cannot hit needs no BLAS. It must not hold back the
    // shared cut or raster publication, and it must not create an empty RT instance.
    auto liquid_mesh = MakeLFCHostMesh(MakeQuadChunk(0.0f, 0), 0x4080C0);
    for (uint32_t index = 0; index < 2; ++index) {
        auto & metadata = liquid_mesh.subchunk_metadata[index];
        metadata.opaque = false;
        metadata.triangle_groups.liquid = 2;
    }
    auto liquid_desc = registered_empty_desc;
    liquid_desc.non_empty = true;
    ASSERT_EQ(asset.UploadLFC_Async(leaf, liquid_desc, liquid_mesh), GigaVoxelUpdateResult::kSuccess);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return ContainsLFCKey(asset.GetLFCRasterVisible(), leaf);
    })) << "non-traced LFC geometry never published its raster projection";
    EXPECT_FALSE(ContainsLFCKey(asset.GetLFCRTVisible(), leaf));
    EXPECT_TRUE(harness.instance().GetPartitionedBLASInstances().empty());
    EXPECT_EQ(asset.GetLFCRasterCut(), asset.GetLFCRTCut());
    EXPECT_EQ(asset.GetLFCStreamingStats().raster_unresolved_nodes, 0u);
    EXPECT_EQ(asset.GetLFCStreamingStats().rt_unresolved_nodes, 0u);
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
    // The parent is refined. Its child with content is the whole cut: the
    // three registered empty children are satisfied without entering it.
    EXPECT_EQ(asset.GetLFCRasterCut().size(), 1u);
    EXPECT_EQ(asset.GetLFCRTCut().size(), 1u);
    EXPECT_TRUE(ContainsLFCKey(asset.GetLFCRasterCut(), GetGigaVoxelLFCChildKey(root, 0)));
    EXPECT_TRUE(asset.GetLFCRasterVisible().empty());
    EXPECT_TRUE(asset.GetLFCRTVisible().empty());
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

// The device budget evicts from the list of evictable nodes, which every
// change of a payload or of a residency maintains. A required upload makes
// room for itself while the budget is full of payloads whose nodes are no
// longer required, the per-frame count bounds the retirements, and a required
// node never loses its payload.
void RunLFCDeviceEvictionScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();
    const GigaVoxelLFCStreamingConfig defaults;
    GigaVoxelLFCStreamingConfig config;
    config.raster_node_screen_size = config.rt_node_screen_size = 0.0f;
    config.raster_hysteresis = config.rt_hysteresis = 0.0f;
    // A node splits while it is closer than the threshold of its level.
    const auto apply_distances = [&](float distance) {
        config.raster_split_distances.fill(distance);
        config.rt_split_distances.fill(distance);
        asset.SetLFCStreamingConfig(config);
    };
    apply_distances(10000.0f);
    harness.view().camera_.position = {-96.0f, 32.0f, 16.0f};
    harness.view().camera_.direction = {1.0f, 0.0f, 0.0f};
    harness.view().camera_.far_plane = 10000.0f;
    harness.view().film_width_ = 1920;
    harness.view().film_height_ = 1080;

    GigaVoxelLFCNodeDesc parent_desc;
    parent_desc.child_mask = 0x3;
    parent_desc.source_revision = 1;
    GigaVoxelLFCNodeDesc leaf_desc;
    leaf_desc.source_revision = 1;
    // Every mesh has the same size, so payloads replace each other one to one.
    const auto upload = [&](GigaVoxelLFCNodeKey key, const GigaVoxelLFCNodeDesc & desc, float bias) {
        ASSERT_EQ(asset.UploadLFC_Async(key, desc, MakeLFCHostMesh(MakeQuadChunk(bias, 0), 0x40C040)),
                  GigaVoxelUpdateResult::kSuccess);
    };
    const auto device_valid = [&](GigaVoxelLFCNodeKey key) {
        return asset.GetChunkDebugInfo(asset.GetLFCChunkId(key)).device_valid;
    };
    const auto in_raster_cut = [&](GigaVoxelLFCNodeKey key) {
        return ContainsLFCKey(asset.GetLFCRasterCut(), key);
    };
    const auto evictable = [&] { return asset.GetLFCStreamingStats().evictable_nodes; };
    const auto consistent = [&] { return asset.CountLFCEvictableMismatches() == 0; };

    // Two trees beside each other along z, each a level-1 root over two leaves.
    const GigaVoxelLFCNodeKey junk {{0, 0, 0}, 1};
    const GigaVoxelLFCNodeKey junk_a = GetGigaVoxelLFCChildKey(junk, 0);
    const GigaVoxelLFCNodeKey junk_b = GetGigaVoxelLFCChildKey(junk, 1);
    const GigaVoxelLFCNodeKey needy {{0, 0, 4}, 1};
    const GigaVoxelLFCNodeKey needy_a = GetGigaVoxelLFCChildKey(needy, 0);
    const GigaVoxelLFCNodeKey needy_b = GetGigaVoxelLFCChildKey(needy, 1);
    upload(junk, parent_desc, 0.0f);
    upload(junk_a, leaf_desc, 1.0f);
    upload(junk_b, leaf_desc, 2.0f);
    upload(needy, parent_desc, 3.0f);

    // The junk parent refined: it holds a payload and is no longer required.
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return in_raster_cut(junk_a) && in_raster_cut(junk_b) && !in_raster_cut(junk);
    })) << "the junk tree never refined";
    EXPECT_TRUE(device_valid(junk));
    EXPECT_EQ(evictable(), 1u);
    ASSERT_TRUE(consistent()) << "the evictable list disagreed with the nodes after a split";

    // Beyond the split distance the parent draws again and its children,
    // payloads still resident, become the evictable ones.
    apply_distances(0.0f);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return in_raster_cut(junk) && !in_raster_cut(junk_a) && !in_raster_cut(junk_b);
    })) << "the junk tree never merged";
    EXPECT_EQ(evictable(), 2u);
    ASSERT_TRUE(consistent()) << "the evictable list disagreed with the nodes after a merge";

    // Over the limit, one retirement per tick while the count is capped at
    // one. The cut nodes keep their payloads although the limit stays passed.
    config.max_device_evictions_per_frame = 1;
    config.device_budget_bytes = asset.GetLFCStreamingStats().resident_bytes / 2;
    asset.SetLFCStreamingConfig(config);
    harness.StepFrame();
    EXPECT_EQ(asset.GetLFCStreamingStats().device_evictions, 1u) << "the per-frame count did not bound the retirements";
    EXPECT_EQ(evictable(), 1u);
    harness.StepFrame();
    EXPECT_EQ(asset.GetLFCStreamingStats().device_evictions, 1u);
    EXPECT_EQ(evictable(), 0u);
    EXPECT_TRUE(device_valid(junk)) << "a cut node lost its payload over the limit";
    EXPECT_TRUE(device_valid(needy)) << "a cut node lost its payload over the limit";
    harness.StepFrame();
    EXPECT_EQ(asset.GetLFCStreamingStats().device_evictions, 0u) << "nothing was evictable";
    ASSERT_TRUE(consistent()) << "the evictable list disagreed with the nodes after evictions";

    // With room the children stream back and the parent refines again.
    config.max_device_evictions_per_frame = defaults.max_device_evictions_per_frame;
    config.device_budget_bytes = defaults.device_budget_bytes;
    apply_distances(10000.0f);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return in_raster_cut(junk_a) && in_raster_cut(junk_b) && !in_raster_cut(junk)
            && device_valid(junk_a) && device_valid(junk_b);
    })) << "the junk tree never refined again";
    EXPECT_EQ(evictable(), 1u);
    ASSERT_TRUE(consistent());

    // The budget is exactly full and the only evictable payload is the junk
    // parent. A required child of the other tree makes room for itself.
    config.device_budget_bytes = asset.GetLFCStreamingStats().resident_bytes;
    asset.SetLFCStreamingConfig(config);
    upload(needy_a, leaf_desc, 4.0f);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] { return device_valid(needy_a); }))
        << "a required upload never made room for itself in a full budget";
    EXPECT_FALSE(device_valid(junk)) << "an evictable payload stayed while a required upload waited";
    EXPECT_EQ(evictable(), 0u);
    ASSERT_TRUE(consistent());

    // Full again, and every resident node is required now: the next child
    // waits, and no required node loses its payload for it.
    config.device_budget_bytes = asset.GetLFCStreamingStats().resident_bytes;
    asset.SetLFCStreamingConfig(config);
    upload(needy_b, leaf_desc, 5.0f);
    for (uint32_t frame = 0; frame < 8; ++frame) harness.StepFrame();
    EXPECT_FALSE(device_valid(needy_b)) << "an upload evicted a required node for its room";
    EXPECT_TRUE(device_valid(junk_a) && device_valid(junk_b)) << "a cut node lost its payload";
    EXPECT_TRUE(device_valid(needy) && device_valid(needy_a)) << "a cut node lost its payload";
    EXPECT_EQ(asset.GetLFCStreamingStats().device_evictions, 0u);
    ASSERT_TRUE(consistent());

    // With room the child arrives, the needy parent refines and is evictable.
    config.device_budget_bytes = defaults.device_budget_bytes;
    asset.SetLFCStreamingConfig(config);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return device_valid(needy_b) && !in_raster_cut(needy);
    })) << "the needy tree never refined";
    EXPECT_EQ(evictable(), 1u);
    ASSERT_TRUE(consistent());

    // Under the limit only the evictable payload leaves, though the limit
    // stays passed.
    config.device_budget_bytes = asset.GetLFCStreamingStats().resident_bytes / 2;
    asset.SetLFCStreamingConfig(config);
    harness.StepFrame();
    EXPECT_FALSE(device_valid(needy)) << "the evictable payload stayed over the limit";
    EXPECT_TRUE(device_valid(needy_a) && device_valid(needy_b)) << "a cut node lost its payload over the limit";
    EXPECT_TRUE(device_valid(junk_a) && device_valid(junk_b)) << "a cut node lost its payload over the limit";
    EXPECT_EQ(evictable(), 0u);
    EXPECT_EQ(asset.GetLFCStreamingStats().device_evictions, 1u);
    ASSERT_TRUE(consistent());

    // A listed node leaves the list with its payload when it is removed.
    config.device_budget_bytes = defaults.device_budget_bytes;
    asset.SetLFCStreamingConfig(config);
    GigaVoxelLFCNodeDesc single_desc = parent_desc;
    single_desc.child_mask = 0x1;
    const GigaVoxelLFCNodeKey lone {{0, 0, 8}, 1};
    upload(lone, single_desc, 6.0f);
    upload(GetGigaVoxelLFCChildKey(lone, 0), leaf_desc, 7.0f);
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] { return !in_raster_cut(lone) && evictable() == 1; }))
        << "the lone tree never refined";
    ASSERT_TRUE(consistent());
    asset.RemoveLFCNode(lone);
    harness.StepFrame();
    EXPECT_EQ(evictable(), 0u) << "a removed node stayed in the evictable list";
    ASSERT_TRUE(consistent());
}

void RunPayloadBoundsScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();
    GigaVoxelStreamingConfig chunk_config {};
    chunk_config.enable_lod = true;
    chunk_config.vc_distance = chunk_config.tfc_distance = 4096.0f;
    chunk_config.max_upload_bytes_per_frame = 1u << 20;
    chunk_config.max_uploads_per_frame = 4;
    chunk_config.max_blas_builds_per_frame = 4;
    asset.SetStreamingConfig(chunk_config);
    GigaVoxelLFCStreamingConfig lfc_config;
    lfc_config.raster_split_distances.fill(0.0f);
    lfc_config.rt_split_distances.fill(0.0f);
    lfc_config.raster_node_screen_size = lfc_config.rt_node_screen_size = 0.0f;
    asset.SetLFCStreamingConfig(lfc_config);
    harness.view().camera_.position = {16.0f, 16.0f, 16.0f};
    harness.view().camera_.direction = {1.0f, 0.0f, 0.0f};
    harness.view().camera_.far_plane = 10000.0f;

    // A level-3 node and two exact chunks, none inside another.
    const GigaVoxelLFCNodeKey node {{-8, 0, 8}, 3};
    const GigaVoxelLFCNodeKey near_leaf {{0, 0, 0}, 0};
    const GigaVoxelLFCNodeKey far_leaf {{40, 0, -40}, 0};
    const GigaVoxelLFCNodeKey empty_leaf {{100, 0, 100}, 0};
    GigaVoxelLFCNodeDesc desc;
    desc.source_revision = 1;
    ASSERT_TRUE(asset.RegisterLFCNode(node, desc));
    ASSERT_TRUE(asset.RegisterLFCNode(empty_leaf, desc));

    const auto union_of = [](std::initializer_list<GigaVoxelLFCNodeKey> keys) {
        AABB bounds = AABB::Empty();
        for (const auto key : keys) bounds.Encapsulate(GetGigaVoxelLFCNodeLocalAABB(key));
        return bounds;
    };
    // The asset bounds change with the payload. The instance refreshes its
    // culling bounds on its next update.
    const auto expect_bounds = [&](const AABB & expected) {
        EXPECT_TRUE(SameBounds(expected, asset.GetPayloadBounds()));
        harness.StepFrame();
        const auto world = harness.instance().GetWorldAABB();
        EXPECT_EQ(glm::dvec3(expected.min), world.min);
        EXPECT_EQ(glm::dvec3(expected.max), world.max);
    };
    const auto is_resident = [&](GigaVoxelChunkId id) {
        return asset.GetChunkDebugInfo(id).stream_state == GigaVoxelDeviceStreamState::kResident;
    };
    const auto upload_chunk = [&](GigaVoxelChunkId id, GigaVoxelLFCNodeKey key) {
        const auto mesh = MakeQuadChunk(0.0f, 0x11u);
        return asset.UploadChunk_Async(id, key.base_leaf_coord, mesh.subchunk_vertex_offsets,
            mesh.subchunk_index_offsets, mesh.subchunk_metadata, mesh.vertices, mesh.indices,
            mesh.triangle_materials);
    };

    expect_bounds(AABB::Empty());
    ASSERT_EQ(GigaVoxelUpdateResult::kSuccess, upload_chunk(100, near_leaf));
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] { return is_resident(100); }));
    expect_bounds(union_of({near_leaf}));

    ASSERT_EQ(GigaVoxelUpdateResult::kSuccess, upload_chunk(200, far_leaf));
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] { return is_resident(200); }));
    expect_bounds(union_of({near_leaf, far_leaf}));

    ASSERT_EQ(GigaVoxelUpdateResult::kSuccess,
        asset.UploadLFC_Async(node, MakeLFCHostMesh(MakeQuadChunk(0.0f, 0), 0x804020)));
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return asset.GetLFCStreamingStats().resident_nodes == 1;
    })) << "LFC node never became resident";
    expect_bounds(union_of({node, near_leaf, far_leaf}));

    // An empty version has no device payload and adds nothing.
    ASSERT_EQ(GigaVoxelUpdateResult::kSuccess, asset.UploadLFC_Async(empty_leaf, GigaVoxelHostMesh {}));
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] {
        return asset.GetLFCStreamingStats().empty_nodes == 1;
    })) << "LFC node never became empty";
    expect_bounds(union_of({node, near_leaf, far_leaf}));

    asset.RemoveChunk(200);
    expect_bounds(union_of({node, near_leaf}));
    asset.RemoveLFCNode(node);
    expect_bounds(union_of({near_leaf}));
    asset.RemoveChunk(100);
    expect_bounds(AABB::Empty());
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
    const auto expected_second_aabb = WorldAABB(asset.GetChunkDebugInfo(second_id).local_aabb)
        .Translated(glm::dvec3(GigaVoxelChunkWorldBase({1, 0, 0})));
    EXPECT_EQ(expected_second_aabb.min, table.GetSlotDescriptor(1).explicit_aabb.min);
    EXPECT_EQ(expected_second_aabb.max, table.GetSlotDescriptor(1).explicit_aabb.max);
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

// =============================================================================
// Draw groups. A chunk whose subchunks hold triangles of several groups takes
// one draw range per group, its subchunks with binary triangles come first in
// the metadata list, and a chunk with nothing but liquid has no BLAS.
// =============================================================================
void RunDrawGroupScenario(bool force_transfer_queue_fallback) {
    GigaVoxelStreamingHarness harness(force_transfer_queue_fallback);
    ASSERT_TRUE(harness.IsValid()) << "harness initialization failed";
    auto & asset = harness.asset();

    constexpr GigaVoxelChunkId kMixedChunk = 500;
    constexpr GigaVoxelChunkId kLiquidChunk = 600;
    auto is_resident = [&](GigaVoxelChunkId id) {
        return asset.GetChunkDebugInfo(id).stream_state
            == GigaVoxelDeviceStreamState::kResident;
    };

    const uint32_t quad_indices[6] = {0, 1, 2, 0, 2, 3};
    // Three subchunks of one quad each. The first is opaque, the second holds
    // one masked and one liquid triangle, the third liquid triangles only.
    TestChunkMesh mesh;
    mesh.subchunk_vertex_offsets = {0, 4, 8};
    mesh.subchunk_index_offsets = {0, 6, 12};
    for (uint32_t quad = 0; quad < 3; ++quad) {
        const float z = 2.0f + 8.0f * quad;
        mesh.vertices.push_back({glm::vec3(1.0f, 1.0f, z)});
        mesh.vertices.push_back({glm::vec3(3.0f, 1.0f, z)});
        mesh.vertices.push_back({glm::vec3(3.0f, 3.0f, z)});
        mesh.vertices.push_back({glm::vec3(1.0f, 3.0f, z)});
        mesh.indices.insert(mesh.indices.end(), quad_indices, quad_indices + 6);
    }
    mesh.triangle_materials = {1u, 1u, 2u, 3u, 4u, 4u};
    GigaVoxelSubchunkTriangleGroups mixed {};
    mixed.masked = 1;
    mixed.liquid = 1;
    GigaVoxelSubchunkTriangleGroups liquid {};
    liquid.liquid = 2;
    mesh.subchunk_metadata = {
        GigaVoxelSubchunkMetadata {0u, 1u},
        GigaVoxelSubchunkMetadata {3u, 0u, mixed},
        GigaVoxelSubchunkMetadata {5u, 0u, liquid}};

    // Counts that do not describe the triangles are refused, and nothing is
    // stored for the chunk.
    {
        auto too_many_liquid = mesh;
        too_many_liquid.subchunk_metadata[2].triangle_groups.liquid = 3;
        EXPECT_EQ(GigaVoxelUpdateResult::kInvalidArgument, asset.UploadChunk_Async(
            700, {0, 0, 0}, too_many_liquid.subchunk_vertex_offsets,
            too_many_liquid.subchunk_index_offsets, too_many_liquid.subchunk_metadata,
            too_many_liquid.vertices, too_many_liquid.indices, too_many_liquid.triangle_materials));
        auto grouped_opaque = mesh;
        grouped_opaque.subchunk_metadata[0].triangle_groups = mixed;
        EXPECT_EQ(GigaVoxelUpdateResult::kInvalidArgument, asset.UploadChunk_Async(
            701, {0, 0, 0}, grouped_opaque.subchunk_vertex_offsets,
            grouped_opaque.subchunk_index_offsets, grouped_opaque.subchunk_metadata,
            grouped_opaque.vertices, grouped_opaque.indices, grouped_opaque.triangle_materials));
        EXPECT_FALSE(asset.GetChunkDebugInfo(700).valid);
        EXPECT_FALSE(asset.GetChunkDebugInfo(701).valid);
    }

    ASSERT_EQ(GigaVoxelUpdateResult::kSuccess, asset.UploadChunk_Async(
        kMixedChunk, {0, 0, 0}, mesh.subchunk_vertex_offsets, mesh.subchunk_index_offsets,
        mesh.subchunk_metadata, mesh.vertices, mesh.indices, mesh.triangle_materials));
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] { return is_resident(kMixedChunk); }))
        << "the mixed chunk never became resident";

    struct RangeSummary {
        uint32_t subchunk;
        uint32_t first_triangle;
        uint32_t triangle_count;
        GigaVoxelDrawGroup group;
    };
    std::vector<RangeSummary> ranges;
    std::vector<uint32_t> listed_subchunks;
    asset.ForEachRasterChunk([&](GigaVoxelChunkId id, const GigaVoxelChunkHandle &,
                                 const std::vector<GigaVoxelSubchunkDrawRange> & draw_ranges,
                                 const auto & subchunks) {
        if (id != kMixedChunk) return;
        for (const auto & range : draw_ranges) {
            ASSERT_TRUE(range.subchunk_index < subchunks.size());
            ranges.push_back({subchunks[range.subchunk_index].subchunk_index,
                              range.first_triangle, range.index_count / 3, range.group});
        }
        for (const auto & subchunk : subchunks) listed_subchunks.push_back(subchunk.subchunk_index);
    });
    // The subchunks that hold binary triangles come first: the hit decode
    // reads a subchunk by the index of its BLAS geometry.
    EXPECT_EQ((std::vector<uint32_t> {0u, 3u, 5u}), listed_subchunks);
    const std::vector<RangeSummary> expected {
        {0u, 0u, 2u, GigaVoxelDrawGroup::kOpaque},
        {3u, 0u, 1u, GigaVoxelDrawGroup::kMasked},
        {3u, 1u, 1u, GigaVoxelDrawGroup::kLiquid},
        {5u, 0u, 2u, GigaVoxelDrawGroup::kLiquid}};
    ASSERT_EQ(expected.size(), ranges.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i].subchunk, ranges[i].subchunk);
        EXPECT_EQ(expected[i].first_triangle, ranges[i].first_triangle);
        EXPECT_EQ(expected[i].triangle_count, ranges[i].triangle_count);
        EXPECT_EQ(expected[i].group, ranges[i].group);
    }
    ASSERT_EQ(1u, harness.instance().GetPartitionedBLASInstances().size());
    EXPECT_NE(nullptr, harness.instance().GetPartitionedBLASInstances()[0].blas);

    // A chunk with nothing but liquid has nothing a ray can hit: it has no
    // BLAS and stays out of the top level structure.
    TestChunkMesh liquid_mesh;
    liquid_mesh.subchunk_vertex_offsets = {0};
    liquid_mesh.subchunk_index_offsets = {0};
    liquid_mesh.vertices.assign(mesh.vertices.begin(), mesh.vertices.begin() + 4);
    liquid_mesh.indices.assign(quad_indices, quad_indices + 6);
    liquid_mesh.triangle_materials = {1u, 1u};
    liquid_mesh.subchunk_metadata = {GigaVoxelSubchunkMetadata {2u, 0u, liquid}};
    ASSERT_EQ(GigaVoxelUpdateResult::kSuccess, asset.UploadChunk_Async(
        kLiquidChunk, {1, 0, 0}, liquid_mesh.subchunk_vertex_offsets,
        liquid_mesh.subchunk_index_offsets, liquid_mesh.subchunk_metadata,
        liquid_mesh.vertices, liquid_mesh.indices, liquid_mesh.triangle_materials));
    ASSERT_TRUE(harness.PumpUntil(kMaxWaitFrames, [&] { return is_resident(kLiquidChunk); }))
        << "the liquid chunk never became resident";
    EXPECT_EQ(1u, harness.instance().GetPartitionedBLASInstances().size());
    bool liquid_listed = false;
    asset.ForEachRasterChunk([&](GigaVoxelChunkId id, const GigaVoxelChunkHandle &,
                                 const std::vector<GigaVoxelSubchunkDrawRange> & draw_ranges,
                                 const auto &) {
        if (id != kLiquidChunk) return;
        liquid_listed = true;
        ASSERT_EQ(1u, draw_ranges.size());
        EXPECT_EQ(GigaVoxelDrawGroup::kLiquid, draw_ranges[0].group);
    });
    EXPECT_TRUE(liquid_listed);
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

TEST(RendererGigaVoxelStreamingTest, DrawGroupsDedicatedTransferQueue) {
    RunDrawGroupScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, DrawGroupsForcedTransferFallback) {
    RunDrawGroupScenario(true);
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

TEST(RendererGigaVoxelStreamingTest, LFCUploadBacklogDedicatedTransferQueue) {
    RunLFCUploadBacklogScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, LFCUploadBacklogForcedTransferFallback) {
    RunLFCUploadBacklogScenario(true);
}

TEST(RendererGigaVoxelStreamingTest, LFCRequestBeforeRegistrationDedicatedTransferQueue) {
    RunLFCRequestBeforeRegistrationScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, LFCRequestBeforeRegistrationForcedTransferFallback) {
    RunLFCRequestBeforeRegistrationScenario(true);
}

TEST(RendererGigaVoxelStreamingTest, LFCRollingMaintenanceDedicatedTransferQueue) {
    RunLFCRollingMaintenanceScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, LFCRollingMaintenanceForcedTransferFallback) {
    RunLFCRollingMaintenanceScenario(true);
}

TEST(RendererGigaVoxelStreamingTest, LFCKnownEmptyChildDedicatedTransferQueue) {
    RunLFCKnownEmptyChildScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, LFCKnownEmptyChildForcedTransferFallback) {
    RunLFCKnownEmptyChildScenario(true);
}

TEST(RendererGigaVoxelStreamingTest, LFCEmptySubtreeDedicatedTransferQueue) {
    RunLFCEmptySubtreeScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, LFCEmptySubtreeForcedTransferFallback) {
    RunLFCEmptySubtreeScenario(true);
}

TEST(RendererGigaVoxelStreamingTest, PayloadBoundsDedicatedTransferQueue) {
    RunPayloadBoundsScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, PayloadBoundsForcedTransferFallback) {
    RunPayloadBoundsScenario(true);
}

TEST(RendererGigaVoxelStreamingTest, LFCDeviceEvictionDedicatedTransferQueue) {
    RunLFCDeviceEvictionScenario(false);
}

TEST(RendererGigaVoxelStreamingTest, LFCDeviceEvictionForcedTransferFallback) {
    RunLFCDeviceEvictionScenario(true);
}

int main(int argc, char ** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
