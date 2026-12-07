/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_draw_registry_adapter.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

#include <renderer/mi_buffer_heap.h>
#include <renderer/mi_draw_registry.h>
#include <renderer/mi_giga_voxel.h>
#include <renderer/mi_resource_allocator.h>
#include <renderer/mi_static_mesh.h>
#include <rhi/rhi_buffer.h>

MI_NAMESPACE_BEGIN

namespace {

constexpr uint32_t kGigaVoxelOpaquePipeline = 0;
constexpr uint32_t kGigaVoxelMaskedPipeline = 1;
constexpr uint32_t kGigaVoxelTranslucentPipeline = 2;
constexpr uint32_t kGigaVoxelLiquidPipeline = 3;
// One raster pipeline per GigaVoxel draw group.
constexpr uint32_t kGigaVoxelPipelineOfGroup[kGigaVoxelDrawGroupCount] = {
    kGigaVoxelOpaquePipeline, kGigaVoxelMaskedPipeline,
    kGigaVoxelTranslucentPipeline, kGigaVoxelLiquidPipeline};
constexpr uint32_t kStaticMeshDeferredPipeline = 0;
constexpr uint32_t kStaticMeshForwardPipeline = 1;

// A GigaVoxel node holds one draw range per subchunk and draw group. The key
// of a range places the group in its low bits.
constexpr uint32_t kGigaVoxelRangeKeyGroupBits = 2;
static_assert((1u << kGigaVoxelRangeKeyGroupBits) == kGigaVoxelDrawGroupCount);

constexpr uint64_t MakeGigaVoxelRangeKey(uint32_t subchunk, uint32_t group) {
    return (static_cast<uint64_t>(subchunk) << kGigaVoxelRangeKeyGroupBits) | group;
}

struct BatchKey {
    DrawSourceType source_type = DrawSourceType::kGeneric;
    uint32_t pipeline_key = 0;
    RHICullModeType cull_mode = RHICullModeType::kNone;
    DrawPassFlags pass_family = DrawPassFlagBits::kMainRaster;
    bool operator == (const BatchKey &) const = default;
};

struct BatchKeyHash {
    size_t operator () (const BatchKey & key) const {
        size_t hash = static_cast<size_t>(key.source_type);
        hash ^= static_cast<size_t>(key.pipeline_key) + 0x9E3779B9u + (hash << 6) + (hash >> 2);
        hash ^= static_cast<size_t>(key.cull_mode) + 0x9E3779B9u + (hash << 6) + (hash >> 2);
        hash ^= static_cast<size_t>(key.pass_family.flags) + 0x9E3779B9u + (hash << 6) + (hash >> 2);
        return hash;
    }
};

template<size_t N>
std::span<const std::byte> AsBytes(const std::array<uint32_t, N> & values) {
    return {reinterpret_cast<const std::byte *>(values.data()), sizeof(values)};
}

} // namespace

struct DrawRegistryAdapter::Impl : public RefCounted<> {
    struct GigaVoxelNode {
        DrawItemId item_id = kInvalidDrawItemId;
        DrawVariantId variant_id = kInvalidDrawVariantId;
        DrawVariantId shadow_variant_id = kInvalidDrawVariantId;
        GigaVoxelLFCNodeKey logical_key {};
        std::unordered_map<uint64_t, DrawRangeId> ranges;
        std::unordered_map<uint64_t, DrawRangeId> shadow_ranges;
    };

    struct GigaVoxelInstanceState {
        GigaVoxelInstance * instance = nullptr;
        GigaVoxel * asset = nullptr;
        glm::dmat4x3 to_world {1.0};
        bool visible = false;
        bool initialized = false;
        uint64_t seen_serial = 0;
        std::unordered_map<GigaVoxelChunkId, GigaVoxelNode> nodes;
    };

    struct StaticMeshInstanceState {
        StaticMeshInstance * instance = nullptr;
        StaticMesh * mesh = nullptr;
        DrawItemId item_id = kInvalidDrawItemId;
        DrawVariantId variant_id = kInvalidDrawVariantId;
        DrawVariantId shadow_variant_id = kInvalidDrawVariantId;
        std::vector<DrawRangeId> ranges;
        std::vector<DrawRangeId> shadow_ranges;
        glm::dmat4x3 to_world {1.0};
        uint64_t instance_revision = UINT64_MAX;
        uint64_t mesh_revision = UINT64_MAX;
        bool visible = false;
        uint64_t seen_serial = 0;
    };

    Impl(DrawRegistry & registry, DeviceBindlessResourceAllocator * device_allocator)
        : registry(registry), device_allocator(device_allocator) {}

    DrawBatchDesc MakeBatchDesc(const BatchKey & key) const {
        DrawBatchDesc desc {};
        desc.source_type = key.source_type;
        desc.pass_family = key.pass_family;
        desc.pipeline_key = key.pipeline_key;
        desc.cull_mode = key.cull_mode;
        if (key.source_type == DrawSourceType::kStaticMesh) {
            desc.vertex_buffer = device_allocator->GetVertexUberBuffer()->GetRHI();
            desc.index_buffer = device_allocator->GetIndexUberBuffer()->GetRHI();
            desc.binding_stride = sizeof(uint32_t) * 2;
        } else {
            auto * heap = GigaVoxel::GetGlobalGeometryHeap();
            desc.vertex_buffer = heap->GetGPUVertexBuffer();
            desc.index_buffer = heap->GetGPUIndexBuffer();
            desc.binding_stride = sizeof(uint32_t) * 4;
        }
        return desc;
    }

    DrawBatchId GetOrCreateBatch(const BatchKey & key) {
        if (const auto found = batches.find(key); found != batches.end()) return found->second;
        const DrawBatchId id = registry.AddBatch(MakeBatchDesc(key));
        if (id != kInvalidDrawBatchId) batches.emplace(key, id);
        return id;
    }

    void RefreshBatchResources() {
        for (const auto & [key, batch_id] : batches) {
            registry.UpdateBatchResources(batch_id, MakeBatchDesc(key));
        }
    }

    void RemoveItem(DrawItemId & item_id, DrawVariantId & variant_id, DrawVariantId & shadow_variant_id) {
        if (shadow_variant_id != kInvalidDrawVariantId) registry.RemoveVariant(shadow_variant_id);
        if (variant_id != kInvalidDrawVariantId) registry.RemoveVariant(variant_id);
        if (item_id != kInvalidDrawItemId) registry.RemoveItem(item_id);
        if (item_id != kInvalidDrawItemId || variant_id != kInvalidDrawVariantId
            || shadow_variant_id != kInvalidDrawVariantId) {
            ++stats.removed_items;
            ++stats.content_revision;
        }
        shadow_variant_id = kInvalidDrawVariantId;
        variant_id = kInvalidDrawVariantId;
        item_id = kInvalidDrawItemId;
    }

    void ClearGigaVoxelNode(GigaVoxelNode & node) {
        RemoveItem(node.item_id, node.variant_id, node.shadow_variant_id);
        node.ranges.clear();
        node.shadow_ranges.clear();
    }

    bool SyncGigaVoxelNode(GigaVoxelInstanceState & state, GigaVoxelChunkId id) {
        auto & node = state.nodes[id];
        bool has_payload = false;
        state.asset->WithDeviceChunk(id,
            [&](GigaVoxelChunkId, const GigaVoxelChunkHandle & handle,
                const std::vector<GigaVoxelSubchunkDrawRange> & draw_ranges, const auto & subchunks) {
                has_payload = handle.valid && !handle.IsEmpty();
                if (!has_payload) return;

                const int32_t level = state.asset->GetLFCLevel(id);
                const GigaVoxelLFCNodeKey logical_key {
                    handle.coord, level >= 0 ? static_cast<uint8_t>(level) : uint8_t {0}};
                if (node.item_id != kInvalidDrawItemId && node.logical_key != logical_key) {
                    ClearGigaVoxelNode(node);
                }

                const auto debug_info = state.asset->GetChunkDebugInfo(id);
                const glm::dvec3 origin = glm::dvec3(GigaVoxelChunkWorldBase(handle.coord));
                const AABB local_bounds {
                    debug_info.local_aabb.min + glm::vec3(origin),
                    debug_info.local_aabb.max + glm::vec3(origin)};
                const WorldAABB world_bounds = WorldAABB(debug_info.local_aabb)
                    .Translated(origin).Transformed(state.instance->GetTransform());
                DrawItemDesc desc {};
                desc.source_type = level >= 0 ? DrawSourceType::kGigaVoxelLFCNode
                    : DrawSourceType::kGigaVoxelExactChunk;
                desc.instance_id = state.instance->GetIndex();
                desc.logical_node_id = GigaVoxelLFCNodeKeyHash {}(logical_key);
                desc.local_bounds = local_bounds;
                desc.world_bounds = world_bounds;
                desc.transform_id = state.instance->GetIndex();
                Transform chunk_transform = state.instance->GetTransform();
                chunk_transform.position = chunk_transform.TransformPoint(origin);
                desc.base_transform = WorldBaseTransform::FromTransform(chunk_transform);
                desc.source_header_id = handle.chunk_header_index;
                desc.source_revision = debug_info.device_revision;
                desc.candidate_pass_mask = DrawPassFlagBits::kMainRaster | DrawPassFlagBits::kShadowDepth;
                desc.lod_level = level;
                if (node.item_id == kInvalidDrawItemId) {
                    node.item_id = registry.AddItem(desc);
                    if (node.item_id == kInvalidDrawItemId) return;
                    node.variant_id = registry.AddVariant(node.item_id, DrawPassFlagBits::kMainRaster);
                    node.shadow_variant_id = registry.AddVariant(node.item_id, DrawPassFlagBits::kShadowDepth);
                    node.logical_key = logical_key;
                    ++stats.giga_voxel_initial_nodes;
                } else {
                    registry.UpdateItem(node.item_id, desc);
                }
                registry.SetItemActive(node.item_id,
                    state.visible && state.asset->IsChunkRasterVisible(id));

                // A node holds one range per subchunk and draw group. The key
                // takes the subchunk as the mesh names it, which the ordering
                // of the metadata list does not change.
                std::unordered_set<uint64_t> seen_ranges;
                std::unordered_set<uint64_t> seen_shadow_ranges;
                seen_ranges.reserve(draw_ranges.size());
                for (const auto & source_range : draw_ranges) {
                    if (source_range.vertex_count == 0 || source_range.index_count == 0
                        || source_range.subchunk_index >= subchunks.size()
                        || source_range.group >= GigaVoxelDrawGroup::kCount) continue;
                    const auto & subchunk = subchunks[source_range.subchunk_index];
                    const uint32_t logical_subchunk = subchunk.subchunk_index;
                    const uint64_t range_key = MakeGigaVoxelRangeKey(
                        logical_subchunk, static_cast<uint32_t>(source_range.group));
                    seen_ranges.insert(range_key);
                    const uint32_t pipeline = kGigaVoxelPipelineOfGroup[
                        static_cast<uint32_t>(source_range.group)];
                    // The opaque group is closed; the others are drawn two-sided.
                    const auto cull_mode = source_range.group == GigaVoxelDrawGroup::kOpaque
                        ? RHICullModeType::kBack : RHICullModeType::kNone;
                    const BatchKey batch_key {
                        DrawSourceType::kGigaVoxelExactChunk, pipeline, cull_mode};
                    const DrawBatchId batch_id = GetOrCreateBatch(batch_key);
                    if (batch_id == kInvalidDrawBatchId) continue;

                    RHIDrawIndexedIndirectCommand command {};
                    command.index_count = source_range.index_count;
                    command.instance_count = 1;
                    command.first_index = handle.index_offset + source_range.index_offset;
                    command.vertex_offset = static_cast<uint32_t>(
                        handle.vertex_offset + source_range.vertex_offset);
                    const std::array<uint32_t, 4> binding {
                        state.instance->GetIndex(), node.item_id,
                        PackGigaVoxelDrawRangeBinding(source_range), handle.chunk_header_index};

                    auto found = node.ranges.find(range_key);
                    DrawRangeId range_id = found == node.ranges.end() ? kInvalidDrawRangeId : found->second;
                    const auto * existing = registry.GetRange(range_id);
                    if (existing && !existing->retired && existing->batch_id != batch_id) {
                        registry.RemoveRange(range_id);
                        range_id = kInvalidDrawRangeId;
                    }
                    if (range_id == kInvalidDrawRangeId) {
                        range_id = registry.AddRange(node.variant_id, batch_id, command);
                        node.ranges[range_key] = range_id;
                    } else {
                        registry.UpdateRangeGeometry(range_id, command);
                    }
                    if (range_id != kInvalidDrawRangeId) {
                        registry.UpdateBindingData(batch_id, registry.GetRange(range_id)->binding_id, AsBytes(binding));
                    }

                    // The shadow map and every traced ray see the binary group
                    // only.
                    const bool casts_shadow = source_range.group == GigaVoxelDrawGroup::kOpaque
                        || source_range.group == GigaVoxelDrawGroup::kMasked;
                    if (!casts_shadow) continue;
                    seen_shadow_ranges.insert(range_key);
                    const BatchKey shadow_batch_key {
                        DrawSourceType::kGigaVoxelExactChunk, pipeline, cull_mode,
                        DrawPassFlags(DrawPassFlagBits::kShadowDepth)};
                    const DrawBatchId shadow_batch_id = GetOrCreateBatch(shadow_batch_key);
                    if (shadow_batch_id == kInvalidDrawBatchId) continue;

                    auto shadow_found = node.shadow_ranges.find(range_key);
                    DrawRangeId shadow_range_id = shadow_found == node.shadow_ranges.end()
                        ? kInvalidDrawRangeId : shadow_found->second;
                    existing = registry.GetRange(shadow_range_id);
                    if (existing && !existing->retired && existing->batch_id != shadow_batch_id) {
                        registry.RemoveRange(shadow_range_id);
                        shadow_range_id = kInvalidDrawRangeId;
                    }
                    if (shadow_range_id == kInvalidDrawRangeId) {
                        shadow_range_id = registry.AddRange(node.shadow_variant_id, shadow_batch_id, command);
                        node.shadow_ranges[range_key] = shadow_range_id;
                    } else {
                        registry.UpdateRangeGeometry(shadow_range_id, command);
                    }
                    if (shadow_range_id != kInvalidDrawRangeId) {
                        registry.UpdateBindingData(shadow_batch_id,
                            registry.GetRange(shadow_range_id)->binding_id, AsBytes(binding));
                    }
                }
                for (auto it = node.ranges.begin(); it != node.ranges.end();) {
                    if (seen_ranges.contains(it->first)) {
                        ++it;
                        continue;
                    }
                    registry.RemoveRange(it->second);
                    it = node.ranges.erase(it);
                }
                for (auto it = node.shadow_ranges.begin(); it != node.shadow_ranges.end();) {
                    if (seen_shadow_ranges.contains(it->first)) {
                        ++it;
                        continue;
                    }
                    registry.RemoveRange(it->second);
                    it = node.shadow_ranges.erase(it);
                }
            });
        if (!has_payload) ClearGigaVoxelNode(node);
        if (has_payload) ++stats.content_revision;
        return has_payload;
    }

    void SyncGigaVoxelInstance(
        GigaVoxelInstanceState & state, GigaVoxelInstance & instance, bool & transform_changed) {
        auto * asset = instance.GetGigaVoxel();
        if (state.asset != asset) {
            for (auto & [id, node] : state.nodes) ClearGigaVoxelNode(node);
            state.nodes.clear();
            state.asset = asset;
            state.initialized = false;
        }
        state.instance = &instance;
        const bool next_visible = instance.IsVisible();
        const bool visibility_changed = !state.initialized || state.visible != next_visible;
        state.visible = next_visible;
        const auto to_world = instance.GetTransform().GetToWorldTransformMatrix();
        transform_changed = !state.initialized || state.to_world != to_world;
        state.to_world = to_world;
        if (!asset) return;

        if (!state.initialized) {
            asset->ForEachRasterChunk([&](GigaVoxelChunkId id, const auto &, const auto &, const auto &) {
                SyncGigaVoxelNode(state, id);
            });
            state.initialized = true;
        } else if (transform_changed) {
            for (auto & [id, node] : state.nodes) SyncGigaVoxelNode(state, id);
        } else if (visibility_changed) {
            for (auto & [id, node] : state.nodes) {
                if (node.item_id != kInvalidDrawItemId) {
                    registry.SetItemActive(node.item_id, state.visible && asset->IsChunkRasterVisible(id));
                }
            }
        }
    }

    void ClearStaticMeshInstance(StaticMeshInstanceState & state) {
        RemoveItem(state.item_id, state.variant_id, state.shadow_variant_id);
        state.ranges.clear();
        state.shadow_ranges.clear();
        state.mesh = nullptr;
    }

    void SyncStaticMeshInstance(StaticMeshInstanceState & state, StaticMeshInstance & instance) {
        auto * mesh = instance.GetStaticMesh();
        const auto to_world = instance.GetTransform().GetToWorldTransformMatrix();
        const bool content_changed = state.item_id == kInvalidDrawItemId || state.mesh != mesh
            || state.instance_revision != instance.GetRasterRevision()
            || (mesh && state.mesh_revision != mesh->GetRasterRevision())
            || state.to_world != to_world;
        state.instance = &instance;
        const bool visibility_changed = state.visible != instance.IsVisible();
        state.to_world = to_world;
        state.visible = instance.IsVisible();
        if (!content_changed) {
            if (visibility_changed) ++stats.content_revision;
            if (state.item_id != kInvalidDrawItemId) registry.SetItemActive(state.item_id, state.visible);
            return;
        }
        ++stats.content_revision;

        state.mesh = mesh;
        state.instance_revision = instance.GetRasterRevision();
        state.mesh_revision = mesh ? mesh->GetRasterRevision() : 0;
        if (!mesh || mesh->IsEmpty()) {
            ClearStaticMeshInstance(state);
            return;
        }

        DrawItemDesc desc {};
        desc.source_type = DrawSourceType::kStaticMesh;
        desc.instance_id = instance.GetIndex();
        desc.logical_node_id = instance.GetIndex();
        desc.local_bounds = mesh->GetAABB();
        desc.world_bounds = instance.GetWorldAABB();
        desc.transform_id = instance.GetIndex();
        desc.source_revision = instance.GetRasterRevision() ^ mesh->GetRasterRevision();
        desc.candidate_pass_mask = DrawPassFlagBits::kMainRaster | DrawPassFlagBits::kShadowDepth;
        if (state.item_id == kInvalidDrawItemId) {
            state.item_id = registry.AddItem(desc);
            if (state.item_id == kInvalidDrawItemId) return;
            state.variant_id = registry.AddVariant(state.item_id, DrawPassFlagBits::kMainRaster);
            state.shadow_variant_id = registry.AddVariant(state.item_id, DrawPassFlagBits::kShadowDepth);
        } else {
            registry.UpdateItem(state.item_id, desc);
        }
        registry.SetItemActive(state.item_id, state.visible);

        const auto & geometries = mesh->GetGeometries();
        const auto & materials = mesh->GetMaterials();
        if (state.ranges.size() < geometries.size()) state.ranges.resize(geometries.size(), kInvalidDrawRangeId);
        if (state.shadow_ranges.size() < geometries.size()) {
            state.shadow_ranges.resize(geometries.size(), kInvalidDrawRangeId);
        }
        for (size_t i = 0; i < geometries.size(); ++i) {
            const auto & geometry = geometries[i];
            const auto & material = materials[i];
            auto * device_geometry = geometry->GetDeviceGeometry();
            DrawRangeId & range_id = state.ranges[i];
            DrawRangeId & shadow_range_id = state.shadow_ranges[i];
            if (!device_geometry) {
                if (range_id != kInvalidDrawRangeId) registry.RemoveRange(range_id);
                if (shadow_range_id != kInvalidDrawRangeId) registry.RemoveRange(shadow_range_id);
                range_id = kInvalidDrawRangeId;
                shadow_range_id = kInvalidDrawRangeId;
                continue;
            }
            const uint32_t pipeline = material->IsForward()
                ? kStaticMeshForwardPipeline : kStaticMeshDeferredPipeline;
            const auto cull_mode = material->IsDoubleSided() ? RHICullModeType::kNone : RHICullModeType::kBack;
            const BatchKey batch_key {DrawSourceType::kStaticMesh, pipeline, cull_mode};
            const BatchKey shadow_batch_key {
                DrawSourceType::kStaticMesh, kStaticMeshDeferredPipeline, cull_mode,
                DrawPassFlags(DrawPassFlagBits::kShadowDepth)};
            const DrawBatchId batch_id = GetOrCreateBatch(batch_key);
            const DrawBatchId shadow_batch_id = GetOrCreateBatch(shadow_batch_key);
            if (batch_id == kInvalidDrawBatchId || shadow_batch_id == kInvalidDrawBatchId) continue;

            RHIDrawIndexedIndirectCommand command {};
            command.index_count = geometry->GetIndexCount();
            command.instance_count = 1;
            command.first_index = static_cast<uint32_t>(
                device_geometry->GetDeviceIndexBuffer()->GetOffset() / sizeof(uint32_t));
            command.vertex_offset = static_cast<uint32_t>(
                device_geometry->GetDeviceVertexBuffer()->GetOffset() / sizeof(DefaultStaticMeshVertex));
            const std::array<uint32_t, 2> binding {instance.GetIndex(), static_cast<uint32_t>(i)};

            const auto * existing = registry.GetRange(range_id);
            if (existing && !existing->retired && existing->batch_id != batch_id) {
                registry.RemoveRange(range_id);
                range_id = kInvalidDrawRangeId;
            }
            if (range_id == kInvalidDrawRangeId) {
                range_id = registry.AddRange(state.variant_id, batch_id, command, geometry->GetAABB());
            } else {
                registry.UpdateRangeGeometry(range_id, command);
                registry.UpdateRangeBounds(range_id, geometry->GetAABB());
            }
            if (range_id != kInvalidDrawRangeId) {
                registry.UpdateBindingData(batch_id, registry.GetRange(range_id)->binding_id, AsBytes(binding));
            }

            existing = registry.GetRange(shadow_range_id);
            if (existing && !existing->retired && existing->batch_id != shadow_batch_id) {
                registry.RemoveRange(shadow_range_id);
                shadow_range_id = kInvalidDrawRangeId;
            }
            if (shadow_range_id == kInvalidDrawRangeId) {
                shadow_range_id = registry.AddRange(
                    state.shadow_variant_id, shadow_batch_id, command, geometry->GetAABB());
            } else {
                registry.UpdateRangeGeometry(shadow_range_id, command);
                registry.UpdateRangeBounds(shadow_range_id, geometry->GetAABB());
            }
            if (shadow_range_id != kInvalidDrawRangeId) {
                registry.UpdateBindingData(shadow_batch_id,
                    registry.GetRange(shadow_range_id)->binding_id, AsBytes(binding));
            }
        }
        for (size_t i = geometries.size(); i < state.ranges.size(); ++i) {
            if (state.ranges[i] != kInvalidDrawRangeId) registry.RemoveRange(state.ranges[i]);
        }
        for (size_t i = geometries.size(); i < state.shadow_ranges.size(); ++i) {
            if (state.shadow_ranges[i] != kInvalidDrawRangeId) registry.RemoveRange(state.shadow_ranges[i]);
        }
        state.ranges.resize(geometries.size());
        state.shadow_ranges.resize(geometries.size());
        ++stats.static_mesh_refreshes;
    }

    void Sync(const std::vector<Renderable *> & renderables) {
        ++sync_serial;
        ++stats.sync_count;
        RefreshBatchResources();
        std::unordered_set<GigaVoxel *> assets;
        for (const auto & renderable : renderables) {
            if (!renderable) continue;
            if (auto * instance = renderable->As<GigaVoxelInstance>()) {
                auto & state = giga_voxel_instances[instance];
                state.seen_serial = sync_serial;
                bool transform_changed = false;
                SyncGigaVoxelInstance(state, *instance, transform_changed);
                if (state.asset) assets.insert(state.asset);
            } else if (auto * static_instance = renderable->As<StaticMeshInstance>()) {
                auto & state = static_mesh_instances[static_instance];
                state.seen_serial = sync_serial;
                SyncStaticMeshInstance(state, *static_instance);
            }
        }

        for (auto * asset : assets) {
            auto dirty = asset->ConsumeRasterDrawDirtyChunks();
            stats.giga_voxel_dirty_chunks += dirty.size();
            for (const GigaVoxelChunkId id : dirty) {
                for (auto & [instance_key, state] : giga_voxel_instances) {
                    if (state.asset != asset) continue;
                    const bool has_payload = SyncGigaVoxelNode(state, id);
                    if (!has_payload) state.nodes.erase(id);
                }
            }
        }

        for (auto it = giga_voxel_instances.begin(); it != giga_voxel_instances.end();) {
            if (it->second.seen_serial == sync_serial) {
                ++it;
                continue;
            }
            for (auto & [id, node] : it->second.nodes) ClearGigaVoxelNode(node);
            it = giga_voxel_instances.erase(it);
        }
        for (auto it = static_mesh_instances.begin(); it != static_mesh_instances.end();) {
            if (it->second.seen_serial == sync_serial) {
                ++it;
                continue;
            }
            ClearStaticMeshInstance(it->second);
            it = static_mesh_instances.erase(it);
        }
    }

    DrawRegistry & registry;
    DeviceBindlessResourceAllocator * device_allocator;
    std::unordered_map<BatchKey, DrawBatchId, BatchKeyHash> batches;
    std::unordered_map<GigaVoxelInstance *, GigaVoxelInstanceState> giga_voxel_instances;
    std::unordered_map<StaticMeshInstance *, StaticMeshInstanceState> static_mesh_instances;
    uint64_t sync_serial = 0;
    Stats stats {};
};

DrawRegistryAdapter::DrawRegistryAdapter(
    DrawRegistry & registry, DeviceBindlessResourceAllocator * device_allocator)
    : impl_(new Impl(registry, device_allocator)) {}

DrawRegistryAdapter::~DrawRegistryAdapter() = default;

void DrawRegistryAdapter::Sync(const std::vector<Renderable *> & renderables) {
    impl_->Sync(renderables);
}

const DrawRegistryAdapter::Stats & DrawRegistryAdapter::GetStats() const {
    return impl_->stats;
}

MI_NAMESPACE_END
