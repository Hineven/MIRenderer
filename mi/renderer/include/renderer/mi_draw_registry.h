/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_DRAW_REGISTRY_H
#define MI_DRAW_REGISTRY_H

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include <core/refcounted.h>
#include <core/util/slot_allocator.h>
#include <renderer/mi_aabb.h>
#include <renderer/mi_delayed_destruction.h>
#include <rhi/rhi_buffer.h>
#include <rhi/rhi_desc.h>
#include <rhi/rhi_pipeline.h>

MI_NAMESPACE_BEGIN

// Persistent logical draw data shared by raster passes. Adapters update these
// records when scene geometry changes; individual views only consume them.
// All methods and records are render-thread only. Numeric ids index stable
// slots, while binding ids are local to a batch and map to first_instance.
using DrawItemId = uint32_t;
using DrawRangeId = uint32_t;
using DrawVariantId = uint32_t;
using DrawBatchId = uint32_t;
using DrawBindingId = uint32_t;

constexpr DrawItemId kInvalidDrawItemId = UINT32_MAX;
constexpr DrawRangeId kInvalidDrawRangeId = UINT32_MAX;
constexpr DrawVariantId kInvalidDrawVariantId = UINT32_MAX;
constexpr DrawBatchId kInvalidDrawBatchId = UINT32_MAX;
constexpr DrawBindingId kInvalidDrawBindingId = UINT32_MAX;

enum class DrawSourceType : uint8_t {
    kGeneric,
    kStaticMesh,
    kGigaVoxelExactChunk,
    kGigaVoxelLFCNode,
};

enum class DrawPassFlagBits : uint32_t {
    kMainRaster = 1u << 0,
    kShadowDepth = 1u << 1,
};
MAKE_FLAGS(DrawPass);

constexpr size_t kDrawPassFamilyCount = 2;

// Returns kDrawPassFamilyCount when the mask does not name exactly one pass.
size_t GetDrawPassFamilyIndex(DrawPassFlags pass_family);

// CPU mirrors consumed by the batch culling compute shader. These arrays are
// updated with their owning records and uploaded without rebuilding draw lists.
struct DrawItemCullData {
    glm::vec4 render_bounds_min;
    glm::vec4 render_bounds_max;
    uint32_t candidate_pass_mask;
    uint32_t active;
    uint32_t generation;
    uint32_t padding;
};
static_assert(sizeof(DrawItemCullData) == 48);

struct DrawRangeCullData {
    RHIDrawIndexedIndirectCommand base_command;
    uint32_t item_id;
    uint32_t active;
    uint32_t padding0;
    uint32_t padding1;
};
static_assert(sizeof(DrawRangeCullData) == 48);

struct DrawItemDesc {
    DrawSourceType source_type = DrawSourceType::kGeneric;
    uint32_t instance_id = UINT32_MAX;
    // Adapters assign an identity that remains stable when device payload slots are reused.
    uint64_t logical_node_id = UINT64_MAX;
    AABB local_bounds = AABB::Empty();
    WorldAABB world_bounds = WorldAABB::Empty();
    uint64_t transform_id = UINT64_MAX;
    // GigaVoxel nodes keep their instance-specific placement beside the stable
    // item id so raster passes can use ordinary RDG buffers instead of bindless
    // per-instance tables. source_header_id addresses the geometry heap.
    WorldBaseTransform base_transform {};
    uint32_t source_header_id = UINT32_MAX;
    uint64_t source_revision = 0;
    DrawPassFlags candidate_pass_mask = DrawPassFlagBits::kMainRaster;
    DrawItemId parent_item = kInvalidDrawItemId;
    int32_t lod_level = -1;
};

struct DrawItem {
    DrawItemId id = kInvalidDrawItemId;
    DrawItemDesc desc {};
    uint32_t generation = 0;
    bool active = false;
    bool retired = false;
    std::array<DrawVariantId, kDrawPassFamilyCount> variants =
        [] {
            std::array<DrawVariantId, kDrawPassFamilyCount> result {};
            result.fill(kInvalidDrawVariantId);
            return result;
        }();
};

struct DrawVariant {
    DrawVariantId id = kInvalidDrawVariantId;
    DrawItemId item_id = kInvalidDrawItemId;
    DrawPassFlags pass_family {};
    std::vector<DrawRangeId> ranges;
    bool active = false;
    bool retired = false;
};

struct DrawRange {
    DrawRangeId id = kInvalidDrawRangeId;
    DrawVariantId variant_id = kInvalidDrawVariantId;
    DrawItemId item_id = kInvalidDrawItemId;
    DrawBatchId batch_id = kInvalidDrawBatchId;
    DrawBindingId binding_id = kInvalidDrawBindingId;
    RHIDrawIndexedIndirectCommand base_command {};
    AABB local_bounds = AABB::Empty();
    uint32_t generation = 0;
    bool active = false;
    bool retired = false;
};

struct DrawBatchDesc {
    DrawSourceType source_type = DrawSourceType::kGeneric;
    TRef<RHIGraphicsPipeline> graphics_pipeline;
    TRef<RHIBuffer> vertex_buffer;
    TRef<RHIBuffer> index_buffer;
    RHICullModeType cull_mode = RHICullModeType::kNone;
    DrawPassFlags pass_family = DrawPassFlagBits::kMainRaster;
    // Adapter-defined shader permutation or subpass within the pass family.
    uint32_t pipeline_key = 0;
    // Zero disables the optional CPU-side binding table. Shader layouts remain batch-specific.
    uint32_t binding_stride = 0;
};

struct DrawBatch {
    DrawBatchId id = kInvalidDrawBatchId;
    DrawSourceType source_type = DrawSourceType::kGeneric;
    TRef<RHIGraphicsPipeline> graphics_pipeline;
    TRef<RHIBuffer> vertex_buffer;
    TRef<RHIBuffer> index_buffer;
    RHICullModeType cull_mode = RHICullModeType::kNone;
    DrawPassFlags pass_family = DrawPassFlagBits::kMainRaster;
    uint32_t pipeline_key = 0;
    uint32_t binding_stride = 0;
    uint32_t generation = 0;
    bool active = false;
    bool retired = false;
    // Sparse binding slots. Removed ranges leave an invalid id until delayed slot reuse.
    std::vector<DrawRangeId> ranges_by_binding;
    std::vector<DrawRangeCullData> range_cull_data;
    std::vector<std::byte> binding_table;
    uint32_t active_range_count = 0;

private:
    ExtendableSlotAllocator binding_allocator_;
    friend class DrawRegistry;
};

struct DrawRegistryStats {
    uint32_t item_slots = 0;
    uint32_t active_items = 0;
    uint32_t variant_slots = 0;
    uint32_t active_variants = 0;
    uint32_t range_slots = 0;
    uint32_t active_ranges = 0;
    uint32_t batch_slots = 0;
    uint32_t active_batches = 0;
    uint32_t binding_slots = 0;
    uint32_t active_bindings = 0;
};

class DrawRegistry : public NonCopyable, public NonMovable {
public:
    DrawRegistry();
    ~DrawRegistry();

    DrawItemId AddItem(const DrawItemDesc & desc);
    bool UpdateItem(DrawItemId item_id, const DrawItemDesc & desc);
    bool SetItemActive(DrawItemId item_id, bool active);
    bool RemoveItem(DrawItemId item_id);

    DrawVariantId AddVariant(DrawItemId item_id, DrawPassFlags pass_family);
    bool RemoveVariant(DrawVariantId variant_id);

    DrawBatchId AddBatch(const DrawBatchDesc & desc);
    bool UpdateBatchResources(DrawBatchId batch_id, const DrawBatchDesc & desc);
    bool RemoveBatch(DrawBatchId batch_id);

    DrawRangeId AddRange(
        DrawVariantId variant_id, DrawBatchId batch_id,
        const RHIDrawIndexedIndirectCommand & base_command,
        const AABB & local_bounds = AABB::Empty());
    bool UpdateRangeGeometry(DrawRangeId range_id, const RHIDrawIndexedIndirectCommand & base_command);
    bool UpdateRangeBounds(DrawRangeId range_id, const AABB & local_bounds);
    bool RemoveRange(DrawRangeId range_id);

    bool UpdateBindingData(DrawBatchId batch_id, DrawBindingId binding_id, std::span<const std::byte> data);

    DrawItem * GetItem(DrawItemId id);
    const DrawItem * GetItem(DrawItemId id) const;
    DrawVariant * GetVariant(DrawVariantId id);
    const DrawVariant * GetVariant(DrawVariantId id) const;
    DrawRange * GetRange(DrawRangeId id);
    const DrawRange * GetRange(DrawRangeId id) const;
    DrawBatch * GetBatch(DrawBatchId id);
    const DrawBatch * GetBatch(DrawBatchId id) const;

    std::span<const DrawItem> GetItems() const { return items_; }
    // Project authoritative double world bounds into the current render space.
    void BuildItemCullData(
        const glm::ivec3 & render_base, std::vector<DrawItemCullData> & output) const;

    size_t GetGigaVoxelTransformRowCount() const { return giga_voxel_transform_row_count_; }
    std::span<const WorldBaseTransform> GetGigaVoxelTransforms() const { return giga_voxel_transforms_; }
    std::span<const WorldBaseTransform> GetPrevGigaVoxelTransforms() const { return prev_giga_voxel_transforms_; }
    std::span<const uint32_t> GetDirtyGigaVoxelTransformRows() const { return dirty_giga_voxel_transform_rows_; }
    std::span<const uint32_t> GetDirtyPrevGigaVoxelTransformRows() const { return dirty_prev_giga_voxel_transform_rows_; }
    void ConsumeGigaVoxelTransformUploads();

    std::span<const DrawVariant> GetVariants() const { return variants_; }
    std::span<const DrawRange> GetRanges() const { return ranges_; }
    std::span<const DrawBatch> GetBatches() const { return batches_; }
    // Batch ids ordered by their complete raster configuration. The order is
    // maintained when batches are created or their resources change.
    std::span<const DrawBatchId> GetOrderedBatchIds() const { return ordered_batch_ids_; }

    // Produce the sparse command for one range without changing its persistent binding id.
    RHIDrawIndexedIndirectCommand MakeRangeCommand(const DrawRange & range) const;

    DrawRegistryStats GetStats() const;
    uint64_t GetFrameIndex() const { return frame_index_; }

    // Retired ids become available only after the delayed destruction queue has advanced.
    void AdvanceFrame();
    // Full reset for teardown and debug rebuilding. Call outside an active render frame.
    void Clear();

private:
    enum class SlotType : uint8_t {
        kItem,
        kVariant,
        kRange,
        kBatch,
        kBinding,
    };

    struct SlotRelease {
        DrawRegistry * registry = nullptr;
        SlotType type = SlotType::kItem;
        DrawBatchId batch_id = kInvalidDrawBatchId;
        uint32_t slot = UINT32_MAX;
        ~SlotRelease();
    };

    static bool CanAllocate(const ExtendableSlotAllocator & allocator);
    void UpdateItemCullData(DrawItemId item_id);
    void MarkGigaVoxelTransformDirty(DrawItemId item_id);
    void MarkPrevGigaVoxelTransformDirty(DrawItemId item_id);
    void InsertOrderedBatch(DrawBatchId batch_id);
    void RemoveOrderedBatch(DrawBatchId batch_id);
    void RetireSlot(SlotType type, uint32_t slot, DrawBatchId batch_id = kInvalidDrawBatchId);
    void ReleaseSlot(const SlotRelease & release);

    std::vector<DrawItem> items_;
    std::vector<DrawItemCullData> item_cull_data_;
    size_t giga_voxel_transform_row_count_ = 0;
    std::vector<WorldBaseTransform> giga_voxel_transforms_;
    std::vector<WorldBaseTransform> prev_giga_voxel_transforms_;
    std::vector<uint32_t> dirty_giga_voxel_transform_rows_;
    std::vector<uint32_t> dirty_prev_giga_voxel_transform_rows_;
    std::vector<uint32_t> giga_voxel_history_rows_;
    std::vector<uint8_t> giga_voxel_transform_dirty_;
    std::vector<uint8_t> prev_giga_voxel_transform_dirty_;
    std::vector<uint8_t> giga_voxel_history_pending_;
    std::vector<DrawVariant> variants_;
    std::vector<DrawRange> ranges_;
    std::vector<DrawBatch> batches_;
    std::vector<DrawBatchId> ordered_batch_ids_;

    ExtendableSlotAllocator item_allocator_;
    ExtendableSlotAllocator variant_allocator_;
    ExtendableSlotAllocator range_allocator_;
    ExtendableSlotAllocator batch_allocator_;
    TDelayedDestructionQueue<SlotRelease> delayed_slots_;
    uint64_t frame_index_ = 0;
};

MI_NAMESPACE_END

#endif // MI_DRAW_REGISTRY_H
