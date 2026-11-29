/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_draw_registry.h>

#include <algorithm>
#include <cstring>
#include <functional>

MI_NAMESPACE_BEGIN

namespace {

bool IsGigaVoxelDrawSource(DrawSourceType type) {
    return type == DrawSourceType::kGigaVoxelExactChunk || type == DrawSourceType::kGigaVoxelLFCNode;
}

bool DrawBatchConfigurationLess(const DrawBatch & a, const DrawBatch & b) {
    if (a.source_type != b.source_type) return a.source_type < b.source_type;
    if (a.pass_family != b.pass_family) return a.pass_family.flags < b.pass_family.flags;
    if (a.pipeline_key != b.pipeline_key) return a.pipeline_key < b.pipeline_key;
    if (a.graphics_pipeline.Raw() != b.graphics_pipeline.Raw()) {
        return std::less<RHIGraphicsPipeline *> {}(a.graphics_pipeline.Raw(), b.graphics_pipeline.Raw());
    }
    if (a.vertex_buffer.Raw() != b.vertex_buffer.Raw()) {
        return std::less<RHIBuffer *> {}(a.vertex_buffer.Raw(), b.vertex_buffer.Raw());
    }
    if (a.index_buffer.Raw() != b.index_buffer.Raw()) {
        return std::less<RHIBuffer *> {}(a.index_buffer.Raw(), b.index_buffer.Raw());
    }
    if (a.cull_mode != b.cull_mode) return a.cull_mode < b.cull_mode;
    if (a.binding_stride != b.binding_stride) return a.binding_stride < b.binding_stride;
    return a.id < b.id;
}

} // namespace

size_t GetDrawPassFamilyIndex(DrawPassFlags pass_family) {
    switch (pass_family.flags) {
        case static_cast<uint32_t>(DrawPassFlagBits::kMainRaster): return 0;
        case static_cast<uint32_t>(DrawPassFlagBits::kShadowDepth): return 1;
        default: return kDrawPassFamilyCount;
    }
}

static void SanitizeRangeCommand(const DrawBatch & batch, RHIDrawIndexedIndirectCommand & command) {
    if (command.index_count == 0 || command.instance_count == 0) {
        command = {};
        return;
    }
    const size_t max_index_count = batch.index_buffer
        ? batch.index_buffer->GetBufferSize() / sizeof(uint32_t) : 0;
    bool valid = command.instance_count == 1 && command.vertex_offset <= INT32_MAX
        && command.index_count <= max_index_count;
    if (valid) {
        valid = command.first_index <= max_index_count - command.index_count;
    }
    if (!valid) {
        MI_WARN("Invalid draw range command rejected: batch={}, index_count={}, instance_count={}, "
            "first_index={}, vertex_offset={}, index_capacity={}", batch.id, command.index_count,
            command.instance_count, command.first_index, command.vertex_offset, max_index_count);
        command = {};
    }
}

DrawRegistry::SlotRelease::~SlotRelease() {
    if (registry) registry->ReleaseSlot(*this);
}

DrawRegistry::DrawRegistry() = default;

DrawRegistry::~DrawRegistry() {
    Clear();
}

bool DrawRegistry::CanAllocate(const ExtendableSlotAllocator & allocator) {
    return !allocator.free_slots_.empty() || allocator.next_slot_index_ != UINT32_MAX;
}

void DrawRegistry::InsertOrderedBatch(DrawBatchId batch_id) {
    const auto position = std::lower_bound(ordered_batch_ids_.begin(), ordered_batch_ids_.end(), batch_id,
        [this](DrawBatchId a, DrawBatchId b) {
            return DrawBatchConfigurationLess(*GetBatch(a), *GetBatch(b));
        });
    ordered_batch_ids_.insert(position, batch_id);
}

void DrawRegistry::RemoveOrderedBatch(DrawBatchId batch_id) {
    const auto position = std::find(ordered_batch_ids_.begin(), ordered_batch_ids_.end(), batch_id);
    mi_assert(position != ordered_batch_ids_.end(), "Ordered draw batch index is missing a live batch.");
    if (position != ordered_batch_ids_.end()) ordered_batch_ids_.erase(position);
}

void DrawRegistry::UpdateItemCullData(DrawItemId item_id) {
    if (item_id >= item_cull_data_.size()) item_cull_data_.resize(static_cast<size_t>(item_id) + 1);
    const auto * item = GetItem(item_id);
    auto & data = item_cull_data_[item_id];
    if (!item) {
        data = {};
        return;
    }
    data.render_bounds_min = {};
    data.render_bounds_max = {};
    data.candidate_pass_mask = item->desc.candidate_pass_mask.flags;
    data.active = item->active && !item->retired ? 1u : 0u;
    data.generation = item->generation;
    data.padding = 0;
}

void DrawRegistry::MarkGigaVoxelTransformDirty(DrawItemId item_id) {
    if (giga_voxel_transform_dirty_[item_id]) return;
    giga_voxel_transform_dirty_[item_id] = 1;
    dirty_giga_voxel_transform_rows_.push_back(item_id);
}

void DrawRegistry::MarkPrevGigaVoxelTransformDirty(DrawItemId item_id) {
    if (prev_giga_voxel_transform_dirty_[item_id]) return;
    prev_giga_voxel_transform_dirty_[item_id] = 1;
    dirty_prev_giga_voxel_transform_rows_.push_back(item_id);
}

void DrawRegistry::ConsumeGigaVoxelTransformUploads() {
    for (const DrawItemId row : dirty_giga_voxel_transform_rows_) {
        giga_voxel_transform_dirty_[row] = 0;
    }
    for (const DrawItemId row : dirty_prev_giga_voxel_transform_rows_) {
        prev_giga_voxel_transform_dirty_[row] = 0;
    }
    dirty_giga_voxel_transform_rows_.clear();
    dirty_prev_giga_voxel_transform_rows_.clear();
}

void DrawRegistry::BuildItemCullData(
    const glm::ivec3 & render_base, std::vector<DrawItemCullData> & output) const {
    output = item_cull_data_;
    output.resize(items_.size());
    for (size_t i = 0; i < items_.size(); ++i) {
        const AABB render_bounds = items_[i].desc.world_bounds.ToRender(render_base);
        output[i].render_bounds_min = glm::vec4(render_bounds.min, 0.0f);
        output[i].render_bounds_max = glm::vec4(render_bounds.max, 0.0f);
    }
}

DrawItemId DrawRegistry::AddItem(const DrawItemDesc & desc) {
    if (!CanAllocate(item_allocator_)) return kInvalidDrawItemId;
    const DrawItemId id = item_allocator_.AllocateSlot();
    if (id >= items_.size()) items_.resize(static_cast<size_t>(id) + 1);
    auto & item = items_[id];
    item = {};
    item.id = id;
    item.desc = desc;
    item.generation = 1;
    item.active = true;
    if (IsGigaVoxelDrawSource(desc.source_type)) {
        if (id >= giga_voxel_transforms_.size()) {
            const size_t size = static_cast<size_t>(id) + 1;
            giga_voxel_transforms_.resize(size);
            prev_giga_voxel_transforms_.resize(size);
            giga_voxel_transform_dirty_.resize(size, 0);
            prev_giga_voxel_transform_dirty_.resize(size, 0);
            giga_voxel_history_pending_.resize(size, 0);
        }
        giga_voxel_transform_row_count_ = std::max(giga_voxel_transform_row_count_, static_cast<size_t>(id) + 1);
        giga_voxel_transforms_[id] = desc.base_transform;
        prev_giga_voxel_transforms_[id] = desc.base_transform;
        giga_voxel_history_pending_[id] = 0;
        MarkGigaVoxelTransformDirty(id);
        MarkPrevGigaVoxelTransformDirty(id);
    }
    UpdateItemCullData(id);
    return id;
}

bool DrawRegistry::UpdateItem(DrawItemId item_id, const DrawItemDesc & desc) {
    auto * item = GetItem(item_id);
    if (!item || item->retired) return false;
    if (IsGigaVoxelDrawSource(desc.source_type)) {
        const bool transform_changed = item->desc.base_transform != desc.base_transform;
        const bool header_changed = item->desc.source_header_id != desc.source_header_id;
        giga_voxel_transforms_[item_id] = desc.base_transform;
        if (transform_changed) {
            if (!giga_voxel_history_pending_[item_id]) {
                giga_voxel_history_pending_[item_id] = 1;
                giga_voxel_history_rows_.push_back(item_id);
            }
        }
        if (transform_changed || header_changed) MarkGigaVoxelTransformDirty(item_id);
    }
    item->desc = desc;
    ++item->generation;
    UpdateItemCullData(item_id);
    return true;
}

bool DrawRegistry::SetItemActive(DrawItemId item_id, bool active) {
    auto * item = GetItem(item_id);
    if (!item || item->retired) return false;
    if (item->active == active) return true;
    item->active = active;
    ++item->generation;
    UpdateItemCullData(item_id);
    return true;
}

bool DrawRegistry::RemoveItem(DrawItemId item_id) {
    auto * item = GetItem(item_id);
    if (!item || item->retired) return false;
    for (const DrawVariantId variant_id : item->variants) {
        if (variant_id != kInvalidDrawVariantId) RemoveVariant(variant_id);
    }
    item->active = false;
    item->retired = true;
    ++item->generation;
    UpdateItemCullData(item_id);
    RetireSlot(SlotType::kItem, item_id);
    return true;
}

DrawVariantId DrawRegistry::AddVariant(DrawItemId item_id, DrawPassFlags pass_family) {
    auto * item = GetItem(item_id);
    const size_t pass_index = GetDrawPassFamilyIndex(pass_family);
    if (!item || item->retired || pass_index == kDrawPassFamilyCount
        || (item->desc.candidate_pass_mask.flags & pass_family.flags) == 0
        || item->variants[pass_index] != kInvalidDrawVariantId
        || !CanAllocate(variant_allocator_)) return kInvalidDrawVariantId;
    const DrawVariantId id = variant_allocator_.AllocateSlot();
    if (id >= variants_.size()) variants_.resize(static_cast<size_t>(id) + 1);
    auto & variant = variants_[id];
    variant = {};
    variant.id = id;
    variant.item_id = item_id;
    variant.pass_family = pass_family;
    variant.active = true;
    // Adding the variant may have reallocated variants_, but item storage is independent.
    item->variants[pass_index] = id;
    return id;
}

bool DrawRegistry::RemoveVariant(DrawVariantId variant_id) {
    auto * variant = GetVariant(variant_id);
    if (!variant || variant->retired) return false;
    while (!variant->ranges.empty()) RemoveRange(variant->ranges.back());
    const DrawItemId item_id = variant->item_id;
    const DrawPassFlags pass_family = variant->pass_family;
    variant->active = false;
    variant->retired = true;
    if (auto * item = GetItem(item_id)) {
        const size_t pass_index = GetDrawPassFamilyIndex(pass_family);
        if (pass_index != kDrawPassFamilyCount && item->variants[pass_index] == variant_id) {
            item->variants[pass_index] = kInvalidDrawVariantId;
        }
    }
    RetireSlot(SlotType::kVariant, variant_id);
    return true;
}

DrawBatchId DrawRegistry::AddBatch(const DrawBatchDesc & desc) {
    if (!CanAllocate(batch_allocator_)) return kInvalidDrawBatchId;
    const DrawBatchId id = batch_allocator_.AllocateSlot();
    if (id >= batches_.size()) batches_.resize(static_cast<size_t>(id) + 1);
    auto & batch = batches_[id];
    batch = {};
    batch.id = id;
    batch.source_type = desc.source_type;
    batch.graphics_pipeline = desc.graphics_pipeline;
    batch.vertex_buffer = desc.vertex_buffer;
    batch.index_buffer = desc.index_buffer;
    batch.cull_mode = desc.cull_mode;
    batch.pass_family = desc.pass_family;
    batch.pipeline_key = desc.pipeline_key;
    batch.binding_stride = desc.binding_stride;
    batch.generation = 1;
    batch.active = true;
    InsertOrderedBatch(id);
    return id;
}

bool DrawRegistry::UpdateBatchResources(DrawBatchId batch_id, const DrawBatchDesc & desc) {
    auto * batch = GetBatch(batch_id);
    if (!batch || batch->retired) return false;
    if (batch->source_type != desc.source_type
        || batch->pass_family != desc.pass_family || batch->pipeline_key != desc.pipeline_key) return false;
    if (batch->binding_stride != desc.binding_stride && !batch->ranges_by_binding.empty()) return false;
    const bool order_changed = batch->graphics_pipeline.Raw() != desc.graphics_pipeline.Raw()
        || batch->vertex_buffer.Raw() != desc.vertex_buffer.Raw()
        || batch->index_buffer.Raw() != desc.index_buffer.Raw()
        || batch->cull_mode != desc.cull_mode || batch->binding_stride != desc.binding_stride;
    if (order_changed) RemoveOrderedBatch(batch_id);
    batch->graphics_pipeline = desc.graphics_pipeline;
    batch->vertex_buffer = desc.vertex_buffer;
    batch->index_buffer = desc.index_buffer;
    batch->cull_mode = desc.cull_mode;
    batch->binding_stride = desc.binding_stride;
    if (order_changed) InsertOrderedBatch(batch_id);
    ++batch->generation;
    return true;
}

bool DrawRegistry::RemoveBatch(DrawBatchId batch_id) {
    auto * batch = GetBatch(batch_id);
    if (!batch || batch->retired) return false;
    const auto has_ranges = std::any_of(
        batch->ranges_by_binding.begin(), batch->ranges_by_binding.end(),
        [](DrawRangeId id) { return id != kInvalidDrawRangeId; });
    if (has_ranges) return false;
    RemoveOrderedBatch(batch_id);
    batch->active = false;
    batch->retired = true;
    ++batch->generation;
    RetireSlot(SlotType::kBatch, batch_id);
    return true;
}

DrawRangeId DrawRegistry::AddRange(
    DrawVariantId variant_id, DrawBatchId batch_id,
    const RHIDrawIndexedIndirectCommand & base_command, const AABB & local_bounds) {
    auto * variant = GetVariant(variant_id);
    auto * batch = GetBatch(batch_id);
    if (!variant || variant->retired || !batch || batch->retired) return kInvalidDrawRangeId;
    auto * item = GetItem(variant->item_id);
    if (!item || item->retired || !CanAllocate(range_allocator_) || !CanAllocate(batch->binding_allocator_)) {
        return kInvalidDrawRangeId;
    }

    const DrawRangeId range_id = range_allocator_.AllocateSlot();
    const DrawBindingId binding_id = batch->binding_allocator_.AllocateSlot();
    if (range_id >= ranges_.size()) ranges_.resize(static_cast<size_t>(range_id) + 1);
    if (binding_id >= batch->ranges_by_binding.size()) {
        batch->ranges_by_binding.resize(static_cast<size_t>(binding_id) + 1, kInvalidDrawRangeId);
        batch->range_cull_data.resize(batch->ranges_by_binding.size());
        batch->binding_table.resize(batch->ranges_by_binding.size() * batch->binding_stride);
    } else if (batch->binding_stride != 0) {
        std::fill_n(
            batch->binding_table.begin() + static_cast<size_t>(binding_id) * batch->binding_stride,
            batch->binding_stride, std::byte {});
        batch->range_cull_data[binding_id] = {};
    }

    auto & range = ranges_[range_id];
    range = {};
    range.id = range_id;
    range.variant_id = variant_id;
    range.item_id = variant->item_id;
    range.batch_id = batch_id;
    range.binding_id = binding_id;
    range.base_command = base_command;
    SanitizeRangeCommand(*batch, range.base_command);
    range.base_command.first_instance = binding_id;
    range.local_bounds = local_bounds;
    range.generation = 1;
    range.active = true;
    batch->ranges_by_binding[binding_id] = range_id;
    batch->range_cull_data[binding_id] = DrawRangeCullData {
        range.base_command, range.item_id, 1, 0, 0};
    ++batch->active_range_count;
    // The range vector may have reallocated; fetch the variant again before linking it.
    variants_[variant_id].ranges.push_back(range_id);
    return range_id;
}

bool DrawRegistry::UpdateRangeGeometry(
    DrawRangeId range_id, const RHIDrawIndexedIndirectCommand & base_command) {
    auto * range = GetRange(range_id);
    if (!range || range->retired) return false;
    range->base_command = base_command;
    if (auto * batch = GetBatch(range->batch_id)) {
        SanitizeRangeCommand(*batch, range->base_command);
        range->base_command.first_instance = range->binding_id;
        batch->range_cull_data[range->binding_id].base_command = range->base_command;
    } else {
        range->base_command = {};
    }
    ++range->generation;
    return true;
}

bool DrawRegistry::UpdateRangeBounds(DrawRangeId range_id, const AABB & local_bounds) {
    auto * range = GetRange(range_id);
    if (!range || range->retired) return false;
    range->local_bounds = local_bounds;
    ++range->generation;
    return true;
}

bool DrawRegistry::RemoveRange(DrawRangeId range_id) {
    auto * range = GetRange(range_id);
    if (!range || range->retired) return false;
    const DrawVariantId variant_id = range->variant_id;
    const DrawBatchId batch_id = range->batch_id;
    const DrawBindingId binding_id = range->binding_id;

    range->active = false;
    range->retired = true;
    range->base_command.index_count = 0;
    range->base_command.instance_count = 0;
    ++range->generation;

    if (auto * batch = GetBatch(batch_id)) {
        mi_assert(batch->ranges_by_binding[binding_id] == range_id, "Draw binding slot owner mismatch.");
        batch->ranges_by_binding[binding_id] = kInvalidDrawRangeId;
        batch->range_cull_data[binding_id].base_command.index_count = 0;
        batch->range_cull_data[binding_id].base_command.instance_count = 0;
        batch->range_cull_data[binding_id].active = 0;
        mi_assert(batch->active_range_count > 0, "Draw batch range count underflow.");
        --batch->active_range_count;
    }
    if (auto * variant = GetVariant(variant_id)) {
        auto & ranges = variant->ranges;
        ranges.erase(std::remove(ranges.begin(), ranges.end(), range_id), ranges.end());
    }
    RetireSlot(SlotType::kBinding, binding_id, batch_id);
    RetireSlot(SlotType::kRange, range_id);
    return true;
}

bool DrawRegistry::UpdateBindingData(
    DrawBatchId batch_id, DrawBindingId binding_id, std::span<const std::byte> data) {
    auto * batch = GetBatch(batch_id);
    if (!batch || !batch->active || binding_id >= batch->ranges_by_binding.size()
        || batch->ranges_by_binding[binding_id] == kInvalidDrawRangeId
        || data.size() != batch->binding_stride) return false;
    if (data.empty()) return true;
    std::memcpy(
        batch->binding_table.data() + static_cast<size_t>(binding_id) * batch->binding_stride,
        data.data(), data.size());
    return true;
}

DrawItem * DrawRegistry::GetItem(DrawItemId id) {
    return id < items_.size() && items_[id].id == id ? &items_[id] : nullptr;
}

const DrawItem * DrawRegistry::GetItem(DrawItemId id) const {
    return id < items_.size() && items_[id].id == id ? &items_[id] : nullptr;
}

DrawVariant * DrawRegistry::GetVariant(DrawVariantId id) {
    return id < variants_.size() && variants_[id].id == id ? &variants_[id] : nullptr;
}

const DrawVariant * DrawRegistry::GetVariant(DrawVariantId id) const {
    return id < variants_.size() && variants_[id].id == id ? &variants_[id] : nullptr;
}

DrawRange * DrawRegistry::GetRange(DrawRangeId id) {
    return id < ranges_.size() && ranges_[id].id == id ? &ranges_[id] : nullptr;
}

const DrawRange * DrawRegistry::GetRange(DrawRangeId id) const {
    return id < ranges_.size() && ranges_[id].id == id ? &ranges_[id] : nullptr;
}

DrawBatch * DrawRegistry::GetBatch(DrawBatchId id) {
    return id < batches_.size() && batches_[id].id == id ? &batches_[id] : nullptr;
}

const DrawBatch * DrawRegistry::GetBatch(DrawBatchId id) const {
    return id < batches_.size() && batches_[id].id == id ? &batches_[id] : nullptr;
}

RHIDrawIndexedIndirectCommand DrawRegistry::MakeRangeCommand(const DrawRange & range) const {
    RHIDrawIndexedIndirectCommand command = range.base_command;
    command.first_instance = range.binding_id;
    if (!range.active) {
        command.index_count = 0;
        command.instance_count = 0;
    }
    return command;
}

DrawRegistryStats DrawRegistry::GetStats() const {
    DrawRegistryStats stats {};
    stats.item_slots = static_cast<uint32_t>(items_.size());
    stats.variant_slots = static_cast<uint32_t>(variants_.size());
    stats.range_slots = static_cast<uint32_t>(ranges_.size());
    stats.batch_slots = static_cast<uint32_t>(batches_.size());
    for (const auto & item : items_) stats.active_items += item.active ? 1 : 0;
    for (const auto & variant : variants_) stats.active_variants += variant.active ? 1 : 0;
    for (const auto & range : ranges_) stats.active_ranges += range.active ? 1 : 0;
    for (const auto & batch : batches_) {
        stats.active_batches += batch.active ? 1 : 0;
        stats.binding_slots += static_cast<uint32_t>(batch.ranges_by_binding.size());
        stats.active_bindings += batch.active_range_count;
    }
    return stats;
}

void DrawRegistry::RetireSlot(SlotType type, uint32_t slot, DrawBatchId batch_id) {
    delayed_slots_.Enqueue(new SlotRelease {this, type, batch_id, slot});
}

void DrawRegistry::ReleaseSlot(const SlotRelease & release) {
    switch (release.type) {
        case SlotType::kItem: item_allocator_.FreeSlot(release.slot); break;
        case SlotType::kVariant: variant_allocator_.FreeSlot(release.slot); break;
        case SlotType::kRange: range_allocator_.FreeSlot(release.slot); break;
        case SlotType::kBatch: batch_allocator_.FreeSlot(release.slot); break;
        case SlotType::kBinding:
            if (release.batch_id < batches_.size()) {
                batches_[release.batch_id].binding_allocator_.FreeSlot(release.slot);
            }
            break;
    }
}

void DrawRegistry::AdvanceFrame() {
    ++frame_index_;
    for (const DrawItemId row : giga_voxel_history_rows_) {
        prev_giga_voxel_transforms_[row] = giga_voxel_transforms_[row];
        giga_voxel_history_pending_[row] = 0;
        MarkPrevGigaVoxelTransformDirty(row);
    }
    giga_voxel_history_rows_.clear();
    delayed_slots_.Tick();
}

void DrawRegistry::Clear() {
    for (auto & item : items_) {
        if (!item.retired && item.id != kInvalidDrawItemId) RemoveItem(item.id);
    }
    delayed_slots_.ClearAllNow();
    items_.clear();
    item_cull_data_.clear();
    giga_voxel_transform_row_count_ = 0;
    giga_voxel_transforms_.clear();
    prev_giga_voxel_transforms_.clear();
    dirty_giga_voxel_transform_rows_.clear();
    dirty_prev_giga_voxel_transform_rows_.clear();
    giga_voxel_history_rows_.clear();
    giga_voxel_transform_dirty_.clear();
    prev_giga_voxel_transform_dirty_.clear();
    giga_voxel_history_pending_.clear();
    variants_.clear();
    ranges_.clear();
    batches_.clear();
    ordered_batch_ids_.clear();
    item_allocator_ = {};
    variant_allocator_ = {};
    range_allocator_ = {};
    batch_allocator_ = {};
    frame_index_ = 0;
}

MI_NAMESPACE_END
