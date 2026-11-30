/*
 * Created: 2026/11/30
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_rt_instances.h>

#include <renderer/mi_renderer.h>
#include <renderer/mi_resource_allocator.h>
#include <renderer/mi_scene.h>

MI_NAMESPACE_BEGIN

namespace {

void ReleaseRTPartitionDelayed(DeviceBindlessResourceAllocator * owner, uint32_t partition) {
    if (auto * allocator = owner->GetPartitionAllocator()) allocator->FreePartition(partition);
}

bool SameInstanceWriteFields(const RenderableBLASInstance & a, const RenderableBLASInstance & b) {
    return a.transform == b.transform
        && a.instance_custom_index == b.instance_custom_index
        && a.instance_mask == b.instance_mask
        && a.instance_contribution_to_hit_group_index == b.instance_contribution_to_hit_group_index
        && a.explicit_aabb.min == b.explicit_aabb.min
        && a.explicit_aabb.max == b.explicit_aabb.max;
}

bool SameInstanceDescriptor(const RenderableBLASInstance & a, const RenderableBLASInstance & b) {
    return a.blas == b.blas && SameInstanceWriteFields(a, b);
}

// UPDATE_INSTANCE requires the existing instance to use an explicit AABB when
// it already references a BLAS. Other instances use WRITE_INSTANCE instead.
bool CanUpdateBLAS(const auto & slot) {
    return slot.trace_active && slot.partition.id != kPTLASPartitionIndexGlobal
        && slot.desc.explicit_aabb.IsValid();
}

uint32_t GrowCapacity(uint32_t current, uint32_t required, uint32_t initial) {
    const uint32_t grown = current < initial ? initial : current + current / 2;
    return std::max(required, grown);
}

} // namespace

RTInstanceTable::RTInstanceTable(Scene * scene) : scene_(scene) {}

RTPartitionHandle RTInstanceTable::CreatePartition(RenderableRTInstanceSet & set) {
    auto * allocator = Renderer::Get().GetDeviceAllocator();
    auto * partition_allocator = allocator->GetPartitionAllocator();
    mi_check(partition_allocator != nullptr, "RT instances require a partition allocator.");
    const uint32_t id = partition_allocator->AllocatePartition();
    PartitionRecord record;
    record.owner = &set;
    record.generation = next_partition_generation_++;
    record.lease = TRef<DelayedDestructionResource>(
        new TDelayedReleaseKeeper<DeviceBindlessResourceAllocator>(
            allocator, id, &ReleaseRTPartitionDelayed));
    auto [it, inserted] = partitions_.emplace(id, std::move(record));
    mi_check(inserted, "A live RT partition id was allocated twice.");
    return {id, it->second.generation};
}

void RTInstanceTable::ReleasePartition(
    RenderableRTInstanceSet & set, RTPartitionHandle partition) {
    auto it = partitions_.find(partition.id);
    if (it == partitions_.end() || it->second.owner != &set
        || it->second.generation != partition.generation) return;
    mi_check(it->second.member_count == 0,
        "Cannot release an RT partition while it still has instances.");
    partitions_.erase(it);
}

RTInstanceTable::PartitionRecord * RTInstanceTable::ResolvePartition(RTPartitionHandle partition) {
    if (partition.id == kPTLASPartitionIndexGlobal) return nullptr;
    auto it = partitions_.find(partition.id);
    if (it == partitions_.end() || it->second.generation != partition.generation) return nullptr;
    return &it->second;
}

void RTInstanceTable::EnsureInstanceCapacity(uint32_t required) {
    if (required <= instance_capacity_) return;
    instance_capacity_ = GrowCapacity(instance_capacity_, required, 256);
    needs_rebuild_ = true;
}

void RTInstanceTable::EnsurePartitionCapacity(uint32_t partition) {
    if (partition == kPTLASPartitionIndexGlobal) return;
    const uint32_t required = partition + 1;
    if (required <= partition_capacity_) return;
    partition_capacity_ = GrowCapacity(partition_capacity_, required, 64);
    needs_rebuild_ = true;
}

void RTInstanceTable::EnsureGlobalCapacity(uint32_t required) {
    if (required <= global_capacity_) return;
    global_capacity_ = GrowCapacity(global_capacity_, required, 16);
    needs_rebuild_ = true;
}

void RTInstanceTable::AddPartitionMember(InstanceSlot &, RTPartitionHandle partition) {
    if (partition.id == kPTLASPartitionIndexGlobal) {
        ++global_member_count_;
        EnsureGlobalCapacity(global_member_count_);
        return;
    }
    auto * record = ResolvePartition(partition);
    mi_check(record != nullptr, "Creating an instance with a stale RT partition handle.");
    if (!record) return;
    ++record->member_count;
    EnsurePartitionCapacity(partition.id);
}

void RTInstanceTable::RemovePartitionMember(InstanceSlot & slot) {
    if (slot.partition.id == kPTLASPartitionIndexGlobal) {
        mi_check(global_member_count_ > 0, "Global RT partition membership underflow.");
        if (global_member_count_ > 0) --global_member_count_;
        return;
    }
    auto * record = ResolvePartition(slot.partition);
    mi_check(record && record->member_count > 0, "RT partition membership underflow.");
    if (record && record->member_count > 0) --record->member_count;
}

RTInstanceHandle RTInstanceTable::CreateInstance(RenderableRTInstanceSet & set,
    RTPartitionHandle partition, const RenderableBLASInstance & desc) {
    mi_check(desc.blas != nullptr, "An active RT instance requires a BLAS.");
    if (!desc.blas) return {};
    if (partition.id != kPTLASPartitionIndexGlobal && !ResolvePartition(partition)) return {};
    const uint32_t slot_index = slot_allocator_.AllocateSlot();
    if (slot_index < slots_.size()) ++reused_slot_count_;
    if (slot_index == slots_.size()) {
        slots_.emplace_back();
        EnsureInstanceCapacity(static_cast<uint32_t>(slots_.size()));
    }
    auto & slot = slots_[slot_index];
    mi_check(!slot.present, "A free RT slot is still present.");
    slot.owner = set.owner_;
    slot.owner_type = set.owner_ ? set.owner_->GetType() : RenderableType::kStaticMeshInstance;
    slot.partition = partition;
    slot.desc = desc;
    slot.desc.partition_index = partition.id;
    slot.blas = TRef<RHIAccelerationStructure>(desc.blas);
    slot.present = true;
    slot.trace_active = set.active_;
    if (slot.generation == 0) slot.generation = 1;
    if (slot.trace_active) ++active_instance_count_;
    AddPartitionMember(slot, partition);
    MarkDirty(slot, RHIPTLASOpType::kWriteInstance);
    return {slot_index, slot.generation};
}

RTInstanceTable::InstanceSlot * RTInstanceTable::Resolve(
    RenderableRTInstanceSet & set, RTInstanceHandle handle) {
    if (handle.slot >= slots_.size()) return nullptr;
    auto & slot = slots_[handle.slot];
    if (!slot.present || slot.owner != set.owner_ || slot.generation != handle.generation) return nullptr;
    return &slot;
}

void RTInstanceTable::ReplaceBLAS(InstanceSlot & slot, TRef<RHIAccelerationStructure> blas) {
    if (slot.blas.Raw() == blas.Raw()) return;
    auto old = std::move(slot.blas);
    slot.blas = std::move(blas);
    slot.desc.blas = slot.blas.Raw();
    RetireBLAS(std::move(old));
}

void RTInstanceTable::RetireBLAS(TRef<RHIAccelerationStructure> blas) {
    if (blas) retired_blas_.push_back(std::move(blas));
}

void RTInstanceTable::UpdateInstance(RenderableRTInstanceSet & set,
    RTInstanceHandle handle, const RenderableBLASInstance & desc) {
    auto * slot = Resolve(set, handle);
    mi_check(slot != nullptr, "Updating an RT instance with a stale handle.");
    if (!slot) return;
    mi_check(desc.blas != nullptr, "Use RemoveInstance to disable an RT instance.");
    if (!desc.blas) return;
    if (SameInstanceDescriptor(slot->desc, desc)) return;
    const bool blas_only = slot->desc.blas != desc.blas
        && SameInstanceWriteFields(slot->desc, desc);
    ReplaceBLAS(*slot, TRef<RHIAccelerationStructure>(desc.blas));
    slot->desc = desc;
    slot->desc.partition_index = slot->partition.id;
    MarkDirty(*slot, blas_only && CanUpdateBLAS(*slot)
        ? RHIPTLASOpType::kUpdateInstance : RHIPTLASOpType::kWriteInstance);
}

void RTInstanceTable::UpdateBLAS(RenderableRTInstanceSet & set,
    RTInstanceHandle handle, TRef<RHIAccelerationStructure> blas) {
    auto * slot = Resolve(set, handle);
    mi_check(slot != nullptr, "Updating an RT BLAS with a stale handle.");
    if (!slot || !blas) return;
    if (slot->blas.Raw() == blas.Raw()) return;
    ReplaceBLAS(*slot, std::move(blas));
    MarkDirty(*slot, CanUpdateBLAS(*slot)
        ? RHIPTLASOpType::kUpdateInstance : RHIPTLASOpType::kWriteInstance);
}

void RTInstanceTable::MoveInstance(RenderableRTInstanceSet & set,
    RTInstanceHandle handle, RTPartitionHandle partition) {
    auto * slot = Resolve(set, handle);
    if (!slot || slot->partition == partition) return;
    if (partition.id != kPTLASPartitionIndexGlobal && !ResolvePartition(partition)) return;
    MarkPartitionDirty(slot->partition.id);
    RemovePartitionMember(*slot);
    slot->partition = partition;
    slot->desc.partition_index = partition.id;
    AddPartitionMember(*slot, partition);
    MarkDirty(*slot, RHIPTLASOpType::kWriteInstance);
}

void RTInstanceTable::RemoveInstance(
    RenderableRTInstanceSet & set, RTInstanceHandle handle) {
    auto * slot = Resolve(set, handle);
    if (!slot) return;
    if (slot->trace_active) {
        mi_check(active_instance_count_ > 0, "Active RT instance count underflow.");
        --active_instance_count_;
        slot->trace_active = false;
    }
    RemovePartitionMember(*slot);
    ReplaceBLAS(*slot, {});
    slot->present = false;
    MarkDirty(*slot, RHIPTLASOpType::kWriteInstance);
    ++slot->generation;
    if (slot->generation == 0) ++slot->generation;
    slot_allocator_.FreeSlot(handle.slot);
}

void RTInstanceTable::RemoveAll(RenderableRTInstanceSet & set) {
    for (uint32_t i = 0; i < slots_.size(); ++i) {
        if (!slots_[i].present || slots_[i].owner != set.owner_) continue;
        RemoveInstance(set, {i, slots_[i].generation});
    }
    for (auto it = partitions_.begin(); it != partitions_.end();) {
        if (it->second.owner == &set) it = partitions_.erase(it);
        else ++it;
    }
}

void RTInstanceTable::SetActive(RenderableRTInstanceSet & set, bool active) {
    for (auto & slot : slots_) {
        if (!slot.present || slot.owner != set.owner_) continue;
        const bool trace_active = active && slot.blas != nullptr;
        if (slot.trace_active == trace_active) continue;
        slot.trace_active = trace_active;
        active_instance_count_ += trace_active ? 1u : UINT32_MAX;
        MarkDirty(slot, RHIPTLASOpType::kWriteInstance);
    }
}

void RTInstanceTable::MarkPartitionDirty(uint32_t partition) {
    if (partition == kPTLASPartitionIndexGlobal) return;
    auto it = partitions_.find(partition);
    if (it == partitions_.end() || it->second.dirty_queued) return;
    it->second.dirty_queued = true;
    dirty_partitions_.push_back(partition);
}

void RTInstanceTable::MarkDirty(InstanceSlot & slot, RHIPTLASOpType op) {
    const uint32_t index = static_cast<uint32_t>(&slot - slots_.data());
    if (!slot.dirty_queued) {
        slot.dirty_queued = true;
        slot.dirty_op = op;
        dirty_slots_.push_back(index);
    } else if (op == RHIPTLASOpType::kWriteInstance) {
        slot.dirty_op = op;
    }
    MarkPartitionDirty(slot.partition.id);
}

uint32_t RTInstanceTable::GetPartitionIndex(const InstanceSlot & slot) const {
    return slot.partition.id;
}

RTInstanceBuildPlan RTInstanceTable::PrepareBuild(const glm::ivec3 & render_origin) {
    RTInstanceBuildPlan plan;
    plan.render_origin = render_origin;
    plan.active_instance_count = active_instance_count_;
    plan.dirty_partition_count = static_cast<uint32_t>(dirty_partitions_.size());
    plan.reused_slot_count = reused_slot_count_;
    reused_slot_count_ = 0;
    if (active_instance_count_ == 0) {
        plan.teardown = ptlas_ != nullptr || !dirty_slots_.empty() || !retired_blas_.empty();
        return plan;
    }
    plan.recreate = needs_rebuild_ || ptlas_ == nullptr;
    plan.rewrite_all = plan.recreate || !render_origin_valid_ || render_origin_ != render_origin;
    plan.input.flags = RHIAccelerationStructureBuildFlagBits::kPreferFastTrace
        | RHIAccelerationStructureBuildFlagBits::kAllowUpdate;
    plan.input.instance_count = instance_capacity_;
    plan.input.max_instance_per_partition_count = instance_capacity_;
    plan.input.partition_count = std::max(1u, partition_capacity_);
    plan.input.max_instance_in_global_partition_count = global_capacity_;
    if (plan.rewrite_all) return plan;

    write_slots_scratch_.clear();
    update_slots_scratch_.clear();
    for (const uint32_t index : dirty_slots_) {
        const auto & slot = slots_[index];
        if (slot.dirty_op == RHIPTLASOpType::kUpdateInstance && slot.trace_active) {
            update_slots_scratch_.push_back(index);
        } else {
            write_slots_scratch_.push_back(index);
        }
    }
    plan.write_slots = write_slots_scratch_;
    plan.update_slots = update_slots_scratch_;
    return plan;
}

void RTInstanceTable::FinishBuild(const RTInstanceBuildPlan & plan) {
    const bool has_work = plan.teardown || plan.recreate || plan.rewrite_all
        || !plan.write_slots.empty() || !plan.update_slots.empty();
    if (!has_work && retired_blas_.empty()) return;
    for (const uint32_t index : dirty_slots_) {
        if (index < slots_.size()) slots_[index].dirty_queued = false;
    }
    dirty_slots_.clear();
    write_slots_scratch_.clear();
    update_slots_scratch_.clear();
    for (const uint32_t partition : dirty_partitions_) {
        auto it = partitions_.find(partition);
        if (it != partitions_.end()) it->second.dirty_queued = false;
    }
    dirty_partitions_.clear();
    if (plan.teardown) {
        ptlas_ = nullptr;
        needs_rebuild_ = true;
        render_origin_valid_ = false;
    } else {
        needs_rebuild_ = false;
        render_origin_ = plan.render_origin;
        render_origin_valid_ = true;
    }
    if (!retired_blas_.empty()) {
        scene_->EnqueueForDelayedDestruction(
            new RetiredPTLASBLASReferences(std::move(retired_blas_)));
        retired_blas_.clear();
    }
}

bool RTInstanceTable::IsSlotPresent(uint32_t slot) const {
    return slot < slots_.size() && slots_[slot].present;
}

uint32_t RTInstanceTable::GetSlotGeneration(uint32_t slot) const {
    return slot < slots_.size() ? slots_[slot].generation : 0;
}

bool RTInstanceTable::IsSlotTraceActive(uint32_t slot) const {
    return slot < slots_.size() && slots_[slot].trace_active;
}

const RenderableBLASInstance & RTInstanceTable::GetSlotDescriptor(uint32_t slot) const {
    mi_check(slot < slots_.size(), "Invalid RT instance slot.");
    return slots_[slot].desc;
}

RenderableType RTInstanceTable::GetSlotOwnerType(uint32_t slot) const {
    mi_check(slot < slots_.size(), "Invalid RT instance slot.");
    return slots_[slot].owner_type;
}

uint32_t RTInstanceTable::GetSlotPartitionIndex(uint32_t slot) const {
    mi_check(slot < slots_.size(), "Invalid RT instance slot.");
    return GetPartitionIndex(slots_[slot]);
}

RenderableRTInstanceSet::RenderableRTInstanceSet(RTInstanceTable * table, Renderable * owner)
    : table_(table), owner_(owner) {}

RenderableRTInstanceSet::~RenderableRTInstanceSet() {
    Clear();
}

RTPartitionHandle RenderableRTInstanceSet::CreatePartition() {
    return table_->CreatePartition(*this);
}

void RenderableRTInstanceSet::ReleasePartition(RTPartitionHandle partition) {
    table_->ReleasePartition(*this, partition);
}

RTInstanceHandle RenderableRTInstanceSet::CreateInstance(
    RTPartitionHandle partition, const RenderableBLASInstance & desc) {
    return table_->CreateInstance(*this, partition, desc);
}

RTInstanceHandle RenderableRTInstanceSet::CreateGlobalInstance(const RenderableBLASInstance & desc) {
    return table_->CreateInstance(*this, {kPTLASPartitionIndexGlobal, 0}, desc);
}

void RenderableRTInstanceSet::UpdateInstance(
    RTInstanceHandle handle, const RenderableBLASInstance & desc) {
    table_->UpdateInstance(*this, handle, desc);
}

void RenderableRTInstanceSet::UpdateBLAS(
    RTInstanceHandle handle, TRef<RHIAccelerationStructure> blas) {
    table_->UpdateBLAS(*this, handle, std::move(blas));
}

void RenderableRTInstanceSet::MoveInstance(
    RTInstanceHandle handle, RTPartitionHandle partition) {
    table_->MoveInstance(*this, handle, partition);
}

void RenderableRTInstanceSet::RemoveInstance(RTInstanceHandle handle) {
    table_->RemoveInstance(*this, handle);
}

void RenderableRTInstanceSet::Clear() {
    if (!table_) return;
    table_->RemoveAll(*this);
    global_handle_ = {};
}

void RenderableRTInstanceSet::SetActive(bool active) {
    if (active_ == active) return;
    active_ = active;
    table_->SetActive(*this, active);
}

void RenderableRTInstanceSet::SyncGlobal(std::span<const RenderableBLASInstance> instances) {
    mi_check(instances.size() <= 1, "The legacy global adapter supports one instance per renderable.");
    if (instances.empty() || !instances[0].blas) {
        if (global_handle_) {
            RemoveInstance(global_handle_);
            global_handle_ = {};
        }
        return;
    }
    if (global_handle_) UpdateInstance(global_handle_, instances[0]);
    else global_handle_ = CreateGlobalInstance(instances[0]);
}

MI_NAMESPACE_END
