/*
 * Created: 2026/11/30
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_RT_INSTANCES_H
#define MI_RT_INSTANCES_H

#include <core/refcounted.h>
#include <core/util/slot_allocator.h>
#include <renderer/mi_renderable.h>
#include <rhi/rhi_ptlas.h>

#include <unordered_map>

MI_NAMESPACE_BEGIN

class Scene;
class RTInstanceTable;
class RenderableRTInstanceSet;

struct RTInstanceHandle {
    uint32_t slot = UINT32_MAX;
    uint32_t generation = 0;
    explicit operator bool() const { return slot != UINT32_MAX; }
    friend bool operator ==(const RTInstanceHandle &, const RTInstanceHandle &) = default;
};

struct RTPartitionHandle {
    uint32_t id = UINT32_MAX;
    uint32_t generation = 0;
    explicit operator bool() const { return id != UINT32_MAX; }
    friend bool operator ==(const RTPartitionHandle &, const RTPartitionHandle &) = default;
};

struct RTInstanceBuildPlan {
    bool teardown = false;
    bool recreate = false;
    bool rewrite_all = false;
    glm::ivec3 render_origin {0};
    RHIPartitionedTLASInstancesInput input {};
    // Empty with rewrite_all false means no build. With rewrite_all true, the
    // renderer writes every slot in the capacity instead of using these lists.
    std::span<const uint32_t> write_slots;
    std::span<const uint32_t> update_slots;
    uint32_t active_instance_count = 0;
    uint32_t dirty_partition_count = 0;
    uint32_t reused_slot_count = 0;
};

// Canonical, render-thread-only RT instance state for one Scene. Renderable
// sets mutate this table; the renderer consumes a build plan without gathering
// unchanged instances from their owners.
class RTInstanceTable : public RefCounted<> {
public:
    explicit RTInstanceTable(Scene * scene);

    TRef<RHIPartitionedTLAS> GetPTLAS() const { return ptlas_; }
    void SetPTLAS(TRef<RHIPartitionedTLAS> ptlas) { ptlas_ = std::move(ptlas); }

    RTInstanceBuildPlan PrepareBuild(const glm::ivec3 & render_origin);
    // Called after the planned uploads and build commands have been recorded.
    void FinishBuild(const RTInstanceBuildPlan & plan);

    uint32_t GetActiveInstanceCount() const { return active_instance_count_; }
    uint32_t GetInstanceCapacity() const { return instance_capacity_; }
    uint32_t GetSlotStorageCount() const { return static_cast<uint32_t>(slots_.size()); }
    bool IsSlotPresent(uint32_t slot) const;
    uint32_t GetSlotGeneration(uint32_t slot) const;
    bool IsSlotTraceActive(uint32_t slot) const;
    const RenderableBLASInstance & GetSlotDescriptor(uint32_t slot) const;
    RenderableType GetSlotOwnerType(uint32_t slot) const;
    uint32_t GetSlotPartitionIndex(uint32_t slot) const;

private:
    friend class RenderableRTInstanceSet;
    struct PartitionRecord {
        RenderableRTInstanceSet * owner = nullptr;
        uint32_t generation = 0;
        uint32_t member_count = 0;
        bool dirty_queued = false;
        TRef<DelayedDestructionResource> lease;
    };
    struct InstanceSlot {
        Renderable * owner = nullptr;
        RenderableType owner_type = RenderableType::kStaticMeshInstance;
        RTPartitionHandle partition {};
        RenderableBLASInstance desc {};
        TRef<RHIAccelerationStructure> blas;
        uint32_t generation = 0;
        bool present = false;
        bool trace_active = false;
        bool dirty_queued = false;
        RHIPTLASOpType dirty_op = RHIPTLASOpType::kWriteInstance;
    };

    RTPartitionHandle CreatePartition(RenderableRTInstanceSet & set);
    void ReleasePartition(RenderableRTInstanceSet & set, RTPartitionHandle partition);
    RTInstanceHandle CreateInstance(RenderableRTInstanceSet & set,
        RTPartitionHandle partition, const RenderableBLASInstance & desc);
    void UpdateInstance(RenderableRTInstanceSet & set, RTInstanceHandle handle,
        const RenderableBLASInstance & desc);
    void UpdateBLAS(RenderableRTInstanceSet & set, RTInstanceHandle handle,
        TRef<RHIAccelerationStructure> blas);
    void MoveInstance(RenderableRTInstanceSet & set, RTInstanceHandle handle,
        RTPartitionHandle partition);
    void RemoveInstance(RenderableRTInstanceSet & set, RTInstanceHandle handle);
    void RemoveAll(RenderableRTInstanceSet & set);
    void SetActive(RenderableRTInstanceSet & set, bool active);

    InstanceSlot * Resolve(RenderableRTInstanceSet & set, RTInstanceHandle handle);
    PartitionRecord * ResolvePartition(RTPartitionHandle partition);
    void EnsureInstanceCapacity(uint32_t required);
    void EnsurePartitionCapacity(uint32_t partition);
    void EnsureGlobalCapacity(uint32_t required);
    void AddPartitionMember(InstanceSlot & slot, RTPartitionHandle partition);
    void RemovePartitionMember(InstanceSlot & slot);
    void MarkDirty(InstanceSlot & slot, RHIPTLASOpType op);
    void MarkPartitionDirty(uint32_t partition);
    void ReplaceBLAS(InstanceSlot & slot, TRef<RHIAccelerationStructure> blas);
    void RetireBLAS(TRef<RHIAccelerationStructure> blas);
    uint32_t GetPartitionIndex(const InstanceSlot & slot) const;

    Scene * scene_ = nullptr;
    TRef<RHIPartitionedTLAS> ptlas_;
    std::vector<InstanceSlot> slots_;
    ExtendableSlotAllocator slot_allocator_;
    std::unordered_map<uint32_t, PartitionRecord> partitions_;
    std::vector<uint32_t> dirty_slots_;
    std::vector<uint32_t> dirty_partitions_;
    std::vector<uint32_t> write_slots_scratch_;
    std::vector<uint32_t> update_slots_scratch_;
    std::vector<TRef<RHIAccelerationStructure>> retired_blas_;
    uint32_t next_partition_generation_ = 1;
    uint32_t instance_capacity_ = 0;
    uint32_t partition_capacity_ = 0;
    uint32_t global_capacity_ = 0;
    uint32_t global_member_count_ = 0;
    uint32_t active_instance_count_ = 0;
    uint32_t reused_slot_count_ = 0;
    bool needs_rebuild_ = true;
    bool render_origin_valid_ = false;
    glm::ivec3 render_origin_ {0};
};

// A Renderable's write interface to its Scene's canonical RT instance table.
class RenderableRTInstanceSet : public RefCounted<> {
    friend class RTInstanceTable;
public:
    RenderableRTInstanceSet(RTInstanceTable * table, Renderable * owner);
    ~RenderableRTInstanceSet() override;

    RTPartitionHandle CreatePartition();
    void ReleasePartition(RTPartitionHandle partition);
    RTInstanceHandle CreateInstance(
        RTPartitionHandle partition, const RenderableBLASInstance & desc);
    RTInstanceHandle CreateGlobalInstance(const RenderableBLASInstance & desc);
    void UpdateInstance(RTInstanceHandle handle, const RenderableBLASInstance & desc);
    void UpdateBLAS(RTInstanceHandle handle, TRef<RHIAccelerationStructure> blas);
    void MoveInstance(RTInstanceHandle handle, RTPartitionHandle partition);
    void RemoveInstance(RTInstanceHandle handle);
    void Clear();
    void SetActive(bool active);

    // Compatibility path for single-BLAS global renderables. GigaVoxel uses
    // the handle-based API above instead of a full partitioned snapshot.
    void SyncGlobal(std::span<const RenderableBLASInstance> instances);

    RTInstanceTable & GetTable() const { return *table_; }
    bool IsActive() const { return active_; }

private:
    TRef<RTInstanceTable> table_;
    Renderable * owner_ = nullptr;
    RTInstanceHandle global_handle_ {};
    bool active_ = true;
};

MI_NAMESPACE_END

#endif // MI_RT_INSTANCES_H
