/*
 * Created: 2026/06/18
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_PARTITION_ALLOCATOR_H
#define MI_PARTITION_ALLOCATOR_H

#include <cstdint>
#include <unordered_set>
#include <vector>

#include <core/base.h>
#include <core/refcounted.h>

MI_NAMESPACE_BEGIN

// =============================================================================
// PartitionAllocator — renderer-layer allocator for PTLAS partition indices.
//
// PTLAS (VK_NV_partitioned_acceleration_structure) partitions are a GLOBAL
// resource: every non-global partition index must be unique across all
// renderables in the scene. This allocator hands out / reclaims partition ids
// so that renderables (e.g. GigaVoxel, one partition per chunk) do not collide.
//
// Freed ids go to a LIFO free list and are recycled before new ids are minted,
// so long-running streaming sessions no longer burn the 32-bit id space.
// Recycling is safe because FreePartition keeps its caller-side timing
// contract: the caller releases an id only after its delayed keeper confirms
// the GPU no longer references the partition, so a recycled id cannot collide
// with an in-flight use of its previous owner.
//
// Current phase (legacy TLAS): the allocator is BOOKKEEPING-ONLY — it assigns
// stable ids and tracks the dirty set, but the legacy TLAS build ignores
// partition ids (it rebuilds all instances every frame). The partial-rebuild
// benefit materializes once PTLAS RHI support lands.
//
// Threading: render-thread-only (called from the TLAS gather / renderable
// Update path).
// =============================================================================
class PartitionAllocator : public RefCounted<> {
public:
    PartitionAllocator() = default;
    ~PartitionAllocator() = default;

    // Allocate a partition id. Recycles a freed id (most recent first) when
    // available, otherwise mints the next fresh id. Every allocation is added
    // to the dirty set so the (future) PTLAS build initializes it.
    uint32_t AllocatePartition() {
        uint32_t id;
        if (!free_ids_.empty()) {
            id = free_ids_.back();
            free_ids_.pop_back();
        } else {
            id = next_id_++;
        }
        live_.insert(id);
        dirty_.insert(id);
        return id;
    }

    // Mark a partition as dirty (needs PTLAS partial rebuild this frame).
    void MarkDirty(uint32_t id) { dirty_.insert(id); }

    // Release a partition id. It becomes invalid for new instances; the caller
    // must have already removed its instances from the gather (after its
    // delayed keeper elapsed). The id is recycled by a later AllocatePartition.
    // Freeing an unknown id is ignored.
    void FreePartition(uint32_t id) {
        if (live_.erase(id) == 0) return;
        dirty_.erase(id);
        free_ids_.push_back(id);
    }

    // Consume + clear the dirty set (the renderer rebuilds these partitions).
    std::unordered_set<uint32_t> ConsumeDirty() {
        std::unordered_set<uint32_t> out;
        out.swap(dirty_);
        return out;
    }

    bool IsLive(uint32_t id) const { return live_.count(id) > 0; }
    size_t GetLiveCount() const { return live_.size(); }
    // Number of recycled ids waiting for reuse.
    size_t GetFreeCount() const { return free_ids_.size(); }

private:
    uint32_t next_id_ {1};  // 0 reserved for global partition convention
    std::unordered_set<uint32_t> live_;
    std::unordered_set<uint32_t> dirty_;
    // Recycled ids, most recently freed last (LIFO reuse).
    std::vector<uint32_t> free_ids_;
};

MI_NAMESPACE_END

#endif // MI_PARTITION_ALLOCATOR_H
