/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_GIGA_VOXEL_REGION_ARENA_H
#define MI_GIGA_VOXEL_REGION_ARENA_H

#include <algorithm>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <core/base.h>
#include <core/platform.h>

MI_NAMESPACE_BEGIN

// =============================================================================
// GigaVoxelRegionArena
// -----------------------------------------------------------------------------
// One contiguous region with per-size-class free lists. Allocations advance a
// frontier upward; freeing the frontier slot returns it to the gap instead of a
// class free list. `base_offset` lets the arena return absolute element offsets
// while its own bookkeeping stays local.
//
// The hot arenas use a fixed capacity: a failed allocation means the fixed hot
// budget is exhausted. The cold arenas grow after the backing buffer has been
// replaced at the same offsets, so no live range ever moves.
//
// Free needs the allocation's class/size, which the caller gets from Allocate
// and is expected to keep (the GigaVoxel heap stores it in the delayed range
// keeper). This keeps the hot path free of a per-allocation map.
// =============================================================================
class GigaVoxelRegionArena {
public:
    struct Allocation {
        size_t offset {};          // absolute element offset
        uint32_t slot_size {};     // reserved size in elements
        uint32_t class_index {};   // internal free-list class (opaque to callers)
        bool valid {};
    };

    GigaVoxelRegionArena(size_t base_offset, size_t capacity,
                         std::vector<uint32_t> classes, bool growable)
        : base_offset_(base_offset),
          capacity_(capacity),
          classes_(std::move(classes)),
          growable_(growable) {
        if (classes_.empty()) {
            PlatformFatalAbort("GigaVoxelRegionArena: need at least one size class.");
        }
        std::sort(classes_.begin(), classes_.end());
        classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());
        free_lists_.assign(classes_.size(), {});
    }

    // Allocate a slot of at least `size` elements. Returns a valid Allocation
    // or an invalid one when the class free lists and the frontier are both
    // exhausted.
    Allocation Allocate(size_t size) {
        Allocation result;
        if (size == 0) size = 1;
        if (size > capacity_ || size > std::numeric_limits<uint32_t>::max()) {
            return result;
        }
        const uint32_t class_index = PickClass(size);
        const uint32_t slot_size = class_index == kExactClass
            ? static_cast<uint32_t>(size) : classes_[class_index];

        size_t local_offset = 0;
        if (!TakeFreeSlot(class_index, slot_size, local_offset)) {
            if (top_ + slot_size > capacity_) return result;
            local_offset = top_;
            top_ += slot_size;
        }
        result.offset = base_offset_ + local_offset;
        result.slot_size = slot_size;
        result.class_index = class_index;
        result.valid = true;
        used_ += slot_size;
        high_watermark_ = std::max(high_watermark_, result.offset + slot_size);
#ifndef NDEBUG
        if (!debug_live_.insert(result.offset).second) {
            PlatformFatalAbort("GigaVoxelRegionArena: allocating an offset that is still live.");
        }
#endif
        return result;
    }

    // True when Allocate(size) would succeed without changing any state. Used by
    // the asset to preflight a hot allocation before destroying existing data.
    bool CanAllocate(size_t size) const {
        if (size == 0) size = 1;
        if (size > capacity_ || size > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        const uint32_t class_index = PickClass(size);
        const uint32_t slot_size = class_index == kExactClass
            ? static_cast<uint32_t>(size) : classes_[class_index];
        if (class_index == kExactClass) {
            auto it = exact_free_.find(slot_size);
            if (it != exact_free_.end() && !it->second.empty()) return true;
        } else if (!free_lists_[class_index].empty()) {
            return true;
        }
        return top_ + slot_size <= capacity_;
    }

    // Release a slot returned by Allocate. `allocation` must be the one
    // Allocate returned; the class/size are not re-derived from the offset.
    void Free(const Allocation &allocation) {
        if (!allocation.valid) return;
#ifndef NDEBUG
        if (debug_live_.erase(allocation.offset) == 0) {
            PlatformFatalAbort("GigaVoxelRegionArena: freeing an unknown allocation.");
        }
#endif
        if (allocation.offset < base_offset_) {
            PlatformFatalAbort("GigaVoxelRegionArena: freeing an offset below the region base.");
        }
        const size_t local_offset = allocation.offset - base_offset_;
        if (allocation.slot_size == 0 ||
            local_offset + allocation.slot_size > capacity_) {
            PlatformFatalAbort("GigaVoxelRegionArena: freeing a range past the region end.");
        }
        if (allocation.class_index != kExactClass &&
            allocation.class_index >= free_lists_.size()) {
            PlatformFatalAbort("GigaVoxelRegionArena: invalid allocation class.");
        }
        used_ -= allocation.slot_size;

        // If this is the frontier slot, return it to the gap.
        if (local_offset + allocation.slot_size == top_) {
            top_ = local_offset;
            return;
        }
        if (allocation.class_index == kExactClass) {
            exact_free_[allocation.slot_size].push_back(local_offset);
        } else {
            free_lists_[allocation.class_index].push_back(local_offset);
        }
    }

    // Slot size Allocate(size) would use. The heap grows by at least this much
    // so a retry cannot fail only because of class rounding.
    size_t GetSlotSize(size_t size) const {
        if (size == 0) size = 1;
        const uint32_t class_index = PickClass(size);
        if (class_index == kExactClass) return size;
        return classes_[class_index];
    }

    // Grow the cold capacity after the GPU buffer has been replaced. Only valid
    // for growable cold arenas; fixed hot arenas never move.
    void GrowCapacity(size_t new_capacity) {
        if (!growable_) {
            PlatformFatalAbort("GigaVoxelRegionArena: only cold arenas are growable.");
        }
        if (new_capacity < capacity_) {
            PlatformFatalAbort("GigaVoxelRegionArena: capacity must not shrink.");
        }
        capacity_ = new_capacity;
    }

    FORCEINLINE size_t GetCapacity() const { return capacity_; }
    FORCEINLINE size_t GetEnd() const { return base_offset_ + capacity_; }
    FORCEINLINE size_t GetTop() const { return base_offset_ + top_; }
    FORCEINLINE size_t GetAllocated() const { return used_; }
    FORCEINLINE size_t GetHighWatermark() const { return high_watermark_; }
#ifndef NDEBUG
    bool DebugIsLive(size_t offset) const { return debug_live_.count(offset) != 0; }
    size_t DebugLiveCount() const { return debug_live_.size(); }
#endif

private:
    static constexpr uint32_t kExactClass = UINT32_MAX;

    uint32_t PickClass(size_t size) const {
        if (size > std::numeric_limits<uint32_t>::max()) return kExactClass;
        auto it = std::lower_bound(classes_.begin(), classes_.end(),
                                   static_cast<uint32_t>(size));
        if (it == classes_.end()) return kExactClass;
        return static_cast<uint32_t>(it - classes_.begin());
    }

    bool TakeFreeSlot(uint32_t class_index, uint32_t slot_size, size_t & out_local) {
        if (class_index == kExactClass) {
            auto it = exact_free_.find(slot_size);
            if (it == exact_free_.end() || it->second.empty()) return false;
            out_local = it->second.back();
            it->second.pop_back();
        } else {
            auto & free_list = free_lists_[class_index];
            if (free_list.empty()) return false;
            out_local = free_list.back();
            free_list.pop_back();
        }
        return true;
    }

    size_t base_offset_ {};
    size_t capacity_ {}; // local element capacity
    size_t top_ {};      // local frontier; all carved slots are below it
    size_t used_ {};
    size_t high_watermark_ {}; // absolute element offset
    bool growable_ {};

    std::vector<uint32_t> classes_; // ascending, deduplicated slot sizes
    std::vector<std::vector<size_t>> free_lists_; // per-class LIFO local offsets
    std::unordered_map<uint32_t, std::vector<size_t>> exact_free_; // huge slots
#ifndef NDEBUG
    // Debug-only double-free / unknown-offset validation. Release builds keep
    // the hot path map-free.
    std::unordered_set<size_t> debug_live_;
#endif
};

MI_NAMESPACE_END

#endif // MI_GIGA_VOXEL_REGION_ARENA_H
