/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef SIZE_CLASS_ALLOCATOR_H
#define SIZE_CLASS_ALLOCATOR_H

#include <algorithm>
#include <bit>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <vector>

#include <core/common.h>
#include <core/platform.h>

MI_NAMESPACE_BEGIN

// =============================================================================
// SizeClassAllocator
// -----------------------------------------------------------------------------
// A fast segregated-fit index allocator over a flat logical range.
//
// The allocator hands out offsets into a caller-owned range; it owns no data.
// Its metadata is a host-side block table, one 16-byte entry per `granule` (a
// small fixed number of elements). Every allocation is a granule-aligned block:
//
//   - Requests are rounded up to `granularity = max(alignment, 16)` elements,
//     then served by splitting a free block down to the exact rounded size.
//     Blocks are never rounded to a whole size class, so internal waste is
//     bounded by the granule size (not by the class ratio).
//   - The class sizes given to the constructor seed the small free-list
//     buckets. Larger sizes use geometric buckets (1.0625x growth), giving a
//     narrow same-bucket size window and a near-best-fit choice. A bitmap over
//     the buckets makes the "find a large enough free list" step O(number of
//     64-bit words), independent of the free-list count.
//   - Free blocks coalesce with their physical neighbors using prev_size /
//     size boundary tags in the block table. Allocate/Free are O(1) amortized
//     (bucket lookup is a small binary search; a bucket scan only visits blocks
//     inside one narrow size window).
//
// Replaces the old class-slot + SimpleSegmentAllocator (std::set first-fit)
// design, which kept two independent address views over the same range and
// could overlap class slots with big blocks. Here every block is reserved in
// one table, so overlap is impossible by construction.
//
// Trade-off: the block table costs one 16-byte entry per granule. With the
// default 16-element granule that is 1 byte per element of range. Callers that
// want less metadata can pass a larger `alignment` (it raises the granularity).
// Chunk geometry is a good fit for that: alignment 64 gives a 0.25 bytes/element
// table, and the <= 63-element rounding per chunk is negligible for mesh-sized
// allocations. Use 16 only when small (tens-to-hundreds of elements) allocations
// are the dominant load.
//
// Not thread-safe; callers serialize access (it is meant to back one
// render-thread heap).
// =============================================================================
class SizeClassAllocator {
public:
    // Sentinel returned by Allocate on failure.
    static constexpr size_t kInvalidOffset = SIZE_MAX;

    // A record of one allocation that moved during Compact().
    struct Relocation {
        size_t old_offset;
        size_t new_offset;
        // Logical (requested) size in elements, not the padded block size.
        size_t size;
    };

    // `capacity_elements` is the logical range size. It is rounded down to a
    // multiple of the internal granularity.
    // `class_sizes` seeds the small free-list buckets; they are rounded up to
    // the granularity and must be non-empty. Requests larger than the largest
    // class use the geometric large buckets.
    // `alignment` is the minimum alignment of returned offsets and the block
    // size granularity floor.
    SizeClassAllocator(size_t capacity_elements,
                       std::initializer_list<uint32_t> class_sizes,
                       uint32_t alignment = 1)
        : granularity_(std::max<uint32_t>(alignment, kMinGranularity)) {
        if (class_sizes.size() == 0) {
            PlatformFatalAbort("SizeClassAllocator: need at least one size class.");
        }
        if (capacity_elements == 0) {
            PlatformFatalAbort("SizeClassAllocator: capacity must be greater than zero.");
        }

        const size_t requested_granules = capacity_elements / granularity_;
        if (requested_granules == 0) {
            PlatformFatalAbort("SizeClassAllocator: capacity is smaller than one granule.");
        }
        if (requested_granules >= kMaxSizeGranules) {
            PlatformFatalAbort("SizeClassAllocator: allocator range is too large.");
        }
        num_granules_ = static_cast<uint32_t>(requested_granules);
        capacity_elements_ = size_t(num_granules_) * granularity_;

        BuildBuckets(class_sizes);

        free_heads_.assign(bucket_sizes_.size(), kInvalidIndex);
        bucket_mask_.assign((bucket_sizes_.size() + 63) / 64, 0);

        // One free block covers the whole range, followed by a sentinel block
        // that terminates the physical block chain.
        meta_.resize(size_t(num_granules_) + 1);
        InitBlock(meta_[0], num_granules_, 0);
        InsertFree(0);

        InitBlock(meta_[num_granules_], 0, num_granules_);
    }

    // Allocate at least `num_elements` contiguous elements. Returns a
    // granule-aligned offset, or kInvalidOffset when no free block fits. The
    // returned block may be larger than requested (up to one granule of
    // padding); the caller may use [offset, offset + num_elements).
    size_t Allocate(size_t num_elements) {
        if (num_elements == 0) num_elements = 1;
        if (num_elements > capacity_elements_ ||
            num_elements > std::numeric_limits<uint32_t>::max()) {
            return kInvalidOffset;
        }

        const uint32_t size_granules = static_cast<uint32_t>(
            (num_elements + granularity_ - 1) / granularity_);
        uint32_t bucket = PickBucket(size_granules);
        if (bucket == kInvalidIndex) return kInvalidOffset;

        uint32_t index = kInvalidIndex;
        while (true) {
            bucket = FindNextNonEmptyBucket(bucket);
            if (bucket == kInvalidIndex) return kInvalidOffset;
            index = PopFittingBlock(bucket, size_granules);
            if (index != kInvalidIndex) break;
            bucket++;
        }

        BlockMeta &block = meta_[index];
        const uint32_t original_size = block.Size();
        const uint32_t alloc_size = size_granules;

        if (original_size > alloc_size) {
            // Split the unused tail into its own free block.
            const uint32_t remainder_index = index + alloc_size;
            const uint32_t remainder_size = original_size - alloc_size;
            InitBlock(meta_[remainder_index], remainder_size, alloc_size);
            InsertFree(remainder_index);

            block.SetSize(alloc_size);
            // The block after the original one now follows the remainder.
            meta_[index + original_size].prev_size = remainder_size;
        } else {
            meta_[index + block.Size()].prev_size = block.Size();
        }

        block.SetFree(false);
        block.SetLogicalSize(static_cast<uint32_t>(num_elements));

        ++live_count_;
        high_watermark_ = std::max(high_watermark_, index + block.Size());
        return size_t(index) * granularity_;
    }

    // Free a block returned by Allocate. `num_elements` is the originally
    // requested size; the block table is authoritative, so this parameter is
    // only informational.
    void Free(size_t offset, size_t num_elements) {
        if (offset % granularity_ != 0) {
            PlatformFatalAbort("SizeClassAllocator::Free: offset is not granule aligned.");
        }
        const uint32_t index = static_cast<uint32_t>(offset / granularity_);
        if (index >= num_granules_) {
            PlatformFatalAbort("SizeClassAllocator::Free: offset is outside the range.");
        }

        BlockMeta &block = meta_[index];
        if (block.Size() == 0 || block.IsFree() || block.LogicalSize() == 0) {
            PlatformFatalAbort("SizeClassAllocator::Free: offset is not a live allocation.");
        }
        (void)num_elements; // metadata is authoritative

        uint32_t merged_index = index;
        uint32_t merged_size = block.Size();
        uint32_t merged_prev_size = block.prev_size;

        // Coalesce the following block.
        const uint32_t next_index = index + block.Size();
        if (next_index < num_granules_ && meta_[next_index].IsFree()) {
            merged_size += meta_[next_index].Size();
            RemoveFree(next_index);
        }

        // Coalesce the preceding block.
        if (merged_prev_size > 0) {
            const uint32_t prev_index = index - merged_prev_size;
            if (meta_[prev_index].IsFree()) {
                RemoveFree(prev_index);
                merged_index = prev_index;
                merged_size += meta_[prev_index].Size();
                merged_prev_size = meta_[prev_index].prev_size;
            }
        }

        BlockMeta &merged = meta_[merged_index];
        merged.SetSize(merged_size);
        merged.prev_size = merged_prev_size;
        merged.SetLogicalSize(0);
        meta_[merged_index + merged_size].prev_size = merged_size;
        InsertFree(merged_index);

        --live_count_;
    }

    // Defragment: pack all live blocks toward the front in their current
    // physical order. Returns old->new relocations for the caller's mirrors.
    // O(live blocks); free space is rebuilt as one tail block.
    std::vector<Relocation> Compact() {
        struct LiveBlock {
            uint32_t index;
            uint32_t size;
            uint32_t logical_size;
        };
        std::vector<LiveBlock> live;
        live.reserve(live_count_);

        // Physical walk; free blocks were coalesced, so this is O(block count).
        uint32_t index = 0;
        while (index < num_granules_) {
            const BlockMeta &block = meta_[index];
            if (block.Size() == 0) break;
            if (!block.IsFree() && block.LogicalSize() != 0) {
                live.push_back({index, block.Size(), block.LogicalSize()});
            }
            index += block.Size();
        }

        std::fill(free_heads_.begin(), free_heads_.end(), kInvalidIndex);
        std::fill(bucket_mask_.begin(), bucket_mask_.end(), 0);

        std::vector<Relocation> relocations;
        relocations.reserve(live.size());

        uint32_t cursor = 0;
        uint32_t prev_size = 0;
        for (const LiveBlock &old : live) {
            InitBlock(meta_[cursor], old.size, prev_size);
            meta_[cursor].SetLogicalSize(old.logical_size);

            if (cursor != old.index) {
                relocations.push_back({
                    size_t(old.index) * granularity_,
                    size_t(cursor) * granularity_,
                    old.logical_size
                });
            }
            prev_size = old.size;
            cursor += old.size;
        }

        InitBlock(meta_[num_granules_], 0, prev_size);

        if (cursor < num_granules_) {
            InitBlock(meta_[cursor], num_granules_ - cursor, prev_size);
            InsertFree(cursor);
            meta_[num_granules_].prev_size = meta_[cursor].Size();
        }

        high_watermark_ = cursor;
        return relocations;
    }

    // Grow the logical range. Existing offsets stay valid; the new tail is
    // exposed as free space (merged with the last block when it is already
    // free). Blocks are never moved.
    void ExpandTo(size_t new_capacity) {
        const size_t requested_granules = new_capacity / granularity_;
        if (requested_granules <= num_granules_) return;
        if (requested_granules >= kMaxSizeGranules) {
            PlatformFatalAbort("SizeClassAllocator::ExpandTo: range is too large.");
        }
        const uint32_t new_granules = static_cast<uint32_t>(requested_granules);

        const uint32_t old_granules = num_granules_;
        num_granules_ = new_granules;
        capacity_elements_ = size_t(new_granules) * granularity_;

        // Append geometric buckets; existing bucket indices stay valid.
        uint32_t last = bucket_sizes_.empty() ? 1u : bucket_sizes_.back();
        while (last < new_granules) {
            uint32_t next = last + std::max<uint32_t>(1, last / 16);
            if (next > new_granules) next = new_granules;
            bucket_sizes_.push_back(next);
            last = next;
        }
        free_heads_.resize(bucket_sizes_.size(), kInvalidIndex);
        bucket_mask_.resize((bucket_sizes_.size() + 63) / 64, 0);

        // The old sentinel records the size of the last physical block.
        const uint32_t last_block_size = meta_[old_granules].prev_size;
        meta_.resize(size_t(new_granules) + 1);

        if (last_block_size > 0 && meta_[old_granules - last_block_size].IsFree()) {
            // Old last block is free: extend it into the new tail.
            const uint32_t last_index = old_granules - last_block_size;
            BlockMeta &last_block = meta_[last_index];
            const uint32_t last_prev_size = last_block.prev_size;
            const uint32_t extended_size = last_block.Size() + (new_granules - old_granules);
            RemoveFree(last_index);
            InitBlock(last_block, extended_size, last_prev_size);
            InsertFree(last_index);

            InitBlock(meta_[new_granules], 0, extended_size);
        } else {
            // Old last block is live: expose the new tail as a fresh free block.
            InitBlock(meta_[old_granules], new_granules - old_granules, last_block_size);
            InsertFree(old_granules);
            InitBlock(meta_[new_granules], 0, new_granules - old_granules);
        }
    }

    FORCEINLINE size_t GetCapacity() const { return capacity_elements_; }

    // Highest offset+1 that has ever been allocated since construction or the
    // last Compact(). Useful for sizing the caller's mirrors.
    FORCEINLINE size_t GetHighWatermark() const {
        return size_t(high_watermark_) * granularity_;
    }

    FORCEINLINE size_t GetLiveCount() const { return live_count_; }
    FORCEINLINE bool IsEmpty() const { return live_count_ == 0; }

private:
    static constexpr uint32_t kInvalidIndex = UINT32_MAX;
    static constexpr uint32_t kMinGranularity = 16;
    // Bit 31 of size_and_flags is the free flag; the size lives in bits 0..30.
    static constexpr uint32_t kMaxSizeGranules = 0x7FFFFFFFu;

    struct FreeLinks {
        uint32_t next_free {};
        uint32_t prev_free {};
    };

    struct BlockMeta {
        uint32_t size_and_flags {}; // [31] free, [0..30] size in granules
        uint32_t prev_size {};      // previous physical block size in granules
        union Links {
            uint32_t logical_size; // live blocks
            FreeLinks free;        // free blocks
            Links() : logical_size(0) {}
        } u;

        FORCEINLINE uint32_t Size() const { return size_and_flags & kMaxSizeGranules; }
        FORCEINLINE bool IsFree() const { return (size_and_flags & 0x80000000u) != 0; }
        FORCEINLINE void SetSize(uint32_t size) {
            size_and_flags = (size_and_flags & 0x80000000u) | (size & kMaxSizeGranules);
        }
        FORCEINLINE void SetFree(bool free) {
            if (free) size_and_flags |= 0x80000000u;
            else size_and_flags &= kMaxSizeGranules;
        }
        FORCEINLINE uint32_t LogicalSize() const { return u.logical_size; }
        FORCEINLINE void SetLogicalSize(uint32_t size) { u.logical_size = size; }
    };

    static_assert(sizeof(BlockMeta) == 16, "BlockMeta must stay 16 bytes.");

    static void InitBlock(BlockMeta &block, uint32_t size, uint32_t prev_size) {
        block.size_and_flags = size & kMaxSizeGranules;
        block.prev_size = prev_size;
        block.u.logical_size = 0;
    }

    void BuildBuckets(std::initializer_list<uint32_t> class_sizes) {
        std::vector<uint32_t> classes;
        classes.reserve(class_sizes.size());
        for (uint32_t size : class_sizes) {
            uint32_t granules = (size + granularity_ - 1) / granularity_;
            if (granules == 0) granules = 1;
            if (granules < num_granules_) classes.push_back(granules);
        }
        std::sort(classes.begin(), classes.end());
        classes.erase(std::unique(classes.begin(), classes.end()), classes.end());

        for (uint32_t c : classes) bucket_sizes_.push_back(c);

        // Geometric large buckets on top of the explicit classes (rationale on
        // the class comment).
        uint32_t last = bucket_sizes_.empty() ? 1u : bucket_sizes_.back();
        while (last < num_granules_) {
            uint32_t next = last + std::max<uint32_t>(1, last / 16);
            if (next > num_granules_) next = num_granules_;
            bucket_sizes_.push_back(next);
            last = next;
        }
        if (bucket_sizes_.empty() || bucket_sizes_.back() != num_granules_) {
            bucket_sizes_.push_back(num_granules_);
        }
        std::sort(bucket_sizes_.begin(), bucket_sizes_.end());
        bucket_sizes_.erase(std::unique(bucket_sizes_.begin(), bucket_sizes_.end()),
                            bucket_sizes_.end());
    }

    // Smallest bucket whose upper size bound is >= size_granules.
    uint32_t PickBucket(uint32_t size_granules) const {
        auto it = std::lower_bound(bucket_sizes_.begin(), bucket_sizes_.end(), size_granules);
        if (it == bucket_sizes_.end()) return kInvalidIndex;
        return static_cast<uint32_t>(it - bucket_sizes_.begin());
    }

    void SetBucketNonEmpty(uint32_t bucket, bool non_empty) {
        uint64_t &word = bucket_mask_[bucket >> 6];
        const uint64_t bit = 1ull << (bucket & 63);
        if (non_empty) word |= bit;
        else word &= ~bit;
    }

    uint32_t FindNextNonEmptyBucket(uint32_t from) const {
        if (from >= bucket_sizes_.size()) return kInvalidIndex;
        uint32_t word_index = from >> 6;
        uint64_t word = bucket_mask_[word_index] & (~0ull << (from & 63));
        while (true) {
            if (word) {
                return word_index * 64 + std::countr_zero(word);
            }
            if (++word_index >= bucket_mask_.size()) return kInvalidIndex;
            word = bucket_mask_[word_index];
        }
    }

    void InsertFree(uint32_t index) {
        BlockMeta &block = meta_[index];
        const uint32_t size = block.Size();
        if (size == 0) {
            PlatformFatalAbort("SizeClassAllocator: cannot insert an empty free block.");
        }
        const uint32_t bucket = PickBucket(size);
        if (bucket == kInvalidIndex) {
            PlatformFatalAbort("SizeClassAllocator: free block exceeds the bucket table.");
        }
        block.SetFree(true);
        block.u.free.prev_free = kInvalidIndex;
        block.u.free.next_free = free_heads_[bucket];
        if (block.u.free.next_free != kInvalidIndex) {
            meta_[block.u.free.next_free].u.free.prev_free = index;
        }
        free_heads_[bucket] = index;
        SetBucketNonEmpty(bucket, true);
    }

    void RemoveFree(uint32_t index) {
        BlockMeta &block = meta_[index];
        if (!block.IsFree()) {
            PlatformFatalAbort("SizeClassAllocator: removing a block that is not free.");
        }
        const uint32_t bucket = PickBucket(block.Size());
        const uint32_t next_free = block.u.free.next_free;
        const uint32_t prev_free = block.u.free.prev_free;
        if (prev_free != kInvalidIndex) {
            meta_[prev_free].u.free.next_free = next_free;
        } else {
            free_heads_[bucket] = next_free;
        }
        if (next_free != kInvalidIndex) {
            meta_[next_free].u.free.prev_free = prev_free;
        }
        if (free_heads_[bucket] == kInvalidIndex) {
            SetBucketNonEmpty(bucket, false);
        }
        block.SetFree(false);
        block.u.free.next_free = kInvalidIndex;
        block.u.free.prev_free = kInvalidIndex;
    }

    // Pop a block from `bucket` that can hold `size_granules`. The bucket may
    // contain blocks smaller than the request (same-bucket size window), so
    // scan the list; callers move on to the next non-empty bucket if none fit.
    uint32_t PopFittingBlock(uint32_t bucket, uint32_t size_granules) {
        uint32_t index = free_heads_[bucket];
        while (index != kInvalidIndex) {
            if (meta_[index].Size() >= size_granules) {
                RemoveFree(index);
                return index;
            }
            index = meta_[index].u.free.next_free;
        }
        return kInvalidIndex;
    }

    uint32_t granularity_ {};
    uint32_t num_granules_ {};
    size_t capacity_elements_ {};
    size_t live_count_ {};
    uint32_t high_watermark_ {}; // in granules, monotonic until Compact

    std::vector<uint32_t> bucket_sizes_;    // ascending upper bounds, in granules
    std::vector<uint32_t> free_heads_;      // bucket -> block index
    std::vector<uint64_t> bucket_mask_;     // non-empty bucket bitmap
    std::vector<BlockMeta> meta_;           // block index -> metadata
};

MI_NAMESPACE_END

#endif // SIZE_CLASS_ALLOCATOR_H
