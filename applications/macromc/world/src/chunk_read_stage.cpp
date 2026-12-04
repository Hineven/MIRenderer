/*
 * Created: 2026/12/04
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "world/chunk_read_stage.h"

#include <algorithm>

#include "world/chunk_registry.h"

MACROMC_WORLD_NAMESPACE_BEGIN

namespace {

// At least this many copies are kept, so that a small budget does not make
// the stage forget the neighbours of the chunk it just copied.
constexpr size_t kMinCapacity = 64;
constexpr size_t kCapacityBudgets = 4;

} // namespace

ChunkReadStage::ChunkReadStage(Resolver resolver) : resolver_(std::move(resolver)) {}

void ChunkReadStage::Request(const ChunkCoord& coord) {
    const mi::TRef<ChunkData> resident = resolver_ ? resolver_(coord) : nullptr;
    auto it = entries_.find(coord);
    if (resident && it != entries_.end() && it->second.IsCurrent(resident)) return;
    if (it == entries_.end()) it = entries_.try_emplace(coord).first;
    if (it->second.requested) return;
    it->second.requested = true;
    pending_.push_back(coord);
    ++pending_count_;
}

mi::TRef<ChunkData> ChunkReadStage::Acquire(const ChunkCoord& coord) {
    const mi::TRef<ChunkData> resident = resolver_ ? resolver_(coord) : nullptr;
    if (resident) {
        const auto it = entries_.find(coord);
        if (it != entries_.end() && it->second.IsCurrent(resident)) return it->second.copy;
    }
    Request(coord);
    return nullptr;
}

void ChunkReadStage::Refresh(const ChunkCoord& coord) {
    const auto it = entries_.find(coord);
    if (it != entries_.end() && it->second.copy) {
        // Its record in published_ is dropped by a later pass.
        --snapshot_count_;
        it->second.copy = nullptr;
        it->second.source = nullptr;
    }
    Request(coord);
}

size_t ChunkReadStage::Publish(size_t budget) {
    budget_ = budget;
    capacity_ = std::max(kMinCapacity, kCapacityBudgets * budget);
    if (pending_.empty()) return 0;

    size_t published = 0;
    // In request order: the chunks of one piece of work come in a row, so they
    // are copied together as long as they fit the budget.
    while (!pending_.empty() && published < budget) {
        const ChunkCoord coord = pending_.front();
        pending_.pop_front();
        const auto it = entries_.find(coord);
        // A chunk that was forgotten and requested again is in twice.
        if (it == entries_.end() || !it->second.requested) continue;
        it->second.requested = false;
        --pending_count_;
        Entry& entry = it->second;
        const mi::TRef<ChunkData> resident = resolver_ ? resolver_(coord) : nullptr;
        if (!resident) {
            // Dropped. A chunk that keeps no copy leaves the table.
            if (!entry.copy) entries_.erase(it);
            continue;            // Dropped. A chunk that keeps no copy leaves the table.
            if (!entry.copy) entries_.erase(it);
            continue;
        }
        if (entry.copy) --snapshot_count_;
        entry.copy = resident->Clone();
        entry.source = resident;
        entry.version = resident->GetContentVersion();
        entry.order = next_order_++;
        published_.emplace_back(coord, entry.order);
        ++snapshot_count_;
        ++published;
    }
    published_total_ += published;

    // What is left waited for this Publish and did not get in. It is dropped,
    // and the readers ask again.
    while (!pending_.empty()) {
        const ChunkCoord coord = pending_.front();
        pending_.pop_front();
        const auto it = entries_.find(coord);
        if (it == entries_.end() || !it->second.requested) continue;
        it->second.requested = false;
        --pending_count_;
        // A chunk that keeps no copy leaves the table.
        // A chunk that keeps no copy leaves the table.
        if (!it->second.copy) entries_.erase(it);
    }

    // The oldest copies go once the table is full.
    while (snapshot_count_ > capacity_ && !published_.empty()) {
        const auto [coord, order_value] = published_.front();
        published_.pop_front();
        const auto it = entries_.find(coord);
        if (it == entries_.end() || it->second.order != order_value || !it->second.copy) continue;
        entries_.erase(it);
        --snapshot_count_;
    }
    // Records of copies that were replaced or forgotten pile up while the
    // table stays below its capacity.
    if (published_.size() > 2 * capacity_) {
        std::deque<std::pair<ChunkCoord, uint64_t>> live;
        for (auto& record : published_) {
            const auto it = entries_.find(record.first);
            if (it != entries_.end() && it->second.order == record.second) live.push_back(std::move(record));
        }
        published_.swap(live);
    }
    return published;
}

void ChunkReadStage::Forget(const ChunkCoord& coord) {
    const auto it = entries_.find(coord);
    if (it == entries_.end()) return;
    if (it->second.copy) --snapshot_count_;
    if (it->second.requested) {
        it->second.requested = false;
        --pending_count_;
    }
    // Its record in published_ is dropped by a later pass.
    entries_.erase(it);
}

MACROMC_WORLD_NAMESPACE_END
