/*
 * Created: 2026/11/26
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_STREAM_WORK_QUEUE_H
#define MACROMC_STREAM_WORK_QUEUE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include <glm/glm.hpp>

#include "core/task.h"
#include "macromc/macromc.h"

MACROMC_NAMESPACE_BEGIN

// =============================================================================
// StreamWorkQueue — the ordering shared by every streaming producer.
//
// Principle: among all pending streaming work, the unit whose world-space
// extent is nearest to the camera runs first. Exact chunk generation, chunk
// meshing, LOD reduction, LOD meshing and provisional sampling all derive
// their TaskGraph priority from the same key (StreamTaskPriority), so units
// from different producers interleave by distance instead of by producer.
//
// The key is a log2 bucket of the camera-to-extent distance. Near work is
// separated finely, about 0.3% of its distance, and far work coarsely. A
// unit's key therefore changes only once the camera has travelled a noticeable
// fraction of that unit's distance, which is what keeps priorities valid
// between refreshes.
//
// Keys are computed when a unit is pushed and go stale as the camera moves.
// Refresh() re-keys whatever is still queued. Staleness between refreshes is
// accepted: units are short and the outstanding count is bounded by the
// owner, so the error a stale key can cause is bounded as well.
//
// Ownership: single-threaded (the gameplay thread). The queue orders work and
// does not run it. The owner decides capacity inside Visit().
//
// Bounding: re-keying costs O(n log n), so an owner whose closure of work is
// larger than it wants to re-key keeps only the nearest entries staged. It
// compares FarthestKey() with the key of the unit about to be pushed and
// PopFarthest()s what is farther, remembering the evicted item elsewhere.
// =============================================================================

inline constexpr uint32_t kStreamKeyBucketsPerOctave = 256;
// Sixteen octaves from one metre: every distance up to 64 km has a bucket.
inline constexpr uint32_t kStreamKeyMax = 16 * kStreamKeyBucketsPerOctave;
// Re-key queued and outstanding units once the camera has moved this far since
// the previous refresh (one chunk).
inline constexpr float kStreamRefreshDistance = 32.0f;

// Axis-aligned world-space box. Both bounds are inclusive.
struct StreamExtent {
    glm::vec3 min {0.0f};
    glm::vec3 max {0.0f};
};

using StreamKey = uint32_t;

// Smaller is nearer: 0 for an extent that contains the camera, kStreamKeyMax
// at 64 km and beyond.
inline StreamKey MakeStreamKey(const glm::vec3 & camera, const StreamExtent & extent) {
    const glm::vec3 outside = glm::max(
        glm::max(extent.min - camera, camera - extent.max), glm::vec3(0.0f));
    const float bucket = std::log2(1.0f + glm::length(outside))
        * static_cast<float>(kStreamKeyBucketsPerOctave);
    return static_cast<StreamKey>(std::clamp(bucket, 0.0f, static_cast<float>(kStreamKeyMax)));
}

// A producer with more than one class of work offsets the key of a lower class
// by a multiple of the key range, so every unit of the higher class sorts
// ahead of every unit of the lower one while each class stays near-first.
// Keys must stay below kStreamKeyRange.
inline constexpr StreamKey kStreamKeyRange = 4 * (kStreamKeyMax + 1);

// Streaming work occupies [kNormal - 1 - kStreamKeyRange, kNormal - 1]. The
// whole range sits below the default priority, so default-priority tasks such
// as shader recompiles and model loads are never delayed behind streaming.
inline mi::TaskPriority StreamTaskPriority(StreamKey key) {
    return mi::TaskPriorities::kNormal - 1 - std::min(key, kStreamKeyRange);
}

enum class StreamVisit : uint8_t {
    kKeep,      // leave the entry queued
    kConsume,   // remove the entry from the queue
    kStop,      // leave the entry queued and end the pass
};

// Distance-ordered queue of arbitrary items. Items are not validated by the
// queue: a producer that loses interest in an item leaves its entry behind
// and the consumer treats an entry as stale when the item no longer needs
// work. Refresh(is_valid) is where stale entries are discarded.
template<typename Item>
class StreamWorkQueue {
public:
    struct Entry {
        StreamKey key = 0;
        // Class offset added to the distance key (see kStreamKeyRange). Kept
        // across Refresh.
        StreamKey bias = 0;
        // FIFO among equal keys. Kept across Refresh so relative order of
        // equally distant units never flips.
        uint64_t sequence = 0;
        StreamExtent extent {};
        Item item {};
    };

    struct NearFirst {
        bool operator()(const Entry & a, const Entry & b) const {
            if (a.key != b.key) return a.key < b.key;
            return a.sequence < b.sequence;
        }
    };

    void SetCamera(const glm::vec3 & camera) { camera_ = camera; }
    const glm::vec3 & GetCamera() const { return camera_; }

    // Keys the item against the current camera, plus `bias` for producers
    // that order classes of work. The caller refreshes first if the camera
    // moved since the last refresh.
    void Push(Item item, const StreamExtent & extent, StreamKey bias = 0) {
        Entry entry;
        entry.bias = bias;
        entry.key = MakeStreamKey(camera_, extent) + bias;
        entry.sequence = next_sequence_++;
        entry.extent = extent;
        entry.item = std::move(item);
        entries_.insert(std::move(entry));
    }

    // Discards the entries whose item fails is_valid and re-keys the rest
    // against the current camera. O(n log n).
    template<typename IsValid>
    void Refresh(IsValid && is_valid) {
        // The key is part of the set's ordering, so entries are taken out
        // before their key changes.
        std::vector<Entry> pending(entries_.begin(), entries_.end());
        entries_.clear();
        for (Entry & entry : pending) {
            if (!is_valid(entry.item)) continue;
            entry.key = MakeStreamKey(camera_, entry.extent) + entry.bias;
            entries_.insert(std::move(entry));
        }
    }

    // Walks the queue near-first. The visitor returns kConsume to remove an
    // entry and kStop to end the pass. It may Push new entries: one pushed
    // with a key not smaller than the current entry is reached later in the
    // same pass, so expanding a unit into its nearer-first children stays a
    // single best-first walk. It must not call Refresh or clear.
    template<typename Visit>
    void Visit(Visit && visit) {
        for (auto it = entries_.begin(); it != entries_.end();) {
            current_ = it;
            visiting_ = true;
            const StreamVisit result = visit(*it);
            visiting_ = false;
            if (result == StreamVisit::kStop) break;
            it = result == StreamVisit::kConsume ? entries_.erase(it) : std::next(it);
        }
    }

    // Ordering key of the farthest entry, nullopt when the queue is empty.
    std::optional<StreamKey> FarthestKey() const {
        if (entries_.empty()) return std::nullopt;
        return std::prev(entries_.end())->key;
    }

    // Removes the farthest entry into `entry`. Returns false when the queue is
    // empty or that entry is the one being visited, whose iterator Visit holds.
    bool PopFarthest(Entry & entry) {
        if (entries_.empty()) return false;
        const auto last = std::prev(entries_.end());
        if (visiting_ && last == current_) return false;
        entry = *last;
        entries_.erase(last);
        return true;
    }

    size_t size() const { return entries_.size(); }
    bool empty() const { return entries_.empty(); }
    void clear() { entries_.clear(); }

private:
    glm::vec3 camera_ {0.0f};
    uint64_t next_sequence_ = 1;
    std::set<Entry, NearFirst> entries_;
    bool visiting_ = false;
    typename std::set<Entry, NearFirst>::iterator current_ {};
};

MACROMC_NAMESPACE_END

#endif // MACROMC_STREAM_WORK_QUEUE_H
