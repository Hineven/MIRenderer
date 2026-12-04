/*
 * Created: 2026/12/04
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_WORLD_CHUNK_READ_STAGE_H
#define MACROMC_WORLD_CHUNK_READ_STAGE_H

#include "world/chunk_data.h"
#include "world/shell_data.h"
#include "core/refcounted.h"

#include <deque>
#include <functional>
#include <unordered_map>
#include <utility>

#include <glm/glm.hpp>

MACROMC_WORLD_NAMESPACE_BEGIN

// =============================================================================
// ChunkReadStage — copies resident chunks for asynchronous readers.
//
// A resident chunk belongs to the gameplay thread, which edits it in place.
// Worker threads never read it: they read the copy the stage made of it. The
// stage runs once per tick, after the block edits and before the dispatches
// that send work to workers:
//
//   S0   LFC tick: a unit that needs a chunk takes its copy (Acquire); a miss
//        registers the chunk for the next Publish
//   S1   block edits
//   S1b  mesh reads are registered, then Publish: copies of the registered
//        chunks in their request order, at most the budget per tick
//   S2   mesh dispatches take their copies (Acquire)
//
// A copy is current while the resident chunk is the object it was made from,
// at the content version it was made at. An edit, a reload or an unload ends
// that: Acquire then returns null and registers the chunk again, and the reader
// tries again after the next Publish. All dispatches of a tick share one copy
// per chunk.
//
// A request is served by the next Publish or dropped: a chunk that is not
// resident then, or that comes after the budget, is not copied, and the reader
// asks again.
//
// The order of the requests is the order of the copies. A reader registers the
// chunks of one piece of work in a row and by its own priority (the mesh
// dispatch goes through the mesh queue, nearest first), so that work gets its
// chunks together. The copies of at most four budgets of chunks are kept: work
// whose chunks are handed out one by one, by the distance of each chunk, does
// not get them all before the first ones go, once a ring of chunks is wider
// than the table. For the same reason a reader whose set is not complete
// refreshes the whole set (Refresh) instead of asking only for what it lacks:
// copies that came one per Publish are one Publish apart in age, and with the
// table full the oldest of them goes at every Publish, so that the set is
// never complete at once.
//
// Threading contract: every method runs on the gameplay thread. The copies go
// out as TRef<ChunkData>; readers treat them as immutable.
// =============================================================================
class ChunkReadStage : public mi::RefCounted<> {
public:
    // The resident chunk of a coord, or null. Called on the gameplay thread.
    using Resolver = std::function<mi::TRef<ChunkData>(const ChunkCoord&)>;

    explicit ChunkReadStage(Resolver resolver);

    // Registers a chunk for the next Publish, unless its copy is current. A
    // repeated call before that Publish waits.
    void Request(const ChunkCoord& coord);

    // The current copy of a resident chunk, or null when there is none: the
    // chunk is not resident, or it changed since its copy was made. A miss
    // registers the chunk for the next Publish.
    mi::TRef<ChunkData> Acquire(const ChunkCoord& coord);

    // Drops the copy of a chunk and registers the chunk, as Request does; a
    // chunk that is registered already is left alone. A reader whose set of
    // chunks is not complete calls it for the whole set, so that one Publish
    // copies the set together.
    void Refresh(const ChunkCoord& coord);

    // Copies the registered chunks in their request order, until `budget` is
    // spent. What comes after the budget is dropped: the readers ask again.
    // Returns the number of copies made.
    size_t Publish(size_t budget);

    // Drops what the stage holds for a chunk. Called when the chunk unloads.
    void Forget(const ChunkCoord& coord);


    // --- Accessors ---
    // The budget of the last Publish.
    size_t GetBudget() const { return budget_; }
    // Chunks registered for the next Publish.
    size_t GetPendingCount() const { return pending_count_; }
    // Chunks whose copy is kept, current or not.
    size_t GetSnapshotCount() const { return snapshot_count_; }
    // Copies made since construction.
    uint64_t GetPublishedTotal() const { return published_total_; }

private:
    struct Entry {
        mi::TRef<ChunkData> copy;
        // Kept while the copy is: another chunk cannot take the source's
        // address and pass for it.
        mi::TRef<ChunkData> source;
        uint64_t version = 0;   // content version of the source at the copy
        uint64_t order = 0;     // publish order
        bool requested = false;

        bool IsCurrent(const mi::TRef<ChunkData>& resident) const {
            return copy && source == resident && version == resident->GetContentVersion();
        }
    };

    Resolver resolver_;
    size_t budget_ = 0;
    size_t capacity_ = 0;
    std::unordered_map<ChunkCoord, Entry, ChunkCoordHash> entries_;
    // Chunks registered since the last Publish, in request order.
    std::deque<ChunkCoord> pending_;
    // (chunk, publish order) of the copies kept, oldest first. A chunk copied
    // again or forgotten leaves a record behind that no longer matches.
    std::deque<std::pair<ChunkCoord, uint64_t>> published_;
    size_t pending_count_ = 0;
    size_t snapshot_count_ = 0;
    uint64_t next_order_ = 1;
    uint64_t published_total_ = 0;
};

MACROMC_WORLD_NAMESPACE_END

#endif // MACROMC_WORLD_CHUNK_READ_STAGE_H
