/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_MESHING_CHUNK_MESHING_CONTEXT_H
#define MACROMC_MESHING_CHUNK_MESHING_CONTEXT_H

#include <atomic>
#include <cstdint>
#include <memory>
#include <unordered_map>

#include "meshing/common.h"
#include "meshing/greedy_mesher.h"
#include "meshing/types.h"
#include "core/refcounted.h"
#include "core/task.h"
#include "registry/block_registry.h"
#include "world/chunk_data.h"
#include "world/chunk_read_stage.h"
#include "world/shell_data.h"
#include "world/types.h"
#include "world/world_data.h"
#include "macromc/stream_work_queue.h"

#include <glm/glm.hpp>

MACROMC_MESHING_NAMESPACE_BEGIN

// Neighbor-aware VoxelSource is implemented in the .cpp as ContextVoxelSource;
// it reads the copies of the center and its face neighbors that ChunkReadStage
// made (no lock).

// Per-chunk meshing state tracked by ChunkMeshingContext.
struct ChunkMeshState {
    MACROMC_WORLD_NAMESPACE::ChunkCoord coord;
    std::shared_ptr<VoxelMeshJobResult> result;     // filled by the mesh job
    std::atomic<bool> done {false};
    mi::TaskGroupRef task_group;                    // owns this chunk's mesh tasks (cancel/reprio together)
};

// ChunkMeshingContext: the multi-threaded greedy-meshing scheduler.
//
// Responsibilities:
//   1. Mesh tasks read copies, never the chunks. A resident chunk belongs to
//      the gameplay thread, which edits it in place; ChunkReadStage copies the
//      chunks a task reads. Every mesh takes its center and six face neighbors.
//      A liquid mesh also takes the four upper side-edge chunks because the
//      shape of a horizontal neighbor can depend on the cell above it.
//      RequestChunkReads registers the face set, and RequestMesh adds the edge
//      set when the center copy contains liquid. The task reads the resulting
//      immutable copies lock-free. This realises TICK_PACING §3.3(II) — zero
//      fine-grained locks on the hot path.
//   2. Distance-based priority: RequestMesh() derives the mesh task priority
//      from the shared streaming key (macromc/stream_work_queue.h), so meshes
//      interleave with chunk generation and LOD work by distance to the camera.
//   3. Per-chunk TaskGroup: each chunk's current mesh job lives in a TaskGroup,
//      so its pending work can be cancelled (chunk unloaded) or re-prioritized
//      (camera moved) atomically. Completed groups are released with the result.
//
// Threading contract (TICK_PACING):
//   - All public methods (RegisterChunk / UnregisterChunk / RequestChunkReads /
//     RequestMesh / UpdatePriorities) and GetResult are called ONLY from
//     MacroMC's gameplay thread. Completed results are transferred to the
//     render thread as opaque mesh commands; the render thread never accesses
//     chunks_.
//   - Mesh task bodies run on worker threads and only touch the copies
//     captured at scheduling time (which extends the copies' lifetime for the
//     task's duration). Workers never touch chunks_.
//   - RegisterChunk must only be called for chunks whose presence == kReady.
class ChunkMeshingContext : public mi::RefCounted<> {
public:
    // `chunk_reads` supplies the copies the mesh tasks read. It must outlive
    // the context.
    static mi::TRef<ChunkMeshingContext> Create(const MACROMC_REGISTRY_NAMESPACE::BlockRegistry& registry,
                                                MACROMC_WORLD_NAMESPACE::ChunkReadStage* chunk_reads);

    // ---- Gameplay-thread API (single-threaded; no internal lock) ----

    // Register a chunk as ready for meshing. Must be called after the chunk's
    // data is generated and stable (presence == kReady). Returns false if
    // already registered. The context keeps no reference to the chunk.
    bool RegisterChunk(MACROMC_WORLD_NAMESPACE::ChunkCoord coord);
    bool HasChunk(MACROMC_WORLD_NAMESPACE::ChunkCoord coord) const;

    // Remove a chunk (e.g. on unload). Cancels its pending mesh tasks first;
    // any in-flight mesh keeps its own copies valid until it finishes.
    void UnregisterChunk(MACROMC_WORLD_NAMESPACE::ChunkCoord coord);

    // Registers the face reads of a mesh of `coord`: its chunk and its in-world
    // face neighbors, when all of them are registered, and none otherwise.
    // RequestMesh adds the four upper side-edge reads after finding liquid in
    // the center copy. Called in the chunk read stage so the face copies exist
    // when RequestMesh runs.
    void RequestChunkReads(MACROMC_WORLD_NAMESPACE::ChunkCoord coord);

    // Request (re-)meshing of a chunk. Schedules one greedy-mesh task that meshes
    // all subchunks into the chunk's VoxelMeshJobResult. The task takes copies
    // of the center + 6 face neighbors from ChunkReadStage, so it can read
    // boundary voxels lock-free on the worker. If the center contains liquid,
    // it also takes the four upper side-edge neighbors needed by the liquid
    // shape rules. Every required in-world neighbor must be registered;
    // vertical neighbors outside the world height are treated as air. When a
    // copy is not there yet, the whole required set is registered again for
    // the next chunk read stage, so that one stage copies it together.
    // camera_position keys the mesh task's priority (MeshTaskPriority). The
    // ChunkCoord overload places the camera at that chunk's centre.
    // Returns the task (so the caller can wait/cancel). Nullptr if a copy is
    // not ready or a mesh is already running, and also if the chunk or any
    // required face neighbor isn't registered; nothing is registered for the
    // chunk read stage then.
    mi::TaskRef RequestMesh(MACROMC_WORLD_NAMESPACE::ChunkCoord coord,
                            const glm::vec3& camera_position);
    mi::TaskRef RequestMesh(MACROMC_WORLD_NAMESPACE::ChunkCoord coord,
                            MACROMC_WORLD_NAMESPACE::ChunkCoord camera_chunk);

    // Re-prioritize every pending chunk mesh against a new camera position.
    // Call once the camera moved by about kStreamRefreshDistance.
    void UpdatePriorities(const glm::vec3& camera_position);

    // The shared streaming key of a chunk, as a TaskGraph priority.
    static mi::TaskPriority MeshTaskPriority(MACROMC_WORLD_NAMESPACE::ChunkCoord coord,
                                              const glm::vec3& camera_position);

    // Take a mesh result if the chunk has finished meshing. Returns nullptr otherwise.
    // The returned shared_ptr keeps the result alive independent of later re-mesh.
    // A successful read releases the completed task and its group; the result
    // remains available through the entry until the next re-mesh. A mesh that
    // could not read its whole neighbourhood is no result: nullptr as well,
    // and Failed stays true until the next RequestMesh. The caller then asks
    // for the mesh again.
    std::shared_ptr<VoxelMeshJobResult> GetResult(MACROMC_WORLD_NAMESPACE::ChunkCoord coord);
    // The last mesh of the chunk failed (see GetResult).
    bool Failed(MACROMC_WORLD_NAMESPACE::ChunkCoord coord) const;


    // Wait for all current mesh tasks without cancelling them.
    void WaitForAll();
    // Stop all mesh work and wait for workers before destroying the mesher.
    void CancelAndWaitAll();

    // ---- Accessors ----
    size_t GetRegisteredCount() const;
    const GreedyMesher& GetMesher() const { return *mesher_; }

private:
    explicit ChunkMeshingContext(const MACROMC_REGISTRY_NAMESPACE::BlockRegistry& registry,
                                 MACROMC_WORLD_NAMESPACE::ChunkReadStage* chunk_reads);

    const MACROMC_REGISTRY_NAMESPACE::BlockRegistry& registry_;
    MACROMC_WORLD_NAMESPACE::ChunkReadStage* chunk_reads_;
    mi::TRef<GreedyMesher> mesher_;

    // Per-chunk registry entry. Only the gameplay thread touches the map;
    // mesh tasks receive the copies they read and never touch it.
    struct Entry {
        std::shared_ptr<VoxelMeshJobResult> result;
        std::shared_ptr<std::atomic<bool>> done;               // set by worker; read by GetResult
        std::shared_ptr<std::atomic<bool>> failed;             // set by worker; read by GetResult
        mi::TaskRef pending_task;                              // last scheduled mesh task
        mi::TaskGroupRef task_group;
        // Priority last applied to pending_task; UpdatePriorities skips the
        // TaskGraph while the streaming key still maps to the same value.
        mi::TaskPriority task_priority = mi::TaskPriorities::kNormal;
        Entry() : done(std::make_shared<std::atomic<bool>>(false)),
                  failed(std::make_shared<std::atomic<bool>>(false)) {}
        Entry(Entry&& other) noexcept = default;
        Entry& operator=(Entry&& other) noexcept = default;
        Entry(const Entry&) = delete;
        Entry& operator=(const Entry&) = delete;
    };
    using ChunkMap = std::unordered_map<MACROMC_WORLD_NAMESPACE::ChunkCoord, Entry,
                                        MACROMC_WORLD_NAMESPACE::ChunkCoordHash>;

    ChunkMap chunks_;
};

MACROMC_MESHING_NAMESPACE_END

#endif // MACROMC_MESHING_CHUNK_MESHING_CONTEXT_H
