/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "meshing/chunk_meshing_context.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "core/task.h"
#include "core/infra.h"
#include "profiler/profiler.h"
#include "world/chunk_coord.h"
#include "world/chunk_registry.h"

MACROMC_MESHING_NAMESPACE_BEGIN

// ============================================================================
// ContextVoxelSource
//
// Reads the neighbor chunks through the copies ChunkReadStage made of them.
// Per TICK_PACING §3.3(II): meshing runs in S2, after sync-gate B has passed,
// and the copies do not change under the task — workers only hold them alive
// for the mesh pass, never a lock.
// ============================================================================
class ContextVoxelSource : public VoxelSource {
public:
    // The copies of {coord -> ChunkData} required by one mesh. Besides the
    // center and its face neighbors, a liquid mesh can need upper side edges.
    // Built by RequestMesh on the gameplay thread; moved into the task body.
    using Snapshot = std::unordered_map<MACROMC_WORLD_NAMESPACE::ChunkCoord,
                                        mi::TRef<MACROMC_WORLD_NAMESPACE::ChunkData>,
                                        MACROMC_WORLD_NAMESPACE::ChunkCoordHash>;

    explicit ContextVoxelSource(Snapshot snapshot, MACROMC_WORLD_NAMESPACE::ChunkCoord center_coord)
        : center_coord_(center_coord), snapshot_(std::move(snapshot)) {}

    MACROMC_REGISTRY_NAMESPACE::BlockId GetBlockIdAtWorld(int32_t bx, int32_t by, int32_t bz) const override {
        using namespace MACROMC_WORLD_NAMESPACE;
        // Beyond the world height there is air.
        if (by < 0 || by >= static_cast<int32_t>(kWorldHeightY)) return kAirBlockId;
        const glm::ivec3 local = BlockWorldToLocal(glm::ivec3(bx, by, bz));
        ChunkCoord cc = BlockWorldToChunkCoord(glm::ivec3(bx, by, bz));

        auto it = snapshot_.find(cc);
        if (it == snapshot_.end() || !it->second) {
            // An in-world block outside the copies. RequestMesh hands a task
            // the complete neighbourhood, so this is a fault. The block reads
            // as air only to let the mesher finish: the task then reports the
            // fault and its result is not published.
            missing_ = true;
            return kAirBlockId;
        }
        return it->second->GetBlockId(
            static_cast<uint32_t>(local.x), static_cast<uint32_t>(local.y), static_cast<uint32_t>(local.z));
    }

    // A block was asked for that is in no copy.
    bool HasMissingChunk() const { return missing_; }

private:
    MACROMC_WORLD_NAMESPACE::ChunkCoord center_coord_;
    Snapshot snapshot_;
    mutable bool missing_ = false;
};

constexpr size_t kFaceMeshReadCount = kFaceNeighborChunkOffsets.size() + 1;
constexpr size_t kUpperSideEdgeReadCount = 4;
constexpr size_t kMaxMeshReadCount = kFaceMeshReadCount + kUpperSideEdgeReadCount;

// The chunks a mesh reads: the chunk and its in-world face neighbors, at most
// seven. A liquid cell at the top of a horizontal face neighbor also needs the
// cell above that neighbor. Those four upper side-edge chunks are included on
// demand. Chunks beyond the vertical world bounds are air.
size_t MeshReadChunks(ChunkCoord coord, ChunkCoord (&out)[kMaxMeshReadCount],
                      bool include_upper_side_edges = false) {
    out[0] = coord;
    size_t count = 1;
    for (const ChunkCoord& offset : kFaceNeighborChunkOffsets) {
        const ChunkCoord nc{coord.x + offset.x, coord.y + offset.y, coord.z + offset.z};
        if (nc.y < 0 || nc.y >= static_cast<int32_t>(kWorldChunkCountY)) continue;
        out[count++] = nc;
    }
    if (include_upper_side_edges) {
        for (const ChunkCoord& offset : kFaceNeighborChunkOffsets) {
            if (offset.y != 0) continue;
            const ChunkCoord nc{coord.x + offset.x, coord.y + 1, coord.z + offset.z};
            if (nc.y >= static_cast<int32_t>(kWorldChunkCountY)) continue;
            out[count++] = nc;
        }
    }
    return count;
}

// ============================================================================
// ChunkMeshingContext
// ============================================================================

ChunkMeshingContext::ChunkMeshingContext(const BlockRegistry& registry, ChunkReadStage* chunk_reads)
    : registry_(registry), chunk_reads_(chunk_reads), mesher_(new GreedyMesher(registry)) {}

mi::TRef<ChunkMeshingContext> ChunkMeshingContext::Create(const BlockRegistry& registry,
                                                         ChunkReadStage* chunk_reads) {
    return mi::TRef<ChunkMeshingContext>(new ChunkMeshingContext(registry, chunk_reads));
}

mi::TaskPriority ChunkMeshingContext::MeshTaskPriority(ChunkCoord coord,
                                                         const glm::vec3& camera_position) {
    return StreamTaskPriority(MakeStreamKey(camera_position, ChunkStreamExtent(coord)));
}

bool ChunkMeshingContext::RegisterChunk(ChunkCoord coord) {
    // Single-threaded (gameplay, S2 + result collection): no lock.
    if (chunks_.contains(coord)) return false;
    Entry e;
    e.result = std::make_shared<VoxelMeshJobResult>();
    e.result->Init();
    e.task_group = mi::Create<mi::TaskGroup>();
    chunks_.emplace(coord, std::move(e));
    return true;
}

bool ChunkMeshingContext::HasChunk(ChunkCoord coord) const {
    return chunks_.contains(coord);
}

void ChunkMeshingContext::UnregisterChunk(ChunkCoord coord) {
    // Single-threaded: no lock. Pull the task group out, erase the entry, then
    // cancel outside the (non-existent now) lock region. Any in-flight mesh
    // task still holds its own copies and finishes (or cooperatively no-ops)
    // on its own.
    auto it = chunks_.find(coord);
    if (it == chunks_.end()) return;
    mi::TaskGroupRef group = std::move(it->second.task_group);
    chunks_.erase(it);
    if (group) group->CancelAll();
}

void ChunkMeshingContext::RequestChunkReads(ChunkCoord coord) {
    if (!chunk_reads_) return;
    ChunkCoord read[kMaxMeshReadCount];
    size_t count = MeshReadChunks(coord, read);
    for (size_t i = 0; i < count; ++i) {
        if (!chunks_.contains(read[i])) return;
    }
    for (size_t i = 0; i < count; ++i) chunk_reads_->Request(read[i]);
}

mi::TaskRef ChunkMeshingContext::RequestMesh(ChunkCoord coord, ChunkCoord camera_chunk) {
    const glm::vec3 centre((camera_chunk.x + 0.5f) * static_cast<float>(kChunkSizeX),
                           (camera_chunk.y + 0.5f) * static_cast<float>(kChunkSizeY),
                           (camera_chunk.z + 0.5f) * static_cast<float>(kChunkSizeZ));
    return RequestMesh(coord, centre);
}

mi::TaskRef ChunkMeshingContext::RequestMesh(ChunkCoord coord, const glm::vec3& camera_position) {
    using namespace MACROMC_WORLD_NAMESPACE;
    // Single-threaded (render/main, S2/S3): no lock. Take the copies of the
    // entry's chunk and its neighbours here, then hand them to the worker task.
    auto it = chunks_.find(coord);
    if (it == chunks_.end()) return nullptr;
    Entry& entry = it->second;

    // One in-flight mesh job per chunk.
    if (entry.pending_task) {
        const auto state = entry.pending_task->GetState();
        if (state == mi::TaskStateType::kReady || state == mi::TaskStateType::kPending ||
            state == mi::TaskStateType::kRunning) {
            return nullptr;
        }
    }
    if (!chunk_reads_) return nullptr;

    const mi::TaskPriority priority = MeshTaskPriority(coord, camera_position);

    // Capture every chunk the mesher can read. Every in-world face neighbor
    // must be registered before dispatch; treating a missing neighbor as air
    // would bake temporary seam faces into the result. Liquid shape evaluation
    // adds the upper side-edge chunks below.
    ContextVoxelSource::Snapshot snapshot;
    ChunkCoord read[kMaxMeshReadCount];
    size_t count = MeshReadChunks(coord, read);
    // A mesh whose neighbourhood is not registered asks for nothing. The
    // dispatch pass goes through the mesh queue nearest first and ends once
    // the stage holds a budget of requests. A mesh is reached before the
    // neighbor it waits for, which is farther and is registered when the pass
    // reaches it: were the chunks such a mesh lacks registered, a row of them
    // would spend the budget on meshes that cannot be dispatched, and the pass
    // would end before their neighbors.
    for (size_t i = 0; i < count; ++i) {
        if (!chunks_.contains(read[i])) return nullptr;
    }
    bool complete = true;
    for (size_t i = 0; i < count; ++i) {
        mi::TRef<ChunkData> copy = chunk_reads_->Acquire(read[i]);
        if (!copy) {
            complete = false;
            continue;
        }
        snapshot.emplace(read[i], std::move(copy));
    }
    if (complete) {
        const ChunkData& center = *snapshot.find(coord)->second;
        bool contains_liquid = false;
        const auto& palette = center.GetPalette();
        for (uint32_t i = 0; i < palette.GetSize(); ++i) {
            const BlockDefinition* def = registry_.GetDefinition(palette.GetEntries()[i].id);
            contains_liquid |= def && def->block_class == BlockClass::kLiquid;
        }
        if (contains_liquid) {
            // ShowsLiquidStrip reads the above cell of a horizontal neighbor.
            // At the neighbor's top layer that is an upper side-edge chunk of
            // this mesh. Only liquid meshes pay for these four extra copies.
            const size_t face_count = count;
            count = MeshReadChunks(coord, read, true);
            for (size_t i = face_count; i < count; ++i) {
                if (!chunks_.contains(read[i])) return nullptr;
            }
            for (size_t i = face_count; i < count; ++i) {
                mi::TRef<ChunkData> copy = chunk_reads_->Acquire(read[i]);
                if (!copy) {
                    complete = false;
                    continue;
                }
                snapshot.emplace(read[i], std::move(copy));
            }
        }
    }
    // A set that is not complete is asked for as a whole. The copies that are
    // there came with other sets, one Publish apart, and the table of copies
    // is too small for a queue of meshes: with the table full, the oldest of
    // them goes at every Publish, and a set completed one chunk per Publish
    // never is. The request then waits for the next chunk read stage.
    if (!complete) {
        for (size_t i = 0; i < count; ++i) chunk_reads_->Refresh(read[i]);
        return nullptr;
    }

    // The previous task is terminal here. Replace its group so completed tasks
    // return their TaskGraph slots instead of accumulating for the chunk's
    // entire residency lifetime.
    entry.pending_task = nullptr;
    entry.task_group = mi::Create<mi::TaskGroup>();

    GreedyMesher* mesher_raw = mesher_.Raw();
    // The previous result may still be read by the render thread.
    auto result_ptr = std::make_shared<VoxelMeshJobResult>();
    result_ptr->Init();
    auto done_ptr = std::make_shared<std::atomic<bool>>(false);
    auto failed_ptr = std::make_shared<std::atomic<bool>>(false);
    entry.result = result_ptr;
    entry.done = done_ptr;
    entry.failed = failed_ptr;

    // The task body owns the snapshot (the copies) and the result; it never
    // touches chunks_ directly, so it is safe to run on a worker lock-free.
    auto body = [coord, mesher_raw, result_ptr, done_ptr, failed_ptr, snapshot = std::move(snapshot)]() mutable {
        // Time a single chunk mesh. Null-safe: no-op when no global profiler.
        ::macromc::Profiler::ScopeHandle mesh_scope =
            []() -> ::macromc::Profiler::ScopeHandle {
                auto* p = ::macromc::Profiler::GetGlobal();
                return p ? p->Scope("mesh.single") : ::macromc::Profiler::ScopeHandle{};
            }();
        // The task ends here and there is nothing to publish when a chunk of
        // the neighbourhood is not in the copies: RequestMesh hands a task the
        // complete neighbourhood, so that is a fault. The mesh is requested
        // again (see GetResult), not built against air.
        const auto fail = [&]() {
            MI_WARN("The chunk ({}, {}, {}) is meshed without its whole neighbourhood; the mesh is requested again.",
                    coord.x, coord.y, coord.z);
            result_ptr->Clear();
            failed_ptr->store(true, std::memory_order_release);
            done_ptr->store(true, std::memory_order_release);
        };
        // The center chunk must be in the snapshot (we registered it).
        auto cit = snapshot.find(coord);
        if (cit == snapshot.end() || !cit->second) {
            fail();
            return;
        }
        ChunkData* chunk = cit->second.Raw();

        // Construct the neighbour-aware source once (it owns the snapshot),
        // then mesh every non-empty subchunk against it.
        ContextVoxelSource source(std::move(snapshot), coord);

        result_ptr->Clear();
        for (uint32_t subchunk_index = 0; subchunk_index < kSubChunksPerChunk; ++subchunk_index) {
            if (chunk->GetSubChunk(static_cast<uint8_t>(subchunk_index)).IsEmpty()) continue;
            // Vertices are relative to the chunk's minimum XYZ corner. World
            // placement is reconstructed from the GigaVoxelChunkCoord on device.
            mesher_raw->MeshSubChunk(
                *chunk, coord, static_cast<uint8_t>(subchunk_index), source,
                result_ptr->subchunk_meshes[subchunk_index]);
        }
        if (source.HasMissingChunk()) {
            fail();
            return;
        }

        // Signal completion so GetResult can return the result next poll.
        done_ptr->store(true, std::memory_order_release);
    };

    auto task = mi::TaskGraph::Get().CreateTask(std::move(body))
                   .SetPriority(priority)
                   .Done(false);  // attach to the group first; Fire() below

    // Attach the task to the chunk's group (single-threaded: no lock).
    it = chunks_.find(coord);
    if (it != chunks_.end()) {
        it->second.pending_task = task;
        it->second.task_priority = priority;
        if (it->second.task_group) it->second.task_group->Add(task);
    }

    task->Fire();
    MI_PROF_INCREMENT(mesh_dispatched, 1);  // counter: meshes dispatched this frame
    return task;
}

void ChunkMeshingContext::UpdatePriorities(const glm::vec3& camera_position) {
    // Single-threaded: no lock. UpdatePriority itself is thread-safe.
    for (auto& [coord, entry] : chunks_) {
        if (!entry.pending_task) continue;
        const mi::TaskPriority priority = MeshTaskPriority(coord, camera_position);
        if (priority == entry.task_priority) continue;
        entry.task_priority = priority;
        entry.pending_task->UpdatePriority(priority);
    }
}

std::shared_ptr<VoxelMeshJobResult> ChunkMeshingContext::GetResult(ChunkCoord coord) {
    // Single-threaded: no lock. Reading a result also retires its task handles;
    // idle resident chunks must not pin slots in the fixed TaskGraph pool.
    auto it = chunks_.find(coord);
    if (it == chunks_.end()) return nullptr;
    auto & entry = it->second;
    if (!entry.done->load(std::memory_order_acquire)) return nullptr;
    entry.pending_task = nullptr;
    entry.task_group = nullptr;
    // A mesh that failed is no result: the caller asks for the mesh again.
    return entry.failed->load(std::memory_order_acquire) ? nullptr : entry.result;
}

bool ChunkMeshingContext::Failed(ChunkCoord coord) const {
    const auto it = chunks_.find(coord);
    return it != chunks_.end() && it->second.failed->load(std::memory_order_acquire);
}

void ChunkMeshingContext::WaitForAll() {
    for (auto& [coord, entry] : chunks_) {
        if (entry.task_group) entry.task_group->WaitAll();
    }
}

void ChunkMeshingContext::CancelAndWaitAll() {
    for (auto& [coord, entry] : chunks_) {
        if (entry.task_group) entry.task_group->CancelAll();
    }
    for (auto& [coord, entry] : chunks_) {
        if (entry.task_group) entry.task_group->WaitAll();
    }
}

size_t ChunkMeshingContext::GetRegisteredCount() const {
    return chunks_.size();
}

MACROMC_MESHING_NAMESPACE_END
