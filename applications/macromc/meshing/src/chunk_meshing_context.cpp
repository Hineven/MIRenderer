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
// Reads neighbor chunks through TRef snapshots captured at task scheduling
// time (no lock). Per TICK_PACING §3.3(II): meshing runs in S2, after sync-gate
// B has passed, so the voxel set is stable — workers need only TRef leases to
// keep the chunks alive for the mesh pass, never a lock.
// ============================================================================
class ContextVoxelSource : public VoxelSource {
public:
    // A snapshot of {coord -> TRef<ChunkData>} for the center + 6 face neighbors.
    // Built by RequestMesh on the gameplay thread; moved into the task body.
    using Snapshot = std::unordered_map<MACROMC_WORLD_NAMESPACE::ChunkCoord,
                                        mi::TRef<MACROMC_WORLD_NAMESPACE::ChunkData>,
                                        MACROMC_WORLD_NAMESPACE::ChunkCoordHash>;

    explicit ContextVoxelSource(Snapshot snapshot, MACROMC_WORLD_NAMESPACE::ChunkCoord center_coord)
        : center_coord_(center_coord), snapshot_(std::move(snapshot)) {}

    MACROMC_REGISTRY_NAMESPACE::BlockId GetBlockIdAtWorld(int32_t bx, int32_t by, int32_t bz) const override {
        using namespace MACROMC_WORLD_NAMESPACE;
        if (by < 0 || by >= static_cast<int32_t>(kWorldHeightY)) return kAirBlockId;
        const glm::ivec3 local = BlockWorldToLocal(glm::ivec3(bx, by, bz));
        ChunkCoord cc = BlockWorldToChunkCoord(glm::ivec3(bx, by, bz));

        auto it = snapshot_.find(cc);
        if (it == snapshot_.end() || !it->second) return kAirBlockId;
        return it->second->GetBlockId(
            static_cast<uint32_t>(local.x), static_cast<uint32_t>(local.y), static_cast<uint32_t>(local.z));
    }

private:
    MACROMC_WORLD_NAMESPACE::ChunkCoord center_coord_;
    Snapshot snapshot_;
};

// ============================================================================
// ChunkMeshingContext
// ============================================================================

ChunkMeshingContext::ChunkMeshingContext(const BlockRegistry& registry)
    : registry_(registry), mesher_(new GreedyMesher(registry)) {}

mi::TRef<ChunkMeshingContext> ChunkMeshingContext::Create(const BlockRegistry& registry) {
    return mi::TRef<ChunkMeshingContext>(new ChunkMeshingContext(registry));
}

mi::TaskPriority ChunkMeshingContext::MeshTaskPriority(ChunkCoord coord,
                                                         const glm::vec3& camera_position) {
    return StreamTaskPriority(MakeStreamKey(camera_position, ChunkStreamExtent(coord)));
}

bool ChunkMeshingContext::RegisterChunk(ChunkCoord coord, mi::TRef<ChunkData> chunk) {
    // Single-threaded (gameplay, S2 + result collection): no lock.
    if (chunks_.find(coord) != chunks_.end()) return false;
    if (!chunk) return false;
    Entry e;
    e.chunk = std::move(chunk);
    e.result = std::make_shared<VoxelMeshJobResult>();
    e.result->Init();
    e.task_group = mi::Create<mi::TaskGroup>();
    chunks_.emplace(coord, std::move(e));
    return true;
}

void ChunkMeshingContext::UnregisterChunk(ChunkCoord coord) {
    // Single-threaded: no lock. Pull the task group out, erase the entry, then
    // cancel outside the (non-existent now) lock region. Cancelling drops the
    // entry's TRef; any in-flight mesh task still holds its own captured TRef
    // snapshot and finishes (or cooperatively no-ops) on its own.
    auto it = chunks_.find(coord);
    if (it == chunks_.end()) return;
    mi::TaskGroupRef group = std::move(it->second.task_group);
    it->second.chunk = nullptr;  // release the context's lease
    chunks_.erase(it);
    if (group) group->CancelAll();
}

mi::TaskRef ChunkMeshingContext::RequestMesh(ChunkCoord coord, ChunkCoord camera_chunk) {
    const glm::vec3 centre((camera_chunk.x + 0.5f) * static_cast<float>(kChunkSizeX),
                           (camera_chunk.y + 0.5f) * static_cast<float>(kChunkSizeY),
                           (camera_chunk.z + 0.5f) * static_cast<float>(kChunkSizeZ));
    return RequestMesh(coord, centre);
}

mi::TaskRef ChunkMeshingContext::RequestMesh(ChunkCoord coord, const glm::vec3& camera_position) {
    using namespace MACROMC_WORLD_NAMESPACE;
    // Single-threaded (render/main, S2/S3): no lock. Snapshot the entry + the
    // neighbour TRefs here, then hand them to the worker task.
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

    const mi::TaskPriority priority = MeshTaskPriority(coord, camera_position);

    // Capture exactly the chunks that can cull a boundary face. Every in-world
    // face neighbor must be ready before dispatch; treating a missing neighbor
    // as air would bake temporary seam faces into the result. Chunks beyond the
    // vertical world bounds are air by definition and need no registration.
    ContextVoxelSource::Snapshot snapshot;
    snapshot.emplace(coord, entry.chunk);
    for (const auto& offset : kFaceNeighborChunkOffsets) {
        const ChunkCoord nc{coord.x + offset.x, coord.y + offset.y, coord.z + offset.z};
        if (nc.y < 0 || nc.y >= static_cast<int32_t>(kWorldChunkCountY)) continue;
        auto nit = chunks_.find(nc);
        if (nit == chunks_.end() || !nit->second.chunk) return nullptr;
        snapshot.emplace(nc, nit->second.chunk);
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
    entry.result = result_ptr;
    entry.done = done_ptr;

    // The task body owns the snapshot (TRef leases) and the result; it never
    // touches chunks_ directly, so it is safe to run on a worker lock-free.
    auto body = [coord, mesher_raw, result_ptr, done_ptr, snapshot = std::move(snapshot)]() mutable {
        // Time a single chunk mesh. Null-safe: no-op when no global profiler.
        ::macromc::Profiler::ScopeHandle mesh_scope =
            []() -> ::macromc::Profiler::ScopeHandle {
                auto* p = ::macromc::Profiler::GetGlobal();
                return p ? p->Scope("mesh.single") : ::macromc::Profiler::ScopeHandle{};
            }();
        // The center chunk must be in the snapshot (we registered it).
        auto cit = snapshot.find(coord);
        if (cit == snapshot.end() || !cit->second) {
            MI_WARN("Can not find the chunk ({}, {}, {}) to be generated within the voxel view context!",
                    coord.x, coord.y, coord.z);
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
    return entry.result;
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
