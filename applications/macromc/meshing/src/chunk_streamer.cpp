/*
 * Created: 2026/06/17
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "meshing/chunk_streamer.h"
#include "meshing/chunk_meshing_context.h"
#include "profiler/profiler.h"
#include "world/chunk_coord.h"

#include <algorithm>
#include <cstdlib>
#include <utility>

MACROMC_MESHING_NAMESPACE_BEGIN

ChunkStreamer::ChunkStreamer(Config config) : config_(std::move(config)) {}

mi::TRef<ChunkStreamer> ChunkStreamer::Create(Config config) {
    return mi::TRef<ChunkStreamer>(new ChunkStreamer(std::move(config)));
}

void ChunkStreamer::SetRegistry(ChunkRegistry* registry) { registry_ = registry; }
void ChunkStreamer::SetMeshingContext(ChunkMeshingContext* meshing) { meshing_ = meshing; }

void ChunkStreamer::Tick(ChunkCoord cam_chunk) {
    const glm::vec3 centre((cam_chunk.x + 0.5f) * static_cast<float>(kChunkSizeX),
                           (cam_chunk.y + 0.5f) * static_cast<float>(kChunkSizeY),
                           (cam_chunk.z + 0.5f) * static_cast<float>(kChunkSizeZ));
    Tick(cam_chunk, centre);
}

void ChunkStreamer::Tick(ChunkCoord cam_chunk, const glm::vec3& camera_position) {
    if (!registry_) return;
    auto * profiler = Profiler::GetGlobal();
    auto tick_scope = profiler ? profiler->Scope("chunk.tick") : Profiler::ScopeHandle {};

    // 1. Reconcile the envelope with the player's chunk (acquire/release camera
    //    residency leases). No-op if the player hasn't crossed a chunk border.
    UpdateEnvelope(cam_chunk);

    // 2. Lease-driven eviction: a coord whose last lease dropped enters grace.
    const auto now = std::chrono::steady_clock::now();
    for (const auto& coord : registry_->ConsumeNewlyUnleased()) {
        if (!envelope_.contains(coord)) pending_unloads_.try_emplace(coord, now);
    }

    // 3. Flush grace-expired unloads from previous ticks.
    FlushGraceQueue();

    // 4. Harvest finished async worldgen; mark newly-ready chunks + their
    // resident face neighbors dirty so S2 will (re-)mesh them. Only face
    // neighbors share boundary faces with the completed chunk.
    std::vector<ChunkCoord> newly_ready;
    {
        auto scope = profiler ? profiler->Scope("chunk.advance") : Profiler::ScopeHandle {};
        newly_ready = registry_->Advance();
    }
    for (const auto& coord : newly_ready) {
        if (envelope_.contains(coord)) dirty_set_.insert(coord);
        for (const auto& offset : kFaceNeighborChunkOffsets) {
            const ChunkCoord nc{coord.x + offset.x, coord.y + offset.y, coord.z + offset.z};
            // Only neighbors already resident need a re-mesh; absent ones will
            // be meshed fresh after their own neighborhood becomes ready.
            if (registry_->Find(nc) && envelope_.contains(nc)) dirty_set_.insert(nc);
        }
    }

    // 5. Start loads with the in-flight budget the harvest just returned.
    DispatchLoads(camera_position);
    if (profiler) {
        profiler->SetGauge("chunk.envelope", envelope_.size());
        profiler->SetGauge("chunk.budgeted_loads", registry_->GetBudgetedLoadCount());
        profiler->SetGauge("chunk.loading", registry_->GetLoadingCount());
    }
}

std::unordered_set<ChunkCoord, ChunkCoordHash> ChunkStreamer::ConsumeDirtySet() {
    return std::move(dirty_set_);
}

std::vector<ChunkCoord> ChunkStreamer::ConsumeUnloadedChunks() {
    return std::move(unloaded_chunks_);
}

bool ChunkStreamer::IsMeshHalo(ChunkCoord c) const {
    if (!envelope_cam_chunk_ || !IsInEnvelope(c)) return false;
    const int R = std::max(0, config_.horizontal_sim_distance / static_cast<int>(kChunkSizeX));
    const int RY = std::max(0, config_.vertical_sim_distance / static_cast<int>(kChunkSizeY));
    const int RV = std::max(0, config_.horizontal_visual_distance / static_cast<int>(kChunkSizeX));
    const int visual_xz = std::max(RV, R + 1);
    const int cheb_xz = std::max(std::abs(c.x - envelope_cam_chunk_->x),
                                 std::abs(c.z - envelope_cam_chunk_->z));
    const int distance_y = std::abs(c.y - envelope_cam_chunk_->y);
    return cheb_xz > visual_xz || distance_y > RY + 1;
}

void ChunkStreamer::DispatchLoads(const glm::vec3& camera_position) {
    if (!registry_ || config_.max_inflight_generations == 0) return;
    const size_t loading = registry_->GetLoadingCount();
    if (loading >= config_.max_inflight_generations) return;
    auto * profiler = Profiler::GetGlobal();
    auto scope = profiler ? profiler->Scope("chunk.dispatch") : Profiler::ScopeHandle {};
    // The registry orders the intents by distance to the camera and re-keys
    // them when the camera has moved since the previous refresh.
    registry_->DispatchBudgetedLoads(config_.max_inflight_generations - loading, camera_position);
}

void ChunkStreamer::UpdateEnvelope(ChunkCoord cam_chunk) {
    // Reconcile only after crossing a chunk border. Dispatch runs on every tick
    // (see Tick) so a large envelope drains within the worldgen budget.
    if (envelope_cam_chunk_ && *envelope_cam_chunk_ == cam_chunk) return;

    // Envelope = simulation / visual boxes plus one outer mesh-only ring,
    // clipped to the world height. The visual box uses the simulation halo's Y
    // extent. Only the outer ring is excluded from meshing; every visual chunk
    // therefore has all in-world face neighbors registered before RequestMesh.
    const int R = std::max(0, config_.horizontal_sim_distance / static_cast<int>(kChunkSizeX));
    const int RY = std::max(0, config_.vertical_sim_distance / static_cast<int>(kChunkSizeY));
    const int RV = std::max(0, config_.horizontal_visual_distance / static_cast<int>(kChunkSizeX));
    const int visual_xz = std::max(RV, R + 1);
    const int RXZ = visual_xz + 1;
    const int min_y = std::max(-(RY + 2), -cam_chunk.y);
    const int max_y = std::min(RY + 2, static_cast<int>(kWorldChunkCountY) - 1 - cam_chunk.y);
    const size_t side = static_cast<size_t>(2 * RXZ + 1);
    std::unordered_set<ChunkCoord, ChunkCoordHash> new_envelope;
    std::unordered_set<ChunkCoord, ChunkCoordHash> new_visual_envelope;
    new_envelope.reserve(side * side * static_cast<size_t>(max_y - min_y + 1));
    // Every new entry becomes a budgeted load. The registry orders those by
    // distance to the camera, so the streamer only states what is wanted and
    // at which simulation state.
    for (int dy = min_y; dy <= max_y; ++dy) {
        const int cy = cam_chunk.y + dy;
        for (int dz = -RXZ; dz <= RXZ; ++dz) {
            for (int dx = -RXZ; dx <= RXZ; ++dx) {
                const ChunkCoord c{cam_chunk.x + dx, cy, cam_chunk.z + dz};
                new_envelope.insert(c);
                const int cheb_xz = std::max(std::abs(dx), std::abs(dz));
                const int distance_y = std::abs(dy);
                if (cheb_xz <= visual_xz && distance_y <= RY + 1) {
                    new_visual_envelope.insert(c);
                    // A ready chunk can leave and later re-enter the visual envelope
                    // without another worldgen completion. Remesh it after its old
                    // renderer host record has been removed by the visual-exit event.
                    if (!visual_envelope_.contains(c)) dirty_set_.insert(c);
                }
                // kActive inside the simulation core; kBorderline on the simulation
                // halo ring; kInactive for visual-only entries beyond the halo.
                const bool in_sim_core = cheb_xz <= R && distance_y <= RY;
                const bool in_sim_halo = cheb_xz <= R + 1 && distance_y <= RY + 1;
                const ChunkSim target_sim = in_sim_core    ? ChunkSim::kActive
                                          : in_sim_halo  ? ChunkSim::kBorderline
                                                         : ChunkSim::kInactive;
                if (!camera_leases_.count(c)) {
                    camera_leases_[c] = registry_->AcquireLease(c, config_.shell_category,
                        target_sim, mi::TaskPriorities::kNormal, LeaseLoadMode::kBudgeted);
                } else if (registry_->Has(c) && registry_->GetSimState(c) != target_sim) {
                    registry_->SetSimState(c, target_sim);
                }
                pending_unloads_.erase(c);  // player re-entered; cancel deferred unload
            }
        }
    }

    // Visual exit emits renderer removal; the chunk stays resident (camera lease
    // covers the full envelope, not just the visual subset).
    for (const auto& c : visual_envelope_) {
        if (!new_visual_envelope.contains(c)) unloaded_chunks_.push_back(c);
    }

    // Envelope exit releases the camera lease; grace unload follows once the last
    // lease drops (a coord still leased by LOD/meshing stays resident).
    for (const auto& c : envelope_) {
        if (!new_envelope.contains(c)) camera_leases_.erase(c);
    }

    visual_envelope_ = std::move(new_visual_envelope);
    envelope_ = std::move(new_envelope);
    envelope_cam_chunk_ = cam_chunk;
}

void ChunkStreamer::MarkBlockEdited(const glm::ivec3& block_world) {
    if (!registry_) return;
    const ChunkCoord coord = BlockWorldToChunkCoord(block_world);
    if (registry_->Find(coord) && envelope_.contains(coord)) dirty_set_.insert(coord);
    // The block lies on the face shared with a neighbor only when its local
    // coordinate along that axis is the first or the last one.
    const glm::ivec3 local = BlockWorldToLocal(block_world);
    for (const ChunkCoord& offset : kFaceNeighborChunkOffsets) {
        const int32_t value = offset.x != 0 ? local.x : offset.y != 0 ? local.y : local.z;
        const int32_t size = offset.x != 0 ? static_cast<int32_t>(kChunkSizeX)
                           : offset.y != 0 ? static_cast<int32_t>(kChunkSizeY)
                                           : static_cast<int32_t>(kChunkSizeZ);
        const bool on_face = offset.x + offset.y + offset.z > 0 ? value == size - 1 : value == 0;
        if (!on_face) continue;
        const ChunkCoord nc{coord.x + offset.x, coord.y + offset.y, coord.z + offset.z};
        // An absent neighbor is meshed fresh once its own neighborhood is ready.
        if (registry_->Find(nc) && envelope_.contains(nc)) dirty_set_.insert(nc);
    }
}

void ChunkStreamer::FlushGraceQueue() {
    if (!registry_ || pending_unloads_.empty()) return;
    auto now = std::chrono::steady_clock::now();
    auto grace = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(config_.unload_grace_seconds));
    for (auto it = pending_unloads_.begin(); it != pending_unloads_.end();) {
        // A lease pins the chunk past its grace timer.
        if ((now - it->second) >= grace && !registry_->HasLease(it->first)) {
            // Tear down meshing-side state before releasing the registry entry,
            // so the meshing context cancels any in-flight mesh task on this
            // chunk.
            if (meshing_) meshing_->UnregisterChunk(it->first);
            dirty_set_.erase(it->first);
            registry_->RequestUnload(it->first);
            // Report the actually-unloaded coord so the app can drop its stale
            // mesh results and remove the renderer-side host record.
            unloaded_chunks_.push_back(it->first);
            it = pending_unloads_.erase(it);
        } else {
            ++it;
        }
    }
}

MACROMC_MESHING_NAMESPACE_END
