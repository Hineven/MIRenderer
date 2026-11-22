/*
 * Created: 2026/06/17
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "meshing/chunk_streamer.h"
#include "meshing/chunk_meshing_context.h"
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
    if (!registry_) return;

    // 1. Reconcile the envelope with the player's chunk. No-op if the player
    //    hasn't crossed a chunk border since last tick.
    UpdateEnvelope(cam_chunk);

    // 2. Flush grace-expired unloads from previous ticks.
    FlushGraceQueue();

    // 3. Harvest finished async worldgen; mark newly-ready chunks + their
    //    resident face neighbors dirty so S2 will (re-)mesh them. Only face
    //    neighbors share boundary faces with the completed chunk.
    auto newly_ready = registry_->Advance();
    for (const auto& coord : newly_ready) {
        dirty_set_.insert(coord);
        for (const auto& offset : kFaceNeighborChunkOffsets) {
            const ChunkCoord nc{coord.x + offset.x, coord.y + offset.y, coord.z + offset.z};
            // Only neighbors already resident need a re-mesh; absent ones will
            // be meshed fresh after their own neighborhood becomes ready.
            if (registry_->Find(nc)) dirty_set_.insert(nc);
        }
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

void ChunkStreamer::DispatchLoads() {
    if (!registry_ || config_.max_inflight_generations == 0) return;
    const size_t loading = registry_->GetLoadingCount();
    if (loading >= config_.max_inflight_generations) return;

    std::vector<std::pair<ChunkCoord, LoadRequest>> queued;
    for (const auto & [coord, request] : load_requests_) {
        if (!registry_->Has(coord)) queued.emplace_back(coord, request);
    }
    std::sort(queued.begin(), queued.end(), [](const auto & a, const auto & b) {
        if (a.second.priority != b.second.priority)
            return a.second.priority > b.second.priority;
        if (a.first.x != b.first.x) return a.first.x < b.first.x;
        if (a.first.y != b.first.y) return a.first.y < b.first.y;
        return a.first.z < b.first.z;
    });
    const size_t count = std::min(queued.size(), config_.max_inflight_generations - loading);
    for (size_t i = 0; i < count; ++i) {
        registry_->RequestLoad(queued[i].first, config_.shell_category,
                               queued[i].second.sim, queued[i].second.priority);
    }
}

void ChunkStreamer::UpdateEnvelope(ChunkCoord cam_chunk) {
    // Reconcile only after crossing a chunk border. Dispatch still runs on every
    // tick so a large envelope drains within the worldgen task budget.
    if (envelope_cam_chunk_ && *envelope_cam_chunk_ == cam_chunk) {
        DispatchLoads();
        return;
    }

    // Envelope = simulation / visual boxes plus one outer mesh-only ring,
    // clipped to the world height. The visual box uses the simulation halo's Y
    // extent. Only the outer ring is excluded from meshing; every visual chunk
    // therefore has all in-world face neighbors registered before RequestMesh.
    const int R = std::max(0, config_.horizontal_sim_distance / static_cast<int>(kChunkSizeX));
    const int RY = std::max(0, config_.vertical_sim_distance / static_cast<int>(kChunkSizeY));
    const int RV = std::max(0, config_.horizontal_visual_distance / static_cast<int>(kChunkSizeX));
    const int visual_xz = std::max(RV, R + 1);
    const int RXZ = visual_xz + 1;
    std::unordered_set<ChunkCoord, ChunkCoordHash> new_envelope;
    for (int dy = -(RY + 2); dy <= RY + 2; ++dy) {
        const int cy = cam_chunk.y + dy;
        if (cy < 0 || cy >= static_cast<int>(kWorldChunkCountY)) continue;
        for (int dz = -RXZ; dz <= RXZ; ++dz) {
            for (int dx = -RXZ; dx <= RXZ; ++dx) {
                new_envelope.insert({cam_chunk.x + dx, cy, cam_chunk.z + dz});
            }
        }
    }

    auto now = std::chrono::steady_clock::now();

    // Entries: reconcile simulation state for the whole overlapping envelope;
    // only newly entered chunks need a registry load request. Pending unloads
    // are cancelled for every entry that is inside again.
    //
    // Generation priority is distance-based: nearest chunks generate first so
    // the player sees terrain appear near->far. We map chebyshev distance
    // [0 .. max_cheb] into a priority window [kLow .. kGenPrioCeil], scaled by
    // the FULL visual radius so ordering stays near-first across the whole
    // union envelope (not just the simulation core). kGenPrioCeil sits just
    // BELOW the mesh task priority range. Mesh tasks use
    // ChunkMeshingContext::ComputePriority which returns up to
    // (max_priority_distance - 1) == 127 by default; by keeping worldgen <= 127
    // as well, a near mesh task (127) never loses to a far worldgen task, and a
    // near worldgen task (127) ties with a near mesh task — mesh is what the
    // player ultimately waits on. The registry is unaware of the player/camera;
    // the streamer computes the priority and hands it over.
    constexpr mi::TaskPriority kGenPrioFloor = mi::TaskPriorities::kLow;   // farthest
    constexpr mi::TaskPriority kGenPrioCeil  = 127;                          // nearest (<= mesh max)
    const int max_cheb = std::max({RXZ, RY + 2});
    std::unordered_map<ChunkCoord, LoadRequest, ChunkCoordHash> new_load_requests;
    std::unordered_set<ChunkCoord, ChunkCoordHash> new_visual_envelope;
    for (const auto& c : new_envelope) {
        const int cheb_xz = std::max(std::abs(c.x - cam_chunk.x), std::abs(c.z - cam_chunk.z));
        const int distance_y = std::abs(c.y - cam_chunk.y);
        if (cheb_xz <= visual_xz && distance_y <= RY + 1) {
            new_visual_envelope.insert(c);
            // A ready chunk can leave and later re-enter the visual envelope
            // without another worldgen completion. Remesh it after its old
            // renderer host record has been removed by the visual-exit event.
            if (!visual_envelope_.count(c)) dirty_set_.insert(c);
        }
        const int cheb = std::max(cheb_xz, distance_y);
        // kActive inside the simulation core; kBorderline on the simulation
        // halo ring (unchanged from the pre-visual behaviour); kInactive for
        // visual-only entries beyond the halo.
        const bool in_sim_core = cheb_xz <= R && distance_y <= RY;
        const bool in_sim_halo = cheb_xz <= R + 1 && distance_y <= RY + 1;
        ChunkSim target_sim = in_sim_core    ? ChunkSim::kActive
                              : in_sim_halo  ? ChunkSim::kBorderline
                                             : ChunkSim::kInactive;

        // Linear interp: cheb=0 -> ceil, cheb=max_cheb -> floor. Use a uint64
        // intermediate to avoid uint32 overflow (the priority range is
        // ~UINT32_MAX/4 wide; scaling by cheb could overflow uint32). Degenerate
        // single-chunk envelopes (max_cheb == 0) skip the division entirely.
        mi::TaskPriority span = kGenPrioCeil - kGenPrioFloor;
        mi::TaskPriority gen_prio = kGenPrioCeil;
        if (max_cheb > 0) {
            gen_prio = static_cast<mi::TaskPriority>(
                kGenPrioCeil - span * static_cast<uint64_t>(cheb) / max_cheb);
        }

        new_load_requests[c] = {target_sim, gen_prio};
        if (registry_->Has(c)) {
            if (registry_->GetSimState(c) != target_sim) {
                registry_->SetSimState(c, target_sim);
            }
        }
        pending_unloads_.erase(c);  // player re-entered; cancel deferred unload
    }

    // Visual exits need renderer removal even when the chunk stays registered
    // as a mesh-only halo. Registry teardown still follows the separate grace
    // queue below.
    for (const auto& c : visual_envelope_) {
        if (!new_visual_envelope.count(c)) unloaded_chunks_.push_back(c);
    }

    // Exits: in the old envelope_ but not in new_envelope. Queue them for
    // graceful unload. This catches exits even for chunks still kLoading
    // (which a registry ready-snapshot scan would miss -> orphan chunks).
    for (const auto& c : envelope_) {
        if (new_envelope.count(c)) continue;  // still inside
        if (!pending_unloads_.count(c)) {     // don't reset an existing timer
            pending_unloads_[c] = now;
        }
    }

    visual_envelope_ = std::move(new_visual_envelope);
    envelope_ = std::move(new_envelope);
    envelope_cam_chunk_ = cam_chunk;
    load_requests_ = std::move(new_load_requests);
    DispatchLoads();
}

void ChunkStreamer::FlushGraceQueue() {
    if (!registry_ || pending_unloads_.empty()) return;
    auto now = std::chrono::steady_clock::now();
    auto grace = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(config_.unload_grace_seconds));
    for (auto it = pending_unloads_.begin(); it != pending_unloads_.end();) {
        if ((now - it->second) >= grace) {
            // Tear down meshing-side state before releasing the registry entry,
            // so the meshing context drops its TRef lease and cancels any
            // in-flight mesh task on this chunk.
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
