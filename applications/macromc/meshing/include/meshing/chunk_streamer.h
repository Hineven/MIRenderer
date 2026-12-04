/*
 * Created: 2026/06/17
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_MESHING_CHUNK_STREAMER_H
#define MACROMC_MESHING_CHUNK_STREAMER_H

#include <chrono>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "meshing/common.h"
#include "world/chunk_data.h"
#include "world/chunk_registry.h"
#include "world/shell_data.h"   // ChunkCoordHash
#include "world/types.h"
#include "core/refcounted.h"
#include "core/task.h"

MACROMC_MESHING_NAMESPACE_BEGIN

// =============================================================================
// ChunkStreamer — the streaming driver extracted out of MacroMCApp.
//
// Owns the S0-stage streaming logic per TICK_PACING §3.1 + CHUNK_REGISTRY_DESIGN
// §5: given a player chunk each tick, it keeps the ChunkRegistry's resident set
// in sync with a 3D envelope, drives graceful (grace-timed) unload of chunks
// that left the envelope, harvests finished async worldgen, and marks the dirty
// set for S2.
//
// The envelope is the UNION of two concentric regions (both anchored at the
// camera chunk, both clipped to the world height):
//   - Simulation region: XZ Chebyshev radius R (horizontal_sim_distance) plus
//     ONE halo ring (the mesher's single-ring neighbour requirement) whose
//     entries stay ChunkSim::kBorderline, and Y radius RY + one halo layer.
//   - Visual region: XZ Chebyshev radius RV at the simulation region's Y
//     extent, plus one mesh-only halo ring. Entries outside the simulation
//     halo are ChunkSim::kInactive. The outer ring is registered for neighbor
//     reads but is not meshed or uploaded to the renderer.
// Gameplay voxel lifetime and render visibility are therefore decoupled: a
// chunk leaving the simulation halo degrades to kInactive instead of unloading,
// and only leaves the registry once it exits the full union envelope.
//
// Design notes:
//   - Decoupled from the renderer. The caller computes cam_chunk from whatever
//     "player position" source it has (a fly camera, an entity, a test harness,
//     or a console command) and passes it to Tick(). This is the seam that lets
//     tests run the real streaming stack headless, and that lets a future
//     CommandRegistry command drive the world from a script.
//   - S2 mesh dispatch stays in the app: ChunkStreamer only *produces* the dirty
//     set (ConsumeDirtySet); the app decides how/when to RequestMesh. This
//     preserves the S0/S2 stage separation (registry stable before meshing).
//   - EventBus GC is NOT done here — it's an EventBus concern, not a streaming
//     concern; the app runs it in S0 after Tick().
//
// Threading contract:
//   - All methods are called ONLY from MacroMC's gameplay thread (main in
//     bypass mode). The registry and meshing context follow the same ownership;
//     the dirty set / envelope / pending_unloads are owned here as well.
// =============================================================================

// Forward declaration of ChunkMeshingContext avoids a heavy include here.
class ChunkMeshingContext;

class ChunkStreamer : public mi::RefCounted<> {
public:
    struct Config {
        // Simulation distances in world meters. They are converted to integer
        // chunk-layer radii; horizontal uses XZ Chebyshev distance, while Y is
        // an independent layer distance. Defaults: 4 XZ layers and 1 Y layer.
        int horizontal_sim_distance = 128;
        int vertical_sim_distance = 64;

        // Visual (render) distance in world meters, converted to an XZ
        // Chebyshev chunk radius. The envelope is the union of the simulation
        // region (plus its single halo ring) and this radius, sharing the
        // simulation region's Y extent: chunks between the simulation halo and
        // this radius load and mesh but stay ChunkSim::kInactive. Horizontal
        // only — vertical extent follows vertical_sim_distance. Default 512m
        // (16 layers), matching the TFC render band.
        int horizontal_visual_distance = 512;

        // Maximum worldgen tasks allowed in flight together. Remaining envelope
        // entries stay queued and are dispatched nearest-first by later Tick
        // calls, even when the camera does not move. The app caps mesh dispatch
        // separately so both producers retain headroom in the shared fixed
        // TaskGraph pool.
        size_t max_inflight_generations = 4096;

        // Grace period before a chunk that left the envelope is actually
        // unloaded. Prevents load/unload thrash when the player jitters across
        // a chunk border.
        double unload_grace_seconds = 10.0;

        // Shell category assigned to every requested load. Single-shell world
        // for now; multi-shell selection comes with the fracture feature.
        ShellCategory shell_category = ShellCategory::kTerrain;
    };

    static mi::TRef<ChunkStreamer> Create(Config config = {});

    // Wire the subsystems. Non-owning pointers; the caller must keep them alive
    // for the streamer's lifetime. The meshing context is optional; when null,
    // dirty-harvest still records neighbours as dirty (useful for tests that
    // only exercise registry behaviour), but unload won't UnregisterChunk.
    void SetRegistry(ChunkRegistry* registry);
    void SetMeshingContext(ChunkMeshingContext* meshing);

    // One streaming tick. cam_chunk is the player/camera's 3D chunk and
    // camera_position the matching world-space position, both computed by the
    // caller. Internally:
    //   1. UpdateEnvelope(cam_chunk) — only if cam_chunk changed since last tick.
    //      Issues leases / SetSimState for new entries, queues exits into
    //      pending_unloads_ (grace).
    //   2. FlushGraceQueue() — unloads chunks whose grace expired; their coords
    //      are recorded for ConsumeUnloadedChunks.
    //   3. DispatchLoads(camera_position) — starts budgeted loads nearest to the
    //      camera first, within max_inflight_generations, and re-keys the loads
    //      still queued once the camera moved by a chunk.
    //   4. registry_->Advance() — harvests finished worldgen; newly-ready chunks
    //      + their resident face neighbors are added to the dirty set.
    // The position-less overload places the camera at the chunk's centre.
    void Tick(ChunkCoord cam_chunk);
    void Tick(ChunkCoord cam_chunk, const glm::vec3& camera_position);

    // A block of a resident chunk changed. The gameplay thread edits chunks
    // in place. The chunk joins the dirty set, and so does a face neighbor on whose
    // shared face the block lies, because that neighbor culls faces against the
    // block. Same conditions as the worldgen harvest: in the envelope.
    void MarkBlockEdited(const glm::ivec3& block_world);

    // Drain and return the dirty set. Called by the app's S2 stage to decide
    // which chunks to RegisterChunk + RequestMesh. The set is cleared on read.
    std::unordered_set<ChunkCoord, ChunkCoordHash> ConsumeDirtySet();

    // Drain renderer host-removal events. A chunk is reported when it leaves
    // the visual envelope (including a transition into the mesh-only halo), or
    // when its registry grace unload completes. The app drops stale gameplay
    // results and queues DestroyChunkMeshCmd; registry lifetime remains governed
    // by the full envelope and grace queue. Duplicate events are harmless.
    std::vector<ChunkCoord> ConsumeUnloadedChunks();

    // --- Query surface (for tests + console introspection) ---
    size_t GetPendingUnloadCount() const { return pending_unloads_.size(); }
    size_t GetEnvelopeSize() const { return envelope_.size(); }
    size_t GetDirtySetSize() const { return dirty_set_.size(); }
    bool IsInEnvelope(ChunkCoord c) const { return envelope_.count(c) > 0; }
    // True for the outer mesh-only ring. The app registers these chunks for
    // neighbor reads and skips RequestMesh / renderer upload for them.
    bool IsMeshHalo(ChunkCoord c) const;
    bool IsPendingUnload(ChunkCoord c) const { return pending_unloads_.count(c) > 0; }
    bool IsDirty(ChunkCoord c) const { return dirty_set_.count(c) > 0; }

private:
    explicit ChunkStreamer(Config config);

    // Reconcile the envelope against cam_chunk (no-op if cam_chunk unchanged).
    void UpdateEnvelope(ChunkCoord cam_chunk);
    // Start queued loads up to the configured in-flight budget, nearest first.
    void DispatchLoads(const glm::vec3& camera_position);
    // Unload grace-expired chunks (cancels their meshing + drops the entry).
    void FlushGraceQueue();

    Config config_;
    ChunkRegistry* registry_ = nullptr;
    ChunkMeshingContext* meshing_ = nullptr;

    // Chunks currently inside the envelope (active + borderline). Authoritative
    // record of "what we asked the registry to load". Diffed tick-to-tick.
    std::unordered_set<ChunkCoord, ChunkCoordHash> envelope_;
    // Inner subset that may be meshed and uploaded. Leaving this subset emits
    // a renderer removal even while the chunk remains registered as mesh halo.
    std::unordered_set<ChunkCoord, ChunkCoordHash> visual_envelope_;
    // Last cam_chunk the envelope was built around. nullopt = not built yet.
    std::optional<ChunkCoord> envelope_cam_chunk_;
    // Camera residency lease per envelope coord, acquired on entry and released
    // on exit.
    std::unordered_map<ChunkCoord, ChunkLease, ChunkCoordHash> camera_leases_;
    // Chunks that left the envelope, awaiting grace-expired unload.
    std::unordered_map<ChunkCoord, std::chrono::steady_clock::time_point,
                       ChunkCoordHash> pending_unloads_;
    // Renderer removal events, including visual-to-halo transitions and
    // grace-expired registry unloads. Drained by ConsumeUnloadedChunks.
    std::vector<ChunkCoord> unloaded_chunks_;
    // Chunks needing (re-)mesh, drained by the app's S2.
    std::unordered_set<ChunkCoord, ChunkCoordHash> dirty_set_;
};

MACROMC_MESHING_NAMESPACE_END

#endif // MACROMC_MESHING_CHUNK_STREAMER_H
