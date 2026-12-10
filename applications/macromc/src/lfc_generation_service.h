/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_LFC_GENERATION_SERVICE_H
#define MACROMC_LFC_GENERATION_SERVICE_H

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>

#include "archive/archive.h"
#include "core/task.h"
#include "gigavoxel_bridge/gigavoxel_bridge.h"
#include "lod/lod.h"
#include "macromc/stream_work_queue.h"
#include "render_command.h"
#include "registry/block_registry.h"
#include "world/chunk_read_stage.h"
#include "world/chunk_registry.h"

MACROMC_NAMESPACE_BEGIN

// Samples a node directly at LOD scale into `out_data` (worker thread).
using ProvisionalChunkGeneratorFn = std::function<void(LodNodeKey, ChunkData *)>;

// Face masks of resident exact chunks, for the folds of the cross-LOD mesher.
// The gameplay thread computes them, right before it launches a unit that
// reads them, and drops the entry of a chunk that left. Workers only read. A
// unit that does not find the mask of a chunk it reads is given up and planned
// again: the fold does not guess, air would mesh faces that are not there.
struct ExactFaceCache {
    std::mutex mutex;
    std::unordered_map<ChunkCoord, LodBoundaryAirMask, ChunkCoordHash> entries;
};

// LoD Far Chunk (LFC) Generation Service. Gameplay-thread owner of LOD data for
// the renderer: it turns the renderer's node requests into final LOD nodes and
// publishes their host meshes back.
//
// Ordering principle (shared with chunk generation and chunk meshing through
// macromc/stream_work_queue.h): among everything that can run, the unit whose
// extent is nearest to the camera runs first. Work comes in two classes, and
// a unit of the higher class always precedes one of the lower class:
//   coverage    gives a node the renderer asked for its first publishable
//               data or mesh. A hole in the picture outranks any refinement,
//               however near.
//   refinement  final data for covered nodes and their subtrees, re-meshes.
//
// Work is split into units, and a unit is exactly one task:
//   Expand        materialize a node's children so they can be scheduled
//   Chunk         produce one L0 leaf (worldgen, or an exact chunk the registry
//                 already holds)
//   Reduce        build one LOD node from its children, one level only
//   Provisional   sample one node at LOD scale for immediate coarse coverage
//   Load          read one archived node
//   Mesh          greedy-mesh one node against its neighbours' boundary masks
// A Reduce is legal only once every child holds final data. A requested node
// without final data therefore gets Provisional coverage right away while its
// subtree is expanded nearest-first; the final node replaces the provisional
// one when its children complete.
//
// A node exists in the table while something needs it: the renderer requested
// it, it is a root seed, its parent waits for its final data, or a neighbour
// meshes against its boundary masks. The last need going away starts a grace
// period, after which the node and its data are dropped. Data of a child is
// released once its parent has been reduced.
//
// Threading: Tick and the notification entry points run on the gameplay thread
// only. Workers receive owning snapshots and never touch the node table. Nor
// do they read a resident chunk: that belongs to the gameplay thread, which
// edits it in place. A leaf that takes over a resident chunk works on a copy
// from ChunkReadStage, and the exact face masks a fold reads are put in the
// cache by the gameplay thread.
class LFCGenerationService : public mi::NonCopyable, public mi::NonMovable {
public:
    struct Config {
        ShellId shell = kInvalidShellId;
        ArchiveIdentity identity {};
        // Increase when the generator or registry identities change so their new
        // exact truth can supersede records written under the old identity.
        uint64_t content_revision = 1;
        // Copies resident chunks for the leaf that takes one over. Null makes
        // every leaf generate its chunk. The caller runs the stage's Publish.
        ChunkReadStage* chunk_reads = nullptr;
        // Generates L0 leaves outside the exact envelope. Null leaves final
        // nodes to exact chunks and archived data.
        const ChunkGeneratorFn* chunk_generator = nullptr;
        // Null disables provisional coverage.
        const ProvisionalChunkGeneratorFn* provisional_generator = nullptr;
        uint8_t root_level = 3;
        int32_t root_radius = 2;
        // Requested nodes above this level get provisional and archived data
        // only; their subtrees are not expanded. Final data for a coarse node
        // needs its whole subtree (8 leaves per level), which neither completes
        // in useful time nor fits the node budget.
        uint8_t max_final_level = 5;
        // A node that only the raster requests gets final data within this
        // distance of the camera and archived data and provisional coverage
        // beyond it, the same as the nodes above max_final_level: the raster
        // resolves far nodes to coarse leaves, and their subtrees are large.
        // A request by ray tracing earns final data at any distance.
        float raster_final_distance = 4000.0f;
        // Units in flight together, tasks and archive loads alike. Together with
        // the registry's in-flight budget this bounds the number of streaming
        // tasks whose priority may go stale.
        size_t max_outstanding_units = 4096;
        // Units planned but not yet admitted. The queue holds the nearest of
        // them; the rest waits in arrival order until room frees. A camera move
        // re-keys the queue, so with the outstanding budget this is the size
        // of the set whose priorities are kept current.
        size_t max_staged_units = 4096;
        // Nodes holding data. Units that add data pause at this size while
        // reductions, which release children, keep running.
        size_t max_retained_nodes = 131072;
        // Archive L0 leaves generated for LOD. Exact chunks of the envelope are
        // archived regardless, by the registry install path.
        bool save_lod_source_chunks = false;
        // Ticks an unneeded node keeps its data before it is dropped, so a
        // request that flickers does not regenerate.
        uint32_t retire_grace_ticks = 60;
    };

    LFCGenerationService() = default;
    ~LFCGenerationService();

    // The archive is the world save, owned by the application; the service
    // borrows it for exact/LOD persistence and drives its Advance() each tick.
    bool Initialize(Config config, ChunkArchive* archive, ChunkRegistry* registry,
                    BlockRegistry* block_registry, RenderCommandQueue* command_queue);
    // `camera` is the world-space position every unit is ordered against.
    void Tick(const glm::vec3& camera, std::span<const GigaVoxelLFCRequestEnvelope> requests);
    void Close();

    // Registry external-load hook. A leaf this service already holds completes
    // the load at once; otherwise the archive is asked, and a miss resumes
    // worldgen with the given priority.
    bool RequestExactLoad(ChunkCoord coord, ShellCategory category, mi::TaskPriority priority,
                          uint64_t load_generation);
    // Revision identifies the payload version. Install and grace-unload notifications
    // for the same ChunkData instance and revision share one Archive write.
    void SaveExact(ChunkCoord coord, mi::TRef<ChunkData> chunk, uint64_t revision);
    // An exact chunk changed by a block edit. It is written under a revision
    // above every revision stored for the coord: the content revision, the
    // revision of the archive record the chunk was loaded from, and the
    // revision of its last edit save in this session. The archive accepts a
    // payload only above the revision it has. Gameplay thread only.
    void SaveExactEdit(ChunkCoord coord, const mi::TRef<ChunkData>& chunk);
    // Exact-chunk residency deltas from the registry install/remove sinks. They
    // maintain the exact coverage the cross-LOD mesher reads. Gameplay thread only.
    void NotifyExactInstall(ChunkCoord coord, const mi::TRef<ChunkData>& chunk);
    void NotifyExactUnload(const ChunkCoord& coord);

    size_t GetNodeCount() const { return nodes_.size(); }
    size_t GetRetainedNodeCount() const { return retained_nodes_; }
    size_t GetOutstandingUnitCount() const { return units_outstanding_; }
    size_t GetQueuedUnitCount() const { return queue_.size(); }
    // Nodes with units waiting for room in queue_.
    size_t GetDeferredUnitCount() const { return deferred_count_; }
    size_t GetPendingCommandCount() const { return pending_commands_.size(); }
    uint64_t GetExactHitCount() const { return exact_hits_; }
    uint64_t GetExactMissCount() const { return exact_misses_; }
    uint64_t GetLodHitCount() const { return lod_hits_; }
    // L0 leaves and L1+ nodes that became final in this session.
    uint64_t GetGeneratedChunkCount() const { return generated_chunks_; }
    uint64_t GetGeneratedNodeCount() const { return generated_nodes_; }

    struct NodeDebugInfo {
        LodSourceKind source_kind {};
        uint64_t mesh_revision = 0;
        bool has_data = false;
        bool active = false;
        bool final_pending = false;
        // Scheduler state, for diagnosing a node that stays unresolved.
        bool published = false;      // a mesh of the current data was sent
        bool mesh_dirty = false;
        bool mesh_final = false;     // built from final data and settled contacts
        bool task_running = false;
        bool retiring = false;
        bool wants_mesh = false;
        bool masks_ready = false;     // every mesh direction has a mask source
        bool in_dirty = false;        // still waiting for its Plan call
        bool deferred = false;        // units wait for room in the queue
        uint32_t data_stamp = 0;
        uint32_t uploaded_data_stamp = 0;
        uint32_t mesh_data_stamp = 0;
        uint8_t queued = 0;          // Unit bits still waiting for admission
        uint8_t contact_dirty = 0;   // directions whose contact may have changed
        uint8_t mesh_pins = 0;       // directions waiting on a neighbour's mask
    };
    // Refreshes the node snapshot on the next tick. Building it walks every
    // requested node, so it is made on request, not per tick.
    void RequestNodeDebugInfo() {
        debug_node_info_pending_.store(true, std::memory_order_release);
    }
    // Thread-safe snapshot of the nodes the renderer requested or that are
    // seeded roots, as of the last requested refresh.
    std::optional<NodeDebugInfo> GetNodeDebugInfo(LodNodeKey key) const;

private:
    enum class Unit : uint8_t {
        kExpand = 0,
        kChunk,
        kReduce,
        kProvisional,
        kLoad,
        kMesh,
        kCount,
    };
    static constexpr uint8_t UnitBit(Unit unit) { return static_cast<uint8_t>(1u << static_cast<uint32_t>(unit)); }

    struct UnitRef {
        LodNodeKey key {};
        Unit unit = Unit::kExpand;
        StreamKey bias = 0;
    };

    struct Node {
        LodNodeKey key {};
        StreamExtent extent {};

        // Why the node exists. None of them set starts the retire grace.
        bool requested = false;       // renderer reasons != 0
        bool seeded = false;          // root seed around the camera
        bool parent_needs = false;    // a materialized parent waits for final data
        uint32_t mesh_users = 0;      // neighbours meshing against this node's masks

        mi::GigaVoxelLFCRequest request {};
        // Set by Plan: the renderer's request is served by a resident exact
        // chunk (see IsShadowedByExact), so nothing is published for it.
        bool shadowed = false;
        // The request earns final data through its raster reason alone, so the
        // camera distance decides (RequestsFinal). Held by distance_gated_.
        bool distance_gated = false;
        // RequestsFinal at the node's last plan.
        bool final_earned = false;
        // Steady-clock time of the request that still awaits final data, 0 when
        // none does. Drives the lfc.final_latency timers.
        uint64_t final_wait_start_ns = 0;

        // Dependency progress of interior nodes.
        bool expanded = false;
        uint8_t missing_children = 0;
        bool counted_missing = false;  // parent.missing_children includes this node

        LodNodeData data;              // data.chunk is null while the node has none
        // Mirrors whether `data` is final, for the per-level counters.
        bool final_data = false;
        // Bumped whenever `data` is replaced. A mesh belongs to the data it was
        // built from; the revision does not change when only contacts do.
        uint32_t data_stamp = 0;
        // Highest mesh revision sent to the renderer for this node, and the
        // tick it was sent in: one emission per node per tick.
        uint64_t published_mesh_revision = 0;
        uint64_t published_tick = UINT64_MAX;
        bool load_tried = false;       // the archive was asked once for this node

        // One queued entry per unit type, one running task per node.
        uint8_t queued = 0;
        // Unit types the queue had no room for, one bit each. Planning queues
        // nothing of such a type until the node leaves the deferred buckets.
        uint8_t deferred = 0;
        mi::TaskRef task;
        StreamKey task_key = 0;
        StreamKey task_bias = 0;
        bool load_pending = false;

        // Mesh. A mesh is built from the node's data and six contact masks,
        // one per direction (see Contact). Both are remembered with it, so a
        // later change is compared against what the mesh was built with.
        // The node's data changed since a mesh last started, or none did.
        bool mesh_dirty = false;
        // Directions whose contact may have changed since a mesh last started.
        uint8_t contact_dirty = 0;
        // The current mesh was built from final data, reading per direction
        // the neighbour's ground truth wherever final data was still to come.
        bool mesh_final = false;
        // Contact masks of the current mesh; face d holds direction d's.
        std::unique_ptr<LodBoundaryAirMask> contact_masks;
        // Directions whose remembered mask is ground truth.
        uint8_t contact_truth = 0;
        // Queued in coverage_dirty_: an exact chunk on a face this node meshes
        // against changed. Evaluated at a low rate to coalesce load bursts.
        bool coverage_dirty = false;
        uint8_t mesh_pins = 0;         // directions whose neighbour was acquired as a mask source
        mi::GigaVoxelHostMesh mesh;
        uint32_t mesh_data_stamp = 0;
        uint64_t mesh_contact_fingerprint = 0;
        uint64_t mesh_hash = 0;
        // What was last sent to the renderer, to skip identical re-uploads.
        uint32_t uploaded_data_stamp = 0;
        uint64_t uploaded_contact_fingerprint = 0;
        uint64_t uploaded_source_fingerprint = 0;
        uint64_t uploaded_mesh_hash = 0;
        uint32_t uploaded_child_mask = 0;

        // Retire bookkeeping.
        bool retiring = false;
        uint64_t retire_tick = 0;
        bool in_dirty = false;
        // Listed in watched_ (requested or seeded), for the debug snapshot.
        bool watched = false;
    };

    struct PendingExactLoad {
        ChunkCoord coord {};
        mi::TaskPriority priority = mi::TaskPriorities::kNormal;
        uint64_t load_generation = 0;
    };

    struct SaveItem {
        LodNodeData node {};
        uint64_t exact_revision = 0;
        bool exact = false;
    };

    struct WorkResult {
        LodNodeKey key {};
        Unit unit = Unit::kChunk;
        LodNodeData data {};
        mi::GigaVoxelHostMesh mesh {};
        // Contact masks the mesh was built with, their hash, and the
        // directions among them that are ground truth.
        LodBoundaryAirMask contact_masks {};
        uint64_t contact_fingerprint = 0;
        uint8_t contact_truth = 0;
        // Data stamp a mesh was built from.
        uint32_t data_stamp = 0;
        uint64_t mesh_hash = 0;
        // Children a mesh can show, selected from the contacts it was built
        // with (LodSimplifier::SelectMeshChildren). A mesh result carries it.
        uint32_t child_mask = 0;
        // The mesh is the node's final one (see Node::mesh_final).
        bool final_mesh = false;
        bool leaf_from_registry = false;
        // The unit built nothing: an exact chunk a contact reads had left
        // since the launch. The gameplay thread plans the unit again.
        bool retry = false;
    };

    struct WorkResultQueue {
        std::mutex mutex;
        std::vector<std::unique_ptr<WorkResult>> results;
    };

    using NodeTable = std::unordered_map<LodNodeKey, Node, LodNodeKeyHash>;
    using NodeTableIterator = NodeTable::iterator;

    // --- Node table ---
    Node& Materialize(LodNodeKey key);
    bool IsFinal(const Node& node) const;
    // Every input change between two ticks shares the next counter value.
    // CommitMeshRevision() moves the counter once, at the end of the tick.
    uint64_t NextMeshRevision();
    void CommitMeshRevision();
    // The leaf's meshing-input revision: its last edit, or the revision it came
    // back from the archive with, or the base revision for untouched worldgen.
    uint64_t LeafMeshRevision(ChunkCoord coord) const;
    bool WantsMesh(const Node& node) const;
    // The request of the node earns it final data (Plan lists the other
    // sources of final data).
    bool RequestsFinal(const Node& node) const;
    bool IsShadowedByExact(const Node& node) const;
    void MarkDirty(Node& node);
    // The two ways node.data changes. Both keep the retained and per-level
    // counters and mark the node's mesh stale.
    bool SetNodeData(Node& node, LodNodeData data);
    void ClearNodeData(Node& node);
    // Decides which units a node needs now and queues the missing ones.
    void Plan(Node& node);
    void Queue(Node& node, Unit unit);
    // A unit the queue had no room for. The node is planned again from the
    // deferred buckets once room frees.
    void Defer(Node& node, Unit unit, uint32_t bucket);
    // Returns the node's deferred units to planning.
    void WakeDeferred(Node& node);
    // Moves the deferred units into the bands of the queue's current camera.
    void RebandDeferred();
    // Ordering class of a unit of this node (see kStreamKeyRange).
    static StreamKey UnitBias(const Node& node, Unit unit);
    void RefillStaged();
    // Ordering class and distance band of a unit key; see deferred_buckets_.
    static uint32_t DeferredBucket(StreamKey key, StreamKey bias);
    void Expand(Node& node);
    // Acquires the contact sources a mesh still lacks: a direction without any
    // source asks its neighbour for data. True once every direction has a
    // source of some kind (see DescribeContact).
    bool EnsureMeshMasks(Node& node);
    // True once every child of `region` on its face `face` holds final data.
    // The children of a face count only as a whole.
    bool FaceChildrenFinal(LodNodeKey region, uint32_t face) const;
    bool MasksReady(const Node& node) const;
    void ReleaseMeshPins(Node& node);
    void Retire(Node& node);
    void SetRequested(Node& node, bool requested);
    void Drop(NodeTableIterator it);
    void ExpireRetiring();

    // --- Completion paths ---
    void InstallFinal(Node& node, LodNodeData data);
    // A node's data changed: advance its parent, invalidate the meshes that
    // read its boundary masks.
    void OnDataChanged(Node& node, bool masks_changed);
    void ReleaseChildren(Node& node);
    void MarkFaceCoverageDirty(LodNodeKey region, uint32_t face);
    void FlushCoverageDirty();

    // --- Units ---
    void Admit();
    void Fire(Node& node, StreamKey key, std::function<void()> body);
    // Drops the nodes whose task finished from running_. With a camera, the
    // priorities of the tasks still running follow it.
    void CompactRunning(const glm::vec3* camera);
    // `resident_copy` is the leaf's copy of a resident exact chunk, or null
    // to generate the chunk.
    void LaunchChunk(Node& node, StreamKey key, mi::TRef<ChunkData> resident_copy);
    void LaunchReduce(Node& node, StreamKey key);
    void LaunchProvisional(Node& node, StreamKey key);
    void LaunchMesh(Node& node, StreamKey key);
    void HarvestWork();

    // --- Requests, seeds, publication ---
    void UpdateSeeds(const glm::vec3& camera);
    void MergeRequest(const GigaVoxelLFCRequestEnvelope& envelope);
    bool Publish(Node& node);
    // Refreshes the topology the renderer holds of a node whose payload it
    // already has, or asks for the payload through the normal path.
    void FlushCommands();

    // --- Archive ---
    void HarvestArchive();
    void DispatchPending();
    void QueueSave(LodNodeData node, bool exact, uint64_t exact_revision = 0);

    // --- Exact coverage ---
    void RefreshExactCoverage();
    void UpdateExactCoverage(const ChunkCoord& coord, int delta);
    bool HasReadyExactFaceCoverage(LodNodeKey region, uint32_t direction) const;
    // Makes sure the cache holds its face masks of every exact chunk on face
    // `direction` of `region`. False when a chunk of the face is not resident,
    // or the tick's mask budget ran out before all of them; the unit that
    // reads the face then waits and is launched on a tick when they are.
    bool EnsureExactFaceMasks(LodNodeKey region, uint32_t direction);
    // Replaces the cached masks of a resident exact chunk with those of its
    // current content, after an edit.
    void RefreshExactChunkMasks(const ChunkCoord& coord);

    // --- Contacts ---
    // Where a mesh reads the contact of one direction. Ground truth is the
    // final data of the same-level neighbour, of that neighbour's children on
    // the shared face, or the exact chunks covering the face. The three give
    // the same mask: a parent's face mask is the fold of its children's. The
    // neighbour's provisional data stands in until one of them exists.
    enum class Contact : uint8_t {
        kNone,
        kProvisional,
        kNeighbour,
        kChildren,
        kExact,
    };
    static bool IsGroundTruth(Contact contact) { return contact >= Contact::kNeighbour; }
    // The best source of `node`'s contact in `direction`. `pending` reports
    // that the neighbour is going to get final data, so ground truth for the
    // direction is still to come.
    Contact DescribeContact(const Node& node, uint32_t direction, bool* pending = nullptr) const;
    // True when every direction has ground truth, or no final data is coming
    // for the neighbour: a final mesh built now needs no other input.
    bool FinalContactsReady(const Node& node) const;
    // Final data of `node` itself is on its way.
    bool OwnFinalPending(const Node& node) const;
    // The mask a mesh reads for `direction`, laid out on face `direction` of
    // `out`. False for a source whose mask is block-level work (kExact).
    bool ReadContact(const Node& node, uint32_t direction, Contact contact,
                     LodBoundaryAirMask& out) const;
    // Reads the contact of every direction a mesh of `node` touches: its
    // kind, the data of the neighbour or of the children on the shared face,
    // and returns the directions whose contact is ground truth. Exact chunks
    // are left to the task, which folds their cached masks (BuildContactMasks).
    uint8_t GatherContacts(const Node& node, std::array<Contact, 6>& contacts,
                           std::array<std::vector<LodNodeData>, 6>& sources) const;
    // Makes sure the cache holds the masks of every exact face these contacts
    // read, on the gameplay thread, before the unit that reads them is
    // launched. False when the tick's mask budget ran out (see
    // EnsureExactFaceMasks).
    bool EnsureContactMasks(LodNodeKey key, const std::array<Contact, 6>& contacts);
    // Face d of the result holds the contact of direction d of `node_key`:
    // the mask of the neighbour in that direction, on its face toward the
    // node, where a source existed. Each contact also enters `neighbours` as
    // a node of the neighbour's key that carries that one mask, for the mesher.
    // Nothing when the mask of an exact chunk a contact reads is not in the
    // cache: the unit is then given up (WorkResult::retry).
    static std::optional<LodBoundaryAirMask> BuildContactMasks(
        LodNodeKey node_key, const std::array<Contact, 6>& contacts,
        const std::array<std::vector<LodNodeData>, 6>& sources,
        ExactFaceCache& cache, std::vector<LodNodeData>& neighbours);
    // Decides whether the node needs a mesh now (see the definition).
    void PlanMesh(Node& node);
    // Examines the flagged directions against the masks the current mesh was
    // built with. True when one of them reads a different mask now.
    bool ContactsChanged(Node& node, uint8_t flagged);
    // Marks the node's contact in `directions` (bit per direction) as possibly
    // changed and queues the node for planning.
    void DirtyMesh(LodNodeKey key, uint8_t directions);
    // Marks every neighbour's contact toward `key`.
    void DirtyMeshNeighbours(LodNodeKey key);

    // --- Diagnostics ---
    void PublishNodeDebugInfo();
    void PublishProfiling();
    // Re-plans watched nodes whose pending mesh work no path re-planned.
    void ReplanStuckWatched();
    void RefreshKeys(const glm::vec3& camera);

    static LodNodeKey ToLodKey(mi::GigaVoxelLFCNodeKey key);
    static mi::GigaVoxelLFCNodeKey ToRendererKey(LodNodeKey key);
    static ArchiveLodKey ToArchiveKey(LodNodeKey key);

    Config config_ {};
    ChunkArchive* archive_ = nullptr;
    ChunkRegistry* registry_ = nullptr;
    BlockRegistry* block_registry_ = nullptr;
    RenderCommandQueue* command_queue_ = nullptr;
    bool initialized_ = false;
    bool closing_ = false;
    uint64_t tick_index_ = 0;
    uint64_t base_revision_ = 1;
    // The single source of mesh revisions. Persisted with the world archive.
    // 0 is reserved for provisional data, so the counter starts at the base
    // revision and only ever grows.
    uint64_t mesh_revision_counter_ = 0;
    // Every change between two ticks shares the next value; the counter moves
    // once at the end of the tick.
    bool mesh_revision_used_ = false;
    uint32_t next_data_stamp_ = 1;
    glm::vec3 camera_ {0.0f};
    glm::vec3 last_key_camera_ {0.0f};
    bool has_key_camera_ = false;

    uint64_t exact_hits_ = 0;
    uint64_t exact_misses_ = 0;
    uint64_t lod_hits_ = 0;
    uint64_t generated_chunks_ = 0;
    uint64_t generated_nodes_ = 0;

    NodeTable nodes_;
    size_t retained_nodes_ = 0;
    // Per level: nodes carrying final / provisional data, and nodes the
    // renderer currently requests. Maintained on every state change so the
    // per-tick gauges need no table scan.
    std::array<uint32_t, kLodMaxLevel + 1> final_by_level_ {};
    std::array<uint32_t, kLodMaxLevel + 1> provisional_by_level_ {};
    std::array<uint32_t, kLodMaxLevel + 1> requested_by_level_ {};
    size_t units_outstanding_ = 0;
    StreamWorkQueue<UnitRef> queue_;
    // Deferred units, one bucket per ordering class (coverage, refinement) and
    // distance band. Refill hands room to the nearest band first, so a unit
    // waits behind nearer work only. A node sits in every bucket one of its
    // units was deferred to; an entry counts while its node has deferred
    // units.
    static constexpr uint32_t kDeferredBucketsPerClass = 32;
    std::array<std::deque<LodNodeKey>, 2 * kDeferredBucketsPerClass> deferred_buckets_;
    uint64_t deferred_bucket_mask_ = 0;   // non-empty buckets, nearest first
    size_t deferred_count_ = 0;
    std::vector<std::pair<LodNodeKey, uint8_t>> reband_scratch_;
    std::vector<LodNodeKey> dirty_;
    std::vector<LodNodeKey> running_;
    std::deque<LodNodeKey> retiring_;
    std::vector<LodNodeKey> coverage_dirty_;
    // Results taken off the worker queue but not integrated yet; drained
    // under the per-tick harvest budget.
    std::vector<std::unique_ptr<WorkResult>> harvest_backlog_;
    // Requested and seeded nodes, the set the debug snapshot reports. Entries
    // can outlive the flag; the snapshot skips those.
    std::vector<LodNodeKey> watched_;
    // Nodes whose request is distance-gated (see Node::distance_gated), walked
    // when the camera moves.
    std::unordered_set<LodNodeKey, LodNodeKeyHash> distance_gated_;
    std::vector<LodNodeKey> seed_keys_;
    // Final nodes this session produced and archived. A node needed again is
    // reloaded instead of regenerated. Bounded; cleared when full.
    std::unordered_map<LodNodeKey, uint64_t, LodNodeKeyHash> known_final_;

    std::shared_ptr<WorkResultQueue> work_results_ = std::make_shared<WorkResultQueue>();
    std::unordered_map<uint64_t, LodNodeKey> lod_loads_;
    std::unordered_map<uint64_t, PendingExactLoad> exact_loads_;
    // Registry loads waiting for a leaf this service is generating.
    std::unordered_map<ChunkCoord, uint64_t, ChunkCoordHash> pending_external_loads_;
    std::unordered_set<ChunkCoord, ChunkCoordHash> archive_exact_installs_;
    std::unordered_map<ChunkCoord, std::pair<const ChunkData*, uint64_t>, ChunkCoordHash> exact_save_records_;
    // The revision of the archive record an exact chunk was loaded from, and
    // the revision of its last edit save in this session. Both are empty for a
    // chunk that was generated here.
    std::unordered_map<ChunkCoord, uint64_t, ChunkCoordHash> exact_archived_revisions_;
    std::unordered_map<ChunkCoord, uint64_t, ChunkCoordHash> exact_edit_revisions_;

    // --- Exact coverage for the cross-LOD mesher ---
    // Resident exact chunks, with the object and content version the service
    // last saw. The units read copies (Config::chunk_reads); this tells a
    // resident chunk from one that has to be generated, and an edited chunk
    // from an unchanged one.
    struct ExactRecord {
        const ChunkData* chunk = nullptr;
        uint64_t version = 0;
    };
    std::unordered_map<ChunkCoord, ExactRecord, ChunkCoordHash> installed_;
    std::vector<std::pair<ChunkCoord, ExactRecord>> exact_pending_installs_;
    std::vector<ChunkCoord> exact_pending_removals_;
    // Per region (any level): number of resident exact chunks on each face. A
    // face is fully covered when its count reaches the face's chunk count.
    std::unordered_map<LodNodeKey, std::array<uint32_t, 6>, LodNodeKeyHash> exact_face_counts_;
    std::shared_ptr<ExactFaceCache> exact_face_cache_ = std::make_shared<ExactFaceCache>();
    // Face masks computed in the current tick, against kFaceMaskBudget.
    uint32_t face_masks_this_tick_ = 0;
    ChunkReadStage* chunk_reads_ = nullptr;

    std::deque<SaveItem> pending_saves_;
    std::unordered_map<uint64_t, SaveItem> inflight_saves_;
    std::deque<RenderCommand> pending_commands_;
    mutable std::mutex debug_node_info_mutex_;
    std::unordered_map<LodNodeKey, NodeDebugInfo, LodNodeKeyHash> debug_node_info_;
    std::atomic<bool> debug_node_info_pending_ = false;
};

MACROMC_NAMESPACE_END

#endif // MACROMC_LFC_GENERATION_SERVICE_H
