/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_LFC_GENERATION_SERVICE_H
#define MACROMC_LFC_GENERATION_SERVICE_H

#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "archive/archive.h"
#include "core/task.h"
#include "gigavoxel_bridge/gigavoxel_bridge.h"
#include "lod/lod.h"
#include "render_command.h"
#include "registry/block_registry.h"
#include "world/chunk_registry.h"

MACROMC_NAMESPACE_BEGIN

// Gameplay-owner of Archive lookups, background LOD generation and render
// publication. Workers capture only immutable generator/registry inputs.
class LFCGenerationService : public mi::NonCopyable, public mi::NonMovable {
public:
    struct Config {
        std::filesystem::path database_path;
        ShellId shell = kInvalidShellId;
        ArchiveIdentity identity {};
        // Increase when generator or registry identities change so their new
        // exact truth can supersede records written under the old identity.
        uint64_t content_revision = 1;
        uint32_t max_inflight_jobs = 2;
        size_t max_queued_inactive_jobs = 1024;
        size_t max_cached_nodes = 512;
        uint64_t eviction_grace_ticks = 600;
        uint8_t root_level = 3;
        int32_t root_radius = 2;
    };

    LFCGenerationService() = default;
    ~LFCGenerationService();

    bool Initialize(Config config, ChunkRegistry * registry, ChunkGeneratorFn * generator,
                    BlockRegistry * block_registry, RenderCommandQueue * command_queue);
    void Tick(ChunkCoord camera_chunk, std::span<const GigaVoxelLFCRequestEnvelope> requests);
    void Close();

    bool RequestExactLoad(ChunkCoord coord, ShellCategory category, mi::TaskPriority priority,
                          uint64_t load_generation);
    void SaveExact(ChunkCoord coord, mi::TRef<ChunkData> chunk, uint64_t revision);

    size_t GetInflightJobCount() const { return jobs_.size(); }
    size_t GetCachedNodeCount() const { return nodes_.size(); }
    size_t GetPendingCommandCount() const { return pending_commands_.size(); }
    uint64_t GetExactHitCount() const { return exact_hits_; }
    uint64_t GetExactMissCount() const { return exact_misses_; }
    uint64_t GetLodHitCount() const { return lod_hits_; }
    uint64_t GetGeneratedNodeCount() const { return generated_nodes_; }

private:
    struct NodeState {
        LodNodeData data {};
        mi::GigaVoxelHostMesh mesh {};
        mi::GigaVoxelLFCRequest request {};
        uint64_t last_used = 0;
        uint64_t mesh_revision = 0;
        uint64_t mesh_neighbor_fingerprint = 0;
        uint64_t queued_upload_revision = 0;
        uint64_t queued_upload_neighbor_fingerprint = 0;
        bool active = false;
        bool renderer_known = false;
        bool load_pending = false;
        bool job_pending = false;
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
        LodNodeData node {};
        mi::GigaVoxelHostMesh mesh {};
        uint64_t neighbor_fingerprint = 0;
        std::vector<LodNodeData> artifacts;
    };

    struct WorkResultQueue {
        std::mutex mutex;
        std::vector<std::unique_ptr<WorkResult>> results;
    };

    void SeedRoots(ChunkCoord camera_chunk);
    void MergeRequest(const GigaVoxelLFCRequestEnvelope & envelope);
    void QueueRegistration(const LodNodeData & node);
    void QueueRegistration(LodNodeKey key, uint64_t minimum_revision);
    void QueueUpload(NodeState & state);
    void StartLodLoad(LodNodeKey key);
    void LaunchJob(LodNodeKey key, std::optional<LodNodeData> archived);
    void HarvestArchive();
    void HarvestWork();
    void DispatchPending();
    void FlushCommands();
    void QueueSave(LodNodeData node, bool exact, uint64_t exact_revision = 0);
    std::vector<LodNodeData> CollectMeshNeighbors(LodNodeKey key) const;
    bool EnsureMeshNeighbors(LodNodeKey key);
    bool HasRasterDescendant(LodNodeKey key) const;
    bool HasRasterAncestor(LodNodeKey key) const;
    bool IsRegionServedAtDifferentLod(LodNodeKey key) const;
    void RefreshExactCoverage();
    uint64_t GetMeshNeighborFingerprint(LodNodeKey key) const;
    bool NeedsRemesh(const NodeState & state) const;
    void RemeshNeighbors(LodNodeKey key);
    void PrepareActiveJobs();
    void EvictCache();
    void CancelAndWaitAll();

    static LodNodeKey ToLodKey(mi::GigaVoxelLFCNodeKey key);
    static mi::GigaVoxelLFCNodeKey ToRendererKey(LodNodeKey key);
    static ArchiveLodKey ToArchiveKey(LodNodeKey key);

    Config config_ {};
    ChunkRegistry * registry_ = nullptr;
    ChunkGeneratorFn * generator_ = nullptr;
    BlockRegistry * block_registry_ = nullptr;
    RenderCommandQueue * command_queue_ = nullptr;
    ChunkArchive archive_;
    bool initialized_ = false;
    bool closing_ = false;
    uint64_t tick_index_ = 0;
    uint64_t exact_hits_ = 0;
    uint64_t exact_misses_ = 0;
    uint64_t lod_hits_ = 0;
    uint64_t generated_nodes_ = 0;

    std::unordered_map<LodNodeKey, NodeState, LodNodeKeyHash> nodes_;
    std::unordered_map<uint64_t, LodNodeKey> lod_loads_;
    std::unordered_map<uint64_t, PendingExactLoad> exact_loads_;
    std::unordered_set<ChunkCoord, ChunkCoordHash> archive_exact_installs_;
    std::unordered_set<LodNodeKey, LodNodeKeyHash> exact_covered_regions_;
    std::unordered_map<LodNodeKey, mi::TaskGroupRef, LodNodeKeyHash> jobs_;
    std::shared_ptr<WorkResultQueue> work_results_ = std::make_shared<WorkResultQueue>();
    std::deque<LodNodeKey> pending_lod_loads_;
    std::deque<std::pair<LodNodeKey, std::optional<LodNodeData>>> pending_jobs_;
    std::deque<SaveItem> pending_saves_;
    std::unordered_map<uint64_t, SaveItem> inflight_saves_;
    std::deque<RenderCommand> pending_commands_;
};

MACROMC_NAMESPACE_END

#endif // MACROMC_LFC_GENERATION_SERVICE_H
