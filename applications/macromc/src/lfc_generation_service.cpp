/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "lfc_generation_service.h"

#include <algorithm>
#include <cmath>
#include <thread>
#include <utility>

#include <xxhash.h>

#include "core/infra.h"
#include "world/chunk_codec.h"

MACROMC_NAMESPACE_BEGIN

namespace {

constexpr std::array<glm::ivec3, 6> kNeighborDirections {{
    {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}
}};

LodNodeKey GetNeighborKey(LodNodeKey key, uint32_t direction) {
    const int32_t horizontal_step = static_cast<int32_t>(LodHierarchy::GetLevelScale(key.level));
    const int32_t vertical_step = static_cast<int32_t>(LodHierarchy::GetLevelScale(
        std::min(key.level, kLodFullHeightLevel)));
    const auto offset = kNeighborDirections[direction];
    key.base_leaf_coord.x += offset.x * horizontal_step;
    key.base_leaf_coord.y += offset.y * vertical_step;
    key.base_leaf_coord.z += offset.z * horizontal_step;
    return key;
}

mi::GigaVoxelHostMesh MakeHostMesh(const LodNodeData & node,
    std::span<const LodNodeData> neighbors, const BlockRegistry & registry) {
    LodMesher mesher(registry);
    auto mesh = std::make_shared<VoxelMeshJobResult>(mesher.Mesh(node, neighbors));
    auto flat = FlattenLFCMesh(mesh);
    mi::GigaVoxelHostMesh result;
    result.subchunk_vertex_offsets = std::move(flat.subchunk_vertex_offsets);
    result.subchunk_index_offsets = std::move(flat.subchunk_index_offsets);
    result.subchunk_metadata = std::move(flat.subchunk_metadata);
    result.vertices = std::move(flat.vertices);
    result.indices = std::move(flat.indices);
    result.triangle_materials = std::move(flat.triangle_materials);
    return result;
}

LodNodeData BuildGeneratedNode(LodNodeKey key, const ChunkGeneratorFn & generator,
    const mi::CancellationTokenRef & token, uint64_t base_revision,
    std::vector<LodNodeData> & artifacts) {
    if (token->IsCancelled()) return {};
    if (key.level == 0) {
        LodNodeData leaf;
        leaf.key = key;
        leaf.chunk = mi::Create<ChunkData>(key.base_leaf_coord);
        generator(key.base_leaf_coord, leaf.chunk.Raw());
        leaf.source_kind = LodSourceKind::kChunkDerived;
        leaf.source_revision = std::max<uint64_t>(base_revision, 1);
        leaf.source_fingerprint = ComputeChunkPayloadHash(EncodeChunk(*leaf.chunk));
        artifacts.push_back(leaf);
        return leaf;
    }

    std::vector<LodNodeData> children;
    children.reserve(8);
    const uint32_t child_count = key.level > kLodFullHeightLevel ? 4 : 8;
    for (uint32_t child = 0; child < 8 && children.size() < child_count; ++child) {
        if (key.level > kLodFullHeightLevel && (child & 2u) != 0) continue;
        children.push_back(BuildGeneratedNode(
            LodHierarchy::GetChildKey(key, child), generator, token, base_revision, artifacts));
        if (token->IsCancelled()) return {};
    }
    auto parent = LodSimplifier::BuildParent(key, children);
    artifacts.push_back(parent);
    return parent;
}

} // namespace

LFCGenerationService::~LFCGenerationService() {
    Close();
}

bool LFCGenerationService::Initialize(Config config, ChunkRegistry * registry,
    ChunkGeneratorFn * generator, BlockRegistry * block_registry, RenderCommandQueue * command_queue) {
    if (initialized_ || !registry || !generator || !*generator || !block_registry
        || !command_queue || config.shell == kInvalidShellId) return false;
    config_ = std::move(config);
    registry_ = registry;
    generator_ = generator;
    block_registry_ = block_registry;
    command_queue_ = command_queue;
    const auto status = archive_.Open(config_.database_path);
    if (status != ArchiveStatus::kOk) {
        MI_LOG(mi::MIInfraLogType::kError, "MacroMC archive open failed: {}", archive_.GetLastError());
        return false;
    }
    initialized_ = true;
    return true;
}

LodNodeKey LFCGenerationService::ToLodKey(mi::GigaVoxelLFCNodeKey key) {
    return {{key.base_leaf_coord.x, key.base_leaf_coord.y, key.base_leaf_coord.z}, key.level};
}

mi::GigaVoxelLFCNodeKey LFCGenerationService::ToRendererKey(LodNodeKey key) {
    return {{key.base_leaf_coord.x, key.base_leaf_coord.y, key.base_leaf_coord.z}, key.level};
}

ArchiveLodKey LFCGenerationService::ToArchiveKey(LodNodeKey key) {
    return {key.base_leaf_coord.x, key.base_leaf_coord.y, key.base_leaf_coord.z, key.level};
}

void LFCGenerationService::QueueRegistration(LodNodeKey key, uint64_t minimum_revision) {
    RegisterLFCNodeCmd cmd;
    cmd.shell = config_.shell;
    cmd.key = ToRendererKey(key);
    cmd.desc.child_mask = key.level == 0 ? 0 : (key.level > kLodFullHeightLevel ? 0x33u : 0xFFu);
    cmd.desc.source_revision = std::max({minimum_revision, config_.content_revision, uint64_t{1}});
    cmd.desc.non_empty = true;
    pending_commands_.emplace_back(std::move(cmd));
}

void LFCGenerationService::QueueRegistration(const LodNodeData & node) {
    RegisterLFCNodeCmd cmd;
    cmd.shell = config_.shell;
    cmd.key = ToRendererKey(node.key);
    cmd.desc.child_mask = node.child_mask;
    cmd.desc.source_kind = static_cast<mi::GigaVoxelLFCSourceKind>(node.source_kind);
    cmd.desc.source_revision = node.source_revision;
    cmd.desc.source_fingerprint = node.source_fingerprint;
    cmd.desc.non_empty = !node.IsEmpty();
    pending_commands_.emplace_back(std::move(cmd));
}

bool LFCGenerationService::HasRasterDescendant(LodNodeKey key) const {
    if (key.level == 0) return false;
    for (uint32_t child = 0; child < 8; ++child) {
        if (key.level > kLodFullHeightLevel && (child & 2u) != 0) continue;
        const auto child_key = LodHierarchy::GetChildKey(key, child);
        const auto it = nodes_.find(child_key);
        const bool raster_active = it != nodes_.end()
            && (it->second.request.reason_mask.flags
                & static_cast<uint32_t>(mi::GigaVoxelLFCRequestReasonFlagBits::kRaster)) != 0;
        if (raster_active || HasRasterDescendant(child_key)) return true;
    }
    return false;
}

bool LFCGenerationService::HasRasterAncestor(LodNodeKey key) const {
    while (key.level < config_.root_level) {
        key = LodHierarchy::GetParentKey(key);
        const auto it = nodes_.find(key);
        if (it != nodes_.end()
            && (it->second.request.reason_mask.flags
                & static_cast<uint32_t>(mi::GigaVoxelLFCRequestReasonFlagBits::kRaster)) != 0) {
            return true;
        }
    }
    return false;
}

bool LFCGenerationService::IsRegionServedAtDifferentLod(LodNodeKey key) const {
    // A folded same-level mip does not describe the surface rendered by an
    // exact chunk or by a finer / coarser LOD across the seam.
    return exact_covered_regions_.contains(key)
        || HasRasterDescendant(key) || HasRasterAncestor(key);
}

void LFCGenerationService::RefreshExactCoverage() {
    exact_covered_regions_.clear();
    if (!registry_) return;
    const auto ready = registry_->GetReadySnapshot();
    for (const auto & [coord, chunk] : ready.chunks) {
        LodNodeKey key {coord, 0};
        while (true) {
            exact_covered_regions_.insert(key);
            if (key.level >= config_.root_level) break;
            key = LodHierarchy::GetParentKey(key);
        }
    }
}

std::vector<LodNodeData> LFCGenerationService::CollectMeshNeighbors(LodNodeKey key) const {
    std::vector<LodNodeData> neighbors;
    neighbors.reserve(6);
    for (uint32_t direction = 0; direction < 6; ++direction) {
        const auto neighbor_key = GetNeighborKey(key, direction);
        if (IsRegionServedAtDifferentLod(neighbor_key)) continue;
        const auto it = nodes_.find(neighbor_key);
        if (it != nodes_.end() && it->second.data.chunk) neighbors.push_back(it->second.data);
    }
    return neighbors;
}

bool LFCGenerationService::EnsureMeshNeighbors(LodNodeKey key) {
    bool ready = true;
    for (uint32_t direction = 0; direction < 6; ++direction) {
        const auto neighbor_key = GetNeighborKey(key, direction);
        if (IsRegionServedAtDifferentLod(neighbor_key)) continue;
        auto [it, inserted] = nodes_.try_emplace(neighbor_key);
        auto & state = it->second;
        if (inserted) state.data.key = neighbor_key;
        if (state.data.chunk) continue;
        ready = false;
        state.last_used = tick_index_;
        if (!state.load_pending && !state.job_pending) StartLodLoad(neighbor_key);
    }
    return ready;
}

uint64_t LFCGenerationService::GetMeshNeighborFingerprint(LodNodeKey key) const {
    uint64_t fingerprint = 0;
    for (uint32_t direction = 0; direction < 6; ++direction) {
        const auto neighbor_key = GetNeighborKey(key, direction);
        const auto it = nodes_.find(neighbor_key);
        const bool present = !IsRegionServedAtDifferentLod(neighbor_key)
            && it != nodes_.end() && it->second.data.chunk;
        const uint64_t revision = present ? it->second.data.source_revision : 0;
        const uint64_t content = present ? it->second.data.source_fingerprint : 0;
        fingerprint = XXH64(&present, sizeof(present), fingerprint);
        fingerprint = XXH64(&revision, sizeof(revision), fingerprint);
        fingerprint = XXH64(&content, sizeof(content), fingerprint);
    }
    return fingerprint;
}

bool LFCGenerationService::NeedsRemesh(const NodeState & state) const {
    return state.data.chunk && (state.mesh_revision != state.data.source_revision
        || state.mesh_neighbor_fingerprint != GetMeshNeighborFingerprint(state.data.key));
}

void LFCGenerationService::RemeshNeighbors(LodNodeKey key) {
    for (uint32_t direction = 0; direction < 6; ++direction) {
        const auto neighbor_key = GetNeighborKey(key, direction);
        const auto it = nodes_.find(neighbor_key);
        if (it == nodes_.end() || !it->second.active || it->second.job_pending
            || !NeedsRemesh(it->second)) continue;
        LaunchJob(neighbor_key, it->second.data);
    }
}

void LFCGenerationService::PrepareActiveJobs() {
    std::vector<LodNodeKey> active_keys;
    for (const auto & [key, state] : nodes_) {
        if (state.active && !state.load_pending && !state.job_pending)
            active_keys.push_back(key);
    }
    for (const auto key : active_keys) {
        auto it = nodes_.find(key);
        if (it == nodes_.end() || !EnsureMeshNeighbors(key)) continue;
        it = nodes_.find(key);
        auto & state = it->second;
        if (state.data.chunk && state.data.source_revision >= state.request.minimum_revision) {
            if (NeedsRemesh(state)) LaunchJob(key, state.data);
        } else {
            StartLodLoad(key);
        }
    }
}

void LFCGenerationService::QueueUpload(NodeState & state) {
    const uint64_t neighbor_fingerprint = GetMeshNeighborFingerprint(state.data.key);
    if (!state.data.chunk || state.mesh_revision != state.data.source_revision
        || state.mesh_neighbor_fingerprint != neighbor_fingerprint
        || (state.queued_upload_revision == state.data.source_revision
            && state.queued_upload_neighbor_fingerprint == neighbor_fingerprint)) return;
    UploadLFCHostCmd cmd;
    cmd.shell = config_.shell;
    cmd.key = ToRendererKey(state.data.key);
    cmd.mesh = state.mesh;
    pending_commands_.emplace_back(std::move(cmd));
    state.queued_upload_revision = state.data.source_revision;
    state.queued_upload_neighbor_fingerprint = neighbor_fingerprint;
}

void LFCGenerationService::SeedRoots(ChunkCoord camera_chunk) {
    const uint8_t level = config_.root_level;
    const int32_t scale = static_cast<int32_t>(LodHierarchy::GetLevelScale(level));
    const int32_t base_x = FloorDiv(camera_chunk.x, scale) * scale;
    const int32_t base_y = FloorDiv(camera_chunk.y, scale) * scale;
    const int32_t base_z = FloorDiv(camera_chunk.z, scale) * scale;
    for (int32_t y = -1; y <= 1; ++y) {
        for (int32_t z = -config_.root_radius; z <= config_.root_radius; ++z) {
            for (int32_t x = -config_.root_radius; x <= config_.root_radius; ++x) {
                const LodNodeKey key {{base_x + x * scale, base_y + y * scale,
                    base_z + z * scale}, level};
                auto [it, inserted] = nodes_.try_emplace(key);
                it->second.last_used = tick_index_;
                if (inserted) it->second.data.key = key;
                if (!it->second.renderer_known) {
                    it->second.renderer_known = true;
                    QueueRegistration(key, 1);
                }
            }
        }
    }
}

void LFCGenerationService::StartLodLoad(LodNodeKey key) {
    auto it = nodes_.find(key);
    if (it == nodes_.end() || it->second.load_pending || it->second.job_pending) return;
    const uint64_t id = archive_.RequestLodLoad(ToArchiveKey(key), config_.identity);
    if (!id) {
        it->second.load_pending = true;
        pending_lod_loads_.push_back(key);
        return;
    }
    it->second.load_pending = true;
    lod_loads_[id] = key;
}

void LFCGenerationService::MergeRequest(const GigaVoxelLFCRequestEnvelope & envelope) {
    if (envelope.shell != config_.shell) return;
    const auto key = ToLodKey(envelope.request.key);
    if (key.level > config_.root_level) return;
    if (envelope.request.reason_mask.flags == 0 && !nodes_.contains(key)) return;
    auto [it, inserted] = nodes_.try_emplace(key);
    auto & state = it->second;
    if (inserted) state.data.key = key;
    if (!state.renderer_known) {
        state.renderer_known = true;
        QueueRegistration(key, envelope.request.minimum_revision);
    }
    state.last_used = tick_index_;
    const bool was_active = state.active;
    state.request = envelope.request;
    state.active = envelope.request.reason_mask.flags != 0;
    if (!state.active) {
        state.queued_upload_revision = 0;
        state.queued_upload_neighbor_fingerprint = 0;
        return;
    }
    if (!EnsureMeshNeighbors(key)) return;
    const auto active_it = nodes_.find(key);
    auto & active_state = active_it->second;
    if (active_state.data.chunk && active_state.data.source_revision >= envelope.request.minimum_revision) {
        if (NeedsRemesh(active_state)) {
            if (!active_state.job_pending) LaunchJob(key, active_state.data);
        } else if (!was_active) {
            QueueUpload(active_state);
        }
        return;
    }
    if (!active_state.load_pending && !active_state.job_pending) StartLodLoad(key);
}

bool LFCGenerationService::RequestExactLoad(
    ChunkCoord coord, ShellCategory, mi::TaskPriority priority, uint64_t load_generation) {
    if (!initialized_ || closing_) return false;
    const uint64_t id = archive_.RequestExactLoad(coord, config_.identity);
    if (!id) return false;
    exact_loads_[id] = {coord, priority, load_generation};
    return true;
}

void LFCGenerationService::SaveExact(ChunkCoord coord, mi::TRef<ChunkData> chunk, uint64_t revision) {
    if (!initialized_ || !chunk) return;
    if (archive_exact_installs_.erase(coord) != 0) return;
    LodNodeData node;
    node.key = {coord, 0};
    node.chunk = std::move(chunk);
    node.source_revision = std::max<uint64_t>(revision, 1);
    node.source_kind = LodSourceKind::kChunkDerived;
    QueueSave(std::move(node), true, std::max(revision, config_.content_revision));
}

void LFCGenerationService::QueueSave(LodNodeData node, bool exact, uint64_t exact_revision) {
    if (!initialized_ || !node.chunk) return;
    if (exact) {
        const uint64_t id = archive_.RequestExactSave(node.key.base_leaf_coord,
            {std::max<uint64_t>(exact_revision, 1), config_.identity}, node.chunk);
        if (!id) pending_saves_.push_back({std::move(node), exact_revision, true});
        else inflight_saves_[id] = {std::move(node), exact_revision, true};
        return;
    }
    ArchiveLodMetadata metadata;
    metadata.source_revision = node.source_revision;
    metadata.source_fingerprint = node.source_fingerprint;
    metadata.identity = config_.identity;
    metadata.simplifier_version = kLodSimplifierVersion;
    metadata.child_mask = node.child_mask;
    metadata.source_kind = static_cast<uint8_t>(node.source_kind);
    const uint64_t id = archive_.RequestLodSave(ToArchiveKey(node.key), metadata, node.chunk);
    if (!id) pending_saves_.push_back({std::move(node), 0, false});
    else inflight_saves_[id] = {std::move(node), 0, false};
}

void LFCGenerationService::LaunchJob(LodNodeKey key, std::optional<LodNodeData> archived) {
    if (closing_) return;
    auto it = nodes_.find(key);
    if (it == nodes_.end() || it->second.job_pending) return;
    if (it->second.active && !EnsureMeshNeighbors(key)) return;
    it = nodes_.find(key);
    if (jobs_.size() >= config_.max_inflight_jobs) {
        if (!it->second.active && pending_jobs_.size() >= config_.max_queued_inactive_jobs) return;
        pending_jobs_.emplace_back(key, std::move(archived));
        it->second.job_pending = true;
        return;
    }

    auto & state = it->second;
    state.job_pending = true;
    auto group = mi::Create<mi::TaskGroup>();
    jobs_[key] = group;
    auto token = group->GetToken();
    auto generator = *generator_;
    auto * block_registry = block_registry_;
    auto results = work_results_;
    const float priority = std::clamp(state.request.priority, 0.0f, 1.0f);
    const uint64_t minimum_revision = std::max({state.request.minimum_revision, config_.content_revision, uint64_t{1}});
    const auto task_priority = static_cast<mi::TaskPriority>(mi::TaskPriorities::kNormal
        + priority * (mi::TaskPriorities::kHigh - mi::TaskPriorities::kNormal));
    auto neighbors = CollectMeshNeighbors(key);
    const uint64_t neighbor_fingerprint = GetMeshNeighborFingerprint(key);
    auto body = [key, archived = std::move(archived), generator = std::move(generator),
        block_registry, token, results, minimum_revision, neighbors = std::move(neighbors),
        neighbor_fingerprint]() mutable {
        if (token->IsCancelled()) return;
        auto result = std::make_unique<WorkResult>();
        if (archived) {
            result->node = std::move(*archived);
        } else {
            result->node = BuildGeneratedNode(
                key, generator, token, minimum_revision, result->artifacts);
        }
        if (token->IsCancelled() || !result->node.chunk) return;
        result->neighbor_fingerprint = neighbor_fingerprint;
        result->mesh = MakeHostMesh(result->node, neighbors, *block_registry);
        std::lock_guard lock(results->mutex);
        results->results.push_back(std::move(result));
    };
    auto task = mi::TaskGraph::Get().CreateTask(std::move(body))
        .SetPriority(task_priority).Done(false);
    group->Add(task);
    task->Fire();
}

void LFCGenerationService::HarvestArchive() {
    archive_.Advance([this](ArchiveCompletion completion) {
        const auto save = inflight_saves_.find(completion.request_id);
        if (save != inflight_saves_.end()) {
            if (completion.status == ArchiveStatus::kOk || completion.status == ArchiveStatus::kStale) {
                inflight_saves_.erase(save);
            } else {
                MI_WARN("Archive save failed with status {}; retaining payload for retry.",
                    static_cast<int>(completion.status));
                pending_saves_.push_back(std::move(save->second));
                inflight_saves_.erase(save);
            }
            return;
        }
        if (completion.kind == ArchiveArtifactKind::kExact) {
            const auto it = exact_loads_.find(completion.request_id);
            if (it == exact_loads_.end()) return;
            const auto pending = it->second;
            exact_loads_.erase(it);
            if (closing_) return;
            if (completion.status == ArchiveStatus::kOk && completion.chunk) {
                ++exact_hits_;
                archive_exact_installs_.insert(pending.coord);
                if (!registry_->CompleteExternalLoad(
                    pending.coord, pending.load_generation, std::move(completion.chunk))) {
                    archive_exact_installs_.erase(pending.coord);
                }
            } else {
                ++exact_misses_;
                if (completion.status != ArchiveStatus::kNotFound) {
                    MI_WARN("Exact archive load failed at ({}, {}, {}): {}; regenerating.",
                        pending.coord.x, pending.coord.y, pending.coord.z,
                        static_cast<int>(completion.status));
                }
                registry_->ResumeGeneration(pending.coord, pending.load_generation, pending.priority);
            }
            return;
        }
        if (completion.kind != ArchiveArtifactKind::kLod) return;
        const auto load = lod_loads_.find(completion.request_id);
        if (load == lod_loads_.end()) return;
        const auto key = load->second;
        lod_loads_.erase(load);
        const auto node = nodes_.find(key);
        if (node == nodes_.end()) return;
        node->second.load_pending = false;
        if (closing_) return;
        if (completion.status == ArchiveStatus::kOk && completion.chunk
            && completion.lod_metadata.simplifier_version == kLodSimplifierVersion
            && completion.lod_metadata.source_revision >= node->second.request.minimum_revision) {
            ++lod_hits_;
            LodNodeData data;
            data.key = key;
            data.chunk = std::move(completion.chunk);
            data.child_mask = completion.lod_metadata.child_mask;
            data.source_kind = static_cast<LodSourceKind>(completion.lod_metadata.source_kind);
            data.source_revision = completion.lod_metadata.source_revision;
            data.source_fingerprint = completion.lod_metadata.source_fingerprint;
            node->second.data = data;
            node->second.mesh = {};
            node->second.mesh_revision = 0;
            node->second.mesh_neighbor_fingerprint = 0;
            node->second.queued_upload_revision = 0;
            node->second.queued_upload_neighbor_fingerprint = 0;
            if (node->second.renderer_known) QueueRegistration(data);
            RemeshNeighbors(key);
            const auto current = nodes_.find(key);
            if (current != nodes_.end() && current->second.active)
                LaunchJob(key, std::move(data));
        } else {
            // A readable record can still be stale for the requested content
            // revision or simplifier. That is an ordinary cache miss.
            if (completion.status != ArchiveStatus::kOk && completion.status != ArchiveStatus::kNotFound) {
                MI_WARN("LOD archive load failed at level {} with status {}; regenerating.",
                    key.level, static_cast<int>(completion.status));
            }
            LaunchJob(key, std::nullopt);
        }
    });
}

void LFCGenerationService::HarvestWork() {
    std::vector<std::unique_ptr<WorkResult>> results;
    {
        std::lock_guard lock(work_results_->mutex);
        results.swap(work_results_->results);
    }
    for (auto & result : results) {
        const auto key = result->node.key;
        const auto job = jobs_.find(key);
        if (job != jobs_.end()) jobs_.erase(job);
        const auto it = nodes_.find(key);
        if (it == nodes_.end()) continue;
        auto & state = it->second;
        state.job_pending = false;
        generated_nodes_ += result->artifacts.size();
        for (auto & artifact : result->artifacts) {
            if (artifact.key.level == 0) QueueSave(artifact, true, artifact.source_revision);
            QueueSave(artifact, false);
        }
        if (state.active && result->node.source_revision < state.request.minimum_revision) {
            LaunchJob(key, std::nullopt);
            continue;
        }
        const bool data_changed = state.data.chunk != result->node.chunk
            || state.data.source_revision != result->node.source_revision
            || state.data.source_fingerprint != result->node.source_fingerprint;
        state.data = result->node;
        state.mesh = std::move(result->mesh);
        state.mesh_revision = state.data.source_revision;
        state.mesh_neighbor_fingerprint = result->neighbor_fingerprint;
        state.queued_upload_revision = 0;
        state.queued_upload_neighbor_fingerprint = 0;
        if (state.renderer_known) QueueRegistration(state.data);
        if (data_changed) RemeshNeighbors(key);
        const auto current = nodes_.find(key);
        if (current != nodes_.end() && current->second.active) {
            if (NeedsRemesh(current->second)) LaunchJob(key, current->second.data);
            else QueueUpload(current->second);
        }
    }
}

void LFCGenerationService::DispatchPending() {
    while (!closing_ && !pending_lod_loads_.empty()) {
        const auto key = pending_lod_loads_.front();
        const auto it = nodes_.find(key);
        if (it == nodes_.end() || it->second.job_pending) {
            pending_lod_loads_.pop_front();
            continue;
        }
        const uint64_t id = archive_.RequestLodLoad(ToArchiveKey(key), config_.identity);
        if (!id) break;
        lod_loads_[id] = key;
        pending_lod_loads_.pop_front();
    }
    while (!closing_ && !pending_jobs_.empty() && jobs_.size() < config_.max_inflight_jobs) {
        const auto is_higher_priority = [this](const auto & a, const auto & b) {
            const auto & a_state = nodes_.at(a.first);
            const auto & b_state = nodes_.at(b.first);
            if (a_state.active != b_state.active) return a_state.active;
            if (a_state.request.priority != b_state.request.priority)
                return a_state.request.priority > b_state.request.priority;
            if (a.first.level != b.first.level) return a.first.level < b.first.level;
            return a_state.last_used > b_state.last_used;
        };
        auto next = pending_jobs_.begin();
        for (auto it = std::next(next); it != pending_jobs_.end(); ++it) {
            const auto node = nodes_.find(it->first);
            if (node == nodes_.end()) continue;
            if (!nodes_.contains(next->first) || is_higher_priority(*it, *next)) next = it;
        }
        auto [key, archived] = std::move(*next);
        pending_jobs_.erase(next);
        const auto it = nodes_.find(key);
        if (it == nodes_.end()) continue;
        if (!it->second.active && archived) {
            it->second.job_pending = false;
            continue;
        }
        it->second.job_pending = false;
        LaunchJob(key, std::move(archived));
    }
    while (!pending_saves_.empty()) {
        auto & item = pending_saves_.front();
        uint64_t id = 0;
        if (item.exact) {
            id = archive_.RequestExactSave(item.node.key.base_leaf_coord,
                {std::max<uint64_t>(item.exact_revision, 1), config_.identity}, item.node.chunk);
        } else {
            ArchiveLodMetadata metadata;
            metadata.source_revision = item.node.source_revision;
            metadata.source_fingerprint = item.node.source_fingerprint;
            metadata.identity = config_.identity;
            metadata.simplifier_version = kLodSimplifierVersion;
            metadata.child_mask = item.node.child_mask;
            metadata.source_kind = static_cast<uint8_t>(item.node.source_kind);
            id = archive_.RequestLodSave(ToArchiveKey(item.node.key), metadata, item.node.chunk);
        }
        if (!id) break;
        inflight_saves_[id] = std::move(item);
        pending_saves_.pop_front();
    }
}

void LFCGenerationService::FlushCommands() {
    constexpr size_t kMaxCommands = 64;
    for (size_t i = 0; i < kMaxCommands && !pending_commands_.empty(); ++i) {
        if (!command_queue_->Push(std::move(pending_commands_.front()))) break;
        pending_commands_.pop_front();
    }
}

void LFCGenerationService::EvictCache() {
    // Eviction is local to generation. Renderer registrations and payloads are
    // owned by the renderer and must remain untouched.
    if (nodes_.size() <= config_.max_cached_nodes) return;
    std::vector<LodNodeKey> candidates;
    for (const auto & [key, state] : nodes_) {
        if (!state.active && !state.load_pending && !state.job_pending
            && tick_index_ - state.last_used >= config_.eviction_grace_ticks) {
            candidates.push_back(key);
        }
    }
    // Keep coarse coverage while shrinking the cache. Removing an old parent
    // before its finer children turns the orphans into isolated terrain scraps.
    std::sort(candidates.begin(), candidates.end(), [this](const auto & a, const auto & b) {
        if (a.level != b.level) return a.level < b.level;
        return nodes_.at(a).last_used < nodes_.at(b).last_used;
    });
    for (const auto & key : candidates) {
        if (nodes_.size() <= config_.max_cached_nodes) break;
        bool has_cached_child = false;
        if (key.level > 0) {
            for (uint32_t child = 0; child < 8; ++child) {
                if (key.level > kLodFullHeightLevel && (child & 2u) != 0) continue;
                if (nodes_.contains(LodHierarchy::GetChildKey(key, child))) {
                    has_cached_child = true;
                    break;
                }
            }
        }
        bool needed_by_active_neighbor = false;
        for (uint32_t direction = 0; direction < 6; ++direction) {
            const auto it = nodes_.find(GetNeighborKey(key, direction));
            if (it != nodes_.end() && it->second.active) {
                needed_by_active_neighbor = true;
                break;
            }
        }
        if (has_cached_child || needed_by_active_neighbor) continue;
        nodes_.erase(key);
    }
}

void LFCGenerationService::Tick(
    ChunkCoord camera_chunk, std::span<const GigaVoxelLFCRequestEnvelope> requests) {
    if (!initialized_) return;
    ++tick_index_;
    RefreshExactCoverage();
    SeedRoots(camera_chunk);
    for (const auto & request : requests) MergeRequest(request);
    HarvestArchive();
    HarvestWork();
    PrepareActiveJobs();
    DispatchPending();
    FlushCommands();
    EvictCache();
}

void LFCGenerationService::CancelAndWaitAll() {
    for (auto & [key, group] : jobs_) if (group) group->CancelAll();
    for (auto & [key, group] : jobs_) if (group) group->WaitAll();
    jobs_.clear();
}

void LFCGenerationService::Close() {
    if (!initialized_) return;
    closing_ = true;
    CancelAndWaitAll();
    HarvestWork();
    pending_lod_loads_.clear();
    pending_jobs_.clear();
    while (!pending_saves_.empty() || !inflight_saves_.empty()) {
        HarvestArchive();
        DispatchPending();
        const auto status = archive_.Flush();
        HarvestArchive();
        if (status == ArchiveStatus::kBusy) {
            std::this_thread::yield();
            continue;
        }
        if (status != ArchiveStatus::kOk) {
            MI_LOG(mi::MIInfraLogType::kError,
                "Archive flush failed during close with status {}.", static_cast<int>(status));
            break;
        }
    }
    archive_.Close();
    HarvestArchive();
    if (!pending_saves_.empty() || !inflight_saves_.empty()) {
        MI_LOG(mi::MIInfraLogType::kError,
            "Archive closed with {} queued and {} in-flight unsaved payloads.",
            pending_saves_.size(), inflight_saves_.size());
    }
    initialized_ = false;
    closing_ = false;
    nodes_.clear();
    exact_covered_regions_.clear();
    lod_loads_.clear();
    exact_loads_.clear();
    pending_lod_loads_.clear();
    pending_jobs_.clear();
    pending_commands_.clear();
}

MACROMC_NAMESPACE_END
