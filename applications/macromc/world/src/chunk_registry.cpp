/*
 * Created: 2026/06/17
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "world/chunk_registry.h"
#include "world/chunk_coord.h"
#include "profiler/profiler.h"
#include "core/infra.h"
#include "core/thr.h"

#include <atomic>
#include <memory>
#include <unordered_set>
#include <utility>

MACROMC_WORLD_NAMESPACE_BEGIN

namespace {

// Times one chunk generation on the worker that runs it. Null-safe: a no-op
// when no global profiler is installed.
Profiler::ScopeHandle ProfilingScope(const char* name) {
    auto* profiler = Profiler::GetGlobal();
    return profiler ? profiler->Scope(name) : Profiler::ScopeHandle {};
}

} // namespace

mi::TRef<ChunkData> RunChunkGenerator(const ChunkGeneratorFn& generator, const ChunkCoord& coord) {
    auto gen_scope = ProfilingScope("worldgen.single");
    auto chunk_scope = ProfilingScope("chunk.generate");
    auto chunk = mi::Create<ChunkData>(coord);
    generator(coord, chunk.Raw());
    return chunk;
}

StreamExtent ChunkStreamExtent(ChunkCoord coord) {
    const glm::vec3 min(static_cast<float>(coord.x * static_cast<int>(kChunkSizeX)),
                        static_cast<float>(coord.y * static_cast<int>(kChunkSizeY)),
                        static_cast<float>(coord.z * static_cast<int>(kChunkSizeZ)));
    return {min, min + glm::vec3(kChunkSizeX, kChunkSizeY, kChunkSizeZ)};
}

ChunkRegistry::ChunkRegistry() = default;

ChunkRegistry::~ChunkRegistry() {
    // Cancel any still-in-flight generation before teardown. TaskGroups hold
    // TRefs to their tasks; cancelling lets running workers exit cleanly. The
    // registry does not own chunk data (WorldShellData does); the Entry's
    // non-owning ChunkData* pointers simply go away with the map.
    for (auto& [coord, entry] : chunks_) {
        if (entry.gen_task_group) entry.gen_task_group->CancelAll();
    }
}

void ChunkRegistry::RegisterGenerator(ShellCategory category, ChunkGeneratorFn* generator) {
    generators_[static_cast<size_t>(category)] = generator;
}

void ChunkRegistry::SetChunkInstallSink(ChunkInstallSink sink) {
    install_sink_ = std::move(sink);
}

void ChunkRegistry::SetChunkRemoveSink(ChunkRemoveSink sink) {
    remove_sink_ = std::move(sink);
}

void ChunkRegistry::SetChunkExternalLoadSink(ChunkExternalLoadSink sink) {
    external_load_sink_ = std::move(sink);
}

bool ChunkRegistry::CompleteExternalLoad(const ChunkCoord& coord, uint64_t load_generation,
                                         mi::TRef<ChunkData> chunk) {
    auto it = chunks_.find(coord);
    if (it == chunks_.end() || it->second.presence != ChunkPresence::kLoading
        || it->second.load_generation != load_generation
        || it->second.gen_task_group || !chunk || !install_sink_) return false;
    auto & entry = it->second;
    entry.chunk = install_sink_(coord, entry.pending_category, std::move(chunk));
    // Either way the entry stopped loading; Advance() drops it from loading_.
    entry.presence = entry.chunk ? ChunkPresence::kReady : ChunkPresence::kAbsent;
    --loading_count_;
    if (!entry.chunk) {
        // A sink that refuses the chunk leaves nothing to keep; drop the entry
        // so the load can be retried.
        chunks_.erase(it);
        return false;
    }
    entry.sim = entry.pending_sim;
    externally_ready_.push_back(coord);
    return true;
}

void ChunkRegistry::ResumeGeneration(const ChunkCoord& coord, uint64_t load_generation,
                                     mi::TaskPriority priority) {
    auto it = chunks_.find(coord);
    if (it == chunks_.end() || it->second.presence != ChunkPresence::kLoading
        || it->second.load_generation != load_generation || it->second.gen_task_group) return;
    LaunchGeneration(it->second, coord, priority);
}

void ChunkRegistry::LaunchGeneration(Entry& entry, const ChunkCoord& coord,
                                     mi::TaskPriority priority) {
    ChunkGeneratorFn* gen = generators_[static_cast<size_t>(entry.pending_category)];
    // No generator registered for this category: leave presence at kAbsent.
    // The chunk will simply never become ready. (Upper layer should ensure a
    // generator exists before requesting load for a category.)
    if (!gen || !*gen) {
        entry.presence = ChunkPresence::kAbsent;
        --loading_count_;
        return;
    }

    entry.gen_task_group = mi::Create<mi::TaskGroup>();
    entry.gen_handle.result_ptr = std::make_shared<mi::TRef<ChunkData>>(mi::TRef<ChunkData>{});
    entry.gen_handle.done_flag = std::make_shared<std::atomic<bool>>(false);
    entry.presence = ChunkPresence::kLoading;
    entry.load_priority = priority;

    // The worker creates the ChunkData, fills it via the injected generator,
    // and stashes the result into the shared slot. Advance() harvests it via
    // the done_flag. We capture the generator by copy (it captures worldgen
    // state by ref, safe because the app outlives the registry) and the token
    // so long generations can cooperatively cancel.
    auto token = entry.gen_task_group->GetToken();
    ChunkGeneratorFn gen_copy = *gen;
    auto result = entry.gen_handle.result_ptr;
    auto done_flag = entry.gen_handle.done_flag;

    auto body = [coord, gen_copy = std::move(gen_copy), token, result, done_flag]() {
        if (token->IsCancelled()) return;
        auto chunk = RunChunkGenerator(gen_copy, coord);
        if (token->IsCancelled()) return;
        *result = std::move(chunk);
        done_flag->store(true, std::memory_order_release);
    };

    // Attach the task to its group before firing.
    auto task = mi::TaskGraph::Get().CreateTask(std::move(body))
                    .SetPriority(priority)
                    .Done(false);
    entry.gen_task_group->Add(task);
    task->Fire();
}

void ChunkRegistry::RequestLoad(const ChunkCoord& coord, ShellCategory category,
                                ChunkSim initial_sim, mi::TaskPriority priority) {
    // The load fulfills any budgeted intent for this coord. Its queue entry
    // goes stale and is dropped by the next dispatch or refresh.
    budgeted_loads_.erase(coord);
    auto it = chunks_.find(coord);
    if (it != chunks_.end()) {
        // Already known: just bump sim if requested.
        if (initial_sim != ChunkSim::kInactive) {
            it->second.sim = initial_sim;
        }
        return;
    }

    Entry entry;
    entry.pending_category = category;
    entry.sim = initial_sim;
    entry.pending_sim = initial_sim;
    entry.load_generation = next_load_generation_++;
    if (next_load_generation_ == 0) next_load_generation_ = 1;
    const auto inserted = chunks_.emplace(coord, std::move(entry)).first;
    inserted->second.presence = ChunkPresence::kLoading;
    loading_.push_back(coord);
    ++loading_count_;
    if (external_load_sink_ && external_load_sink_(
            coord, category, priority, inserted->second.load_generation)) return;
    LaunchGeneration(inserted->second, coord, priority);
}

void ChunkRegistry::RequestUnload(const ChunkCoord& coord) {
    // A leased chunk must not unload.
    if (HasLease(coord)) return;
    auto it = chunks_.find(coord);
    if (it == chunks_.end()) return;
    std::erase(externally_ready_, coord);
    budgeted_loads_.erase(coord);

    // Cancel any in-flight generation first (cooperative: running workers exit).
    if (it->second.gen_task_group) {
        it->second.gen_task_group->CancelAll();
    }
    if (it->second.presence == ChunkPresence::kLoading) --loading_count_;
    // Notify the owning layer to drop its owning TRef (the registry never owned
    // the chunk data itself). Any external TRef leases (e.g. held by the meshing
    // context) keep the data alive until they too release.
    if (it->second.chunk && remove_sink_) {
        remove_sink_(coord);
    }
    chunks_.erase(it);
}

void ChunkRegistry::SetSimState(const ChunkCoord& coord, ChunkSim sim) {
    auto it = chunks_.find(coord);
    if (it == chunks_.end()) return;
    it->second.sim = sim;
    // If still loading, also record as pending so Advance() applies it.
    if (it->second.presence == ChunkPresence::kLoading) {
        it->second.pending_sim = sim;
    }
}

std::vector<ChunkCoord> ChunkRegistry::Advance() {
    std::vector<ChunkCoord> newly_ready = std::move(externally_ready_);
    externally_ready_.clear();
    size_t still_loading = 0;
    for (size_t read = 0; read < loading_.size(); ++read) {
        const ChunkCoord coord = loading_[read];
        auto it = chunks_.find(coord);
        // Completed externally or unloaded since the last pass.
        if (it == chunks_.end() || it->second.presence != ChunkPresence::kLoading) continue;
        Entry& entry = it->second;
        if (!entry.gen_handle.done_flag) {
            // Claimed by the external loader and still waiting for it.
            loading_[still_loading++] = coord;
            continue;
        }

        // Non-blocking completion check: the generation worker sets done_flag
        // (release) after writing the result slot.
        if (!entry.gen_handle.done_flag->load(std::memory_order_acquire)) {
            loading_[still_loading++] = coord;
            continue;
        }

        // Cancelled generation (token fired mid-run): drop to kAbsent and let a
        // future RequestLoad retry. done_flag may be true even on cancel if the
        // worker set it before observing the token, so we accept whatever landed.
        if (entry.gen_handle.result_ptr && *entry.gen_handle.result_ptr) {
            // Hand the owning TRef to the install sink (upper layer stores it in
            // the owning container, e.g. WorldShellData) and keep the returned
            // non-owning pointer for state queries. Without a sink the data has
            // nowhere to live, so we cannot mark the chunk ready.
            if (install_sink_) {
                entry.chunk = install_sink_(coord, entry.pending_category,
                                            std::move(*entry.gen_handle.result_ptr));
                entry.presence = entry.chunk ? ChunkPresence::kReady : ChunkPresence::kAbsent;
            } else {
                // No sink: the generated data would be dropped immediately. Leave
                // the chunk absent rather than hold a dangling reference.
                entry.presence = ChunkPresence::kAbsent;
            }
            // Apply any sim that was requested while loading (only if ready).
            if (entry.presence == ChunkPresence::kReady) {
                entry.sim = entry.pending_sim;
                newly_ready.push_back(coord);
            }
        } else {
            // Generation produced nothing (cancelled before writing).
            entry.presence = ChunkPresence::kAbsent;
        }

        // Clear the handle + task group either way — shared_ptr refs and the
        // group's TRef drop here.
        entry.gen_task_group = nullptr;
        entry.gen_handle = {};
        // An absent entry holds no state worth keeping, and leaving it in the
        // index would make a later RequestLoad a no-op. Drop it so the load
        // can be retried.
        if (entry.presence == ChunkPresence::kAbsent) chunks_.erase(it);
    }
    loading_.resize(still_loading);
    loading_count_ = still_loading;
    ready_total_ += newly_ready.size();
    if (!newly_ready.empty()) {
        MI_PROF_INCREMENT(worldgen_chunks_ready, newly_ready.size());
    }
    return newly_ready;
}

void ChunkRegistry::WaitForAll() {
    for (const auto& coord : loading_) {
        const auto it = chunks_.find(coord);
        if (it != chunks_.end() && it->second.gen_task_group) it->second.gen_task_group->WaitAll();
    }
}

void ChunkRegistry::CancelAndWaitAll() {
    for (auto& [coord, entry] : chunks_) {
        if (entry.gen_task_group) entry.gen_task_group->CancelAll();
    }
    for (auto& [coord, entry] : chunks_) {
        if (entry.gen_task_group) entry.gen_task_group->WaitAll();
    }
}

ChunkData* ChunkRegistry::Find(const ChunkCoord& coord) const {
    auto it = chunks_.find(coord);
    if (it == chunks_.end()) return nullptr;
    if (it->second.presence != ChunkPresence::kReady) return nullptr;
    return it->second.chunk;
}

ChunkPresence ChunkRegistry::GetPresence(const ChunkCoord& coord) const {
    auto it = chunks_.find(coord);
    if (it == chunks_.end()) return ChunkPresence::kAbsent;
    return it->second.presence;
}

ChunkSim ChunkRegistry::GetSimState(const ChunkCoord& coord) const {
    auto it = chunks_.find(coord);
    if (it == chunks_.end()) return ChunkSim::kInactive;
    return it->second.sim;
}

bool ChunkRegistry::Has(const ChunkCoord& coord) const {
    return chunks_.find(coord) != chunks_.end();
}

size_t ChunkRegistry::GetEntryCount() const {
    return chunks_.size();
}

size_t ChunkRegistry::GetLoadingCount() const {
    return loading_count_;
}

ChunkRegistry::ActiveSnapshot ChunkRegistry::GetActiveSnapshot() const {
    ActiveSnapshot snap;
    for (const auto& [coord, entry] : chunks_) {
        if (entry.presence == ChunkPresence::kReady && entry.sim == ChunkSim::kActive) {
            snap.chunks.emplace_back(coord, entry.chunk);
        }
    }
    return snap;
}

ChunkRegistry::ReadySnapshot ChunkRegistry::GetReadySnapshot() const {
    ReadySnapshot snap;
    for (const auto& [coord, entry] : chunks_) {
        if (entry.presence == ChunkPresence::kReady) {
            snap.chunks.emplace_back(coord, entry.chunk);
        }
    }
    return snap;
}

std::vector<ChunkCoord> ChunkRegistry::GetResidentRegions() const {
    // Collect the distinct region coords that still contain at least one entry.
    // Cheap relative to a tick: one pass over chunks_ + a hash set dedupe.
    std::unordered_set<ChunkCoord, ChunkCoordHash> seen;
    seen.reserve(chunks_.size());
    for (const auto& [coord, entry] : chunks_) {
        (void)entry;
        seen.insert(ChunkToRegionCoord(coord));
    }
    return std::vector<ChunkCoord>(seen.begin(), seen.end());
}

// =============================================================================
// Residency leases
// =============================================================================

namespace {
// Gameplay thread only; the untagged main thread (bypass / tests) is allowed too.
void AssertLeaseThread() {
    mi_assert(mi::IsGameplayThread()
        || mi::GetCurrentThreadType() == mi::ThreadType::kUnknown,
        "ChunkLease acquire/release must run on the gameplay thread");
}
} // namespace

ChunkLease::ChunkLease(ChunkLease&& other) noexcept
    : registry_(other.registry_), coord_(other.coord_) {
    other.registry_ = nullptr;
}

ChunkLease& ChunkLease::operator=(ChunkLease&& other) noexcept {
    if (this != &other) {
        Reset();
        registry_ = other.registry_;
        coord_ = other.coord_;
        other.registry_ = nullptr;
    }
    return *this;
}

ChunkLease::~ChunkLease() { Reset(); }

void ChunkLease::Reset() {
    if (registry_) {
        AssertLeaseThread();
        registry_->ReleaseLease(coord_);
        registry_ = nullptr;
    }
}

ChunkLease ChunkRegistry::AcquireLease(const ChunkCoord& coord, ShellCategory category,
                                       ChunkSim sim, mi::TaskPriority priority,
                                       LeaseLoadMode mode) {
    AssertLeaseThread();
    ++lease_counts_[coord];
    auto it = chunks_.find(coord);
    if (it == chunks_.end()) {
        if (mode == LeaseLoadMode::kImmediate) {
            RequestLoad(coord, category, sim, priority);
        } else if (!budgeted_loads_.contains(coord)) {
            budgeted_loads_.emplace(coord, BudgetedLoad {category, sim});
            budgeted_queue_.Push(coord, ChunkStreamExtent(coord));
        }
    } else if (sim != ChunkSim::kInactive && it->second.sim != sim) {
        SetSimState(coord, sim);
    }
    return ChunkLease(this, coord);
}

void ChunkRegistry::ReleaseLease(const ChunkCoord& coord) {
    AssertLeaseThread();
    auto it = lease_counts_.find(coord);
    if (it == lease_counts_.end()) return;
    if (--it->second == 0) {
        lease_counts_.erase(it);
        newly_unleased_.push_back(coord);
    }
}

bool ChunkRegistry::HasLease(const ChunkCoord& coord) const {
    auto it = lease_counts_.find(coord);
    return it != lease_counts_.end() && it->second > 0;
}

std::vector<ChunkCoord> ChunkRegistry::ConsumeNewlyUnleased() {
    return std::move(newly_unleased_);
}

void ChunkRegistry::RefreshLoadPriorities(const glm::vec3& camera) {
    last_key_camera_ = camera;
    has_key_camera_ = true;
    budgeted_queue_.SetCamera(camera);
    budgeted_queue_.Refresh([this](const ChunkCoord& coord) {
        return budgeted_loads_.contains(coord);
    });
    size_t still_loading = 0;
    for (size_t read = 0; read < loading_.size(); ++read) {
        const ChunkCoord coord = loading_[read];
        auto it = chunks_.find(coord);
        if (it == chunks_.end() || it->second.presence != ChunkPresence::kLoading) continue;
        if (it->second.gen_task_group) {
            const auto priority = StreamTaskPriority(MakeStreamKey(camera, ChunkStreamExtent(coord)));
            if (priority != it->second.load_priority) {
                it->second.load_priority = priority;
                it->second.gen_task_group->SetPriorityAll(priority);
            }
        }
        loading_[still_loading++] = coord;
    }
    loading_.resize(still_loading);
    loading_count_ = still_loading;
}

size_t ChunkRegistry::DispatchBudgetedLoads(size_t max_count, const glm::vec3& camera) {
    if (!has_key_camera_
        || glm::length(camera - last_key_camera_) >= kStreamRefreshDistance) {
        RefreshLoadPriorities(camera);
    }
    if (max_count == 0 || budgeted_loads_.empty()) return 0;
    size_t dispatched = 0;
    budgeted_queue_.Visit([&](const auto& entry) {
        if (dispatched >= max_count) return StreamVisit::kStop;
        const auto it = budgeted_loads_.find(entry.item);
        // The intent was withdrawn by a direct RequestLoad or an unload.
        if (it == budgeted_loads_.end()) return StreamVisit::kConsume;
        const BudgetedLoad load = it->second;
        budgeted_loads_.erase(it);
        RequestLoad(entry.item, load.category, load.sim, StreamTaskPriority(entry.key));
        ++dispatched;
        return StreamVisit::kConsume;
    });
    return dispatched;
}

MACROMC_WORLD_NAMESPACE_END
