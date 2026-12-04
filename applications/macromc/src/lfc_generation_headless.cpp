/*
 * Created: 2026/11/25
 * Author:  hineven
 * See LICENSE for licensing.
 */

// Drives LFCGenerationService with a fixed request set without initializing
// a window, Renderer or RHI. The input file contains a camera chunk (the
// camera sits at its centre) followed by node rows: level x y z priority
// [raster|rt|both]. The priority column is accepted and ignored: units are
// ordered by distance to the camera.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <xxhash.h>

#include "core/infra.h"
#include "core/task.h"
#include "infra_impl/infra.h"
#include "lfc_generation_service.h"
#include "meshing/chunk_streamer.h"
#include "profiler/profiler.h"
#include "world/chunk_coord.h"
#include "world/world_data.h"
#include "worldgen/macro_terrain_worldgen.h"

using namespace macromc;

namespace {

struct HeadlessRequest {
    mi::GigaVoxelLFCNodeKey key {};
    float priority = 1.0f;
    uint32_t reason_mask = static_cast<uint32_t>(mi::GigaVoxelLFCRequestReasonFlagBits::kRaster);
};

bool LoadRequests(const std::filesystem::path & path, ChunkCoord & camera,
    std::vector<HeadlessRequest> & requests) {
    std::ifstream input(path);
    std::string tag;
    if (!(input >> tag >> camera.x >> camera.y >> camera.z) || tag != "camera") return false;
    while (input >> tag) {
        if (tag != "node") return false;
        HeadlessRequest request;
        uint32_t level = 0;
        if (!(input >> level >> request.key.base_leaf_coord.x >> request.key.base_leaf_coord.y
            >> request.key.base_leaf_coord.z >> request.priority)) return false;
        std::string suffix;
        std::getline(input, suffix);
        std::istringstream suffix_stream(suffix);
        std::string reason;
        if (suffix_stream >> reason) {
            if (reason == "raster") {
                request.reason_mask = static_cast<uint32_t>(mi::GigaVoxelLFCRequestReasonFlagBits::kRaster);
            } else if (reason == "rt") {
                request.reason_mask = static_cast<uint32_t>(mi::GigaVoxelLFCRequestReasonFlagBits::kRT);
            } else if (reason == "both") {
                request.reason_mask = static_cast<uint32_t>(mi::GigaVoxelLFCRequestReasonFlagBits::kRaster)
                    | static_cast<uint32_t>(mi::GigaVoxelLFCRequestReasonFlagBits::kRT);
            } else return false;
            if (suffix_stream >> reason) return false;
        }
        if (level > mi::kGigaVoxelLFCMaxLevel) return false;
        request.key.level = static_cast<uint8_t>(level);
        requests.push_back(request);
    }
    return !requests.empty();
}

void WriteProfilingReport(const std::filesystem::path & path, Profiler & profiler) {
    auto metrics = profiler.GetSnapshot();
    std::sort(metrics.begin(), metrics.end(), [](const auto & a, const auto & b) { return a.name < b.name; });
    std::ofstream output(path);
    output << "name,type,total_ms,call_count,avg_ms,min_ms,max_ms,last_ms,value\n";
    for (const auto & metric : metrics) {
        const bool is_timer = metric.type == MetricType::kTimer;
        const char * type = is_timer ? "timer" : metric.type == MetricType::kGauge ? "gauge" : "counter";
        const double total_ms = is_timer ? metric.total_ns * 1e-6 : 0.0;
        const double average_ms = is_timer && metric.call_count ? total_ms / metric.call_count : 0.0;
        const double min_ms = is_timer ? metric.min_ns * 1e-6 : 0.0;
        const double max_ms = is_timer ? metric.max_ns * 1e-6 : 0.0;
        const double last_ms = is_timer ? metric.last_ns * 1e-6 : 0.0;
        output << metric.name << ',' << type << ',' << total_ms << ',' << metric.call_count << ','
            << average_ms << ',' << min_ms << ',' << max_ms << ',' << last_ms << ',' << metric.value << '\n';
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 7) {
        std::cerr << "usage: macromc_lfc_headless <requests.txt> <database.sqlite3> [seconds] [profiling.csv] [max_outstanding_units] [exact_radius_chunks]\n";
        return 2;
    }
    const double duration_seconds = argc >= 4 ? std::stod(argv[3]) : 60.0;
    const std::filesystem::path profiling_path = argc >= 5 ? argv[4] : std::filesystem::path {};
    const uint32_t max_outstanding_units = argc >= 6 ? static_cast<uint32_t>(std::stoul(argv[5])) : 4096;
    // With a radius, the exact chunks within it around the camera are loaded
    // through the registry, as the streamer does in the app. The service then
    // takes over resident chunks and folds their faces. Zero loads none, which
    // keeps a run comparable with earlier ones.
    const int32_t exact_radius = argc == 7 ? std::stoi(argv[6]) : 0;
    if (max_outstanding_units == 0) {
        std::cerr << "max_outstanding_units must be positive\n";
        return 2;
    }
    ChunkCoord camera {};
    std::vector<HeadlessRequest> node_requests;
    if (!LoadRequests(argv[1], camera, node_requests)) {
        std::cerr << "failed to read request file\n";
        return 2;
    }

    mi::TransferInfra(std::make_unique<mi::MyInfra>(true));
    mi::GetInfra().Init();
    const auto limits = mi::GetInfra().GetResourceLimits();
    mi::TaskGraph::InitializeSingleton(0, std::max(limits.max_high_performance_thread_count - 2, 1));
    auto profiler = Profiler::Create();
    Profiler::SetGlobal(profiler.Raw());

    auto & blocks = GetGlobalBlockRegistry();
    blocks.RegisterBuiltinBlocks();
    ChunkArchive archive;
    if (archive.Open(argv[2]) != ArchiveStatus::kOk) {
        std::cerr << "failed to open world archive: " << archive.GetLastError() << "\n";
        Profiler::SetGlobal(nullptr);
        mi::TaskGraph::DestroySingleton();
        mi::GetInfra().Shutdown();
        mi::DestroyInfra();
        return 1;
    }
    MacroTerrainConfig terrain_config {};
    terrain_config.seed = 12345;
    const uint64_t generator_identity = MacroTerrainGenerator::ConfigHash(terrain_config);
    MacroTerrainWorldgen terrain;
    terrain.Initialize(terrain_config, &archive);
    if (!terrain.WaitReady()) {
        std::cerr << "failed to initialize macro terrain\n";
        Profiler::SetGlobal(nullptr);
        mi::TaskGraph::DestroySingleton();
        mi::GetInfra().Shutdown();
        mi::DestroyInfra();
        return 1;
    }
    profiler->Reset();

    auto world = mi::Create<WorldData>();
    auto terrain_shell = world->CreateShell(ShellCategory::kTerrain);
    const ShellId shell_id = terrain_shell ? terrain_shell->GetId() : kInvalidShellId;
    auto registry = mi::Create<ChunkRegistry>();
    WorldShellData * null_shell = nullptr;
    ChunkGeneratorFn generator = [&terrain, null_shell](const ChunkCoord & coord, ChunkData * out) {
        terrain.GenerateChunk(null_shell, coord, out);
    };
    ProvisionalChunkGeneratorFn provisional = [&terrain](LodNodeKey key, ChunkData * out) {
        terrain.GenerateProvisionalChunk(key.base_leaf_coord, key.level, out);
    };
    registry->RegisterGenerator(ShellCategory::kTerrain, &generator);

    ChunkStreamer::Config streamer_config;
    streamer_config.horizontal_sim_distance = 0;
    streamer_config.vertical_sim_distance = 0;
    streamer_config.horizontal_visual_distance = 0;
    auto streamer = ChunkStreamer::Create(streamer_config);
    streamer->SetRegistry(registry.Raw());
    // Workers read copies of the resident chunks, as in the app
    // (MacroMCApp::StageS1b_ChunkReads).
    auto chunk_reads = mi::Create<ChunkReadStage>(
        [&world, shell_id](const ChunkCoord & coord) -> mi::TRef<ChunkData> {
            auto shell = world->GetShell(shell_id);
            return shell ? shell->GetChunk(coord) : nullptr;
        });

    auto command_queue = std::make_unique<RenderCommandQueue>();
    LFCGenerationService service;
    registry->SetChunkInstallSink(
        [&service, &world, shell_id](const ChunkCoord & coord, ShellCategory,
            mi::TRef<ChunkData> chunk) -> ChunkData * {
            auto shell = world->GetShell(shell_id);
            if (!shell) return nullptr;
            auto * raw = chunk.Raw();
            service.SaveExact(coord, chunk, 1);
            service.NotifyExactInstall(coord, chunk);
            shell->SetChunk(coord, std::move(chunk));
            return raw;
        });
    registry->SetChunkRemoveSink([&service, &world, shell_id](const ChunkCoord & coord) {
        auto shell = world->GetShell(shell_id);
        if (!shell) return;
        service.SaveExact(coord, shell->GetChunk(coord), 1);
        service.NotifyExactUnload(coord);
        shell->RemoveChunk(coord);
    });

    LFCGenerationService::Config config;
    config.shell = shell_id;
    constexpr char kRegistryIdentity[] = "macromc.builtin-blocks.v1";
    config.identity = {generator_identity, XXH64(kRegistryIdentity, sizeof(kRegistryIdentity) - 1, 0)};
    config.content_revision = 2;
    config.chunk_generator = &generator;
    config.provisional_generator = &provisional;
    config.root_level = 11;
    config.root_radius = 1;
    config.max_outstanding_units = max_outstanding_units;
    config.chunk_reads = chunk_reads.Raw();
    if (!service.Initialize(std::move(config), &archive, registry.Raw(), &blocks,
        command_queue.get())) {
        std::cerr << "failed to initialize LFC generation service\n";
        Profiler::SetGlobal(nullptr);
        mi::TaskGraph::DestroySingleton();
        mi::GetInfra().Shutdown();
        mi::DestroyInfra();
        return 1;
    }
    registry->SetChunkExternalLoadSink(
        [&service](const ChunkCoord & coord, ShellCategory category, mi::TaskPriority priority,
            uint64_t load_generation) {
            return service.RequestExactLoad(coord, category, priority, load_generation);
        });

    std::vector<GigaVoxelLFCRequestEnvelope> requests;
    requests.reserve(node_requests.size());
    for (const auto & node : node_requests) {
        auto & envelope = requests.emplace_back();
        envelope.shell = shell_id;
        envelope.request.key = node.key;
        envelope.request.minimum_revision = 2;
        envelope.request.priority = node.priority;
        envelope.request.reason_mask.flags = node.reason_mask;
        envelope.request.needs_payload = true;
    }

    using Clock = std::chrono::steady_clock;
    constexpr auto kTickInterval = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(1.0 / 60.0));
    const auto start = Clock::now();
    auto next_tick = start;
    auto next_report = start;
    uint64_t uploaded_commands = 0;
    size_t final_count = 0;
    const size_t visible_count = static_cast<size_t>(std::count_if(
        node_requests.begin(), node_requests.end(), [](const auto & node) { return node.priority >= 1.5f; }));
    std::cout << "seconds,visible_final,visible_provisional,visible_missing,visible_dependencies,all_final,raster_final,rt_final,generated,generated_chunks,nodes,retained,outstanding,queued,deferred,lod_hits,uploads,base_resident,base_loading,base_budgeted_loads\n";

    // The exact chunks of the optional envelope, nearest to the camera first.
    std::vector<ChunkCoord> exact_coords;
    if (exact_radius > 0) {
        const int32_t layers = std::min<int32_t>(exact_radius, 2);
        for (int32_t dy = -layers; dy <= layers; ++dy) {
            for (int32_t dz = -exact_radius; dz <= exact_radius; ++dz) {
                for (int32_t dx = -exact_radius; dx <= exact_radius; ++dx) {
                    const ChunkCoord coord {camera.x + dx, camera.y + dy, camera.z + dz};
                    if (coord.y < 0 || coord.y >= static_cast<int32_t>(kWorldChunkCountY)) continue;
                    exact_coords.push_back(coord);
                }
            }
        }
        const glm::vec3 camera_position(
            (camera.x + 0.5f) * static_cast<float>(kChunkSizeX),
            (camera.y + 0.5f) * static_cast<float>(kChunkSizeY),
            (camera.z + 0.5f) * static_cast<float>(kChunkSizeZ));
        std::sort(exact_coords.begin(), exact_coords.end(), [&](const ChunkCoord & a, const ChunkCoord & b) {
            return MakeStreamKey(camera_position, ChunkStreamExtent(a))
                < MakeStreamKey(camera_position, ChunkStreamExtent(b));
        });
    }
    size_t exact_requested = 0;
    uint64_t iteration = 0;
    // The app's default budget of the chunk read stage.
    constexpr size_t kChunkReadBudget = 128;
    constexpr uint64_t kEnvelopeStartIterations = 10;

    while (true) {
        const auto now = Clock::now();
        const double elapsed = std::chrono::duration<double>(now - start).count();
        if (elapsed >= duration_seconds || (visible_count > 0 && final_count == visible_count)) break;
        const glm::vec3 camera_position(
            (camera.x + 0.5f) * static_cast<float>(kChunkSizeX),
            (camera.y + 0.5f) * static_cast<float>(kChunkSizeY),
            (camera.z + 0.5f) * static_cast<float>(kChunkSizeZ));
        const bool report = now >= next_report;
        // The tick publishes the snapshot it is asked for.
        if (report) service.RequestNodeDebugInfo();
        streamer->Tick(camera, camera_position);
        streamer->ConsumeDirtySet();
        streamer->ConsumeUnloadedChunks();
        // The envelope asks for all of its exact chunks at once, and a few
        // iterations in: leaves are in flight by then, so some loads are
        // satisfied by a leaf the service is producing, and the chunks are
        // resident while the LOD data is still arriving, which is when a mesh
        // reads the exact chunks across its boundary.
        if (exact_radius > 0 && iteration >= kEnvelopeStartIterations) {
            for (; exact_requested < exact_coords.size(); ++exact_requested) {
                const ChunkCoord coord = exact_coords[exact_requested];
                registry->RequestLoad(coord, ShellCategory::kTerrain, ChunkSim::kInactive,
                    StreamTaskPriority(MakeStreamKey(camera_position, ChunkStreamExtent(coord))));
            }
        }
        if (exact_radius > 0) registry->Advance();
        // Chunks installed by now are copied for the workers before the tick
        // asks for them.
        chunk_reads->Publish(camera_position, kChunkReadBudget);
        service.Tick(camera_position, requests);
        RenderCommand command;
        while (command_queue->Pop(command)) ++uploaded_commands;
        profiler->MergeFrame();
        if (report) {
            size_t provisional_count = 0;
            size_t missing_count = 0;
            size_t dependency_count = 0;
            size_t all_final_count = 0;
            size_t raster_final_count = 0;
            size_t rt_final_count = 0;
            final_count = 0;
            for (const auto & node : node_requests) {
                const LodNodeKey key {{node.key.base_leaf_coord.x, node.key.base_leaf_coord.y,
                    node.key.base_leaf_coord.z}, node.key.level};
                const auto info = service.GetNodeDebugInfo(key);
                const bool is_final = info && info->has_data && info->source_kind == LodSourceKind::kChunkDerived;
                const bool is_provisional = info && info->has_data && info->source_kind == LodSourceKind::kProvisional;
                if (is_final) {
                    ++all_final_count;
                    if ((node.reason_mask & static_cast<uint32_t>(
                        mi::GigaVoxelLFCRequestReasonFlagBits::kRaster)) != 0) ++raster_final_count;
                    if ((node.reason_mask & static_cast<uint32_t>(
                        mi::GigaVoxelLFCRequestReasonFlagBits::kRT)) != 0) ++rt_final_count;
                }
                if (node.priority >= 1.5f) {
                    if (info && info->final_pending) ++dependency_count;
                    if (is_final) ++final_count;
                    else if (is_provisional) ++provisional_count;
                    else ++missing_count;
                }
            }
            std::cout << elapsed << ',' << final_count << ',' << provisional_count << ',' << missing_count
                << ',' << dependency_count << ',' << all_final_count << ',' << raster_final_count
                << ',' << rt_final_count << ','
                << service.GetGeneratedChunkCount() + service.GetGeneratedNodeCount()
                << ',' << service.GetGeneratedChunkCount()
                << ',' << service.GetNodeCount() << ',' << service.GetRetainedNodeCount()
                << ',' << service.GetOutstandingUnitCount() << ',' << service.GetQueuedUnitCount()
                << ',' << service.GetDeferredUnitCount()
                << ',' << service.GetLodHitCount() << ',' << uploaded_commands
                << ',' << registry->GetEntryCount() << ',' << registry->GetLoadingCount()
                << ',' << registry->GetBudgetedLoadCount() << '\n';
            next_report = now + std::chrono::seconds(1);
        }
        ++iteration;
        next_tick += kTickInterval;
        std::this_thread::sleep_until(next_tick);
    }
    service.Close();
    archive.Close();
    registry->CancelAndWaitAll();
    profiler->MergeFrame();
    if (!profiling_path.empty()) WriteProfilingReport(profiling_path, *profiler);
    Profiler::SetGlobal(nullptr);
    streamer = nullptr;
    // Drops the copies and the chunks they keep alive.
    chunk_reads = nullptr;
    registry = nullptr;
    world = nullptr;
    mi::TaskGraph::DestroySingleton();
    mi::GetInfra().Shutdown();
    mi::DestroyInfra();
    return 0;
}
