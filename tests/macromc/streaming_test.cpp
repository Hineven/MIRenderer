/*
 * Created: 2026/06/17
 * Author:  hineven
 * See LICENSE for licensing.
 */

// Streaming stress tests for ChunkStreamer + ChunkRegistry + ChunkMeshingContext.
//
// These tests run the REAL streaming stack (real worldgen tasks on the
// TaskGraph, real registry state machine, real meshing scheduler) headless —
// no RHI / window / renderer. They inject a synthetic camera chunk into
// ChunkStreamer::Tick() to drive the envelope, exactly the seam a future
// console command or ZMQ remote control would use.
//
// Fixture mirrors MeshingSchedulerTest (greedy_meshing_test.cpp): MyInfra(true)
// + TaskGraph(4,0) bootstraps worker threads without any GPU dependency.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "meshing/chunk_streamer.h"
#include "meshing/chunk_meshing_context.h"
#include "meshing/types.h"
#include "profiler/profiler.h"
#include "world/chunk_read_stage.h"
#include "world/chunk_registry.h"
#include "world/chunk_data.h"
#include "world/chunk_coord.h"
#include "world/shell_data.h"
#include "world/world_data.h"
#include "worldgen/simple_terrain_worldgen.h"
#include "worldgen/empty_worldgen.h"
#include "registry/block_registry.h"
#include "core/infra.h"
#include "core/task.h"
#include "infra_impl/infra.h"

using namespace macromc;

namespace {
// Small radius so tests stay fast. The registry envelope includes the
// simulation region, its halo, and one additional mesh-only outer ring.
constexpr int kTestRadius = 2;
constexpr int kTestVerticalLayers = 6;
constexpr size_t EnvelopeSizeFor(int radius) {
    const auto side = 2 * radius + 5;
    return size_t(side) * size_t(side) * kTestVerticalLayers;
}

// Pending-count only tracks queued work. TaskGroup completion waits also cover
// workers that have dequeued a task but are still writing its result.
void WaitForPendingTasks(ChunkRegistry & registry, ChunkMeshingContext & ctx) {
    registry.WaitForAll();
    ctx.WaitForAll();
}

// Run the streamer for a few ticks, letting the TaskGraph's worldgen workers
// catch up, then drain pending tasks so all in-flight generation is settled.
// Returns the list of chunks that became dirty over those ticks (so a test can
// assert on mesh readiness without coupling to exact worldgen timing).
std::unordered_set<ChunkCoord, ChunkCoordHash> RunTicksAndDrain(
    ChunkStreamer& streamer, ChunkRegistry & registry, ChunkMeshingContext & ctx,
    ChunkCoord cam_chunk, int ticks) {
    std::unordered_set<ChunkCoord, ChunkCoordHash> all_dirty;
    for (int i = 0; i < ticks; ++i) {
        streamer.Tick(cam_chunk);
        auto d = streamer.ConsumeDirtySet();
        all_dirty.insert(d.begin(), d.end());
    }
    WaitForPendingTasks(registry, ctx);
    // One more tick to harvest any generation that finished during the wait.
    streamer.Tick(cam_chunk);
    auto d = streamer.ConsumeDirtySet();
    all_dirty.insert(d.begin(), d.end());
    return all_dirty;
}

// Streamer config from integer chunk-layer radii. `visual_layers` <= sim
// layers (+ halo) collapses the visual ring to nothing (sim-only envelope);
// visual_layers > sim layers + 1 extends the union envelope with kInactive
// visual-only chunks.
ChunkStreamer::Config MakeConfigLayers(int sim_layers, int visual_layers, double grace_seconds) {
    ChunkStreamer::Config cfg;
    cfg.horizontal_sim_distance = sim_layers * static_cast<int>(kChunkSizeX);
    cfg.vertical_sim_distance = static_cast<int>(kChunkSizeY);
    cfg.horizontal_visual_distance = visual_layers * static_cast<int>(kChunkSizeX);
    cfg.unload_grace_seconds = grace_seconds;
    return cfg;
}
} // namespace

// ============================================================================
// Fixture: BlockRegistry + infra + TaskGraph + ChunkRegistry + worldgen wiring
// + ChunkMeshingContext + ChunkStreamer. Mirrors MeshingSchedulerTest.
// ============================================================================
class StreamingStressTest : public ::testing::Test {
protected:
    void SetUp() override {
        GetGlobalBlockRegistry().RegisterBuiltinBlocks();
        mi::TransferInfra(std::make_unique<mi::MyInfra>(true));
        mi::GetInfra().Init();
        mi::TaskGraph::InitializeSingleton(4, 0);

        // WorldData owns chunk data; ChunkRegistry tracks state only. Mirror
        // the app's ownership split (see MacroMCApp::InitWorldSubsystems).
        world_ = mi::Create<WorldData>();
        auto terrain_shell = world_->CreateShell(ShellCategory::kTerrain);
        primary_terrain_shell_ = terrain_shell ? terrain_shell->GetId() : kInvalidShellId;

        registry_ = mi::Create<ChunkRegistry>();
        // Workers read copies of the chunks. The stage takes them from the
        // terrain shell, as in the app.
        reads_ = mi::Create<ChunkReadStage>(
            [this](const ChunkCoord& coord) -> mi::TRef<ChunkData> {
                auto shell = world_->GetShell(primary_terrain_shell_);
                return shell ? shell->GetChunk(coord) : nullptr;
            });
        ctx_ = ChunkMeshingContext::Create(GetGlobalBlockRegistry(), reads_.Raw());

        // Wire worldgens (same adapter pattern as MacroMCApp::InitWorldSubsystems).
        macromc::WorldShellData* null_shell = nullptr;
        terrain_gen_fn_ = [gen = &terrain_worldgen_, null_shell](
                              const ChunkCoord& coord, ChunkData* out_data) {
            gen->GenerateChunk(null_shell, coord, out_data);
        };
        empty_gen_fn_ = [gen = &empty_worldgen_, null_shell](
                            const ChunkCoord& coord, ChunkData* out_data) {
            gen->GenerateChunk(null_shell, coord, out_data);
        };
        registry_->RegisterGenerator(ShellCategory::kTerrain, &terrain_gen_fn_);
        registry_->RegisterGenerator(ShellCategory::kEmpty, &empty_gen_fn_);

        // Ownership sinks: registry hands owning TRef to the terrain shell,
        // keeps the returned non-owning pointer. Remove sink drops the owner.
        registry_->SetChunkInstallSink(
            [this](const ChunkCoord& coord, ShellCategory /*cat*/, mi::TRef<ChunkData> chunk) -> ChunkData* {
                auto shell = world_->GetShell(primary_terrain_shell_);
                if (!shell) return nullptr;
                ChunkData* raw = chunk.Raw();
                shell->SetChunk(coord, std::move(chunk));
                return raw;
            });
        registry_->SetChunkRemoveSink(
            [this](const ChunkCoord& coord) {
                auto shell = world_->GetShell(primary_terrain_shell_);
                if (shell) shell->RemoveChunk(coord);
            });

        ChunkStreamer::Config cfg;
        cfg.horizontal_sim_distance = kTestRadius * static_cast<int>(kChunkSizeX);
        cfg.vertical_sim_distance = static_cast<int>(kChunkSizeY);
        // Keep the fixture's visual radius inside the simulation halo so the
        // existing tests only add the common mesh-only outer ring.
        cfg.horizontal_visual_distance = cfg.horizontal_sim_distance;
        cfg.unload_grace_seconds = 0.05;  // short, so grace tests can sleep briefly
        streamer_ = ChunkStreamer::Create(cfg);
        streamer_->SetRegistry(registry_.Raw());
        streamer_->SetMeshingContext(ctx_.Raw());

        // Profiler: install as global so worldgen/mesh worker scopes + counters
        // record. Reset between tests via TearDown.
        profiler_ = Profiler::Create();
        Profiler::SetGlobal(profiler_.Raw());
    }

    void TearDown() override {
        // Drain any in-flight worker tasks BEFORE tearing down the subsystems.
        // worldgen/mesh tasks reach into the registry + the global profiler; if
        // they're still running when we destroy those, it's a use-after-free.
        // (Some tests dispatch work without waiting — e.g. JitterAcrossBorder.)
        WaitForPendingTasks(*registry_, *ctx_);
        Profiler::SetGlobal(nullptr);
        profiler_ = nullptr;
        streamer_ = nullptr;
        ctx_ = nullptr;
        reads_ = nullptr;
        registry_ = nullptr;  // drops non-owning ChunkData* refs
        world_ = nullptr;     // releases the owning TRef<ChunkData> storage
        mi::TaskGraph::DestroySingleton();
        mi::GetInfra().Shutdown();
        mi::DestroyInfra();
    }

    // S1b and S2 (replica), as the app runs them: register the ready chunks of
    // `dirty`, have the chunk read stage copy them and their registered face
    // neighbours, then start the mesh of each one whose neighbourhood is
    // complete. Requests that wait stay in `dirty`; `started` collects the
    // chunks whose mesh was started.
    std::vector<mi::TaskRef> MeshDirty(std::unordered_set<ChunkCoord, ChunkCoordHash>& dirty,
                                       ChunkCoord camera_chunk,
                                       std::unordered_set<ChunkCoord, ChunkCoordHash>* started = nullptr) {
        const glm::vec3 camera(ChunkCoordToBlockOrigin(camera_chunk)
                               + glm::ivec3(kChunkSizeX / 2, kChunkSizeY / 2, kChunkSizeZ / 2));
        for (auto it = dirty.begin(); it != dirty.end();) {
            const ChunkCoord coord = *it;
            if (!registry_->Find(coord)) {
                it = dirty.erase(it);
                continue;
            }
            ctx_->RegisterChunk(coord);
            ctx_->RequestChunkReads(coord);
            ++it;
        }
        reads_->Publish(camera, 4096);
        std::vector<mi::TaskRef> tasks;
        for (auto it = dirty.begin(); it != dirty.end();) {
            auto task = ctx_->RequestMesh(*it, camera);
            if (task) {
                tasks.push_back(task);
                if (started) started->insert(*it);
                it = dirty.erase(it);
            } else {
                ++it;
            }
        }
        return tasks;
    }

    // Helper: fully drain worldgen for the current camera position and return
    // how many registry entries are present (ready + loading).
    size_t DrainAndCountEntries() {
        // worldgen is fast for small radius; a few ticks + drain is enough.
        for (int i = 0; i < 5; ++i) {
            streamer_->Tick(last_cam_);
            (void)streamer_->ConsumeDirtySet();
        }
        WaitForPendingTasks(*registry_, *ctx_);
        streamer_->Tick(last_cam_);
        (void)streamer_->ConsumeDirtySet();
        return registry_->GetEntryCount();
    }

    macromc::SimpleTerrainWorldgen terrain_worldgen_{12345};
    macromc::EmptyWorldgen empty_worldgen_;
    ChunkGeneratorFn terrain_gen_fn_;
    ChunkGeneratorFn empty_gen_fn_;

    mi::TRef<WorldData> world_;
    ShellId primary_terrain_shell_ = kInvalidShellId;
    mi::TRef<ChunkRegistry> registry_;
    mi::TRef<ChunkReadStage> reads_;
    mi::TRef<ChunkMeshingContext> ctx_;
    mi::TRef<ChunkStreamer> streamer_;
    mi::TRef<Profiler> profiler_;
    ChunkCoord last_cam_{0, 2, 0};  // tracks the last cam_chunk fed to Tick()
};

// ============================================================================
// 1. Walking in a line: chunks load near the player and the far ones eventually
//    enter the grace queue (and unload after grace). Envelope size is constant.
// ============================================================================
TEST_F(StreamingStressTest, WalksInLine_ChunksLoadAndUnloadGracefully) {
    // Seed the initial envelope and let worldgen settle.
    last_cam_ = {0, 2, 0};
    RunTicksAndDrain(*streamer_, *registry_, *ctx_, last_cam_, 3);

    // The envelope should be the full chebyshev ball around the camera.
    EXPECT_EQ(streamer_->GetEnvelopeSize(), EnvelopeSizeFor(kTestRadius));

    // Walk +X for a while. After each step the far -X chunks should leave the
    // envelope and enter the grace queue; the near +X chunks should load.
    size_t pending_seen = 0;
    for (int step = 1; step <= 20; ++step) {
        last_cam_ = {step, 2, 0};
        streamer_->Tick(last_cam_);
        (void)streamer_->ConsumeDirtySet();

        // Envelope size stays constant as we walk — this is the core invariant.
        EXPECT_EQ(streamer_->GetEnvelopeSize(), EnvelopeSizeFor(kTestRadius));

        // Chunks far behind us (-X) that left the envelope should accumulate in
        // the grace queue (not yet unloaded, since the loop runs far faster than
        // the grace window). This proves exits are tracked.
        pending_seen = std::max(pending_seen, streamer_->GetPendingUnloadCount());
    }
    // We walked far enough that exits must have started queueing.
    EXPECT_GT(pending_seen, 0u);

    // Registry entries are bounded: envelope + grace backlog. Walking 20 steps
    // with a 7-wide (R+1=3) front advances ~7 new chunks per step, but grace
    // holds the ones behind. The total never grows without bound; assert it's
    // well under the naive worst case (20 steps * front width).
    size_t entries_during_walk = registry_->GetEntryCount();
    EXPECT_LE(entries_during_walk, EnvelopeSizeFor(kTestRadius) * 5);

    // Now let the grace window expire and tick again. Chunks that left the
    // envelope get unloaded, so the registry shrinks back toward just the
    // current envelope. (grace = 0.05s in the fixture config.)
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    streamer_->Tick(last_cam_);
    (void)streamer_->ConsumeDirtySet();

    // After grace flush, entries are bounded by the envelope again (unload
    // tears down each expired chunk). Allow a little slack for chunks that
    // finished worldgen right at the boundary.
    size_t entries_after_grace = registry_->GetEntryCount();
    EXPECT_LE(entries_after_grace, EnvelopeSizeFor(kTestRadius) + 5)
        << "grace-flushed registry should be near the envelope size, got "
        << entries_after_grace;
    // And critically, the pending-unload queue drained significantly.
    EXPECT_LT(streamer_->GetPendingUnloadCount(), pending_seen);
}

// ============================================================================
// 2. Jitter across a chunk border: a chunk near the seam must not thrash
//    load/unload. The grace queue absorbs the oscillation.
// ============================================================================
TEST_F(StreamingStressTest, JitterAcrossBorder_NoThrashLoad) {
    last_cam_ = {0, 2, 0};
    RunTicksAndDrain(*streamer_, *registry_, *ctx_, last_cam_, 3);
    size_t entries_before = registry_->GetEntryCount();

    // Bounce between (0,0) and (1,0) 20 times. With grace=0.05s this is far
    // faster than the grace window, so no chunk should actually unload.
    for (int i = 0; i < 20; ++i) {
        last_cam_ = {(i % 2), 2, 0};
        streamer_->Tick(last_cam_);
        (void)streamer_->ConsumeDirtySet();
    }
    // The union of the two envelopes is only slightly larger than one (a column
    // shifts by one), so entries must not explode. Grace prevents unload here.
    size_t entries_after = registry_->GetEntryCount();
    EXPECT_LE(entries_after, entries_before + EnvelopeSizeFor(kTestRadius));
    // And critically, no chunk should have been unloaded mid-jitter (grace not
    // expired): the pending-unload set may be non-empty, but the registry did
    // not shrink below the single-envelope baseline.
    EXPECT_GE(entries_after, EnvelopeSizeFor(kTestRadius));
}

// ============================================================================
// 3. Regression: a chunk that leaves the envelope while still kLoading must be
//    tracked for unload (the envelope set — not a registry ready-snapshot — is
//    the source of truth). Previously a kLoading chunk that exited would be
//    missed and become an orphan.
// ============================================================================
TEST_F(StreamingStressTest, OrphanChunk_KLoadingExitIsTracked) {
    // Use a fresh streamer with zero grace so we can deterministically force an
    // unload right after exit, regardless of wall-clock timing. Sim-only
    // envelope (visual <= sim radius) to keep this test's original semantics.
    auto fast_streamer = ChunkStreamer::Create(MakeConfigLayers(kTestRadius, kTestRadius, 0.0));
    fast_streamer->SetRegistry(registry_.Raw());
    fast_streamer->SetMeshingContext(ctx_.Raw());

    // Step 1: stand at (0,0) and tick ONCE. This issues RequestLoad for the
    // whole envelope; most chunks are still kLoading (worldgen hasn't run yet).
    fast_streamer->Tick({0, 2, 0});
    (void)fast_streamer->ConsumeDirtySet();
    // Confirm we have loading entries (worldgen not yet drained).
    size_t entries_after_one_tick = registry_->GetEntryCount();
    ASSERT_GT(entries_after_one_tick, 0u);

    // Step 2: jump far away (outside the old envelope entirely). Every chunk
    // from the (0,0) envelope is now an exit — including kLoading ones. With
    // zero grace, the next Tick must flush (unload) all of them.
    ChunkCoord far_away{1000, 2, 1000};
    fast_streamer->Tick(far_away);
    (void)fast_streamer->ConsumeDirtySet();

    // The (0,0) envelope chunks must all be gone from the registry now: zero
    // grace means FlushGraceQueue unloaded every exit, kLoading or not. This is
    // the orphan-chunk regression guard.
    for (int cy = 0; cy <= 4; ++cy) {
        for (int dx = -(kTestRadius+1); dx <= (kTestRadius+1); ++dx) {
            for (int dz = -(kTestRadius+1); dz <= (kTestRadius+1); ++dz) {
                EXPECT_FALSE(registry_->Has({dx, cy, dz}))
                    << "chunk {" << dx << "," << cy << "," << dz << "} should have been unloaded";
            }
        }
    }
    // But the far-away envelope loaded instead.
    EXPECT_TRUE(registry_->Has(far_away));
}

TEST_F(StreamingStressTest, VerticalSimulationUsesThreeLayersAndReconcilesOverlap) {
    last_cam_ = {0, 2, 0};
    streamer_->Tick(last_cam_);
    for (int cy = 0; cy <= 4; ++cy) {
        ASSERT_TRUE(registry_->Has({0, cy, 0}));
        const auto expected = (cy >= 1 && cy <= 3) ? ChunkSim::kActive : ChunkSim::kBorderline;
        EXPECT_EQ(registry_->GetSimState({0, cy, 0}), expected);
    }

    // Crossing one Y layer must update retained chunks in both directions.
    last_cam_ = {0, 3, 0};
    streamer_->Tick(last_cam_);
    int active_layers = 0;
    for (int cy = 0; cy < static_cast<int>(kWorldChunkCountY); ++cy) {
        const ChunkCoord coord{0, cy, 0};
        if (!registry_->Has(coord)) continue;
        if (registry_->GetSimState(coord) == ChunkSim::kActive) ++active_layers;
        if (cy >= 1 && cy <= 5) {
            const auto expected = (cy >= 2 && cy <= 4) ? ChunkSim::kActive : ChunkSim::kBorderline;
            EXPECT_EQ(registry_->GetSimState(coord), expected);
        }
    }
    EXPECT_EQ(active_layers, 3);
}

TEST_F(StreamingStressTest, VerticalEnvelopeClipsAtWorldBounds) {
    last_cam_ = {0, 0, 0};
    streamer_->Tick(last_cam_);
    EXPECT_EQ(streamer_->GetEnvelopeSize(), size_t(2 * kTestRadius + 5) * (2 * kTestRadius + 5) * 4);
    EXPECT_FALSE(registry_->Has({0, -1, 0}));
    EXPECT_EQ(registry_->GetSimState({0, 0, 0}), ChunkSim::kActive);
    EXPECT_EQ(registry_->GetSimState({0, 1, 0}), ChunkSim::kActive);
    EXPECT_EQ(registry_->GetSimState({0, 2, 0}), ChunkSim::kBorderline);

    last_cam_ = {0, static_cast<int>(kWorldChunkCountY) - 1, 0};
    streamer_->Tick(last_cam_);
    EXPECT_EQ(streamer_->GetEnvelopeSize(), size_t(2 * kTestRadius + 5) * (2 * kTestRadius + 5) * 4);
    EXPECT_FALSE(registry_->Has({0, static_cast<int>(kWorldChunkCountY), 0}));
    EXPECT_EQ(registry_->GetSimState({0, 62, 0}), ChunkSim::kActive);
    EXPECT_EQ(registry_->GetSimState({0, 63, 0}), ChunkSim::kActive);
    EXPECT_EQ(registry_->GetSimState({0, 61, 0}), ChunkSim::kBorderline);
}

// ============================================================================
// Visual envelope: an independent visual (render) radius larger than the sim
// radius extends the union envelope with kInactive visual-only chunks. Sim
// states degrade kActive -> kBorderline -> kInactive as the player walks away
// instead of unloading, and only exits of the FULL union envelope grace-unload
// (reporting coords so the app can issue renderer host-record removals).
// Config: sim 1 XZ layer (32m), visual 3 XZ layers (96m), vertical 1 layer.
// Union envelope = XZ radius max(3, 1+1)+1=4, Y radius 1+2=3.
// At camera cy=2 the lower mesh-only layer is clipped, giving 9x9x6 = 486.
// ============================================================================
TEST_F(StreamingStressTest, VisualEnvelope_UnionExtendsEnvelopeAndDegradesSimStates) {
    auto streamer = ChunkStreamer::Create(MakeConfigLayers(1, 3, 0.05));
    streamer->SetRegistry(registry_.Raw());
    streamer->SetMeshingContext(ctx_.Raw());

    streamer->Tick({0, 2, 0});
    (void)streamer->ConsumeDirtySet();

    EXPECT_EQ(streamer->GetEnvelopeSize(), size_t(9) * 9 * 6);

    // Sim classification is positional and applied at load request time, so it
    // is observable before worldgen finishes.
    EXPECT_EQ(registry_->GetSimState({0, 2, 0}), ChunkSim::kActive);      // core
    EXPECT_EQ(registry_->GetSimState({1, 2, 1}), ChunkSim::kActive);      // core, XZ+Y edge
    EXPECT_EQ(registry_->GetSimState({2, 2, 0}), ChunkSim::kBorderline);  // sim halo ring (R+1=2) kept
    EXPECT_EQ(registry_->GetSimState({0, 4, 0}), ChunkSim::kBorderline);  // vertical halo layer (RY+1=2)
    EXPECT_EQ(registry_->GetSimState({3, 2, 0}), ChunkSim::kInactive);    // visual-only (halo < xz <= RV)
    EXPECT_EQ(registry_->GetSimState({3, 4, 0}), ChunkSim::kInactive);    // visual-only at halo Y edge

    // Visual-only chunks are real registry loads. The next ring exists only
    // for meshing neighbor reads, and anything beyond it is outside.
    EXPECT_TRUE(registry_->Has({3, 2, 0}));
    EXPECT_FALSE(streamer->IsMeshHalo({3, 2, 0}));
    EXPECT_TRUE(registry_->Has({4, 2, 0}));
    EXPECT_TRUE(streamer->IsMeshHalo({4, 2, 0}));
    EXPECT_FALSE(streamer->IsInEnvelope({5, 2, 0}));

    // The dirty set spans the whole union envelope (visual-only chunks mesh
    // through the same S2 pipeline as sim chunks).
    auto dirty = RunTicksAndDrain(*streamer, *registry_, *ctx_, {0, 2, 0}, 2);
    EXPECT_GT(dirty.count(ChunkCoord{3, 2, 0}), 0u)
        << "visual-only chunk should be marked dirty once ready";
}

TEST_F(StreamingStressTest, VisualToMeshHaloRemovesRendererHostWithoutRegistryUnload) {
    auto streamer = ChunkStreamer::Create(MakeConfigLayers(1, 3, 10.0));
    streamer->SetRegistry(registry_.Raw());
    streamer->SetMeshingContext(ctx_.Raw());

    streamer->Tick({0, 2, 0});
    (void)streamer->ConsumeDirtySet();
    (void)streamer->ConsumeUnloadedChunks();

    const ChunkCoord trailing_visual{-3, 2, 0};
    streamer->Tick({1, 2, 0});
    auto removals = streamer->ConsumeUnloadedChunks();
    EXPECT_EQ(std::count(removals.begin(), removals.end(), trailing_visual), 1);
    EXPECT_TRUE(streamer->IsMeshHalo(trailing_visual));
    EXPECT_TRUE(registry_->Has(trailing_visual))
        << "visual removal must not tear down the meshing halo's voxel data";

    streamer->Tick({0, 2, 0});
    auto dirty = streamer->ConsumeDirtySet();
    EXPECT_GT(dirty.count(trailing_visual), 0u)
        << "re-entering visual must restore a mesh without another worldgen completion";
}

TEST_F(StreamingStressTest, GenerationBudgetDrainsWithoutCameraMovement) {
    auto config = MakeConfigLayers(1, 3, 0.05);
    config.max_inflight_generations = 64;
    auto streamer = ChunkStreamer::Create(config);
    streamer->SetRegistry(registry_.Raw());
    streamer->SetMeshingContext(ctx_.Raw());

    constexpr size_t envelope_size = size_t(9) * 9 * 6;
    streamer->Tick({0, 2, 0});
    EXPECT_EQ(registry_->GetEntryCount(), size_t(64));
    for (size_t tick = 0; tick < 16 && registry_->GetEntryCount() < envelope_size; ++tick) {
        const size_t previous = registry_->GetEntryCount();
        WaitForPendingTasks(*registry_, *ctx_);
        streamer->Tick({0, 2, 0});
        EXPECT_EQ(streamer->GetEnvelopeSize(), envelope_size);
        EXPECT_GE(registry_->GetEntryCount(), previous);
        (void)streamer->ConsumeDirtySet();
    }
    EXPECT_EQ(registry_->GetEntryCount(), envelope_size);
    EXPECT_TRUE(registry_->Has({4, 2, 0}));
}

TEST_F(StreamingStressTest, VisualOnlyChunk_StaysResidentAfterLeavingSimHalo) {
    auto streamer = ChunkStreamer::Create(MakeConfigLayers(1, 3, 0.05));
    streamer->SetRegistry(registry_.Raw());
    streamer->SetMeshingContext(ctx_.Raw());

    last_cam_ = {0, 2, 0};
    RunTicksAndDrain(*streamer, *registry_, *ctx_, last_cam_, 2);
    ASSERT_TRUE(registry_->Has({0, 2, 0}));

    // Walk away: the chunk behind us degrades core -> halo -> visual-only but
    // never exits the union envelope, so it must never unload.
    last_cam_ = {2, 2, 0};
    streamer->Tick(last_cam_);
    (void)streamer->ConsumeUnloadedChunks();
    ASSERT_TRUE(streamer->IsInEnvelope({0, 2, 0}));
    EXPECT_EQ(registry_->GetSimState({0, 2, 0}), ChunkSim::kBorderline);

    last_cam_ = {3, 2, 0};
    streamer->Tick(last_cam_);
    (void)streamer->ConsumeUnloadedChunks();
    ASSERT_TRUE(streamer->IsInEnvelope({0, 2, 0}));
    EXPECT_EQ(registry_->GetSimState({0, 2, 0}), ChunkSim::kInactive);

    // Past the grace window (0.05s) the chunk must STILL be resident: leaving
    // the sim halo is a sim-state demotion, not an unload. Chunks that did exit
    // the union envelope on the way (the x=-3..-2 columns) flush here instead.
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    streamer->Tick(last_cam_);
    auto unloaded = streamer->ConsumeUnloadedChunks();
    EXPECT_TRUE(registry_->Has({0, 2, 0})) << "visual-only chunk must not grace-unload";
    EXPECT_FALSE(streamer->IsPendingUnload({0, 2, 0}));
    EXPECT_EQ(std::count(unloaded.begin(), unloaded.end(), ChunkCoord{0, 2, 0}), 0);
}

TEST_F(StreamingStressTest, LeaveVisualEnvelope_GraceUnloadReportsCoordsForRendererRemoval) {
    // Zero grace: exits flush on the very tick they are queued, deterministic.
    auto streamer = ChunkStreamer::Create(MakeConfigLayers(1, 3, 0.0));
    streamer->SetRegistry(registry_.Raw());
    streamer->SetMeshingContext(ctx_.Raw());

    streamer->Tick({0, 2, 0});
    (void)streamer->ConsumeDirtySet();
    ASSERT_TRUE(registry_->Has({0, 2, 0}));  // sim core
    ASSERT_TRUE(registry_->Has({2, 2, 0}));  // sim halo
    ASSERT_TRUE(registry_->Has({3, 2, 0}));  // visual-only
    const size_t envelope_before = streamer->GetEnvelopeSize();
    ASSERT_EQ(envelope_before, size_t(9) * 9 * 6);

    // Jump far beyond the visual radius: every envelope chunk exits and (zero
    // grace) flushes on the same tick.
    const ChunkCoord far_cam{100, 2, 0};
    streamer->Tick(far_cam);
    (void)streamer->ConsumeDirtySet();

    // App-side replica of MacroMCApp::StageS0's unload drain: every reported
    // coord becomes a renderer host-record removal (DestroyChunkMeshCmd).
    std::unordered_set<ChunkCoord, ChunkCoordHash> pending_removals;
    for (const auto& coord : streamer->ConsumeUnloadedChunks()) {
        pending_removals.insert(coord);
    }

    // Every exited chunk is reported exactly once — sim core, halo ring, and
    // visual-only alike — and none survive in the registry.
    EXPECT_EQ(pending_removals.size(), envelope_before);
    EXPECT_EQ(pending_removals.count({0, 2, 0}), 1u);
    EXPECT_EQ(pending_removals.count({2, 2, 0}), 1u);
    EXPECT_EQ(pending_removals.count({3, 2, 0}), 1u);
    EXPECT_FALSE(registry_->Has({0, 2, 0}));
    EXPECT_FALSE(registry_->Has({3, 2, 0}));
    // The new envelope loaded instead and is not part of the removal output.
    EXPECT_TRUE(registry_->Has(far_cam));
    EXPECT_EQ(pending_removals.count(far_cam), 0u);

    // Drain-once semantics: a second consume returns nothing new.
    EXPECT_TRUE(streamer->ConsumeUnloadedChunks().empty());
}

// ============================================================================
// 4. When a chunk becomes ready, its already-resident neighbours are marked
//    dirty (so S2 can re-mesh them to cull the now-shared boundary faces).
// ============================================================================
TEST_F(StreamingStressTest, NewlyReadyMarksNeighboursDirty) {
    last_cam_ = {0, 2, 0};
    // Tick once to issue loads; drain worldgen so everything becomes ready.
    auto dirty = RunTicksAndDrain(*streamer_, *registry_, *ctx_, last_cam_, 1);

    // The center chunk (0,2,0) became ready this pass -> it's dirty.
    EXPECT_TRUE(dirty.count(ChunkCoord{0, 2, 0}) > 0);
    // Its neighbours also became ready and should be dirty too. Pick an
    // in-envelope neighbour and confirm.
    ChunkCoord neighbour{1, 2, 0};
    ASSERT_TRUE(streamer_->IsInEnvelope(neighbour));
    EXPECT_TRUE(dirty.count(neighbour) > 0)
        << "resident neighbour of a newly-ready chunk should be marked dirty";
}

// ============================================================================
// 5. ConsumeDirtySet drains: after consuming, the dirty set is empty until the
//    next Advance produces new ready chunks.
// ============================================================================
TEST_F(StreamingStressTest, ConsumeDirtySetDrainsUntilNextHarvest) {
    last_cam_ = {0, 2, 0};
    auto dirty = RunTicksAndDrain(*streamer_, *registry_, *ctx_, last_cam_, 1);
    ASSERT_FALSE(dirty.empty());
    // After consuming, the streamer's dirty set is empty.
    EXPECT_EQ(streamer_->GetDirtySetSize(), 0u);
    // A tick with no new completions produces no dirty entries.
    streamer_->Tick(last_cam_);
    EXPECT_EQ(streamer_->GetDirtySetSize(), 0u);
    (void)streamer_->ConsumeDirtySet();
}

// ============================================================================
// 5b. A block edit marks its chunk, and a face neighbour on whose shared face
//     the block lies. Edge and corner neighbours share no face with the block.
// ============================================================================
TEST_F(StreamingStressTest, BlockEditMarksTheChunkAndTheTouchedFaceNeighbourDirty) {
    last_cam_ = {0, 2, 0};
    RunTicksAndDrain(*streamer_, *registry_, *ctx_, last_cam_, 2);
    ASSERT_TRUE(streamer_->ConsumeDirtySet().empty());

    const ChunkCoord centre{1, 2, 0};
    const ChunkCoord plus_x{2, 2, 0};
    const ChunkCoord minus_x{0, 2, 0};
    const ChunkCoord below{1, 1, 0};
    const ChunkCoord minus_z{1, 2, -1};
    ASSERT_TRUE(registry_->Find(centre));
    ASSERT_TRUE(registry_->Find(plus_x));

    // A block in the interior of the chunk.
    streamer_->MarkBlockEdited(glm::ivec3{1 * static_cast<int>(kChunkSizeX) + 5,
                                          2 * static_cast<int>(kChunkSizeY) + 5, 5});
    auto dirty = streamer_->ConsumeDirtySet();
    ASSERT_EQ(dirty.size(), 1u);
    EXPECT_EQ(dirty.count(centre), 1u);

    // A block on the +x face: the chunk and its +x neighbour.
    streamer_->MarkBlockEdited(glm::ivec3{1 * static_cast<int>(kChunkSizeX) + 31,
                                          2 * static_cast<int>(kChunkSizeY) + 5, 5});
    dirty = streamer_->ConsumeDirtySet();
    ASSERT_EQ(dirty.size(), 2u);
    EXPECT_EQ(dirty.count(centre), 1u);
    EXPECT_EQ(dirty.count(plus_x), 1u);

    // The corner block at local (0, 0, 0): the -x, -y and -z neighbours share
    // a face with it.
    streamer_->MarkBlockEdited(glm::ivec3{1 * static_cast<int>(kChunkSizeX),
                                          2 * static_cast<int>(kChunkSizeY), 0});
    dirty = streamer_->ConsumeDirtySet();
    ASSERT_EQ(dirty.size(), 4u);
    EXPECT_EQ(dirty.count(centre), 1u);
    EXPECT_EQ(dirty.count(minus_x), 1u);
    EXPECT_EQ(dirty.count(below), 1u);
    EXPECT_EQ(dirty.count(minus_z), 1u);
}

// ============================================================================
// 5c. After an edit the re-mesh reads the edited chunk: the resident object
//     stays the same, the new mesh has the placed block, and a copy taken
//     before the edit keeps the old blocks.
// ============================================================================
TEST_F(StreamingStressTest, EditedChunkRemeshesFromTheEditedChunk) {
    last_cam_ = {0, 2, 0};
    auto dirty = RunTicksAndDrain(*streamer_, *registry_, *ctx_, last_cam_, 2);
    const ChunkCoord coord{0, 2, 0};
    ASSERT_TRUE(dirty.count(coord));

    std::vector<mi::TaskRef> mesh_tasks;
    for (int pass = 0; pass < 2; ++pass) {
        auto tasks = MeshDirty(dirty, last_cam_);
        mesh_tasks.insert(mesh_tasks.end(), tasks.begin(), tasks.end());
    }
    mi::TaskGraph::Get().WaitForTasks(mesh_tasks);
    auto first = ctx_->GetResult(coord);
    ASSERT_TRUE(first);

    // A copy of the chunk before the edit, as a worker dispatched earlier
    // holds one.
    const mi::TRef<ChunkData> before = reads_->Acquire(coord);
    ASSERT_TRUE(before);

    // The edit, as S1 performs it: the resident chunk changes in place.
    const glm::ivec3 block{16, 2 * static_cast<int>(kChunkSizeY) + 60, 16};
    const glm::ivec3 local = BlockWorldToLocal(block);
    auto shell = world_->GetShell(primary_terrain_shell_);
    const mi::TRef<ChunkData> chunk = shell->GetChunk(coord);
    ASSERT_TRUE(chunk);
    ASSERT_EQ(chunk->GetBlockId(local.x, local.y, local.z), kAirBlockId);
    chunk->SetBlock(local.x, local.y, local.z, BuiltinBlocks::kGrassId);
    streamer_->MarkBlockEdited(block);
    dirty = streamer_->ConsumeDirtySet();
    ASSERT_EQ(dirty.size(), 1u);

    // The copy of the edited chunk is stale until the next chunk read stage.
    EXPECT_FALSE(reads_->Acquire(coord));
    const auto tasks = MeshDirty(dirty, last_cam_);
    ASSERT_EQ(tasks.size(), 1u);
    mi::TaskGraph::Get().WaitForTasks(tasks);
    auto second = ctx_->GetResult(coord);
    ASSERT_TRUE(second);

    // The subchunk of the placed block had no triangles and now has the six
    // faces of a block surrounded by air.
    const uint8_t subchunk = ChunkLocalToSubChunkIndex(local.x, local.y, local.z);
    ASSERT_EQ(before->GetSubChunk(subchunk).GetState(), SubChunkState::kEmpty);
    EXPECT_TRUE(first->subchunk_meshes[subchunk].IsEmpty());
    EXPECT_EQ(second->subchunk_meshes[subchunk].GetTriangleCount(), 12u);
    EXPECT_EQ(second->GetTotalTriangleCount(), first->GetTotalTriangleCount() + 12u);

    // The object in the registry is the one that was edited. The copy taken
    // before the edit still has the old blocks; the current copy has the new
    // one.
    EXPECT_EQ(registry_->Find(coord), chunk.Raw());
    EXPECT_EQ(shell->GetChunk(coord).Raw(), chunk.Raw());
    EXPECT_EQ(chunk->GetBlockId(local.x, local.y, local.z), BuiltinBlocks::kGrassId);
    EXPECT_EQ(before->GetBlockId(local.x, local.y, local.z), kAirBlockId);
    const mi::TRef<ChunkData> after = reads_->Acquire(coord);
    ASSERT_TRUE(after);
    EXPECT_NE(after.Raw(), before.Raw());
    EXPECT_EQ(after->GetBlockId(local.x, local.y, local.z), BuiltinBlocks::kGrassId);
}

// ============================================================================
// 6. S2→S3 pipeline: dirty chunks get meshed (S2), and the results can be
//    polled via GetResult (S3). This mirrors the app's StageS2/StageS3 logic
//    but drives it through the public meshing-context API, verifying that a
//    chunk requested in S2 produces a non-empty mesh result pollable in S3
//    once the worker finishes. (The in-flight/pending containers themselves
//    are app-internal; this test exercises the GetResult contract they rely on.)
// ============================================================================
TEST_F(StreamingStressTest, S3PollsCompletedMeshesFromS2) {
    last_cam_ = {0, 2, 0};
    // S0: produce some ready + dirty chunks.
    auto dirty = RunTicksAndDrain(*streamer_, *registry_, *ctx_, last_cam_, 2);
    ASSERT_FALSE(dirty.empty());

    // S1b and S2 (replica): register each ready chunk, let the chunk read stage
    // copy it, and let RequestMesh defer it until all six in-world face
    // neighbors are registered. Deferred requests persist into the next pass
    // rather than being dispatched with a partial neighborhood.
    std::unordered_set<ChunkCoord, ChunkCoordHash> in_flight;
    std::vector<mi::TaskRef> mesh_tasks;
    for (int pass = 0; pass < 2; ++pass) {
        auto tasks = MeshDirty(dirty, last_cam_, &in_flight);
        mesh_tasks.insert(mesh_tasks.end(), tasks.begin(), tasks.end());
    }
    ASSERT_FALSE(in_flight.empty());

    // S3 (replica) attempt 1: immediately after dispatch, most meshes are still
    // running on workers — GetResult should return null for them.
    std::unordered_map<ChunkCoord, std::shared_ptr<VoxelMeshJobResult>, ChunkCoordHash>
        pending;
    for (auto it = in_flight.begin(); it != in_flight.end();) {
        auto r = ctx_->GetResult(*it);
        if (r) { pending[*it] = std::move(r); it = in_flight.erase(it); }
        else { ++it; }
    }

    // Wait for the actual mesh tasks. GetPendingTaskCount only tracks queued
    // work and can reach zero while a worker is still writing its result.
    mi::TaskGraph::Get().WaitForTasks(mesh_tasks);
    for (auto it = in_flight.begin(); it != in_flight.end();) {
        auto r = ctx_->GetResult(*it);
        if (r) { pending[*it] = std::move(r); it = in_flight.erase(it); }
        else { ++it; }
    }

    // Every dispatched chunk must have produced a result.
    EXPECT_TRUE(in_flight.empty());
    EXPECT_FALSE(pending.empty());

    // At least one pending result must have real geometry (terrain chunks
    // generate surface faces). Sum triangles across all subchunks of one result.
    bool any_non_empty = false;
    for (const auto& [coord, result] : pending) {
        for (const auto& sub : result->subchunk_meshes) {
            if (!sub.IsEmpty()) { any_non_empty = true; break; }
        }
        if (any_non_empty) break;
    }
    EXPECT_TRUE(any_non_empty) << "expected at least one non-empty mesh result";
}

// ============================================================================
// 7. Performance profile: walk a long line under a realistic envelope, then
//    report worldgen throughput, total chunks generated, and mean tick time.
//    This is a measurement test (no hard pass/fail threshold — it prints the
//    numbers); it only asserts that work actually happened (chunks > 0).
//
//    Uses the default 128m horizontal and 64m vertical simulation distances,
//    producing an 11x11x5 envelope away from the world height bounds.
// ============================================================================
TEST_F(StreamingStressTest, PerformanceProfile_WorldgenThroughputAndTickTime) {
    constexpr int kRealisticRadius = 4;
    constexpr int kSteps = 40;  // walk 40 chunks along +X

    // Standalone streamer with the realistic radius (the fixture's streamer_
    // uses kTestRadius=2 for the correctness tests; reuse its registry/ctx).
    // Sim-only envelope keeps this profile's original 11x11x5 workload.
    auto streamer = ChunkStreamer::Create(MakeConfigLayers(kRealisticRadius, kRealisticRadius, 0.05));
    streamer->SetRegistry(registry_.Raw());
    streamer->SetMeshingContext(ctx_.Raw());

    profiler_->Reset();  // start clean

    // Each "tick": advance the camera by one chunk, run the streamer tick under
    // a profiler scope (so MergeFrame aggregates it), and let worldgen settle a
    // little. We don't fully drain every tick (that would hide streaming lag);
    // instead we drain once at the end so the timer captures real per-chunk cost.
    auto wall_start = std::chrono::high_resolution_clock::now();
    double tick_ns_total = 0;
    int tick_count = 0;
    ChunkCoord cam{0, 2, 0};
    for (int step = 0; step <= kSteps; ++step) {
        cam = {step, 2, 0};
        auto tick_begin = std::chrono::high_resolution_clock::now();
        {
            auto scope = profiler_->Scope("tick.streaming_step");
            streamer->Tick(cam);
            (void)streamer->ConsumeDirtySet();
        }
        auto tick_end = std::chrono::high_resolution_clock::now();
        tick_ns_total += std::chrono::duration_cast<std::chrono::nanoseconds>(
                             tick_end - tick_begin).count();
        ++tick_count;
        profiler_->MergeFrame();  // fold this step's worker data in
    }
    // Final drain so all in-flight worldgen completes and gets counted.
    WaitForPendingTasks(*registry_, *ctx_);
    streamer->Tick(cam);
    (void)streamer->ConsumeDirtySet();
    profiler_->MergeFrame();
    auto wall_end = std::chrono::high_resolution_clock::now();

    // --- Gather metrics ---
    auto snaps = profiler_->GetSnapshot();
    const MetricSnapshot* wg_single = nullptr;
    const MetricSnapshot* wg_ready = nullptr;
    const MetricSnapshot* tick_step = nullptr;
    uint64_t wg_total_ns = 0, wg_calls = 0, chunks_ready = 0;
    for (const auto& m : snaps) {
        if (m.name == "worldgen.single") { wg_single = &m; wg_total_ns = m.total_ns; wg_calls = m.call_count; }
        if (m.name == "worldgen_chunks_ready") { wg_ready = &m; chunks_ready = m.value; }
        if (m.name == "tick.streaming_step") tick_step = &m;
    }

    double wall_s = std::chrono::duration<double>(wall_end - wall_start).count();
    double mean_tick_us = (tick_count > 0) ? (tick_ns_total / 1000.0 / tick_count) : 0.0;
    double wg_total_s = wg_total_ns / 1e9;
    double wg_mean_us = (wg_calls > 0) ? (wg_total_ns / 1000.0 / wg_calls) : 0.0;
    // Throughput: chunks generated per wall-clock second of worldgen work.
    double chunks_per_sec = (wg_total_s > 0) ? (static_cast<double>(wg_calls) / wg_total_s) : 0.0;

    // --- Report (always printed; no threshold so it's stable across machines) ---
    MI_LOG(mi::MIInfraLogType::kInfo,
           "========================================");
    MI_LOG(mi::MIInfraLogType::kInfo,
           "[perf] streaming profile (radius={}, steps={}):", kRealisticRadius, kSteps);
    MI_LOG(mi::MIInfraLogType::kInfo,
           "[perf]   chunks generated (worldgen.single calls): {}", wg_calls);
    MI_LOG(mi::MIInfraLogType::kInfo,
           "[perf]   chunks became ready (counter):           {}", chunks_ready);
    MI_LOG(mi::MIInfraLogType::kInfo,
           "[perf]   worldgen mean per-chunk:   {:.1f} us", wg_mean_us);
    MI_LOG(mi::MIInfraLogType::kInfo,
           "[perf]   worldgen throughput:       {:.1f} chunks/s", chunks_per_sec);
    MI_LOG(mi::MIInfraLogType::kInfo,
           "[perf]   worldgen total time:       {:.2f} ms", wg_total_s * 1000.0);
    MI_LOG(mi::MIInfraLogType::kInfo,
           "[perf]   mean streaming-step time:  {:.1f} us (over {} steps)",
           mean_tick_us, tick_count);
    MI_LOG(mi::MIInfraLogType::kInfo,
           "[perf]   wall-clock total:          {:.2f} ms", wall_s * 1000.0);
    MI_LOG(mi::MIInfraLogType::kInfo,
           "[perf]   registry entries now:      {}", registry_->GetEntryCount());
    MI_LOG(mi::MIInfraLogType::kInfo,
           "========================================");

    // Only sanity-check that work happened; numbers are informational.
    EXPECT_GT(wg_calls, 0u);
    EXPECT_GT(chunks_ready, 0u);
}

TEST_F(StreamingStressTest, ExternalArchiveLoadInstallsThroughRegistry) {
    const ChunkCoord coord {0, 2, 0};
    bool claimed = false;
    uint64_t load_generation = 0;
    registry_->SetChunkExternalLoadSink(
        [&](const ChunkCoord & requested, ShellCategory, mi::TaskPriority, uint64_t generation) {
            claimed = requested == coord;
            load_generation = generation;
            return true;
        });
    registry_->RequestLoad(coord, ShellCategory::kTerrain);
    ASSERT_TRUE(claimed);
    EXPECT_EQ(registry_->GetPresence(coord), ChunkPresence::kLoading);

    auto chunk = mi::Create<ChunkData>(coord);
    chunk->SetBlock(1, 2, 3, GetGlobalBlockRegistry().GetBlockId("stone"));
    ASSERT_TRUE(registry_->CompleteExternalLoad(coord, load_generation, chunk));
    const auto ready = registry_->Advance();
    EXPECT_TRUE(std::ranges::find(ready, coord) != ready.end());
    ASSERT_TRUE(registry_->Find(coord));
    EXPECT_EQ(registry_->Find(coord)->GetBlock(1, 2, 3).id, chunk->GetBlock(1, 2, 3).id);
}

TEST_F(StreamingStressTest, ExternalArchiveMissResumesWorldgen) {
    const ChunkCoord coord {0, 2, 0};
    uint64_t load_generation = 0;
    registry_->SetChunkExternalLoadSink(
        [&](const ChunkCoord &, ShellCategory, mi::TaskPriority, uint64_t generation) {
            load_generation = generation;
            return true;
        });
    registry_->RequestLoad(coord, ShellCategory::kTerrain);
    ASSERT_EQ(registry_->GetPresence(coord), ChunkPresence::kLoading);
    registry_->ResumeGeneration(coord, load_generation, mi::TaskPriorities::kNormal);
    WaitForPendingTasks(*registry_, *ctx_);
    const auto ready = registry_->Advance();
    EXPECT_TRUE(std::ranges::find(ready, coord) != ready.end());
    EXPECT_EQ(registry_->GetPresence(coord), ChunkPresence::kReady);
}

TEST_F(StreamingStressTest, ExternalLoadUnloadedBeforeHarvestDoesNotEmitDirtyChunk) {
    const ChunkCoord coord {0, 2, 0};
    uint64_t load_generation = 0;
    registry_->SetChunkExternalLoadSink(
        [&](const ChunkCoord &, ShellCategory, mi::TaskPriority, uint64_t generation) {
            load_generation = generation;
            return true;
        });
    registry_->RequestLoad(coord, ShellCategory::kTerrain);
    auto chunk = mi::Create<ChunkData>(coord);
    ASSERT_TRUE(registry_->CompleteExternalLoad(coord, load_generation, chunk));
    registry_->RequestUnload(coord);
    const auto ready = registry_->Advance();
    EXPECT_TRUE(std::ranges::find(ready, coord) == ready.end());
    EXPECT_FALSE(registry_->Has(coord));
}

TEST_F(StreamingStressTest, ExternalLoadGenerationRejectsStaleCompletion) {
    const ChunkCoord coord {0, 2, 0};
    std::vector<uint64_t> generations;
    registry_->SetChunkExternalLoadSink(
        [&](const ChunkCoord &, ShellCategory, mi::TaskPriority, uint64_t generation) {
            generations.push_back(generation);
            return true;
        });
    registry_->RequestLoad(coord, ShellCategory::kTerrain);
    registry_->RequestUnload(coord);
    registry_->RequestLoad(coord, ShellCategory::kTerrain);
    ASSERT_EQ(generations.size(), 2u);

    auto stale = mi::Create<ChunkData>(coord);
    stale->Fill(GetGlobalBlockRegistry().GetBlockId("stone"));
    EXPECT_FALSE(registry_->CompleteExternalLoad(coord, generations[0], stale));
    EXPECT_EQ(registry_->GetPresence(coord), ChunkPresence::kLoading);
    registry_->ResumeGeneration(coord, generations[0], mi::TaskPriorities::kNormal);
    EXPECT_EQ(registry_->GetLoadingCount(), 1u);

    auto current = mi::Create<ChunkData>(coord);
    current->Fill(GetGlobalBlockRegistry().GetBlockId("snow"));
    ASSERT_TRUE(registry_->CompleteExternalLoad(coord, generations[1], current));
    registry_->Advance();
    ASSERT_TRUE(registry_->Find(coord));
    EXPECT_EQ(registry_->Find(coord)->GetBlock(0, 0, 0).id, current->GetBlock(0, 0, 0).id);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
