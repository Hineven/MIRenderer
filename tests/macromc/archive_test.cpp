/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <gtest/gtest.h>

#include "archive/archive.h"
#include "registry/block_registry.h"

#include <sqlite3.h>

#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

using namespace macromc;

namespace {

class ArchiveTest : public ::testing::Test {
protected:
    void SetUp() override {
        GetGlobalBlockRegistry().RegisterBuiltinBlocks();
        const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
        directory_ = std::filesystem::temp_directory_path()
            / ("macromc_archive_test_" + std::to_string(unique));
        database_ = directory_ / "world.sqlite";
        std::filesystem::create_directories(directory_);
        ASSERT_EQ(archive_.Open(database_), ArchiveStatus::kOk) << archive_.GetLastError();
    }

    void TearDown() override {
        archive_.Close();
        std::error_code ec;
        std::filesystem::remove_all(directory_, ec);
    }

    std::vector<ArchiveCompletion> Collect() {
        EXPECT_EQ(archive_.Flush(), ArchiveStatus::kOk) << archive_.GetLastError();
        std::vector<ArchiveCompletion> result;
        archive_.Advance([&](ArchiveCompletion completion) { result.push_back(std::move(completion)); });
        return result;
    }

    ArchiveCompletion CollectOne(ArchiveArtifactKind kind, uint64_t request_id = 0) {
        auto completions = Collect();
        for (auto & completion : completions) {
            if (completion.kind == kind && (!request_id || completion.request_id == request_id)) {
                return std::move(completion);
            }
        }
        ADD_FAILURE() << "missing completion for artifact kind " << static_cast<int>(kind)
                      << ", request " << request_id;
        return {};
    }

    ChunkArchive archive_;
    std::filesystem::path directory_;
    std::filesystem::path database_;
};

TRef<ChunkData> MakeChunk(ChunkCoord coord) {
    auto chunk = mi::Create<ChunkData>(coord);
    chunk->Fill(BlockData{BuiltinBlocks::kDirtId, 0});
    chunk->SetBlock(2, 3, 4, BlockData{BuiltinBlocks::kStoneId, 7});
    chunk->SetBlock(31, 63, 31, BlockData{BuiltinBlocks::kSnowId, 2});
    return chunk;
}

// Opens the test database outside the archive and runs one statement.
static void UpdateDatabase(const std::filesystem::path & database, const char * sql) {
    sqlite3 * db = nullptr;
    ASSERT_EQ(sqlite3_open(database.string().c_str(), &db), SQLITE_OK);
    char * error = nullptr;
    const int result = sqlite3_exec(db, sql, nullptr, nullptr, &error);
    if (error) sqlite3_free(error);
    ASSERT_EQ(result, SQLITE_OK);
    sqlite3_close(db);
}

TEST_F(ArchiveTest, ExactSaveCloseReopenAndLoad) {
    const ChunkCoord coord {1, 2, 3};
    const ArchiveExactMetadata metadata {7, {11, 22}};
    ASSERT_NE(archive_.RequestExactSave(coord, metadata, MakeChunk(coord)), 0);

    // Close drains the accepted write before releasing the SQLite connection.
    archive_.Close();
    ASSERT_EQ(archive_.Open(database_), ArchiveStatus::kOk) << archive_.GetLastError();
    const uint64_t load_id = archive_.RequestExactLoad(coord, metadata.identity);
    ASSERT_NE(load_id, 0);
    const auto completion = CollectOne(ArchiveArtifactKind::kExact, load_id);
    ASSERT_EQ(completion.status, ArchiveStatus::kOk) << archive_.GetLastError();
    ASSERT_TRUE(completion.chunk);
    EXPECT_EQ(completion.chunk->GetBlock(2, 3, 4), BlockData(BuiltinBlocks::kStoneId, 7));
    EXPECT_EQ(completion.chunk->GetBlock(31, 63, 31), BlockData(BuiltinBlocks::kSnowId, 2));
    EXPECT_EQ(completion.exact_metadata.revision, 7u);
    EXPECT_EQ(completion.exact_metadata.identity.generator, 11u);
    EXPECT_EQ(completion.exact_metadata.identity.registry, 22u);

    ASSERT_NE(archive_.RequestExactLoad({99, 0, 0}), 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kExact).status, ArchiveStatus::kNotFound);
}

TEST_F(ArchiveTest, LodAndMetadataRoundTrip) {
    const ArchiveLodKey key {4, 5, 6, 2};
    ArchiveLodMetadata metadata;
    metadata.source_revision = 9;
    metadata.source_fingerprint = 0x12345678;
    metadata.identity = {33, 44};
    metadata.simplifier_version = 3;
    metadata.child_mask = 0x35;
    metadata.dirty = 1;
    metadata.boundary_air_valid_faces = 0x3F;
    metadata.boundary_air[0] = 0x0123456789ABCDEFull;
    metadata.boundary_air[79] = 0xFEDCBA9876543210ull;
    metadata.source_kind = 2;
    ASSERT_NE(archive_.RequestLodSave(key, metadata, MakeChunk({key.x, key.y, key.z})), 0);
    ASSERT_NE(archive_.RequestMetadataSave("seed", "12345"), 0);
    Collect();
    archive_.Close();
    ASSERT_EQ(archive_.Open(database_), ArchiveStatus::kOk) << archive_.GetLastError();

    ASSERT_NE(archive_.RequestLodLoad(key, metadata.identity), 0);
    const auto lod = CollectOne(ArchiveArtifactKind::kLod);
    ASSERT_EQ(lod.status, ArchiveStatus::kOk) << archive_.GetLastError();
    ASSERT_TRUE(lod.chunk);
    EXPECT_EQ(lod.chunk->GetBlock(2, 3, 4), BlockData(BuiltinBlocks::kStoneId, 7));
    EXPECT_EQ(lod.lod_metadata.source_revision, 9u);
    EXPECT_EQ(lod.lod_metadata.source_fingerprint, 0x12345678u);
    EXPECT_EQ(lod.lod_metadata.simplifier_version, 3u);
    EXPECT_EQ(lod.lod_metadata.child_mask, 0x35u);
    EXPECT_EQ(lod.lod_metadata.dirty, 1u);
    EXPECT_EQ(lod.lod_metadata.boundary_air_valid_faces, 0x3Fu);
    EXPECT_EQ(lod.lod_metadata.boundary_air, metadata.boundary_air);
    EXPECT_EQ(lod.lod_metadata.source_kind, 2u);

    const ArchiveLodKey invalid_key {40, 50, 60, 3};
    ASSERT_NE(archive_.RequestLodSave(invalid_key, {}, MakeChunk({40, 50, 60})), 0);
    const uint64_t invalid_load_id = archive_.RequestLodLoad(invalid_key);
    ASSERT_NE(invalid_load_id, 0);
    const auto invalid = CollectOne(ArchiveArtifactKind::kLod, invalid_load_id);
    EXPECT_EQ(invalid.status, ArchiveStatus::kOk);
    EXPECT_EQ(invalid.lod_metadata.boundary_air_valid_faces, 0u);

    ASSERT_NE(archive_.RequestMetadataLoad("seed"), 0);
    const auto meta = CollectOne(ArchiveArtifactKind::kMetadata);
    ASSERT_EQ(meta.status, ArchiveStatus::kOk);
    EXPECT_EQ(meta.metadata_value, "12345");
    ASSERT_NE(archive_.RequestMetadataLoad("missing"), 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kMetadata).status, ArchiveStatus::kNotFound);
}

TEST_F(ArchiveTest, OlderRevisionDoesNotOverwrite) {
    const ChunkCoord coord {0, 0, 0};
    ASSERT_NE(archive_.RequestExactSave(coord, {5, {1, 2}}, MakeChunk(coord)), 0);
    Collect();
    ASSERT_NE(archive_.RequestExactSave(coord, {4, {1, 2}}, MakeChunk(coord)), 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kExact).status, ArchiveStatus::kStale);

    ASSERT_NE(archive_.RequestExactLoad(coord, {1, 2}), 0);
    auto completion = CollectOne(ArchiveArtifactKind::kExact);
    ASSERT_EQ(completion.status, ArchiveStatus::kOk);
    EXPECT_EQ(completion.exact_metadata.revision, 5u);

    ASSERT_NE(archive_.RequestExactLoad(coord, {999, 2}), 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kExact).status, ArchiveStatus::kVersionMismatch);
}

TEST_F(ArchiveTest, SameRevisionDifferentPayloadIsStale) {
    const ChunkCoord coord {2, 0, 0};
    ASSERT_NE(archive_.RequestExactSave(coord, {5, {1, 2}}, MakeChunk(coord)), 0);
    Collect();

    auto conflicting = mi::Create<ChunkData>(coord);
    conflicting->Fill(BuiltinBlocks::kSnowId);
    const uint64_t save_id = archive_.RequestExactSave(coord, {5, {1, 2}}, conflicting);
    ASSERT_NE(save_id, 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kExact, save_id).status, ArchiveStatus::kStale);

    const uint64_t load_id = archive_.RequestExactLoad(coord, {1, 2});
    ASSERT_NE(load_id, 0);
    const auto loaded = CollectOne(ArchiveArtifactKind::kExact, load_id);
    ASSERT_EQ(loaded.status, ArchiveStatus::kOk);
    EXPECT_EQ(loaded.chunk->GetBlock(2, 3, 4), BlockData(BuiltinBlocks::kStoneId, 7));
}

TEST_F(ArchiveTest, NewerSimplifierReplacesSameSourceRevision) {
    const ArchiveLodKey key {3, 0, 0, 2};
    ArchiveLodMetadata metadata;
    metadata.source_revision = 5;
    metadata.simplifier_version = 1;
    metadata.identity = {1, 2};
    ASSERT_NE(archive_.RequestLodSave(key, metadata, MakeChunk({key.x, key.y, key.z})), 0);
    Collect();

    auto simplified = mi::Create<ChunkData>(ChunkCoord {key.x, key.y, key.z});
    simplified->Fill(BuiltinBlocks::kSnowId);
    metadata.simplifier_version = 2;
    const uint64_t upgrade_id = archive_.RequestLodSave(key, metadata, simplified);
    ASSERT_NE(upgrade_id, 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kLod, upgrade_id).status, ArchiveStatus::kOk);

    const uint64_t load_id = archive_.RequestLodLoad(key, metadata.identity);
    ASSERT_NE(load_id, 0);
    auto loaded = CollectOne(ArchiveArtifactKind::kLod, load_id);
    ASSERT_EQ(loaded.status, ArchiveStatus::kOk);
    EXPECT_EQ(loaded.lod_metadata.simplifier_version, 2u);
    EXPECT_EQ(loaded.chunk->GetBlock(2, 3, 4), BlockData(BuiltinBlocks::kSnowId, 0));

    metadata.simplifier_version = 1;
    const uint64_t stale_id = archive_.RequestLodSave(key, metadata, MakeChunk({key.x, key.y, key.z}));
    ASSERT_NE(stale_id, 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kLod, stale_id).status, ArchiveStatus::kStale);
}

TEST_F(ArchiveTest, FlushPublishesCompletionBeforeReturning) {
    for (int i = 0; i < 32; ++i) {
        const ChunkCoord coord {i, 0, 0};
        const uint64_t save_id = archive_.RequestExactSave(coord, {1, {1, 2}}, MakeChunk(coord));
        ASSERT_NE(save_id, 0);
        ASSERT_EQ(archive_.Flush(), ArchiveStatus::kOk);
        bool found = false;
        archive_.Advance([&](ArchiveCompletion completion) {
            found |= completion.request_id == save_id && completion.status == ArchiveStatus::kOk;
        });
        ASSERT_TRUE(found) << "Flush returned before completion became visible at iteration " << i;
    }
}

TEST_F(ArchiveTest, ModifiedDatabasePayloadFailsChecksum) {
    const ChunkCoord coord {8, 0, 0};
    ASSERT_NE(archive_.RequestExactSave(coord, {1, {1, 1}}, MakeChunk(coord)), 0);
    archive_.Close();
    UpdateDatabase(database_, "UPDATE chunk_exact SET payload=randomblob(length(payload));");

    ASSERT_EQ(archive_.Open(database_), ArchiveStatus::kOk) << archive_.GetLastError();
    const uint64_t load_id = archive_.RequestExactLoad(coord);
    ASSERT_NE(load_id, 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kExact, load_id).status, ArchiveStatus::kCorrupt);
}

TEST_F(ArchiveTest, ModifiedLodPayloadFailsChecksum) {
    const ArchiveLodKey key {9, 0, 0, 2};
    ArchiveLodMetadata metadata;
    metadata.source_revision = 1;
    metadata.simplifier_version = 3;
    ASSERT_NE(archive_.RequestLodSave(key, metadata, MakeChunk({9, 0, 0})), 0);
    archive_.Close();
    UpdateDatabase(database_, "UPDATE lod_node SET payload=randomblob(length(payload));");

    ASSERT_EQ(archive_.Open(database_), ArchiveStatus::kOk) << archive_.GetLastError();
    const uint64_t load_id = archive_.RequestLodLoad(key);
    ASSERT_NE(load_id, 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kLod, load_id).status, ArchiveStatus::kCorrupt);
}

TEST_F(ArchiveTest, ModifiedBoundaryAirFailsChecksum) {
    const ArchiveLodKey key {9, 0, 0, 2};
    ArchiveLodMetadata metadata;
    metadata.source_revision = 1;
    metadata.simplifier_version = 3;
    metadata.boundary_air_valid_faces = 0x3F;
    metadata.boundary_air[12] = 0x1234;
    ASSERT_NE(archive_.RequestLodSave(key, metadata, MakeChunk({9, 0, 0})), 0);
    archive_.Close();
    UpdateDatabase(database_, "UPDATE lod_node SET boundary_air=zeroblob(1280);");

    ASSERT_EQ(archive_.Open(database_), ArchiveStatus::kOk) << archive_.GetLastError();
    const uint64_t load_id = archive_.RequestLodLoad(key);
    ASSERT_NE(load_id, 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kLod, load_id).status, ArchiveStatus::kCorrupt);
}

// No migration: a database of another schema version does not open, older or
// newer, and the caller recreates it.
TEST_F(ArchiveTest, OtherSchemaVersionDoesNotOpen) {
    archive_.Close();
    for (const char * sql : {"PRAGMA user_version=2;", "PRAGMA user_version=99;"}) {
        UpdateDatabase(database_, sql);
        EXPECT_EQ(archive_.Open(database_), ArchiveStatus::kVersionMismatch) << sql;
        EXPECT_FALSE(archive_.IsOpen());
    }
}

// A record written in another payload format is a miss on every load. A save
// replaces it whatever the revision guard says about the stored one.
TEST_F(ArchiveTest, RecordOfAnotherPayloadFormatIsReplaced) {
    const ChunkCoord coord {12, 0, 0};
    const ArchiveExactMetadata exact {3, {1, 2}};
    ASSERT_NE(archive_.RequestExactSave(coord, exact, MakeChunk(coord)), 0);
    const ArchiveLodKey lod_key {13, 0, 0, 2};
    ArchiveLodMetadata lod;
    lod.source_revision = 3;
    ASSERT_NE(archive_.RequestLodSave(lod_key, lod, MakeChunk({lod_key.x, lod_key.y, lod_key.z})), 0);
    Collect();
    archive_.Close();
    // What a record of codec version 0 looks like to this build: another
    // format, and another content than the current coding of the same chunk.
    UpdateDatabase(database_, "UPDATE chunk_exact SET format_ver=99, content_hash=12345;"
                              "UPDATE lod_node SET format_ver=99, content_hash=12345;");

    ASSERT_EQ(archive_.Open(database_), ArchiveStatus::kOk) << archive_.GetLastError();
    ASSERT_NE(archive_.RequestExactLoad(coord), 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kExact).status, ArchiveStatus::kVersionMismatch);
    ASSERT_NE(archive_.RequestLodLoad(lod_key), 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kLod).status, ArchiveStatus::kVersionMismatch);

    // The same revision as the stored record.
    ASSERT_NE(archive_.RequestExactSave(coord, exact, MakeChunk(coord)), 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kExact).status, ArchiveStatus::kOk);
    ASSERT_NE(archive_.RequestLodSave(lod_key, lod, MakeChunk({lod_key.x, lod_key.y, lod_key.z})), 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kLod).status, ArchiveStatus::kOk);
    ASSERT_NE(archive_.RequestExactLoad(coord), 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kExact).status, ArchiveStatus::kOk);
    ASSERT_NE(archive_.RequestLodLoad(lod_key), 0);
    EXPECT_EQ(CollectOne(ArchiveArtifactKind::kLod).status, ArchiveStatus::kOk);
}

} // namespace
