/*
 * Created: 2026/03/08
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <algorithm>
#include <gtest/gtest.h>
#include <cstring>
#include <vector>
#include "world/block_data.h"
#include "world/chunk_data.h"
#include "world/chunk_codec.h"
#include "world/chunk_read_stage.h"
#include "world/shell_data.h"
#include "world/world_data.h"
#include "world/sub_chunk.h"
#include "world/palette.h"
#include "world/chunk_coord.h"
#include "worldgen/simple_terrain_worldgen.h"
#include "worldgen/empty_worldgen.h"
#include "registry/block_registry.h"

using namespace macromc;

// glm vector == returns a bool-vector, not a bool, so it can't be used directly
// in gtest's EXPECT_EQ. This helper compares two ivec3 componentwise.
static testing::AssertionResult CmpIVec3(const char* a_expr, const char* b_expr,
                                         const glm::ivec3& a, const glm::ivec3& b) {
    if (glm::all(glm::equal(a, b))) return testing::AssertionSuccess();
    return testing::AssertionFailure()
           << a_expr << " != " << b_expr << ": (" << a.x << "," << a.y << "," << a.z
           << ") vs (" << b.x << "," << b.y << "," << b.z << ")";
}
#define EXPECT_IVEC3_EQ(a, b) EXPECT_PRED_FORMAT2(CmpIVec3, a, b)

// ChunkCoord is a dedicated 3D struct with operator==, so it compares directly.
#define EXPECT_CHUNKCOORD_EQ(a, b) EXPECT_EQ(a, b)

class WorldTest : public ::testing::Test {
protected:
    void SetUp() override {
        GetGlobalBlockRegistry().RegisterBuiltinBlocks();
    }
};

// =============================================================================
// BlockData Tests
// =============================================================================

TEST_F(WorldTest, BlockDataDefaultIsAir) {
    BlockData block;
    EXPECT_TRUE(block.IsAir());
    EXPECT_EQ(block.id, kAirBlockId);
}

TEST_F(WorldTest, BlockDataSetStone) {
    BlockData block;
    block.id = BuiltinBlocks::kStoneId;
    EXPECT_FALSE(block.IsAir());
    EXPECT_EQ(block.id, BuiltinBlocks::kStoneId);
}

// =============================================================================
// Palette Tests
// =============================================================================

TEST_F(WorldTest, PaletteAddAndFind) {
    Palette palette;
    // Slot 0 is reserved for Air by construction (SubChunk relies on this).
    EXPECT_EQ(palette.GetSize(), 1);
    EXPECT_EQ(palette.GetBlockId(0), kAirBlockId);

    uint8_t idx = palette.AddBlock(BuiltinBlocks::kStoneId);
    EXPECT_EQ(idx, 1);
    EXPECT_EQ(palette.GetSize(), 2);
    EXPECT_EQ(palette.GetBlockId(1), BuiltinBlocks::kStoneId);

    // FindOrAdd existing
    uint8_t idx2 = palette.FindOrAdd(BuiltinBlocks::kStoneId);
    EXPECT_EQ(idx2, 1);  // Same index
    EXPECT_EQ(palette.GetSize(), 2);

    // Add different block
    uint8_t idx3 = palette.FindOrAdd(BuiltinBlocks::kDirtId);
    EXPECT_EQ(idx3, 2);
    EXPECT_EQ(palette.GetSize(), 3);
}

TEST_F(WorldTest, PaletteAlwaysReservesAirAtSlotZero) {
    // The air-at-slot-0 invariant must hold regardless of insertion order.
    Palette palette;
    palette.AddBlock(BuiltinBlocks::kStoneId);   // -> 1
    palette.AddBlock(BuiltinBlocks::kBedrockId); // -> 2

    EXPECT_EQ(palette.GetBlockId(0), kAirBlockId);
    EXPECT_EQ(palette.Find(kAirBlockId).value_or(0xFF), 0);

    // After Clear, the invariant must still hold.
    palette.Clear();
    EXPECT_EQ(palette.GetSize(), 1);
    EXPECT_EQ(palette.GetBlockId(0), kAirBlockId);
    EXPECT_EQ(palette.Find(kAirBlockId).value_or(0xFF), 0);
}

TEST_F(WorldTest, PaletteDifferentStatesGetDifferentEntries) {
    // Same id, different state must occupy distinct palette slots.
    Palette palette;
    BlockData top_slab{BuiltinBlocks::kStoneId, 1};
    BlockData bot_slab{BuiltinBlocks::kStoneId, 2};

    uint8_t i_top = palette.FindOrAdd(top_slab);
    uint8_t i_bot = palette.FindOrAdd(bot_slab);
    ASSERT_NE(i_top, i_bot);

    // Same {id,state} must map back to the same slot.
    EXPECT_EQ(palette.FindOrAdd(top_slab), i_top);
    EXPECT_EQ(palette.FindOrAdd(bot_slab), i_bot);

    // GetBlockData round-trips the full identity.
    EXPECT_EQ(palette.GetBlockData(i_top), top_slab);
    EXPECT_EQ(palette.GetBlockData(i_bot), bot_slab);
    // GetBlockId returns just the id (same for both).
    EXPECT_EQ(palette.GetBlockId(i_top), BuiltinBlocks::kStoneId);
    EXPECT_EQ(palette.GetBlockId(i_bot), BuiltinBlocks::kStoneId);
}

// =============================================================================
// SubChunk Tests
// =============================================================================

TEST_F(WorldTest, SubChunkEmptyByDefault) {
    SubChunk sc(0);
    EXPECT_TRUE(sc.IsEmpty());
    EXPECT_EQ(sc.GetIndex(5, 5, 5), 0);
}

TEST_F(WorldTest, SubChunkSetAndGet) {
    SubChunk sc(0);
    sc.SetIndex(3, 4, 5, 42);
    EXPECT_TRUE(sc.IsMixed());
    EXPECT_EQ(sc.GetIndex(3, 4, 5), 42);
    EXPECT_EQ(sc.GetIndex(0, 0, 0), 0);  // Other positions remain 0
}

TEST_F(WorldTest, SubChunkFill) {
    SubChunk sc(0);
    sc.Fill(7);
    EXPECT_TRUE(sc.IsUniform());
    EXPECT_EQ(sc.GetUniformIndex(), 7);
    EXPECT_EQ(sc.GetIndex(0, 0, 0), 7);
    EXPECT_EQ(sc.GetIndex(15, 15, 15), 7);
}

TEST_F(WorldTest, SubChunkFillAir) {
    SubChunk sc(0);
    sc.Fill(5);
    sc.Fill(0);  // Fill with air -> should become empty
    EXPECT_TRUE(sc.IsEmpty());
}

// Sections and LOD nodes are written cell by cell. The subchunk becomes
// uniform on the write that fills it with one index.
TEST_F(WorldTest, SubChunkBecomesUniformWhenOneIndexFillsIt) {
    SubChunk sc(0);
    uint32_t written = 0;
    for (uint32_t y = 0; y < kSubChunkSize; ++y) {
        for (uint32_t z = 0; z < kSubChunkSize; ++z) {
            for (uint32_t x = 0; x < kSubChunkSize; ++x) {
                sc.SetIndex(x, y, z, 9);
                ++written;
                if (written < kBlocksPerSubChunk) EXPECT_TRUE(sc.IsMixed()) << written;
            }
        }
    }
    EXPECT_TRUE(sc.IsUniform());
    EXPECT_EQ(sc.GetUniformIndex(), 9);
    EXPECT_EQ(sc.GetIndices(), nullptr);
    EXPECT_EQ(sc.GetIndex(0, 0, 0), 9);
    EXPECT_EQ(sc.GetIndex(15, 15, 15), 9);

    // A different index makes the subchunk mixed again; the others are intact.
    sc.SetIndex(5, 5, 5, 4);
    EXPECT_TRUE(sc.IsMixed());
    EXPECT_EQ(sc.GetIndex(5, 5, 5), 4);
    EXPECT_EQ(sc.GetIndex(0, 0, 0), 9);
    // Two indices were present, so the tracking has ended: writing the same
    // index back keeps the array until RecomputeState reads the cells.
    sc.SetIndex(5, 5, 5, 9);
    EXPECT_TRUE(sc.IsMixed());
    EXPECT_EQ(sc.GetIndex(5, 5, 5), 9);
    sc.RecomputeState();
    EXPECT_TRUE(sc.IsUniform());
    EXPECT_EQ(sc.GetUniformIndex(), 9);
}

TEST_F(WorldTest, SubChunkKeepsTwoIndicesMixed) {
    SubChunk sc(0);
    for (uint32_t y = 0; y < kSubChunkSize; ++y) {
        for (uint32_t z = 0; z < kSubChunkSize; ++z) {
            for (uint32_t x = 0; x < kSubChunkSize; ++x) {
                sc.SetIndex(x, y, z, 9);
            }
        }
    }
    ASSERT_TRUE(sc.IsUniform());
    sc.SetIndex(1, 2, 3, 4);
    ASSERT_TRUE(sc.IsMixed());
    sc.SetIndex(4, 5, 6, 7);
    EXPECT_TRUE(sc.IsMixed());
    EXPECT_EQ(sc.GetIndex(1, 2, 3), 4);
    EXPECT_EQ(sc.GetIndex(4, 5, 6), 7);
    EXPECT_EQ(sc.GetIndex(0, 0, 0), 9);
}

// RecomputeState reads the cells an external writer changed and starts the
// tracking of the one non-air index from what it finds.
TEST_F(WorldTest, SubChunkTrackingRestartsAfterExternalWrites) {
    SubChunk sc(0);
    sc.Allocate();
    uint8_t* cells = sc.GetMutableIndices();
    for (size_t i = 0; i < 100; ++i) cells[i] = 4;
    sc.RecomputeState();
    ASSERT_TRUE(sc.IsMixed());
    for (uint32_t y = 0; y < kSubChunkSize; ++y) {
        for (uint32_t z = 0; z < kSubChunkSize; ++z) {
            for (uint32_t x = 0; x < kSubChunkSize; ++x) {
                if (GetBlockIndexInSubChunk(x, y, z) >= 100) sc.SetIndex(x, y, z, 4);
            }
        }
    }
    EXPECT_TRUE(sc.IsUniform());
    EXPECT_EQ(sc.GetUniformIndex(), 4);
}

// Without RecomputeState the subchunk knows nothing about cells written
// through the array, so it keeps the array and still reads every cell.
TEST_F(WorldTest, SubChunkExternalWriteWithoutRecomputeKeepsContent) {
    SubChunk sc(0);
    sc.Allocate();
    sc.GetMutableIndices()[GetBlockIndexInSubChunk(0, 0, 0)] = 4;
    for (uint32_t y = 0; y < kSubChunkSize; ++y) {
        for (uint32_t z = 0; z < kSubChunkSize; ++z) {
            for (uint32_t x = 0; x < kSubChunkSize; ++x) {
                if (GetBlockIndexInSubChunk(x, y, z) != 0) sc.SetIndex(x, y, z, 4);
            }
        }
    }
    EXPECT_TRUE(sc.IsMixed());
    for (uint32_t y = 0; y < kSubChunkSize; ++y) {
        for (uint32_t z = 0; z < kSubChunkSize; ++z) {
            for (uint32_t x = 0; x < kSubChunkSize; ++x) {
                ASSERT_EQ(sc.GetIndex(x, y, z), 4);
            }
        }
    }
    sc.RecomputeState();
    EXPECT_TRUE(sc.IsUniform());
}

TEST_F(WorldTest, ChunkWrittenCellByCellEncodesLikeAFilledOne) {
    const ChunkCoord coord {1, 2, 3};
    auto written = mi::Create<ChunkData>(coord);
    auto filled = mi::Create<ChunkData>(coord);
    for (uint32_t y = 0; y < kChunkSizeY; ++y) {
        for (uint32_t z = 0; z < kChunkSizeZ; ++z) {
            for (uint32_t x = 0; x < kChunkSizeX; ++x) {
                written->SetBlock(x, y, z, BuiltinBlocks::kStoneId);
            }
        }
    }
    filled->Fill(BuiltinBlocks::kStoneId);
    const auto encoded = EncodeChunk(*written);
    EXPECT_EQ(encoded.size(), EncodeChunk(*filled).size());
    auto decoded = mi::Create<ChunkData>(coord);
    ASSERT_EQ(DecodeChunk(encoded, *decoded), ChunkCodecStatus::kOk);
    for (uint32_t y = 0; y < kChunkSizeY; y += 7) {
        for (uint32_t z = 0; z < kChunkSizeZ; z += 5) {
            for (uint32_t x = 0; x < kChunkSizeX; x += 3) {
                EXPECT_EQ(decoded->GetBlockId(x, y, z), BuiltinBlocks::kStoneId);
            }
        }
    }
}

// =============================================================================
// ChunkData Tests
// =============================================================================

TEST_F(WorldTest, ChunkDataCreate) {
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});
    EXPECT_CHUNKCOORD_EQ(chunk->GetCoord(), ChunkCoord(0, 0, 0));
    // Note: ChunkData no longer carries presence/sim state — that lives in
    // ChunkRegistry. See chunk_registry.h / chunk_registry tests.
}

TEST_F(WorldTest, ChunkDataSetGetBlock) {
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});

    chunk->SetBlock(5, 40, 10, BuiltinBlocks::kStoneId);
    EXPECT_EQ(chunk->GetBlockId(5, 40, 10), BuiltinBlocks::kStoneId);
}

TEST_F(WorldTest, ChunkDataAddressesAllSubChunkAxes) {
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});
    chunk->SetBlock(15, 15, 15, BuiltinBlocks::kStoneId);
    chunk->SetBlock(16, 16, 16, BuiltinBlocks::kDirtId);
    chunk->SetBlock(31, 63, 31, BuiltinBlocks::kGrassId);

    EXPECT_EQ(chunk->GetBlockId(15, 15, 15), BuiltinBlocks::kStoneId);
    EXPECT_EQ(chunk->GetBlockId(16, 16, 16), BuiltinBlocks::kDirtId);
    EXPECT_EQ(chunk->GetBlockId(31, 63, 31), BuiltinBlocks::kGrassId);
    EXPECT_EQ(chunk->CountNonEmptySubChunks(), 3u);
}

TEST_F(WorldTest, ChunkDataFill) {
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});
    chunk->Fill(BuiltinBlocks::kDirtId);

    // All positions should be dirt
    EXPECT_EQ(chunk->GetBlockId(0, 0, 0), BuiltinBlocks::kDirtId);
    EXPECT_EQ(chunk->GetBlockId(31, 63, 31), BuiltinBlocks::kDirtId);
}

TEST_F(WorldTest, ChunkDataSetBlockWithState) {
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});

    // Set a block carrying state, read back the full {id, state}.
    BlockData top_slab{BuiltinBlocks::kStoneId, 1};
    chunk->SetBlock(5, 40, 10, top_slab);
    EXPECT_EQ(chunk->GetBlock(5, 40, 10), top_slab);
    EXPECT_EQ(chunk->GetBlock(5, 40, 10).state, 1);

    // A neighbouring cell with the same id but different state must store
    // distinctly (distinct palette entries).
    BlockData bot_slab{BuiltinBlocks::kStoneId, 2};
    chunk->SetBlock(6, 40, 10, bot_slab);
    EXPECT_EQ(chunk->GetBlock(6, 40, 10), bot_slab);

    // Id-only SetBlock defaults state to 0.
    chunk->SetBlock(7, 40, 10, BuiltinBlocks::kStoneId);
    EXPECT_EQ(chunk->GetBlock(7, 40, 10).state, 0);
}

TEST_F(WorldTest, ChunkDataCloneIsIndependent) {
    auto chunk = mi::Create<ChunkData>(ChunkCoord{3, 1, -2});
    // An empty subchunk (y 0..15), a mixed one holding a single stone, and a
    // uniform one (y 32..47).
    chunk->SetBlock(16, 17, 16, BuiltinBlocks::kStoneId);
    for (uint32_t y = 32; y < 48; ++y) {
        for (uint32_t z = 0; z < 16; ++z) {
            for (uint32_t x = 0; x < 16; ++x) {
                chunk->SetBlock(x, y, z, BuiltinBlocks::kDirtId);
            }
        }
    }
    const auto state_is = [](const ChunkData& data, uint8_t subchunk, SubChunkState state) {
        return data.GetSubChunk(subchunk).GetState() == state;
    };
    // Subchunk index: x + 2 * z + 4 * y in subchunk units.
    ASSERT_TRUE(state_is(*chunk, 0, SubChunkState::kEmpty));
    ASSERT_TRUE(state_is(*chunk, 7, SubChunkState::kMixed));
    ASSERT_TRUE(state_is(*chunk, 8, SubChunkState::kUniform));

    const mi::TRef<ChunkData> copy = chunk->Clone();
    ASSERT_NE(copy.Raw(), chunk.Raw());
    EXPECT_CHUNKCOORD_EQ(copy->GetCoord(), chunk->GetCoord());
    for (uint32_t y = 0; y < 48; ++y) {
        for (uint32_t z = 0; z < 16; ++z) {
            for (uint32_t x = 0; x < 16; ++x) {
                ASSERT_EQ(copy->GetBlock(x, y, z), chunk->GetBlock(x, y, z));
            }
        }
    }

    // Each edit on the copy changes the storage state of its subchunk. The
    // original keeps its content and its states.
    copy->SetBlock(16, 17, 16, kAirBlockId);
    copy->SetBlock(5, 36, 5, BuiltinBlocks::kGrassId);
    copy->SetBlock(1, 2, 3, BuiltinBlocks::kSandId);
    EXPECT_EQ(copy->GetBlockId(16, 17, 16), kAirBlockId);
    EXPECT_EQ(copy->GetBlockId(5, 36, 5), BuiltinBlocks::kGrassId);
    EXPECT_EQ(copy->GetBlockId(1, 2, 3), BuiltinBlocks::kSandId);
    EXPECT_EQ(chunk->GetBlockId(16, 17, 16), BuiltinBlocks::kStoneId);
    EXPECT_EQ(chunk->GetBlockId(5, 36, 5), BuiltinBlocks::kDirtId);
    EXPECT_EQ(chunk->GetBlockId(1, 2, 3), kAirBlockId);
    EXPECT_TRUE(state_is(*chunk, 0, SubChunkState::kEmpty));
    EXPECT_TRUE(state_is(*chunk, 7, SubChunkState::kMixed));
    EXPECT_TRUE(state_is(*chunk, 8, SubChunkState::kUniform));

    // And the other way round: an edit on the original leaves the copy alone.
    chunk->SetBlock(16, 18, 16, BuiltinBlocks::kGrassId);
    EXPECT_EQ(copy->GetBlockId(16, 18, 16), kAirBlockId);
}

TEST_F(WorldTest, ChunkDataSubChunkAccess) {
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});

    // All subchunks should be empty initially
    for (size_t i = 0; i < kSubChunksPerChunk; ++i) {
        EXPECT_TRUE(chunk->GetSubChunk(static_cast<uint8_t>(i)).IsEmpty());
    }
    EXPECT_EQ(chunk->CountNonEmptySubChunks(), 0u);
}

// =============================================================================
// Coordinate Utility Tests
// =============================================================================

TEST_F(WorldTest, CoordConversion) {
    EXPECT_CHUNKCOORD_EQ(BlockWorldToChunkCoord({0, 0, 0}), ChunkCoord(0, 0, 0));
    EXPECT_CHUNKCOORD_EQ(BlockWorldToChunkCoord({31, 63, 31}), ChunkCoord(0, 0, 0));
    EXPECT_CHUNKCOORD_EQ(BlockWorldToChunkCoord({32, 64, 32}), ChunkCoord(1, 1, 1));
    EXPECT_CHUNKCOORD_EQ(BlockWorldToChunkCoord({0, 4095, 0}), ChunkCoord(0, 63, 0));

    // Floor division keeps all axes consistent across negative boundaries.
    EXPECT_CHUNKCOORD_EQ(BlockWorldToChunkCoord({-1, -1, -1}), ChunkCoord(-1, -1, -1));
    EXPECT_CHUNKCOORD_EQ(BlockWorldToChunkCoord({-32, -64, -32}), ChunkCoord(-1, -1, -1));
    EXPECT_CHUNKCOORD_EQ(BlockWorldToChunkCoord({-33, -65, -33}), ChunkCoord(-2, -2, -2));
    EXPECT_IVEC3_EQ(BlockWorldToLocal({-1, -1, -1}), glm::ivec3(31, 63, 31));
    EXPECT_IVEC3_EQ(BlockWorldToLocal({32, 64, 32}), glm::ivec3(0, 0, 0));
    EXPECT_IVEC3_EQ(ChunkCoordToBlockOrigin({2, 3, 4}), glm::ivec3(64, 192, 128));
}

TEST_F(WorldTest, SubChunkIndexConversion) {
    EXPECT_EQ(LocalYToSubChunkIndex(0), 0);
    EXPECT_EQ(LocalYToSubChunkIndex(15), 0);
    EXPECT_EQ(LocalYToSubChunkIndex(16), 1);
    EXPECT_EQ(LocalYToSubChunkIndex(63), 3);

    EXPECT_EQ(SubChunkIndexToLocalY(0), 0u);
    EXPECT_EQ(SubChunkIndexToLocalY(1), 16u);
    EXPECT_EQ(SubChunkIndexToLocalY(3), 48u);

    EXPECT_EQ(ChunkLocalToSubChunkIndex(0, 0, 0), 0);
    EXPECT_EQ(ChunkLocalToSubChunkIndex(16, 0, 0), 1);
    EXPECT_EQ(ChunkLocalToSubChunkIndex(0, 0, 16), 2);
    EXPECT_EQ(ChunkLocalToSubChunkIndex(0, 16, 0), 4);
    EXPECT_EQ(ChunkLocalToSubChunkIndex(31, 63, 31), 15);
    EXPECT_IVEC3_EQ(SubChunkIndexToChunkLocalOrigin(15), glm::ivec3(16, 48, 16));
}

// =============================================================================
// ChunkCodec Tests
// =============================================================================

static void ExpectChunkContentEqual(const ChunkData & expected, const ChunkData & actual) {
    EXPECT_CHUNKCOORD_EQ(expected.GetCoord(), actual.GetCoord());
    for (uint32_t y = 0; y < kChunkSizeY; ++y) {
        for (uint32_t z = 0; z < kChunkSizeZ; ++z) {
            for (uint32_t x = 0; x < kChunkSizeX; ++x) {
                ASSERT_EQ(expected.GetBlock(x, y, z), actual.GetBlock(x, y, z))
                    << "block mismatch at " << x << ", " << y << ", " << z;
            }
        }
    }
}

TEST_F(WorldTest, ChunkCodecEmptyRoundTripIsDeterministic) {
    ChunkData source({-3, 7, 11});
    const auto encoded = EncodeChunk(source);
    ChunkData decoded({-3, 7, 11});
    ASSERT_EQ(DecodeChunk(encoded, decoded), ChunkCodecStatus::kOk);
    ExpectChunkContentEqual(source, decoded);
    EXPECT_EQ(EncodeChunk(decoded), encoded);
}

TEST_F(WorldTest, ChunkCodecUniformAndMixedRoundTrip) {
    ChunkData source({2, 3, 4});
    source.Fill(BlockData{BuiltinBlocks::kDirtId, 0});
    source.SetBlock(0, 0, 0, BlockData{BuiltinBlocks::kStoneId, 7});
    source.SetBlock(15, 15, 15, BlockData{BuiltinBlocks::kGrassId, 2});
    source.SetBlock(31, 63, 31, BlockData{BuiltinBlocks::kSnowId, 1});
    source.SetBlock(16, 32, 16, BlockData{kAirBlockId, 0});

    const auto encoded = EncodeChunk(source);
    ChunkData decoded({2, 3, 4});
    ASSERT_EQ(DecodeChunk(encoded, decoded), ChunkCodecStatus::kOk);
    ExpectChunkContentEqual(source, decoded);
    EXPECT_EQ(EncodeChunk(decoded), encoded);
}

// Rewrites the payload hash of a record that was altered on purpose, so that
// the decoder reaches the altered bytes instead of stopping at the hash.
static void RefreshPayloadHash(std::vector<uint8_t> & record) {
    const uint64_t hash = ComputeChunkPayloadHash(record);
    for (uint32_t shift = 0; shift < 64; shift += 8) record[32 + shift / 8] = uint8_t(hash >> shift);
}

TEST_F(WorldTest, ChunkCodecRejectsCorruptionAndVersionMismatch) {
    ChunkData source({0, 0, 0});
    source.SetBlock(1, 2, 3, BlockData{BuiltinBlocks::kStoneId, 0});
    source.SetBlock(20, 2, 3, BlockData{BuiltinBlocks::kDirtId, 4});
    auto encoded = EncodeChunk(source);
    ChunkData decoded({0, 0, 0});

    auto wrong_version = encoded;
    ++wrong_version[4];
    EXPECT_EQ(DecodeChunk(wrong_version, decoded), ChunkCodecStatus::kVersionMismatch);

    auto bad_hash = encoded;
    bad_hash.back() ^= 0x80;
    EXPECT_EQ(DecodeChunk(bad_hash, decoded), ChunkCodecStatus::kCorrupt);

    // Subchunk 0 is mixed and run-coded. Its coding starts after the 48-byte
    // header, three palette entries, the four-byte subchunk header and the
    // two-byte length of the coding. Its first run holds air.
    constexpr size_t kRunBytes = 48 + 3 * 4 + 4 + 2;
    ASSERT_GT(encoded.size(), kRunBytes);

    auto bad_length = encoded; // claims more bytes than the record holds
    bad_length[kRunBytes - 1] = 0x7F;
    RefreshPayloadHash(bad_length);
    EXPECT_EQ(DecodeChunk(bad_length, decoded), ChunkCodecStatus::kCorrupt);

    auto short_runs = encoded; // the runs stop short of the subchunk
    ASSERT_GT(short_runs[kRunBytes - 2], 0);
    --short_runs[kRunBytes - 2];
    RefreshPayloadHash(short_runs);
    EXPECT_EQ(DecodeChunk(short_runs, decoded), ChunkCodecStatus::kCorrupt);

    auto bad_index = encoded; // the first run names palette entry 3 of 3
    bad_index[kRunBytes] |= 0x3;
    RefreshPayloadHash(bad_index);
    EXPECT_EQ(DecodeChunk(bad_index, decoded), ChunkCodecStatus::kCorrupt);

    auto trailing = encoded;
    trailing.push_back(0);
    EXPECT_EQ(DecodeChunk(trailing, decoded), ChunkCodecStatus::kCorrupt);
}

// Layers take few runs, and a subchunk whose runs would not be shorter than
// its cells is stored raw. Both come back as the same blocks.
TEST_F(WorldTest, ChunkCodecRunCodingRoundTrip) {
    ChunkData source({-7, 3, 12});
    // A stepped surface in the lowest subchunks: stone below, a grass layer,
    // air above.
    for (uint32_t z = 0; z < kChunkSizeZ; ++z) {
        for (uint32_t x = 0; x < kChunkSizeX; ++x) {
            const uint32_t height = 3 + (x + z) % 5;
            for (uint32_t y = 0; y < height; ++y) {
                source.SetBlock(x, y, z, BlockData{
                    y + 1 == height ? BuiltinBlocks::kGrassId : BuiltinBlocks::kStoneId, 0});
            }
        }
    }
    // 128 states of one block push the palette past 128 entries, so a run
    // costs 12 bits. Cells alternating between two of them then need more
    // than the raw 4096 bytes.
    for (uint32_t i = 0; i < 128; ++i) {
        source.SetBlock(i % 32, 40 + i / 32, 0, BlockData{BuiltinBlocks::kSnowId, uint16_t(i + 1)});
    }
    for (uint32_t y = 48; y < 64; ++y) {
        for (uint32_t z = 16; z < 32; ++z) {
            for (uint32_t x = 0; x < 32; ++x) {
                source.SetBlock(x, y, z, BlockData{BuiltinBlocks::kSnowId, uint16_t((x + y + z) % 2 + 1)});
            }
        }
    }

    const auto encoded = EncodeChunk(source);
    ChunkData decoded({-7, 3, 12});
    ASSERT_EQ(DecodeChunk(encoded, decoded), ChunkCodecStatus::kOk);
    ExpectChunkContentEqual(source, decoded);
    EXPECT_EQ(EncodeChunk(decoded), encoded);

    // Walk the record: two subchunks hold nothing but alternating cells, so
    // their runs would need more than the raw cells and they are stored raw.
    // The six coded ones together take less space than those two.
    size_t position = 48 + 4 * decoded.GetPalette().GetSize();
    size_t raw = 0, coded_bytes = 0;
    for (size_t i = 0; i < kSubChunksPerChunk; ++i) {
        const bool mixed = encoded[position] == static_cast<uint8_t>(SubChunkState::kMixed);
        const bool raw_cells = (encoded[position + 3] & 1) != 0;
        position += 4;
        if (!mixed) continue;
        if (raw_cells) {
            ++raw;
            position += kBlocksPerSubChunk;
            continue;
        }
        const size_t length = 2 + encoded[position] + (encoded[position + 1] << 8);
        coded_bytes += length;
        position += length;
    }
    EXPECT_EQ(raw, 2u);
    EXPECT_EQ(position, encoded.size());
    EXPECT_LT(coded_bytes, 2 * kBlocksPerSubChunk);
}

TEST_F(WorldTest, ChunkCodecFailureLeavesDestinationUnchanged) {
    ChunkData source({1, 2, 3});
    source.SetBlock(4, 5, 6, BlockData{BuiltinBlocks::kStoneId, 0});
    const auto encoded = EncodeChunk(source);
    ChunkData decoded({0, 0, 0});
    decoded.Fill(BlockData{BuiltinBlocks::kDirtId, 0});
    EXPECT_EQ(DecodeChunk(encoded, decoded), ChunkCodecStatus::kInvalidArgument);
    EXPECT_EQ(decoded.GetBlock(4, 5, 6), BlockData(BuiltinBlocks::kDirtId));
}

// =============================================================================
// WorldShellData Tests
// =============================================================================

TEST_F(WorldTest, ShellDataCreate) {
    auto shell = mi::Create<WorldShellData>(1, ShellCategory::kTerrain);
    EXPECT_EQ(shell->GetId(), 1u);
    EXPECT_EQ(shell->GetCategory(), ShellCategory::kTerrain);
    EXPECT_EQ(shell->GetChunkCount(), 0u);
}

TEST_F(WorldTest, ShellDataAddChunk) {
    auto shell = mi::Create<WorldShellData>(1, ShellCategory::kTerrain);
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});

    shell->SetChunk(ChunkCoord{0, 0, 0}, chunk);
    EXPECT_EQ(shell->GetChunkCount(), 1u);
    EXPECT_TRUE(shell->HasChunk(ChunkCoord{0, 0, 0}));

    auto retrieved = shell->GetChunk(ChunkCoord{0, 0, 0});
    ASSERT_NE(retrieved.Raw(), nullptr);
    EXPECT_CHUNKCOORD_EQ(retrieved->GetCoord(), ChunkCoord(0, 0, 0));
}

// =============================================================================
// WorldData Tests
// =============================================================================

TEST_F(WorldTest, WorldDataCreateShell) {
    auto world = mi::Create<WorldData>();
    auto shell = world->CreateShell(ShellCategory::kTerrain);

    ASSERT_NE(shell.Raw(), nullptr);
    EXPECT_EQ(world->GetShellCount(), 1u);
    EXPECT_EQ(world->GetPrimaryShell(), shell.Raw());
}

TEST_F(WorldTest, WorldDataMultipleShells) {
    auto world = mi::Create<WorldData>();

    auto shell1 = world->CreateShell(ShellCategory::kTerrain);
    auto shell2 = world->CreateShell(ShellCategory::kEmpty);

    EXPECT_EQ(world->GetShellCount(), 2u);
    EXPECT_NE(shell1->GetId(), shell2->GetId());
}

// =============================================================================
// WorldGen Tests
// =============================================================================

TEST_F(WorldTest, SimpleTerrainWorldgen) {
    macromc::SimpleTerrainWorldgen gen(12345);
    auto shell = mi::Create<WorldShellData>(1, ShellCategory::kTerrain);
    auto bottom = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});
    auto top = mi::Create<ChunkData>(ChunkCoord{0, 63, 0});

    gen.GenerateChunk(shell.Raw(), ChunkCoord{0, 0, 0}, bottom.Raw());
    gen.GenerateChunk(shell.Raw(), ChunkCoord{0, 63, 0}, top.Raw());

    EXPECT_EQ(bottom->GetBlockId(0, 0, 0), BuiltinBlocks::kBedrockId);

    int air_count = 0;
    for (uint32_t x = 0; x < kChunkSizeX; x++) {
        for (uint32_t z = 0; z < kChunkSizeZ; z++) {
            if (top->GetBlockId(x, 63, z) == kAirBlockId) air_count++;
        }
    }
    EXPECT_EQ(air_count, static_cast<int>(kChunkSizeX * kChunkSizeZ));
}

TEST_F(WorldTest, SimpleTerrainWorldgenAirSubChunksAreEmpty) {
    // Above-surface vertical chunks must retain the default-air representation.
    macromc::SimpleTerrainWorldgen gen(12345);
    auto shell = mi::Create<WorldShellData>(1, ShellCategory::kTerrain);
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 2, 0});

    gen.GenerateChunk(shell.Raw(), ChunkCoord{0, 2, 0}, chunk.Raw());

    // Default terrain is below y=96, so the y=128..191 chunk is entirely air.
    EXPECT_EQ(chunk->CountNonEmptySubChunks(), 0u);
    const SubChunk& top = chunk->GetSubChunk(15);
    EXPECT_TRUE(top.IsEmpty());
    EXPECT_EQ(chunk->GetBlockId(0, 63, 0), kAirBlockId);
}

TEST_F(WorldTest, EmptyWorldgen) {
    macromc::EmptyWorldgen gen;
    auto shell = mi::Create<WorldShellData>(1, ShellCategory::kEmpty);
    auto chunk = mi::Create<ChunkData>(ChunkCoord{0, 0, 0});

    gen.GenerateChunk(shell.Raw(), ChunkCoord{0, 0, 0}, chunk.Raw());

    // Everything should be air
    EXPECT_EQ(chunk->GetBlockId(0, 0, 0), kAirBlockId);
    EXPECT_EQ(chunk->GetBlockId(8, 63, 8), kAirBlockId);
    EXPECT_EQ(chunk->CountNonEmptySubChunks(), 0u);
}

TEST_F(WorldTest, ChunkDataContentVersionAdvancesWithWrites) {
    auto chunk = mi::Create<ChunkData>(ChunkCoord{1, 2, 3});
    const uint64_t start = chunk->GetContentVersion();
    // Reading changes nothing.
    chunk->GetBlock(1, 1, 1);
    EXPECT_EQ(chunk->GetContentVersion(), start);

    chunk->SetBlock(1, 1, 1, BuiltinBlocks::kStoneId);
    EXPECT_EQ(chunk->GetContentVersion(), start + 1);
    // Writing the block that is already there counts as well.
    chunk->SetBlock(1, 1, 1, BuiltinBlocks::kStoneId);
    EXPECT_EQ(chunk->GetContentVersion(), start + 2);
    chunk->Fill(BuiltinBlocks::kDirtId);
    EXPECT_EQ(chunk->GetContentVersion(), start + 3);

    // A copy carries the version of its source. Writing either object leaves
    // the other's version alone.
    const mi::TRef<ChunkData> copy = chunk->Clone();
    EXPECT_EQ(copy->GetContentVersion(), start + 3);
    chunk->SetBlock(0, 0, 0, BuiltinBlocks::kGrassId);
    EXPECT_EQ(copy->GetContentVersion(), start + 3);
    EXPECT_EQ(chunk->GetContentVersion(), start + 4);
    copy->SetBlock(0, 0, 0, BuiltinBlocks::kGrassId);
    EXPECT_EQ(copy->GetContentVersion(), start + 4);
    EXPECT_EQ(chunk->GetContentVersion(), start + 4);
}

// =============================================================================
// ChunkReadStage Tests
// =============================================================================

// A map of resident chunks stands in for the shell that owns them.
class ChunkReadStageTest : public ::testing::Test {
protected:
    std::unordered_map<ChunkCoord, mi::TRef<ChunkData>, ChunkCoordHash> world_;
    mi::TRef<ChunkReadStage> stage_;

    void SetUp() override {
        GetGlobalBlockRegistry().RegisterBuiltinBlocks();
        stage_ = mi::Create<ChunkReadStage>([this](const ChunkCoord& coord) -> mi::TRef<ChunkData> {
            const auto it = world_.find(coord);
            return it == world_.end() ? nullptr : it->second;
        });
    }

    // A resident chunk at `coord` with a stone at (1, 1, 1).
    mi::TRef<ChunkData> Install(ChunkCoord coord) {
        const auto chunk = mi::Create<ChunkData>(coord);
        chunk->SetBlock(1, 1, 1, BuiltinBlocks::kStoneId);
        world_[coord] = chunk;
        return chunk;
    }
};

TEST_F(ChunkReadStageTest, RequestIsServedByTheNextPublish) {
    const auto source = Install(ChunkCoord{2, 3, 4});
    stage_->Request(ChunkCoord{2, 3, 4});
    EXPECT_EQ(stage_->GetPendingCount(), 1u);
    EXPECT_EQ(stage_->Acquire(ChunkCoord{2, 3, 4}).Raw(), nullptr);

    EXPECT_EQ(stage_->Publish(4), 1u);
    EXPECT_EQ(stage_->GetPendingCount(), 0u);
    const mi::TRef<ChunkData> copy = stage_->Acquire(ChunkCoord{2, 3, 4});
    ASSERT_NE(copy.Raw(), nullptr);
    EXPECT_NE(copy.Raw(), source.Raw());
    EXPECT_CHUNKCOORD_EQ(copy->GetCoord(), source->GetCoord());
    EXPECT_EQ(copy->GetBlockId(1, 1, 1), BuiltinBlocks::kStoneId);
    EXPECT_EQ(copy->GetContentVersion(), source->GetContentVersion());

    // Every reader gets the same copy, and nothing more is copied.
    EXPECT_EQ(stage_->Acquire(ChunkCoord{2, 3, 4}).Raw(), copy.Raw());
    EXPECT_EQ(stage_->Publish(4), 0u);
    EXPECT_EQ(stage_->GetPublishedTotal(), 1u);
    EXPECT_EQ(stage_->GetSnapshotCount(), 1u);
}

TEST_F(ChunkReadStageTest, RepeatedRequestsShareOneCopy) {
    Install(ChunkCoord{0, 0, 0});
    stage_->Request(ChunkCoord{0, 0, 0});
    stage_->Request(ChunkCoord{0, 0, 0});
    EXPECT_EQ(stage_->Acquire(ChunkCoord{0, 0, 0}).Raw(), nullptr);
    EXPECT_EQ(stage_->GetPendingCount(), 1u);
    EXPECT_EQ(stage_->Publish(4), 1u);
    // A request for a chunk whose copy is current copies nothing.
    stage_->Request(ChunkCoord{0, 0, 0});
    EXPECT_EQ(stage_->GetPendingCount(), 0u);
    EXPECT_EQ(stage_->Publish(4), 0u);
}

TEST_F(ChunkReadStageTest, RefreshAsksForTheChunkAgain) {
    const auto source = Install(ChunkCoord{0, 0, 0});
    const uint32_t held_by_owner = source->GetRefCount();
    stage_->Request(ChunkCoord{0, 0, 0});
    stage_->Publish(4);
    const mi::TRef<ChunkData> first = stage_->Acquire(ChunkCoord{0, 0, 0});
    ASSERT_NE(first.Raw(), nullptr);

    // The copy is gone from the table and the chunk is registered again. The
    // stage lets go of the chunk; the reader that holds the old copy keeps it.
    stage_->Refresh(ChunkCoord{0, 0, 0});
    EXPECT_EQ(stage_->GetSnapshotCount(), 0u);
    EXPECT_EQ(stage_->GetPendingCount(), 1u);
    EXPECT_EQ(source->GetRefCount(), held_by_owner);
    EXPECT_EQ(stage_->Acquire(ChunkCoord{0, 0, 0}).Raw(), nullptr);
    EXPECT_EQ(first->GetBlockId(1, 1, 1), BuiltinBlocks::kStoneId);

    EXPECT_EQ(stage_->Publish(4), 1u);
    const mi::TRef<ChunkData> second = stage_->Acquire(ChunkCoord{0, 0, 0});
    ASSERT_NE(second.Raw(), nullptr);
    EXPECT_NE(second.Raw(), first.Raw());
    // A chunk that is registered already is left alone.
    stage_->Refresh(ChunkCoord{0, 0, 0});
    stage_->Refresh(ChunkCoord{0, 0, 0});
    EXPECT_EQ(stage_->GetSnapshotCount(), 0u);
    EXPECT_EQ(stage_->GetPendingCount(), 1u);
    stage_->Forget(ChunkCoord{0, 0, 0});
    EXPECT_EQ(stage_->GetPendingCount(), 0u);
}

TEST_F(ChunkReadStageTest, BudgetServesTheRequestsInTheirOrder) {
    Install(ChunkCoord{20, 0, 0});
    Install(ChunkCoord{5, 0, 0});
    Install(ChunkCoord{0, 0, 0});
    Install(ChunkCoord{0, 0, 30});
    // Asked for from far to near: the order of the requests is the order of
    // the copies. A reader that goes nearest first registers nearest first.
    for (const ChunkCoord& coord : {ChunkCoord{20, 0, 0}, ChunkCoord{0, 0, 30},
                                    ChunkCoord{0, 0, 0}, ChunkCoord{5, 0, 0}}) {
        stage_->Request(coord);
    }
    EXPECT_EQ(stage_->Publish(2), 2u);
    EXPECT_NE(stage_->Acquire(ChunkCoord{20, 0, 0}).Raw(), nullptr);
    EXPECT_NE(stage_->Acquire(ChunkCoord{0, 0, 30}).Raw(), nullptr);
    // The two that came after the budget were dropped; asking registers them again.
    EXPECT_EQ(stage_->Acquire(ChunkCoord{0, 0, 0}).Raw(), nullptr);
    EXPECT_EQ(stage_->Acquire(ChunkCoord{5, 0, 0}).Raw(), nullptr);
    EXPECT_EQ(stage_->GetPendingCount(), 2u);
    EXPECT_EQ(stage_->Publish(4), 2u);
    EXPECT_NE(stage_->Acquire(ChunkCoord{0, 0, 0}).Raw(), nullptr);
    EXPECT_NE(stage_->Acquire(ChunkCoord{5, 0, 0}).Raw(), nullptr);
}

// The loop of the S2 stage over meshes that wait for their copies: each one
// asks for its chunk and its six face neighbours, which registers what it
// lacks, and the pass stops once the stage holds a budget of requests. The
// meshes are a ring of chunks around the camera, wide enough that the table of
// copies (four budgets) turns over before the three rings it needs are copied.
// Copied by the distance of each chunk, a mesh never held all seven at once:
// the chunks of the ring inside it were gone by the time those outside came.
TEST_F(ChunkReadStageTest, MeshesOnAWideRingAllGetTheirChunks) {
    constexpr int kRadius = 30;
    constexpr size_t kBudget = 16;
    const ChunkCoord kFaces[] = {{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0},
                                 {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    std::vector<ChunkCoord> waiting;
    // Three layers: a mesh also reads the chunks above and below it.
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -kRadius - 1; dx <= kRadius + 1; ++dx) {
            for (int dz = -kRadius - 1; dz <= kRadius + 1; ++dz) {
                Install(ChunkCoord{dx, dy, dz});
                if (dy == 0 && std::max(dx < 0 ? -dx : dx, dz < 0 ? -dz : dz) == kRadius) {
                    waiting.push_back(ChunkCoord{dx, 0, dz});
                }
            }
        }
    }
    // 240 meshes, and a tick copies 16 chunks: two or three meshes.
    ASSERT_EQ(waiting.size(), 240u);
    for (int tick = 0; tick < 400 && !waiting.empty(); ++tick) {
        stage_->Publish(kBudget);
        std::vector<ChunkCoord> still_waiting;
        for (size_t i = 0; i < waiting.size(); ++i) {
            bool complete = true;
            for (const ChunkCoord& face : kFaces) {
                const ChunkCoord c{waiting[i].x + face.x, waiting[i].y + face.y, waiting[i].z + face.z};
                // A miss registers the chunk.
                if (!stage_->Acquire(c)) complete = false;
            }
            if (!complete) {
                still_waiting.push_back(waiting[i]);
                // The rest would only queue behind these requests.
                if (stage_->GetPendingCount() >= kBudget) {
                    still_waiting.insert(still_waiting.end(), waiting.begin() + i + 1, waiting.end());
                    break;
                }
            }
        }
        waiting.swap(still_waiting);
    }
    EXPECT_TRUE(waiting.empty());
}

TEST_F(ChunkReadStageTest, EditMakesTheCopyStale) {
    const auto source = Install(ChunkCoord{0, 0, 0});
    stage_->Request(ChunkCoord{0, 0, 0});
    stage_->Publish(4);
    const mi::TRef<ChunkData> before = stage_->Acquire(ChunkCoord{0, 0, 0});
    ASSERT_NE(before.Raw(), nullptr);

    source->SetBlock(1, 1, 1, BuiltinBlocks::kGrassId);
    EXPECT_EQ(stage_->Acquire(ChunkCoord{0, 0, 0}).Raw(), nullptr);
    EXPECT_EQ(stage_->GetPendingCount(), 1u);
    // The reader that holds the old copy keeps the old blocks.
    EXPECT_EQ(before->GetBlockId(1, 1, 1), BuiltinBlocks::kStoneId);

    EXPECT_EQ(stage_->Publish(4), 1u);
    const mi::TRef<ChunkData> after = stage_->Acquire(ChunkCoord{0, 0, 0});
    ASSERT_NE(after.Raw(), nullptr);
    EXPECT_NE(after.Raw(), before.Raw());
    EXPECT_EQ(after->GetBlockId(1, 1, 1), BuiltinBlocks::kGrassId);
    EXPECT_EQ(after->GetContentVersion(), source->GetContentVersion());
    // The stale copy was replaced, not added.
    EXPECT_EQ(stage_->GetSnapshotCount(), 1u);
}

TEST_F(ChunkReadStageTest, ReloadedChunkIsNotTheCopiedOne) {
    const auto first = Install(ChunkCoord{0, 0, 0});
    const uint32_t held_by_owner = first->GetRefCount();
    stage_->Request(ChunkCoord{0, 0, 0});
    stage_->Publish(4);
    ASSERT_NE(stage_->Acquire(ChunkCoord{0, 0, 0}).Raw(), nullptr);
    // The stage keeps the chunk while it holds the copy, so that no other
    // chunk can take its address.
    EXPECT_EQ(first->GetRefCount(), held_by_owner + 1);

    // Unloaded without Forget, then loaded again: a new object at the same
    // version. The old copy does not pass for it.
    world_.clear();
    const auto second = Install(ChunkCoord{0, 0, 0});
    EXPECT_EQ(second->GetContentVersion(), first->GetContentVersion());
    EXPECT_NE(second.Raw(), first.Raw());
    EXPECT_EQ(stage_->Acquire(ChunkCoord{0, 0, 0}).Raw(), nullptr);

    stage_->Forget(ChunkCoord{0, 0, 0});
    EXPECT_EQ(stage_->GetSnapshotCount(), 0u);
    // The first chunk is no longer in the map: this test holds it alone.
    EXPECT_EQ(first->GetRefCount(), held_by_owner - 1);
    EXPECT_EQ(second->GetRefCount(), held_by_owner);
}

TEST_F(ChunkReadStageTest, ChunkThatIsNotResidentIsNotCopied) {
    stage_->Request(ChunkCoord{7, 0, 0});
    EXPECT_EQ(stage_->Publish(4), 0u);
    EXPECT_EQ(stage_->GetPendingCount(), 0u);
    EXPECT_EQ(stage_->GetSnapshotCount(), 0u);
    // Once it is resident, the next request gets it.
    Install(ChunkCoord{7, 0, 0});
    EXPECT_EQ(stage_->Acquire(ChunkCoord{7, 0, 0}).Raw(), nullptr);
    EXPECT_EQ(stage_->Publish(4), 1u);
}

TEST_F(ChunkReadStageTest, ForgetDropsAPendingRequest) {
    Install(ChunkCoord{0, 0, 0});
    stage_->Request(ChunkCoord{0, 0, 0});
    stage_->Forget(ChunkCoord{0, 0, 0});
    EXPECT_EQ(stage_->GetPendingCount(), 0u);
    // The chunk is still resident: a later request is served again.
    stage_->Request(ChunkCoord{0, 0, 0});
    EXPECT_EQ(stage_->Publish(4), 1u);
}

TEST_F(ChunkReadStageTest, OldestCopiesGoWhenTheTableIsFull) {
    // The table keeps at least 64 copies.
    for (int x = 0; x < 65; ++x) {
        Install(ChunkCoord{x, 0, 0});
        stage_->Request(ChunkCoord{x, 0, 0});
        ASSERT_EQ(stage_->Publish(1), 1u);
    }
    EXPECT_EQ(stage_->GetSnapshotCount(), 64u);
    EXPECT_EQ(stage_->Acquire(ChunkCoord{0, 0, 0}).Raw(), nullptr);
    EXPECT_NE(stage_->Acquire(ChunkCoord{64, 0, 0}).Raw(), nullptr);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
