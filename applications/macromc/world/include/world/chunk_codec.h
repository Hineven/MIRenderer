/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_WORLD_CHUNK_CODEC_H
#define MACROMC_WORLD_CHUNK_CODEC_H

#include "world/common.h"
#include "world/chunk_data.h"

#include <cstdint>
#include <span>
#include <vector>

MACROMC_WORLD_NAMESPACE_BEGIN

// A self-describing ChunkData record. Empty and uniform subchunks store their
// kind and index; a mixed subchunk stores its cells as runs along the storage
// order of the subchunk, each a palette index and a 4-bit count that holds the
// run length minus one, or raw when the runs would not be shorter. The payload
// hash covers every palette and subchunk byte; archive metadata repeats it so
// a database read can reject corruption before invoking the decoder.
inline constexpr uint16_t kChunkCodecVersion = 1;

enum class ChunkCodecStatus : uint8_t {
    kOk,
    kInvalidArgument,
    kVersionMismatch,
    kCorrupt,
};

std::vector<uint8_t> EncodeChunk(const ChunkData & chunk);

// Decodes into a newly constructed chunk whose coordinate matches the record.
// On failure, `out` is left unchanged.
ChunkCodecStatus DecodeChunk(std::span<const uint8_t> record, ChunkData & out);

uint64_t ComputeChunkPayloadHash(std::span<const uint8_t> record);

MACROMC_WORLD_NAMESPACE_END

#endif // MACROMC_WORLD_CHUNK_CODEC_H
