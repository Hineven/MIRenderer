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

// v0 is an uncompressed, self-describing ChunkData record. The payload hash
// covers every palette and subchunk byte; archive metadata repeats it so a
// database read can reject corruption before invoking the decoder.
inline constexpr uint16_t kChunkCodecVersion = 0;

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
