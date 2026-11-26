/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "world/chunk_codec.h"

#include "world/chunk_coord.h"

#include <xxhash.h>

#include <cstring>

MACROMC_WORLD_NAMESPACE_BEGIN

namespace {

constexpr size_t kHeaderSize = 48;
constexpr uint8_t kMagic[4] = {'M', 'C', 'H', 'K'};

void WriteU16(std::vector<uint8_t> & out, uint16_t value) {
    out.push_back(static_cast<uint8_t>(value));
    out.push_back(static_cast<uint8_t>(value >> 8));
}

void WriteU32(std::vector<uint8_t> & out, uint32_t value) {
    for (uint32_t shift = 0; shift < 32; shift += 8) out.push_back(static_cast<uint8_t>(value >> shift));
}

void WriteU64(std::vector<uint8_t> & out, uint64_t value) {
    for (uint32_t shift = 0; shift < 64; shift += 8) out.push_back(static_cast<uint8_t>(value >> shift));
}

uint16_t ReadU16At(std::span<const uint8_t> data, size_t offset) {
    return static_cast<uint16_t>(data[offset]) | static_cast<uint16_t>(data[offset + 1] << 8);
}

uint32_t ReadU32At(std::span<const uint8_t> data, size_t offset) {
    uint32_t value = 0;
    for (uint32_t shift = 0; shift < 32; shift += 8) value |= uint32_t(data[offset++]) << shift;
    return value;
}

uint64_t ReadU64At(std::span<const uint8_t> data, size_t offset) {
    uint64_t value = 0;
    for (uint32_t shift = 0; shift < 64; shift += 8) value |= uint64_t(data[offset++]) << shift;
    return value;
}

void WriteU64At(std::vector<uint8_t> & out, size_t offset, uint64_t value) {
    for (uint32_t shift = 0; shift < 64; shift += 8) out[offset++] = static_cast<uint8_t>(value >> shift);
}

class Reader {
public:
    Reader(std::span<const uint8_t> data, size_t position) : data_(data), position_(position) {}

    bool U8(uint8_t & value) {
        if (position_ == data_.size()) return false;
        value = data_[position_++];
        return true;
    }

    bool U16(uint16_t & value) {
        if (data_.size() - position_ < 2) return false;
        value = ReadU16At(data_, position_);
        position_ += 2;
        return true;
    }

    bool Bytes(std::span<uint8_t> dst) {
        if (data_.size() - position_ < dst.size()) return false;
        std::memcpy(dst.data(), data_.data() + position_, dst.size());
        position_ += dst.size();
        return true;
    }

    bool Skip(size_t size) {
        if (data_.size() - position_ < size) return false;
        position_ += size;
        return true;
    }

    size_t Position() const { return position_; }

private:
    std::span<const uint8_t> data_;
    size_t position_ {};
};

} // namespace

std::vector<uint8_t> EncodeChunk(const ChunkData & chunk) {
    std::vector<uint8_t> out;
    // Only mixed subchunks carry block data. Reserving the worst case asked
    // for about 135 KB per chunk, a large-allocation path on Windows that
    // contends with the worker threads; callers encode on the gameplay thread.
    size_t mixed = 0;
    for (size_t i = 0; i < kSubChunksPerChunk; ++i) {
        if (chunk.GetSubChunk(static_cast<uint8_t>(i)).IsMixed()) ++mixed;
    }
    out.reserve(kHeaderSize + Palette::kMaxSize * 4 + kSubChunksPerChunk * 4
        + mixed * kBlocksPerSubChunk);
    out.insert(out.end(), std::begin(kMagic), std::end(kMagic));
    WriteU16(out, kChunkCodecVersion);
    WriteU16(out, static_cast<uint16_t>(kHeaderSize));
    const auto coord = chunk.GetCoord();
    WriteU32(out, static_cast<uint32_t>(coord.x));
    WriteU32(out, static_cast<uint32_t>(coord.y));
    WriteU32(out, static_cast<uint32_t>(coord.z));
    const auto & palette = chunk.GetPalette();
    WriteU16(out, palette.GetSize());
    WriteU16(out, static_cast<uint16_t>(kSubChunksPerChunk));
    WriteU64(out, 0); // Patched with the payload size below.
    WriteU64(out, 0); // Patched with the payload hash below.
    WriteU64(out, 0);

    for (uint16_t i = 0; i < palette.GetSize(); ++i) {
        const auto & entry = palette.GetEntries()[i];
        WriteU16(out, entry.id);
        WriteU16(out, entry.state);
    }
    for (size_t i = 0; i < kSubChunksPerChunk; ++i) {
        const auto & sub = chunk.GetSubChunk(static_cast<uint8_t>(i));
        out.push_back(static_cast<uint8_t>(sub.GetState()));
        out.push_back(sub.GetSectionY());
        out.push_back(sub.IsUniform() ? sub.GetUniformIndex() : 0);
        out.push_back(0);
        if (sub.IsMixed()) {
            const auto * indices = sub.GetIndices();
            out.insert(out.end(), indices, indices + kBlocksPerSubChunk);
        }
    }
    const uint64_t payload_size = out.size() - kHeaderSize;
    const uint64_t payload_hash = XXH64(out.data() + kHeaderSize, payload_size, 0);
    WriteU64At(out, 24, payload_size);
    WriteU64At(out, 32, payload_hash);
    return out;
}

uint64_t ComputeChunkPayloadHash(std::span<const uint8_t> record) {
    if (record.size() < kHeaderSize) return 0;
    const uint64_t payload_size = ReadU64At(record, 24);
    if (payload_size != record.size() - kHeaderSize) return 0;
    return XXH64(record.data() + kHeaderSize, payload_size, 0);
}

ChunkCodecStatus DecodeChunk(std::span<const uint8_t> record, ChunkData & out) {
    if (record.size() < kHeaderSize) return ChunkCodecStatus::kCorrupt;
    if (std::memcmp(record.data(), kMagic, sizeof(kMagic)) != 0) return ChunkCodecStatus::kCorrupt;
    if (ReadU16At(record, 4) != kChunkCodecVersion) return ChunkCodecStatus::kVersionMismatch;
    if (ReadU16At(record, 6) != kHeaderSize || ReadU64At(record, 40) != 0) return ChunkCodecStatus::kCorrupt;
    const auto coord = out.GetCoord();
    if (static_cast<int32_t>(ReadU32At(record, 8)) != coord.x
        || static_cast<int32_t>(ReadU32At(record, 12)) != coord.y
        || static_cast<int32_t>(ReadU32At(record, 16)) != coord.z) {
        return ChunkCodecStatus::kInvalidArgument;
    }
    const uint16_t palette_size = ReadU16At(record, 20);
    const uint16_t subchunk_count = ReadU16At(record, 22);
    const uint64_t payload_size = ReadU64At(record, 24);
    if (palette_size == 0 || palette_size > Palette::kMaxSize
        || subchunk_count != kSubChunksPerChunk || payload_size != record.size() - kHeaderSize
        || ReadU64At(record, 32) != ComputeChunkPayloadHash(record)) {
        return ChunkCodecStatus::kCorrupt;
    }

    PaletteEntry palette[Palette::kMaxSize];
    Reader reader(record, kHeaderSize);
    for (uint16_t i = 0; i < palette_size; ++i) {
        if (!reader.U16(palette[i].id) || !reader.U16(palette[i].state)) return ChunkCodecStatus::kCorrupt;
    }
    if (palette[0].id != MACROMC_REGISTRY_NAMESPACE::kAirBlockId || palette[0].state != 0) {
        return ChunkCodecStatus::kCorrupt;
    }

    // Validate the complete record before modifying the destination. The second
    // pass below repeats only trivial reads and cannot fail on validated input.
    for (size_t i = 0; i < kSubChunksPerChunk; ++i) {
        uint8_t state = 0, section_y = 0, uniform_index = 0, flags = 0;
        if (!reader.U8(state) || !reader.U8(section_y) || !reader.U8(uniform_index) || !reader.U8(flags)) {
            return ChunkCodecStatus::kCorrupt;
        }
        const auto expected_y = SubChunkIndexToChunkLocalOrigin(static_cast<uint8_t>(i)).y / kSubChunkSize;
        if (section_y != expected_y || flags != 0 || state > static_cast<uint8_t>(SubChunkState::kMixed)) {
            return ChunkCodecStatus::kCorrupt;
        }
        if (state == static_cast<uint8_t>(SubChunkState::kEmpty)) {
            if (uniform_index != 0) return ChunkCodecStatus::kCorrupt;
        } else if (state == static_cast<uint8_t>(SubChunkState::kUniform)) {
            if (uniform_index == 0 || uniform_index >= palette_size) return ChunkCodecStatus::kCorrupt;
        } else {
            if (uniform_index != 0) return ChunkCodecStatus::kCorrupt;
            for (size_t block = 0; block < kBlocksPerSubChunk; ++block) {
                uint8_t index = 0;
                if (!reader.U8(index) || index >= palette_size) return ChunkCodecStatus::kCorrupt;
            }
        }
    }
    if (reader.Position() != record.size()) return ChunkCodecStatus::kCorrupt;

    out.GetPalette().Clear();
    for (uint16_t i = 1; i < palette_size; ++i) out.GetPalette().AddBlock(palette[i]);
    reader = Reader(record, kHeaderSize + static_cast<size_t>(palette_size) * 4);
    for (size_t i = 0; i < kSubChunksPerChunk; ++i) {
        uint8_t state = 0, section_y = 0, uniform_index = 0, flags = 0;
        reader.U8(state);
        reader.U8(section_y);
        reader.U8(uniform_index);
        reader.U8(flags);
        auto & sub = out.GetSubChunk(static_cast<uint8_t>(i));
        if (state == static_cast<uint8_t>(SubChunkState::kEmpty)) {
            sub.Release();
        } else if (state == static_cast<uint8_t>(SubChunkState::kUniform)) {
            sub.Fill(uniform_index);
        } else {
            sub.Allocate();
            reader.Bytes({sub.GetMutableIndices(), kBlocksPerSubChunk});
            sub.RecomputeState();
        }
        sub.SetSectionY(section_y);
    }
    return ChunkCodecStatus::kOk;
}

MACROMC_WORLD_NAMESPACE_END
