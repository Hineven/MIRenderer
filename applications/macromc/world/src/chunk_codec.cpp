/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "world/chunk_codec.h"

#include "world/chunk_coord.h"

#include <xxhash.h>

#include <bit>
#include <cstring>

MACROMC_WORLD_NAMESPACE_BEGIN

namespace {

constexpr size_t kHeaderSize = 48;
constexpr uint8_t kMagic[4] = {'M', 'C', 'H', 'K'};

// Run coding of a mixed subchunk. A run is one palette index and the cells
// that hold it consecutively in the storage order of the subchunk (x fastest,
// y slowest); the count field holds the run length minus one. Terrain comes
// in layers, so that order keeps a uniform region contiguous, and a run of
// the longest kind covers one whole row of 16 cells.
constexpr uint32_t kRunCountBits = 4;
constexpr uint32_t kRunMaxCells = 1u << kRunCountBits;
// Flag of a mixed subchunk whose cells follow uncoded.
constexpr uint8_t kRawCellsFlag = 1;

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

// Bits go out lowest first, a run's index before its count.
class BitWriter {
public:
    explicit BitWriter(std::vector<uint8_t> & out) : out_(out) {}

    // Writes nothing for zero bits, the index of a one-entry palette.
    void Write(uint32_t value, uint32_t bits) {
        if (bits == 0) return;
        pending_ |= value << held_bits_;
        held_bits_ += bits;
        while (held_bits_ >= 8) {
            out_.push_back(static_cast<uint8_t>(pending_));
            pending_ >>= 8;
            held_bits_ -= 8;
        }
    }

    void Finish() {
        if (held_bits_ == 0) return;
        out_.push_back(static_cast<uint8_t>(pending_));
        pending_ = 0;
        held_bits_ = 0;
    }

private:
    std::vector<uint8_t> & out_;
    uint32_t pending_ = 0;
    uint32_t held_bits_ = 0;
};

class BitReader {
public:
    BitReader(const uint8_t * data, size_t size) : data_(data), size_(size) {}

    bool Has(uint32_t bits) {
        return held_bits_ + 8 * (size_ - position_) >= bits;
    }

    // The caller checks Has() first.
    uint32_t Read(uint32_t bits) {
        while (held_bits_ < bits) {
            pending_ |= uint64_t(data_[position_++]) << held_bits_;
            held_bits_ += 8;
        }
        const uint32_t value = static_cast<uint32_t>(pending_ & ((1ull << bits) - 1));
        pending_ >>= bits;
        held_bits_ -= bits;
        return value;
    }

    // Bits left unread, padding included.
    uint32_t RemainingBits() const {
        return held_bits_ + 8 * static_cast<uint32_t>(size_ - position_);
    }

private:
    const uint8_t * data_;
    size_t size_;
    size_t position_ = 0;
    uint64_t pending_ = 0;
    uint32_t held_bits_ = 0;
};

// Appends the coding of one mixed subchunk: its byte count, then the runs.
// Returns false and leaves `out` unchanged when the coding is not shorter
// than the raw cells.
bool EncodeRuns(const uint8_t * cells, uint32_t index_bits, std::vector<uint8_t> & out) {
    const size_t begin = out.size();
    out.resize(begin + 2);
    BitWriter writer(out);
    uint32_t run = 1;
    for (size_t cell = 1; cell <= kBlocksPerSubChunk; ++cell) {
        if (cell < kBlocksPerSubChunk && cells[cell] == cells[cell - 1] && run < kRunMaxCells) {
            ++run;
            continue;
        }
        writer.Write(cells[cell - 1], index_bits);
        writer.Write(run - 1, kRunCountBits);
        run = 1;
    }
    writer.Finish();
    if (out.size() - begin > kBlocksPerSubChunk) {
        out.resize(begin);
        return false;
    }
    const uint16_t length = static_cast<uint16_t>(out.size() - begin - 2);
    out[begin] = static_cast<uint8_t>(length);
    out[begin + 1] = static_cast<uint8_t>(length >> 8);
    return true;
}

// Parses the runs of one coded subchunk. With `cells` null nothing is written
// and the pass only checks the coding: every index belongs to the palette and
// the runs cover the subchunk exactly, ending in the last byte.
bool DecodeRuns(std::span<const uint8_t> data, uint32_t index_bits, uint16_t palette_size,
                uint8_t * cells) {
    BitReader reader(data.data(), data.size());
    uint32_t written = 0;
    while (written < kBlocksPerSubChunk) {
        if (!reader.Has(index_bits + kRunCountBits)) return false;
        const uint32_t index = reader.Read(index_bits);
        const uint32_t count = reader.Read(kRunCountBits) + 1;
        if (index >= palette_size) return false;
        written += count;
        if (written > kBlocksPerSubChunk) return false;
        if (cells) std::memset(cells + written - count, static_cast<int>(index), count);
    }
    return reader.RemainingBits() < 8;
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

    bool Take(size_t size, std::span<const uint8_t> & out) {
        if (data_.size() - position_ < size) return false;
        out = data_.subspan(position_, size);
        position_ += size;
        return true;
    }

    size_t Position() const { return position_; }

private:
    std::span<const uint8_t> data_;
    size_t position_ {};
};

// Bits that hold the palette index of a run.
uint32_t IndexBits(uint16_t palette_size) {
    return std::bit_width(static_cast<uint32_t>(palette_size - 1));
}

} // namespace

std::vector<uint8_t> EncodeChunk(const ChunkData & chunk) {
    std::vector<uint8_t> out;
    // Raw cells are the fallback of the run coding, so the reserve is still
    // the worst case. Reserving it for every chunk asked for about 135 KB per
    // chunk, a large-allocation path on Windows that contends with the worker
    // threads; callers encode on the gameplay thread.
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
    const uint32_t index_bits = IndexBits(palette.GetSize());
    for (size_t i = 0; i < kSubChunksPerChunk; ++i) {
        const auto & sub = chunk.GetSubChunk(static_cast<uint8_t>(i));
        out.push_back(static_cast<uint8_t>(sub.GetState()));
        out.push_back(sub.GetSectionY());
        out.push_back(sub.IsUniform() ? sub.GetUniformIndex() : 0);
        const size_t flags_at = out.size();
        out.push_back(0);
        if (!sub.IsMixed()) continue;
        const auto * indices = sub.GetIndices();
        if (!EncodeRuns(indices, index_bits, out)) {
            out[flags_at] = kRawCellsFlag;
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

// Header fields of one subchunk: kind, section, uniform index and flags.
struct SubChunkHeader {
    uint8_t state = 0;
    uint8_t section_y = 0;
    uint8_t uniform_index = 0;
    uint8_t flags = 0;
};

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
    const uint32_t index_bits = IndexBits(palette_size);

    // Validate the complete record before modifying the destination. The second
    // pass below repeats the reads and cannot fail on validated input.
    reader = Reader(record, kHeaderSize + static_cast<size_t>(palette_size) * 4);
    for (size_t i = 0; i < kSubChunksPerChunk; ++i) {
        SubChunkHeader header;
        if (!reader.U8(header.state) || !reader.U8(header.section_y)
            || !reader.U8(header.uniform_index) || !reader.U8(header.flags)) {
            return ChunkCodecStatus::kCorrupt;
        }
        const auto expected_y = SubChunkIndexToChunkLocalOrigin(static_cast<uint8_t>(i)).y / kSubChunkSize;
        if (header.section_y != expected_y || header.state > static_cast<uint8_t>(SubChunkState::kMixed)) {
            return ChunkCodecStatus::kCorrupt;
        }
        const auto state = static_cast<SubChunkState>(header.state);
        if (state == SubChunkState::kEmpty) {
            if (header.uniform_index != 0 || header.flags != 0) return ChunkCodecStatus::kCorrupt;
        } else if (state == SubChunkState::kUniform) {
            if (header.uniform_index == 0 || header.uniform_index >= palette_size
                || header.flags != 0) {
                return ChunkCodecStatus::kCorrupt;
            }
        } else {
            if (header.uniform_index != 0 || (header.flags & ~kRawCellsFlag) != 0) {
                return ChunkCodecStatus::kCorrupt;
            }
            if ((header.flags & kRawCellsFlag) != 0) {
                std::span<const uint8_t> cells;
                if (!reader.Take(kBlocksPerSubChunk, cells)) return ChunkCodecStatus::kCorrupt;
                for (const uint8_t index : cells) {
                    if (index >= palette_size) return ChunkCodecStatus::kCorrupt;
                }
                continue;
            }
            uint16_t length = 0;
            std::span<const uint8_t> coded;
            if (!reader.U16(length) || !reader.Take(length, coded)) return ChunkCodecStatus::kCorrupt;
            if (!DecodeRuns(coded, index_bits, palette_size, nullptr)) return ChunkCodecStatus::kCorrupt;
        }
    }
    if (reader.Position() != record.size()) return ChunkCodecStatus::kCorrupt;

    out.GetPalette().Clear();
    for (uint16_t i = 1; i < palette_size; ++i) out.GetPalette().AddBlock(palette[i]);
    reader = Reader(record, kHeaderSize + static_cast<size_t>(palette_size) * 4);
    for (size_t i = 0; i < kSubChunksPerChunk; ++i) {
        SubChunkHeader header;
        reader.U8(header.state);
        reader.U8(header.section_y);
        reader.U8(header.uniform_index);
        reader.U8(header.flags);
        auto & sub = out.GetSubChunk(static_cast<uint8_t>(i));
        const auto state = static_cast<SubChunkState>(header.state);
        if (state == SubChunkState::kEmpty) {
            sub.Release();
        } else if (state == SubChunkState::kUniform) {
            sub.Fill(header.uniform_index);
        } else {
            sub.Allocate();
            uint16_t length = 0;
            std::span<const uint8_t> data;
            if ((header.flags & kRawCellsFlag) != 0) {
                reader.Take(kBlocksPerSubChunk, data);
                std::memcpy(sub.GetMutableIndices(), data.data(), kBlocksPerSubChunk);
            } else {
                reader.U16(length);
                reader.Take(length, data);
                DecodeRuns(data, index_bits, palette_size, sub.GetMutableIndices());
            }
            sub.RecomputeState();
        }
        sub.SetSectionY(header.section_y);
    }
    return ChunkCodecStatus::kOk;
}

MACROMC_WORLD_NAMESPACE_END
