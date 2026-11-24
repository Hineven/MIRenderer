/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_ARCHIVE_ARCHIVE_H
#define MACROMC_ARCHIVE_ARCHIVE_H

#include "macromc/macromc.h"
#include "world/chunk_data.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <string>

MACROMC_NAMESPACE_BEGIN

enum class ArchiveStatus : uint8_t {
    kOk,
    kNotFound,
    kVersionMismatch,
    kCorrupt,
    kCancelled,
    kIoError,
    kStale,
    kBusy,
};

enum class ArchiveArtifactKind : uint8_t {
    kExact,
    kLod,
    kMetadata,
    kFlush,
};

struct ArchiveIdentity {
    uint64_t generator = 0;
    uint64_t registry = 0;
};

struct ArchiveExactMetadata {
    uint64_t revision = 0;
    ArchiveIdentity identity {};
};

struct ArchiveLodKey {
    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;
    uint8_t level = 0;
};

struct ArchiveLodMetadata {
    uint64_t source_revision = 0;
    uint64_t source_fingerprint = 0;
    ArchiveIdentity identity {};
    uint32_t simplifier_version = 0;
    uint32_t child_mask = 0;
    uint32_t dirty = 0;
    uint8_t source_kind = 0;
};

struct ArchiveCompletion {
    uint64_t request_id = 0;
    ArchiveArtifactKind kind = ArchiveArtifactKind::kExact;
    ArchiveStatus status = ArchiveStatus::kIoError;
    ChunkCoord coord {};
    ArchiveLodKey lod_key {};
    ArchiveExactMetadata exact_metadata {};
    ArchiveLodMetadata lod_metadata {};
    TRef<ChunkData> chunk {};
    std::string metadata_key {};
    std::string metadata_value {};
};

// One writer thread owns the SQLite connection. Producers submit immutable
// requests without waiting; the controlling thread harvests completions through
// Advance(). A zero request id means the bounded queue was full or closing.
class ChunkArchive : public NonCopyable, public NonMovable {
public:
    ChunkArchive();
    ~ChunkArchive();

    ArchiveStatus Open(const std::filesystem::path & database_path);
    void Close();
    bool IsOpen() const;
    std::string GetLastError() const;

    uint64_t RequestExactSave(ChunkCoord coord, ArchiveExactMetadata metadata,
                              TRef<ChunkData> chunk);
    uint64_t RequestExactLoad(ChunkCoord coord, ArchiveIdentity expected_identity = {});

    uint64_t RequestLodSave(ArchiveLodKey key, ArchiveLodMetadata metadata,
                            TRef<ChunkData> chunk);
    uint64_t RequestLodLoad(ArchiveLodKey key, ArchiveIdentity expected_identity = {});

    uint64_t RequestMetadataSave(std::string key, std::string value);
    uint64_t RequestMetadataLoad(std::string key);

    size_t Advance(const std::function<void(ArchiveCompletion)> & consumer);
    ArchiveStatus Flush();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

MACROMC_NAMESPACE_END

#endif // MACROMC_ARCHIVE_ARCHIVE_H
