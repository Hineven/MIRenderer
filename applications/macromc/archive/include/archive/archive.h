/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_ARCHIVE_ARCHIVE_H
#define MACROMC_ARCHIVE_ARCHIVE_H

#include "macromc/macromc.h"
#include "world/chunk_data.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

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
    kMacroTerrain,
    kFlush,
};

// World-wide macro terrain persisted as compressed per-plane blobs. The archive
// stores these bytes opaquely; the worldgen layer owns (de)serialization and the
// zstd codec. config_hash identifies the generating config so a different world
// config regenerates rather than loading mismatched terrain.
struct ArchiveMacroTerrain {
    uint64_t seed = 0;
    uint64_t config_hash = 0;
    int32_t width = 0;
    int32_t height = 0;
    uint32_t plane_format_version = 0;
    uint32_t codec = 0;
    std::vector<std::vector<uint8_t>> planes;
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
    uint64_t mesh_revision = 0;
    uint64_t source_fingerprint = 0;
    ArchiveIdentity identity {};
    uint32_t simplifier_version = 0;
    // Persisted copy of LodNodeData::child_mask: bit i = geometric child i
    // non-empty (X/Y/Z bit layout). The renderer skips mask-0 children without
    // requesting them. Valid bits: LodHierarchy::GetFullChildMask(level).
    uint32_t child_mask = 0;
    uint32_t dirty = 0;
    uint32_t boundary_air_valid_faces = 0;
    std::array<uint64_t, kLodBoundaryAirMaskWords> boundary_air {};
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
// Reads (exact, LOD and metadata loads) are served before writes, so a burst of
// saves cannot hold a requested chunk or node behind it.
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

    // Blocking metadata read for startup state (the mesh revision counter).
    // Returns kOk and fills `value`, or kNotFound when the world has no such key.
    ArchiveStatus LoadMetadataValue(std::string key, std::string & value);

    // Blocking scan of the largest revision stored in any table. Seeds the mesh
    // revision counter when the metadata value is behind (an unclean shutdown).
    ArchiveStatus LoadMeshRevisionFloor(uint64_t & max_revision);

    // Synchronous world-save operations for the one-time startup macro terrain
    // load/save. They block on the archive writer thread (like Flush) and are
    // meant for the control thread during init/close, not the per-frame path.
    // Load returns kOk and fills `record`, or kNotFound / kVersionMismatch when
    // the world holds no macro terrain for this config (regenerate it).
    // GetLastError() describes every other status.
    ArchiveStatus SaveMacroTerrain(const ArchiveMacroTerrain & record);
    ArchiveStatus LoadMacroTerrain(uint64_t expected_config_hash,
                                   std::optional<ArchiveMacroTerrain> & record);

    size_t Advance(const std::function<void(ArchiveCompletion)> & consumer);
    ArchiveStatus Flush();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

MACROMC_NAMESPACE_END

#endif // MACROMC_ARCHIVE_ARCHIVE_H
