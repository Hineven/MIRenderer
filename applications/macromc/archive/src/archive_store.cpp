/*
 * Created: 2026/11/25
 * Author:  hineven
 * See LICENSE for licensing.
 */

// ChunkArchive storage SQL: exact chunks, LOD nodes, text metadata and the
// compressed macro terrain planes. These run on the archive writer thread via
// ProcessOne; see archive_impl.h for the backend declaration and archive.cpp
// for lifecycle/threading.

#include "archive_impl.h"

#include <span>

MACROMC_NAMESPACE_BEGIN

ArchiveStatus ChunkArchive::Impl::SaveExact(const Request & request, ArchiveCompletion &) {
    // The revision guard keeps an older or conflicting payload of the same
    // world from replacing a newer one. A record written under another
    // generator or registry identity, or in another payload format, can never
    // be loaded by this world, so it is replaced regardless of its revision.
    Statement statement;
    if (!Prepare("INSERT INTO chunk_exact(cx,cy,cz,revision,format_ver,codec,generator_id,registry_id,content_hash,payload,game_state) "
                 "VALUES(?,?,?,?,?,0,?,?,?,?,NULL) "
                 "ON CONFLICT(cx,cy,cz) DO UPDATE SET "
                 "revision=excluded.revision,format_ver=excluded.format_ver,codec=excluded.codec,"
                 "generator_id=excluded.generator_id,registry_id=excluded.registry_id,"
                 "content_hash=excluded.content_hash,payload=excluded.payload,game_state=excluded.game_state "
                 "WHERE excluded.revision > chunk_exact.revision "
                 "OR (excluded.revision = chunk_exact.revision AND excluded.content_hash = chunk_exact.content_hash) "
                 "OR chunk_exact.generator_id<>excluded.generator_id "
                 "OR chunk_exact.registry_id<>excluded.registry_id "
                 "OR chunk_exact.format_ver<>excluded.format_ver;", statement)) {
        return ArchiveStatus::kIoError;
    }
    const auto coord = request.coord;
    const auto & meta = request.exact;
    const uint64_t hash = ComputeChunkPayloadHash(request.bytes);
    sqlite3_bind_int(statement.value, 1, coord.x);
    sqlite3_bind_int(statement.value, 2, coord.y);
    sqlite3_bind_int(statement.value, 3, coord.z);
    sqlite3_bind_int64(statement.value, 4, static_cast<sqlite3_int64>(meta.revision));
    sqlite3_bind_int(statement.value, 5, kChunkCodecVersion);
    sqlite3_bind_int64(statement.value, 6, static_cast<sqlite3_int64>(meta.identity.generator));
    sqlite3_bind_int64(statement.value, 7, static_cast<sqlite3_int64>(meta.identity.registry));
    sqlite3_bind_int64(statement.value, 8, static_cast<sqlite3_int64>(hash));
    sqlite3_bind_blob(statement.value, 9, request.bytes.data(), static_cast<int>(request.bytes.size()), SQLITE_TRANSIENT);
    if (!StepDone(statement.value)) return ArchiveStatus::kIoError;
    return sqlite3_changes(db) == 0 ? ArchiveStatus::kStale : ArchiveStatus::kOk;
}

ArchiveStatus ChunkArchive::Impl::LoadExact(const Request & request, ArchiveCompletion & completion) {
    Statement statement;
    if (!Prepare("SELECT revision,format_ver,codec,generator_id,registry_id,content_hash,payload "
                 "FROM chunk_exact WHERE cx=? AND cy=? AND cz=?;", statement)) {
        return ArchiveStatus::kIoError;
    }
    sqlite3_bind_int(statement.value, 1, request.coord.x);
    sqlite3_bind_int(statement.value, 2, request.coord.y);
    sqlite3_bind_int(statement.value, 3, request.coord.z);
    const int result = sqlite3_step(statement.value);
    if (result == SQLITE_DONE) return ArchiveStatus::kNotFound;
    if (result != SQLITE_ROW) {
        SetError(sqlite3_errmsg(db));
        return ArchiveStatus::kIoError;
    }
    completion.exact_metadata.revision = static_cast<uint64_t>(sqlite3_column_int64(statement.value, 0));
    const int format = sqlite3_column_int(statement.value, 1);
    const int codec = sqlite3_column_int(statement.value, 2);
    completion.exact_metadata.identity.generator = static_cast<uint64_t>(sqlite3_column_int64(statement.value, 3));
    completion.exact_metadata.identity.registry = static_cast<uint64_t>(sqlite3_column_int64(statement.value, 4));
    const uint64_t expected_hash = static_cast<uint64_t>(sqlite3_column_int64(statement.value, 5));
    const auto * bytes = static_cast<const uint8_t *>(sqlite3_column_blob(statement.value, 6));
    const int byte_count = sqlite3_column_bytes(statement.value, 6);
    if ((request.expected_identity.generator && request.expected_identity.generator != completion.exact_metadata.identity.generator)
        || (request.expected_identity.registry && request.expected_identity.registry != completion.exact_metadata.identity.registry)) {
        return ArchiveStatus::kVersionMismatch;
    }
    if (format != kChunkCodecVersion || codec != 0) return ArchiveStatus::kVersionMismatch;
    if (byte_count <= 0 || !bytes) return ArchiveStatus::kCorrupt;
    const std::span record(bytes, static_cast<size_t>(byte_count));
    if (ComputeChunkPayloadHash(record) != expected_hash) return ArchiveStatus::kCorrupt;
    auto chunk = mi::Create<ChunkData>(request.coord);
    const auto status = FromCodecStatus(DecodeChunk(record, *chunk));
    if (status == ArchiveStatus::kOk) completion.chunk = std::move(chunk);
    return status;
}

ArchiveStatus ChunkArchive::Impl::SaveLod(const Request & request, ArchiveCompletion &) {
    // A record in another payload format is a miss on every load, so it gives
    // way to the current one whatever the revisions (see SaveExact).
    Statement statement;
    if (!Prepare("INSERT INTO lod_node(level,nx,ny,nz,source_kind,source_rev,source_fingerprint,generator_id,registry_id,"
                 "simplifier_ver,child_mask,format_ver,codec,dirty,content_hash,boundary_air_valid,boundary_air_hash,boundary_air,payload) "
                 "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,0,?,?,?,?,?,?) "
                 "ON CONFLICT(level,nx,ny,nz) DO UPDATE SET source_kind=excluded.source_kind,source_rev=excluded.source_rev,"
                 "source_fingerprint=excluded.source_fingerprint,generator_id=excluded.generator_id,registry_id=excluded.registry_id,"
                 "simplifier_ver=excluded.simplifier_ver,child_mask=excluded.child_mask,format_ver=excluded.format_ver,codec=excluded.codec,dirty=excluded.dirty,"
                 "content_hash=excluded.content_hash,boundary_air_valid=excluded.boundary_air_valid,"
                 "boundary_air_hash=excluded.boundary_air_hash,boundary_air=excluded.boundary_air,payload=excluded.payload "
                 "WHERE excluded.source_rev > lod_node.source_rev "
                 "OR (excluded.source_rev = lod_node.source_rev AND excluded.simplifier_ver > lod_node.simplifier_ver) "
                 "OR (excluded.source_rev = lod_node.source_rev AND excluded.content_hash = lod_node.content_hash) "
                 "OR lod_node.format_ver<>excluded.format_ver;", statement)) {
        return ArchiveStatus::kIoError;
    }
    const auto & key = request.lod_key;
    const auto & meta = request.lod;
    const uint64_t hash = ComputeChunkPayloadHash(request.bytes);
    sqlite3_bind_int(statement.value, 1, key.level);
    sqlite3_bind_int(statement.value, 2, key.x);
    sqlite3_bind_int(statement.value, 3, key.y);
    sqlite3_bind_int(statement.value, 4, key.z);
    sqlite3_bind_int(statement.value, 5, meta.source_kind);
    sqlite3_bind_int64(statement.value, 6, static_cast<sqlite3_int64>(meta.source_revision));
    sqlite3_bind_int64(statement.value, 7, static_cast<sqlite3_int64>(meta.source_fingerprint));
    sqlite3_bind_int64(statement.value, 8, static_cast<sqlite3_int64>(meta.identity.generator));
    sqlite3_bind_int64(statement.value, 9, static_cast<sqlite3_int64>(meta.identity.registry));
    sqlite3_bind_int(statement.value, 10, static_cast<int>(meta.simplifier_version));
    sqlite3_bind_int(statement.value, 11, static_cast<int>(meta.child_mask));
    sqlite3_bind_int(statement.value, 12, kChunkCodecVersion);
    sqlite3_bind_int(statement.value, 13, static_cast<int>(meta.dirty));
    sqlite3_bind_int64(statement.value, 14, static_cast<sqlite3_int64>(hash));
    sqlite3_bind_int(statement.value, 15, static_cast<int>(meta.boundary_air_valid_faces));
    sqlite3_bind_int64(statement.value, 16, static_cast<sqlite3_int64>(ComputeBoundaryAirHash(meta)));
    if (meta.boundary_air_valid_faces != 0) {
        sqlite3_bind_blob(statement.value, 17, meta.boundary_air.data(),
            static_cast<int>(sizeof(meta.boundary_air)), SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(statement.value, 17);
    }
    sqlite3_bind_blob(statement.value, 18, request.bytes.data(), static_cast<int>(request.bytes.size()), SQLITE_TRANSIENT);
    if (!StepDone(statement.value)) return ArchiveStatus::kIoError;
    return sqlite3_changes(db) == 0 ? ArchiveStatus::kStale : ArchiveStatus::kOk;
}

ArchiveStatus ChunkArchive::Impl::LoadLod(const Request & request, ArchiveCompletion & completion) {
    Statement statement;
    if (!Prepare("SELECT source_kind,source_rev,source_fingerprint,generator_id,registry_id,simplifier_ver,child_mask,format_ver,codec,"
                 "dirty,content_hash,payload,boundary_air_valid,boundary_air_hash,boundary_air FROM lod_node WHERE level=? AND nx=? AND ny=? AND nz=?;", statement)) {
        return ArchiveStatus::kIoError;
    }
    sqlite3_bind_int(statement.value, 1, request.lod_key.level);
    sqlite3_bind_int(statement.value, 2, request.lod_key.x);
    sqlite3_bind_int(statement.value, 3, request.lod_key.y);
    sqlite3_bind_int(statement.value, 4, request.lod_key.z);
    const int result = sqlite3_step(statement.value);
    if (result == SQLITE_DONE) return ArchiveStatus::kNotFound;
    if (result != SQLITE_ROW) {
        SetError(sqlite3_errmsg(db));
        return ArchiveStatus::kIoError;
    }
    auto & meta = completion.lod_metadata;
    meta.source_kind = static_cast<uint8_t>(sqlite3_column_int(statement.value, 0));
    meta.source_revision = static_cast<uint64_t>(sqlite3_column_int64(statement.value, 1));
    meta.source_fingerprint = static_cast<uint64_t>(sqlite3_column_int64(statement.value, 2));
    meta.identity.generator = static_cast<uint64_t>(sqlite3_column_int64(statement.value, 3));
    meta.identity.registry = static_cast<uint64_t>(sqlite3_column_int64(statement.value, 4));
    meta.simplifier_version = static_cast<uint32_t>(sqlite3_column_int(statement.value, 5));
    meta.child_mask = static_cast<uint32_t>(sqlite3_column_int(statement.value, 6));
    const int format = sqlite3_column_int(statement.value, 7);
    const int codec = sqlite3_column_int(statement.value, 8);
    meta.dirty = static_cast<uint32_t>(sqlite3_column_int(statement.value, 9));
    const uint64_t expected_hash = static_cast<uint64_t>(sqlite3_column_int64(statement.value, 10));
    const auto * bytes = static_cast<const uint8_t *>(sqlite3_column_blob(statement.value, 11));
    const int byte_count = sqlite3_column_bytes(statement.value, 11);
    meta.boundary_air_valid_faces = static_cast<uint32_t>(sqlite3_column_int(statement.value, 12));
    const uint64_t boundary_hash = static_cast<uint64_t>(sqlite3_column_int64(statement.value, 13));
    const auto * boundary_bytes = static_cast<const uint8_t *>(sqlite3_column_blob(statement.value, 14));
    const int boundary_byte_count = sqlite3_column_bytes(statement.value, 14);
    if ((meta.boundary_air_valid_faces & ~0x3Fu) != 0
        || (meta.boundary_air_valid_faces != 0
            && boundary_byte_count != static_cast<int>(sizeof(meta.boundary_air)))
        || (boundary_byte_count != 0
            && boundary_byte_count != static_cast<int>(sizeof(meta.boundary_air)))) {
        return ArchiveStatus::kCorrupt;
    }
    if (boundary_byte_count > 0) {
        if (!boundary_bytes) return ArchiveStatus::kCorrupt;
        std::memcpy(meta.boundary_air.data(), boundary_bytes, sizeof(meta.boundary_air));
    }
    if ((meta.boundary_air_valid_faces != 0 || boundary_hash != 0 || boundary_byte_count != 0)
        && ComputeBoundaryAirHash(meta) != boundary_hash) return ArchiveStatus::kCorrupt;
    if ((request.expected_identity.generator && request.expected_identity.generator != meta.identity.generator)
        || (request.expected_identity.registry && request.expected_identity.registry != meta.identity.registry)) {
        return ArchiveStatus::kVersionMismatch;
    }
    if (format != kChunkCodecVersion || codec != 0) return ArchiveStatus::kVersionMismatch;
    if (byte_count <= 0 || !bytes) return ArchiveStatus::kCorrupt;
    const std::span record(bytes, static_cast<size_t>(byte_count));
    if (ComputeChunkPayloadHash(record) != expected_hash) return ArchiveStatus::kCorrupt;
    ChunkCoord coord {request.lod_key.x, request.lod_key.y, request.lod_key.z};
    auto chunk = mi::Create<ChunkData>(coord);
    const auto status = FromCodecStatus(DecodeChunk(record, *chunk));
    if (status == ArchiveStatus::kOk) completion.chunk = std::move(chunk);
    return status;
}

ArchiveStatus ChunkArchive::Impl::SaveMetadata(const Request & request, ArchiveCompletion & completion) {
    Statement statement;
    if (!Prepare("INSERT INTO archive_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value;", statement)) {
        return ArchiveStatus::kIoError;
    }
    sqlite3_bind_text(statement.value, 1, request.key.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(statement.value, 2, request.value.c_str(), -1, SQLITE_TRANSIENT);
    if (!StepDone(statement.value)) return ArchiveStatus::kIoError;
    completion.metadata_value = request.value;
    return ArchiveStatus::kOk;
}

ArchiveStatus ChunkArchive::Impl::LoadMetadata(const Request & request, ArchiveCompletion & completion) {
    Statement statement;
    if (!Prepare("SELECT value FROM archive_meta WHERE key=?;", statement)) return ArchiveStatus::kIoError;
    sqlite3_bind_text(statement.value, 1, request.key.c_str(), -1, SQLITE_TRANSIENT);
    const int result = sqlite3_step(statement.value);
    if (result == SQLITE_DONE) return ArchiveStatus::kNotFound;
    if (result != SQLITE_ROW) {
        SetError(sqlite3_errmsg(db));
        return ArchiveStatus::kIoError;
    }
    const auto * value = reinterpret_cast<const char *>(sqlite3_column_text(statement.value, 0));
    completion.metadata_value = value ? value : "";
    return ArchiveStatus::kOk;
}

ArchiveStatus ChunkArchive::Impl::SaveMacroTerrainImpl(const Request & request) {
    const auto & record = request.macro;
    if (!Exec("DELETE FROM macro_terrain_header;") || !Exec("DELETE FROM macro_terrain_plane;")) {
        return ArchiveStatus::kIoError;
    }
    Statement header;
    if (!Prepare("INSERT INTO macro_terrain_header(id,config_hash,seed,width,height,"
                 "plane_format_version,codec,plane_count) VALUES(0,?,?,?,?,?,?,?);", header)) {
        return ArchiveStatus::kIoError;
    }
    sqlite3_bind_int64(header.value, 1, static_cast<int64_t>(record.config_hash));
    sqlite3_bind_int64(header.value, 2, static_cast<int64_t>(record.seed));
    sqlite3_bind_int(header.value, 3, record.width);
    sqlite3_bind_int(header.value, 4, record.height);
    sqlite3_bind_int(header.value, 5, static_cast<int>(record.plane_format_version));
    sqlite3_bind_int(header.value, 6, static_cast<int>(record.codec));
    sqlite3_bind_int(header.value, 7, static_cast<int>(record.planes.size()));
    if (!StepDone(header.value)) return ArchiveStatus::kIoError;
    Statement plane;
    if (!Prepare("INSERT INTO macro_terrain_plane(plane_index,data) VALUES(?,?);", plane)) {
        return ArchiveStatus::kIoError;
    }
    for (size_t i = 0; i < record.planes.size(); ++i) {
        sqlite3_reset(plane.value);
        sqlite3_clear_bindings(plane.value);
        sqlite3_bind_int(plane.value, 1, static_cast<int>(i));
        const auto & blob = record.planes[i];
        sqlite3_bind_blob(plane.value, 2, blob.data(), static_cast<int>(blob.size()), SQLITE_TRANSIENT);
        if (!StepDone(plane.value)) return ArchiveStatus::kIoError;
    }
    return ArchiveStatus::kOk;
}

ArchiveStatus ChunkArchive::Impl::LoadMacroTerrainImpl(const Request & request) {
    Statement header;
    if (!Prepare("SELECT config_hash,seed,width,height,plane_format_version,codec,plane_count "
                 "FROM macro_terrain_header WHERE id=0;", header)) {
        return ArchiveStatus::kIoError;
    }
    const int result = sqlite3_step(header.value);
    if (result == SQLITE_DONE) return ArchiveStatus::kNotFound;
    if (result != SQLITE_ROW) {
        SetError(sqlite3_errmsg(db));
        return ArchiveStatus::kIoError;
    }
    ArchiveMacroTerrain record;
    record.config_hash = static_cast<uint64_t>(sqlite3_column_int64(header.value, 0));
    record.seed = static_cast<uint64_t>(sqlite3_column_int64(header.value, 1));
    record.width = sqlite3_column_int(header.value, 2);
    record.height = sqlite3_column_int(header.value, 3);
    record.plane_format_version = static_cast<uint32_t>(sqlite3_column_int(header.value, 4));
    record.codec = static_cast<uint32_t>(sqlite3_column_int(header.value, 5));
    const int plane_count = sqlite3_column_int(header.value, 6);
    if (record.config_hash != request.expected_config_hash) return ArchiveStatus::kVersionMismatch;
    Statement plane;
    if (!Prepare("SELECT data FROM macro_terrain_plane WHERE plane_index=?;", plane)) {
        return ArchiveStatus::kIoError;
    }
    record.planes.resize(plane_count);
    for (int i = 0; i < plane_count; ++i) {
        sqlite3_reset(plane.value);
        sqlite3_clear_bindings(plane.value);
        sqlite3_bind_int(plane.value, 1, i);
        if (sqlite3_step(plane.value) != SQLITE_ROW) {
            SetError(sqlite3_errmsg(db));
            return ArchiveStatus::kCorrupt;
        }
        const auto * blob = static_cast<const uint8_t *>(sqlite3_column_blob(plane.value, 0));
        const int bytes = sqlite3_column_bytes(plane.value, 0);
        if (!blob || bytes < 0) return ArchiveStatus::kCorrupt;
        record.planes[i].assign(blob, blob + bytes);
    }
    request.macro_result->data = std::move(record);
    return ArchiveStatus::kOk;
}

MACROMC_NAMESPACE_END