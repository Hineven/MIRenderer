/*
 * Created: 2026/11/25
 * Author:  hineven
 * See LICENSE for licensing.
 */

// Private backend declaration for ChunkArchive. The SQLite connection is owned
// by a single writer thread (ThreadMain); producers enqueue immutable requests
// and the control thread harvests completions via Advance(). Storage SQL lives
// in archive_store.cpp; lifecycle/threading/dispatch and the public API live in
// archive.cpp. This header is included only by those two translation units.

#ifndef MACROMC_ARCHIVE_ARCHIVE_IMPL_H
#define MACROMC_ARCHIVE_ARCHIVE_IMPL_H

#include "archive/archive.h"
#include "core/thr.h"
#include "profiler/profiler.h"
#include "world/chunk_codec.h"

#include <sqlite3.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

MACROMC_NAMESPACE_BEGIN

inline constexpr int kArchiveApplicationId = 0x4D4D4341; // 'MMCA'
inline constexpr int kArchiveSchemaVersion = 4;
// Additive tables: created idempotently so databases opened before they existed
// gain them on the next open instead of regenerating macro terrain every launch.
inline constexpr const char * kMacroTerrainSchema =
    "CREATE TABLE IF NOT EXISTS macro_terrain_header ("
    " id INTEGER PRIMARY KEY CHECK(id=0), config_hash INTEGER NOT NULL,"
    " seed INTEGER NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,"
    " plane_format_version INTEGER NOT NULL, codec INTEGER NOT NULL,"
    " plane_count INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS macro_terrain_plane ("
    " plane_index INTEGER PRIMARY KEY, data BLOB NOT NULL);";
inline constexpr size_t kMaxQueuedRequests = 1024;
inline constexpr size_t kMaxRequestsPerBatch = 64;

struct ArchiveCoordHash {
    size_t operator () (const ChunkCoord & coord) const {
        size_t hash = std::hash<int32_t> {}(coord.x);
        hash ^= std::hash<int32_t> {}(coord.y) + static_cast<size_t>(0x9E3779B9u)
            + (hash << 6) + (hash >> 2);
        hash ^= std::hash<int32_t> {}(coord.z) + static_cast<size_t>(0x9E3779B9u)
            + (hash << 6) + (hash >> 2);
        return hash;
    }
};

struct ArchiveLodKeyEqual {
    bool operator () (const ArchiveLodKey & a, const ArchiveLodKey & b) const {
        return a.x == b.x && a.y == b.y && a.z == b.z && a.level == b.level;
    }
};

struct ArchiveLodKeyHash {
    size_t operator () (const ArchiveLodKey & key) const {
        size_t hash = ArchiveCoordHash {}(ChunkCoord {key.x, key.y, key.z});
        hash ^= std::hash<uint8_t> {}(key.level) + static_cast<size_t>(0x9E3779B9u)
            + (hash << 6) + (hash >> 2);
        return hash;
    }
};

struct Statement {
    sqlite3_stmt * value = nullptr;
    ~Statement() {
        if (value) sqlite3_finalize(value);
    }
};

inline ArchiveStatus FromCodecStatus(ChunkCodecStatus status) {
    switch (status) {
        case ChunkCodecStatus::kOk: return ArchiveStatus::kOk;
        case ChunkCodecStatus::kVersionMismatch: return ArchiveStatus::kVersionMismatch;
        case ChunkCodecStatus::kInvalidArgument:
        case ChunkCodecStatus::kCorrupt: return ArchiveStatus::kCorrupt;
    }
    return ArchiveStatus::kCorrupt;
}

inline uint64_t ComputeBoundaryAirHash(const ArchiveLodMetadata & metadata) {
    uint64_t hash = 1469598103934665603ull;
    const auto mix = [&hash](const void * data, size_t size) {
        const auto * bytes = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < size; ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
    };
    mix(&metadata.boundary_air_valid_faces, sizeof(metadata.boundary_air_valid_faces));
    mix(metadata.boundary_air.data(), sizeof(metadata.boundary_air));
    return hash;
}

inline uint64_t ArchiveNowNs() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline Profiler::ScopeHandle ArchiveProfilingScope(const char * name) {
    auto * profiler = Profiler::GetGlobal();
    return profiler ? profiler->Scope(name) : Profiler::ScopeHandle {};
}

struct ChunkArchive::Impl {
    enum class RequestType : uint8_t {
        kExactSave,
        kExactLoad,
        kLodSave,
        kLodLoad,
        kMetadataSave,
        kMetadataLoad,
        kMeshRevisionFloor,
        kMacroTerrainSave,
        kMacroTerrainLoad,
        kFlush,
    };

    struct MacroTerrainResult {
        ArchiveStatus status = ArchiveStatus::kIoError;
        std::optional<ArchiveMacroTerrain> data;
    };

    struct Request {
        RequestType type = RequestType::kFlush;
        uint64_t id = 0;
        uint64_t enqueue_time_ns = 0;
        ChunkCoord coord {};
        ArchiveLodKey lod_key {};
        ArchiveExactMetadata exact {};
        ArchiveLodMetadata lod {};
        ArchiveIdentity expected_identity {};
        std::vector<uint8_t> bytes;
        std::string key;
        std::string value;
        std::shared_ptr<std::promise<ArchiveStatus>> flush_promise;
        ArchiveMacroTerrain macro;
        uint64_t expected_config_hash = 0;
        std::shared_ptr<MacroTerrainResult> macro_result;
        std::shared_ptr<std::promise<MacroTerrainResult>> macro_promise;
        // A blocking metadata read. When set, the completion is not posted to
        // the streaming consumer; the waiter takes it directly.
        std::shared_ptr<std::promise<std::pair<ArchiveStatus, std::string>>> metadata_promise;
        // A blocking query of the largest revision ever stored, used to seed
        // the mesh revision counter after an unclean shutdown.
        std::shared_ptr<uint64_t> floor_result;
        std::shared_ptr<std::promise<ArchiveStatus>> floor_promise;
    };

    struct OpenResult {
        std::mutex mutex;
        std::condition_variable cv;
        bool done = false;
        ArchiveStatus status = ArchiveStatus::kIoError;
        std::string error;
    };

    sqlite3 * db = nullptr;
    std::thread thread;
    mutable std::mutex mutex;
    std::condition_variable queue_cv;
    // Two FIFO lanes. Loads wait on nothing and sit on the streaming critical
    // path (a requested chunk or LOD node is not usable until the archive has
    // answered), while saves only delay durability. The writer drains the
    // urgent lane first, so a burst of saves cannot hold a load behind it.
    std::deque<Request> urgent_requests;
    std::deque<Request> requests;
    // Keys with a save still queued. A load of such a key stays in the normal
    // lane behind that save: overtaking it would answer "not found" for data
    // the caller has just produced.
    std::unordered_set<ChunkCoord, ArchiveCoordHash> pending_exact_saves;
    std::unordered_set<ArchiveLodKey, ArchiveLodKeyHash, ArchiveLodKeyEqual> pending_lod_saves;
    std::deque<ArchiveCompletion> completions;
    size_t outstanding_requests = 0;
    uint64_t next_request_id = 0;
    bool accepting_requests = false;
    bool stop_requested = false;
    bool is_open = false;
    std::string last_error;

    ~Impl() {
        if (db) sqlite3_close(db);
    }

    static const char * QueueMetricName(RequestType type) {
        switch (type) {
            case RequestType::kExactSave: return "archive.queue.exact_save";
            case RequestType::kExactLoad: return "archive.queue.exact_load";
            case RequestType::kLodSave: return "archive.queue.lod_save";
            case RequestType::kLodLoad: return "archive.queue.lod_load";
            case RequestType::kMetadataSave: return "archive.queue.metadata_save";
            case RequestType::kMetadataLoad: return "archive.queue.metadata_load";
            case RequestType::kMacroTerrainSave: return "archive.queue.macro_terrain_save";
            case RequestType::kMacroTerrainLoad: return "archive.queue.macro_terrain_load";
            case RequestType::kFlush: return "archive.queue.flush";
        }
        return "archive.queue.unknown";
    }

    static const char * RejectedMetricName(RequestType type) {
        switch (type) {
            case RequestType::kExactSave: return "archive.rejected.exact_save";
            case RequestType::kExactLoad: return "archive.rejected.exact_load";
            case RequestType::kLodSave: return "archive.rejected.lod_save";
            case RequestType::kLodLoad: return "archive.rejected.lod_load";
            case RequestType::kMetadataSave: return "archive.rejected.metadata_save";
            case RequestType::kMetadataLoad: return "archive.rejected.metadata_load";
            case RequestType::kMacroTerrainSave: return "archive.rejected.macro_terrain_save";
            case RequestType::kMacroTerrainLoad: return "archive.rejected.macro_terrain_load";
            case RequestType::kFlush: return "archive.rejected.flush";
        }
        return "archive.rejected.unknown";
    }

    // Reads take the urgent lane. Saves, flushes and the synchronous macro
    // terrain requests keep FIFO order among themselves in the normal lane.
    static bool IsUrgent(RequestType type) {
        return type == RequestType::kExactLoad || type == RequestType::kLodLoad
            || type == RequestType::kMetadataLoad;
    }

    void SetError(const std::string & error) {
        std::lock_guard lock(mutex);
        last_error = error;
    }

    bool Exec(const char * sql) {
        char * error = nullptr;
        const int result = sqlite3_exec(db, sql, nullptr, nullptr, &error);
        if (result == SQLITE_OK) return true;
        const std::string message = error ? error : "unknown SQLite error";
        sqlite3_free(error);
        SetError(message);
        return false;
    }

    bool Prepare(const char * sql, Statement & statement) {
        const int result = sqlite3_prepare_v2(db, sql, -1, &statement.value, nullptr);
        if (result == SQLITE_OK) return true;
        SetError(sqlite3_errmsg(db));
        return false;
    }

    bool StepDone(sqlite3_stmt * statement) {
        const int result = sqlite3_step(statement);
        if (result == SQLITE_DONE) return true;
        SetError(sqlite3_errmsg(db));
        return false;
    }

    bool ReadPragmaInt(const char * sql, int & value) {
        Statement statement;
        if (!Prepare(sql, statement)) return false;
        const int result = sqlite3_step(statement.value);
        if (result != SQLITE_ROW) {
            SetError(sqlite3_errmsg(db));
            return false;
        }
        value = sqlite3_column_int(statement.value, 0);
        return true;
    }

    static ArchiveCompletion MakeCompletion(const Request & request) {
        ArchiveCompletion completion;
        completion.request_id = request.id;
        completion.coord = request.coord;
        completion.lod_key = request.lod_key;
        completion.exact_metadata = request.exact;
        completion.lod_metadata = request.lod;
        completion.metadata_key = request.key;
        switch (request.type) {
            case RequestType::kExactSave:
            case RequestType::kExactLoad: completion.kind = ArchiveArtifactKind::kExact; break;
            case RequestType::kLodSave:
            case RequestType::kLodLoad: completion.kind = ArchiveArtifactKind::kLod; break;
            case RequestType::kMetadataSave:
            case RequestType::kMetadataLoad: completion.kind = ArchiveArtifactKind::kMetadata; break;
            case RequestType::kMacroTerrainSave:
            case RequestType::kMacroTerrainLoad: completion.kind = ArchiveArtifactKind::kMacroTerrain; break;
            case RequestType::kFlush: completion.kind = ArchiveArtifactKind::kFlush; break;
        }
        return completion;
    }

    // Lifecycle / threading / dispatch (archive.cpp).
    ArchiveStatus OpenDatabase(const std::filesystem::path & path);
    ArchiveStatus ProcessOne(const Request & request, ArchiveCompletion & completion);
    void ProcessBatch(std::vector<Request> & batch);
    uint64_t Enqueue(Request request);
    void ThreadMain(const std::filesystem::path & path, const std::shared_ptr<OpenResult> & result);

    // Storage SQL (archive_store.cpp).
    ArchiveStatus SaveExact(const Request & request, ArchiveCompletion & completion);
    ArchiveStatus LoadExact(const Request & request, ArchiveCompletion & completion);
    ArchiveStatus SaveLod(const Request & request, ArchiveCompletion & completion);
    ArchiveStatus LoadLod(const Request & request, ArchiveCompletion & completion);
    ArchiveStatus SaveMetadata(const Request & request, ArchiveCompletion & completion);
    ArchiveStatus LoadMetadata(const Request & request, ArchiveCompletion & completion);
    ArchiveStatus QueryMeshRevisionFloor(const Request & request);
    ArchiveStatus SaveMacroTerrainImpl(const Request & request);
    ArchiveStatus LoadMacroTerrainImpl(const Request & request);
};

MACROMC_NAMESPACE_END

#endif // MACROMC_ARCHIVE_ARCHIVE_IMPL_H