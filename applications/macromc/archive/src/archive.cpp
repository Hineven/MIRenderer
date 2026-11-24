/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "archive/archive.h"

#include "core/thr.h"
#include "world/chunk_codec.h"

#include <sqlite3.h>

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

MACROMC_NAMESPACE_BEGIN

namespace {

constexpr int kArchiveApplicationId = 0x4D4D4341; // 'MMCA'
constexpr int kArchiveSchemaVersion = 2;
constexpr size_t kMaxQueuedRequests = 1024;
constexpr size_t kMaxRequestsPerBatch = 64;

struct Statement {
    sqlite3_stmt * value = nullptr;
    ~Statement() {
        if (value) sqlite3_finalize(value);
    }
};

ArchiveStatus FromCodecStatus(ChunkCodecStatus status) {
    switch (status) {
        case ChunkCodecStatus::kOk: return ArchiveStatus::kOk;
        case ChunkCodecStatus::kVersionMismatch: return ArchiveStatus::kVersionMismatch;
        case ChunkCodecStatus::kInvalidArgument:
        case ChunkCodecStatus::kCorrupt: return ArchiveStatus::kCorrupt;
    }
    return ArchiveStatus::kCorrupt;
}

} // namespace

struct ChunkArchive::Impl {
    enum class RequestType : uint8_t {
        kExactSave,
        kExactLoad,
        kLodSave,
        kLodLoad,
        kMetadataSave,
        kMetadataLoad,
        kFlush,
    };

    struct Request {
        RequestType type = RequestType::kFlush;
        uint64_t id = 0;
        ChunkCoord coord {};
        ArchiveLodKey lod_key {};
        ArchiveExactMetadata exact {};
        ArchiveLodMetadata lod {};
        ArchiveIdentity expected_identity {};
        std::vector<uint8_t> bytes;
        std::string key;
        std::string value;
        std::shared_ptr<std::promise<ArchiveStatus>> flush_promise;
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
    std::deque<Request> requests;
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

    ArchiveStatus OpenDatabase(const std::filesystem::path & path) {
        std::error_code ec;
        if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            SetError("Failed to create archive directory: " + ec.message());
            return ArchiveStatus::kIoError;
        }
        const int result = sqlite3_open_v2(path.string().c_str(), &db,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nullptr);
        if (result != SQLITE_OK) {
            SetError(db ? sqlite3_errmsg(db) : "Failed to allocate SQLite handle");
            return ArchiveStatus::kIoError;
        }
        if (!Exec("PRAGMA journal_mode=WAL;") || !Exec("PRAGMA synchronous=NORMAL;")
            || !Exec("PRAGMA busy_timeout=5000;") || !Exec("PRAGMA foreign_keys=ON;")) {
            return ArchiveStatus::kIoError;
        }
        int application_id = 0;
        if (!ReadPragmaInt("PRAGMA application_id;", application_id)) return ArchiveStatus::kIoError;
        if (application_id == 0) {
            const std::string pragma = "PRAGMA application_id=" + std::to_string(kArchiveApplicationId) + ";";
            if (!Exec(pragma.c_str())) return ArchiveStatus::kIoError;
        } else if (application_id != kArchiveApplicationId) {
            SetError("Database application_id does not identify a MacroMC archive.");
            return ArchiveStatus::kVersionMismatch;
        }
        int schema_version = 0;
        if (!ReadPragmaInt("PRAGMA user_version;", schema_version)) return ArchiveStatus::kIoError;
        if (schema_version > kArchiveSchemaVersion) {
            SetError("Archive schema is newer than this build.");
            return ArchiveStatus::kVersionMismatch;
        }
        if (schema_version == 0) {
            if (!Exec("BEGIN IMMEDIATE;"
                      "CREATE TABLE archive_meta ("
                      " key TEXT PRIMARY KEY, value BLOB NOT NULL) WITHOUT ROWID;"
                      "CREATE TABLE chunk_exact ("
                      " cx INTEGER NOT NULL, cy INTEGER NOT NULL, cz INTEGER NOT NULL,"
                      " revision INTEGER NOT NULL, format_ver INTEGER NOT NULL,"
                      " codec INTEGER NOT NULL, generator_id INTEGER NOT NULL,"
                      " registry_id INTEGER NOT NULL, content_hash INTEGER NOT NULL,"
                      " payload BLOB NOT NULL, game_state BLOB,"
                      " PRIMARY KEY(cx, cy, cz));"
                      "CREATE TABLE lod_node ("
                      " level INTEGER NOT NULL, nx INTEGER NOT NULL, ny INTEGER NOT NULL, nz INTEGER NOT NULL,"
                      " source_kind INTEGER NOT NULL, source_rev INTEGER NOT NULL,"
                      " source_fingerprint INTEGER NOT NULL, generator_id INTEGER NOT NULL,"
                      " registry_id INTEGER NOT NULL, simplifier_ver INTEGER NOT NULL,"
                      " child_mask INTEGER NOT NULL DEFAULT 0, format_ver INTEGER NOT NULL, codec INTEGER NOT NULL,"
                      " dirty INTEGER NOT NULL DEFAULT 0, content_hash INTEGER NOT NULL,"
                      " payload BLOB NOT NULL, PRIMARY KEY(level, nx, ny, nz));"
                      "CREATE INDEX lod_dirty_idx ON lod_node(dirty) WHERE dirty <> 0;"
                      "PRAGMA user_version=2;"
                      "COMMIT;")) {
                Exec("ROLLBACK;");
                return ArchiveStatus::kIoError;
            }
        }
        if (schema_version == 1) {
            if (!Exec("BEGIN IMMEDIATE;"
                      "ALTER TABLE lod_node ADD COLUMN child_mask INTEGER NOT NULL DEFAULT 0;"
                      "UPDATE lod_node SET child_mask=CASE WHEN level>6 THEN 51 ELSE 255 END;"
                      "PRAGMA user_version=2;"
                      "COMMIT;")) {
                Exec("ROLLBACK;");
                return ArchiveStatus::kIoError;
            }
        }
        return ArchiveStatus::kOk;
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
            case RequestType::kFlush: completion.kind = ArchiveArtifactKind::kFlush; break;
        }
        return completion;
    }

    ArchiveStatus SaveExact(const Request & request, ArchiveCompletion &) {
        Statement statement;
        if (!Prepare("INSERT INTO chunk_exact(cx,cy,cz,revision,format_ver,codec,generator_id,registry_id,content_hash,payload,game_state) "
                     "VALUES(?,?,?,?,0,0,?,?,?,?,NULL) "
                     "ON CONFLICT(cx,cy,cz) DO UPDATE SET "
                     "revision=excluded.revision,format_ver=excluded.format_ver,codec=excluded.codec,"
                     "generator_id=excluded.generator_id,registry_id=excluded.registry_id,"
                     "content_hash=excluded.content_hash,payload=excluded.payload,game_state=excluded.game_state "
                     "WHERE excluded.revision > chunk_exact.revision "
                     "OR (excluded.revision = chunk_exact.revision AND excluded.content_hash = chunk_exact.content_hash);", statement)) {
            return ArchiveStatus::kIoError;
        }
        const auto coord = request.coord;
        const auto & meta = request.exact;
        const uint64_t hash = ComputeChunkPayloadHash(request.bytes);
        sqlite3_bind_int(statement.value, 1, coord.x);
        sqlite3_bind_int(statement.value, 2, coord.y);
        sqlite3_bind_int(statement.value, 3, coord.z);
        sqlite3_bind_int64(statement.value, 4, static_cast<sqlite3_int64>(meta.revision));
        sqlite3_bind_int64(statement.value, 5, static_cast<sqlite3_int64>(meta.identity.generator));
        sqlite3_bind_int64(statement.value, 6, static_cast<sqlite3_int64>(meta.identity.registry));
        sqlite3_bind_int64(statement.value, 7, static_cast<sqlite3_int64>(hash));
        sqlite3_bind_blob(statement.value, 8, request.bytes.data(), static_cast<int>(request.bytes.size()), SQLITE_TRANSIENT);
        if (!StepDone(statement.value)) return ArchiveStatus::kIoError;
        return sqlite3_changes(db) == 0 ? ArchiveStatus::kStale : ArchiveStatus::kOk;
    }

    ArchiveStatus LoadExact(const Request & request, ArchiveCompletion & completion) {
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

    ArchiveStatus SaveLod(const Request & request, ArchiveCompletion &) {
        Statement statement;
        if (!Prepare("INSERT INTO lod_node(level,nx,ny,nz,source_kind,source_rev,source_fingerprint,generator_id,registry_id,"
                     "simplifier_ver,child_mask,format_ver,codec,dirty,content_hash,payload) VALUES(?,?,?,?,?,?,?,?,?,?,?,0,0,?,?,?) "
                     "ON CONFLICT(level,nx,ny,nz) DO UPDATE SET source_kind=excluded.source_kind,source_rev=excluded.source_rev,"
                     "source_fingerprint=excluded.source_fingerprint,generator_id=excluded.generator_id,registry_id=excluded.registry_id,"
                     "simplifier_ver=excluded.simplifier_ver,child_mask=excluded.child_mask,format_ver=excluded.format_ver,codec=excluded.codec,dirty=excluded.dirty,"
                     "content_hash=excluded.content_hash,payload=excluded.payload WHERE excluded.source_rev > lod_node.source_rev "
                     "OR (excluded.source_rev = lod_node.source_rev AND excluded.simplifier_ver > lod_node.simplifier_ver) "
                     "OR (excluded.source_rev = lod_node.source_rev AND excluded.content_hash = lod_node.content_hash);", statement)) {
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
        sqlite3_bind_int(statement.value, 12, static_cast<int>(meta.dirty));
        sqlite3_bind_int64(statement.value, 13, static_cast<sqlite3_int64>(hash));
        sqlite3_bind_blob(statement.value, 14, request.bytes.data(), static_cast<int>(request.bytes.size()), SQLITE_TRANSIENT);
        if (!StepDone(statement.value)) return ArchiveStatus::kIoError;
        return sqlite3_changes(db) == 0 ? ArchiveStatus::kStale : ArchiveStatus::kOk;
    }

    ArchiveStatus LoadLod(const Request & request, ArchiveCompletion & completion) {
        Statement statement;
        if (!Prepare("SELECT source_kind,source_rev,source_fingerprint,generator_id,registry_id,simplifier_ver,child_mask,format_ver,codec,"
                     "dirty,content_hash,payload FROM lod_node WHERE level=? AND nx=? AND ny=? AND nz=?;", statement)) {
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

    ArchiveStatus SaveMetadata(const Request & request, ArchiveCompletion & completion) {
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

    ArchiveStatus LoadMetadata(const Request & request, ArchiveCompletion & completion) {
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

    ArchiveStatus ProcessOne(const Request & request, ArchiveCompletion & completion) {
        switch (request.type) {
            case RequestType::kExactSave: return SaveExact(request, completion);
            case RequestType::kExactLoad: return LoadExact(request, completion);
            case RequestType::kLodSave: return SaveLod(request, completion);
            case RequestType::kLodLoad: return LoadLod(request, completion);
            case RequestType::kMetadataSave: return SaveMetadata(request, completion);
            case RequestType::kMetadataLoad: return LoadMetadata(request, completion);
            case RequestType::kFlush: return ArchiveStatus::kOk;
        }
        return ArchiveStatus::kIoError;
    }

    void ProcessBatch(std::vector<Request> & batch) {
        const bool has_write = std::any_of(batch.begin(), batch.end(), [](const Request & request) {
            return request.type == RequestType::kExactSave || request.type == RequestType::kLodSave
                || request.type == RequestType::kMetadataSave;
        });
        const bool transaction = has_write && Exec("BEGIN IMMEDIATE;");

        std::vector<ArchiveCompletion> batch_completions;
        batch_completions.reserve(batch.size());
        ArchiveStatus batch_status = has_write && !transaction ? ArchiveStatus::kIoError : ArchiveStatus::kOk;
        if (batch_status == ArchiveStatus::kOk) {
            for (const auto & request : batch) {
                auto completion = MakeCompletion(request);
                completion.status = ProcessOne(request, completion);
                if (completion.status == ArchiveStatus::kIoError) {
                    batch_status = ArchiveStatus::kIoError;
                    break;
                }
                batch_completions.push_back(std::move(completion));
            }
        } else {
            batch_status = ArchiveStatus::kIoError;
        }

        if (transaction) {
            if (batch_status == ArchiveStatus::kOk) {
                if (!Exec("COMMIT;")) batch_status = ArchiveStatus::kIoError;
            }
            if (batch_status != ArchiveStatus::kOk) Exec("ROLLBACK;");
        }
        if (batch_status != ArchiveStatus::kOk) {
            batch_completions.clear();
            for (const auto & request : batch) {
                auto completion = MakeCompletion(request);
                completion.status = ArchiveStatus::kIoError;
                batch_completions.push_back(std::move(completion));
            }
        }
        if (!batch_completions.empty()) {
            std::lock_guard lock(mutex);
            for (auto & completion : batch_completions) completions.push_back(std::move(completion));
        }
        for (const auto & request : batch) {
            if (request.flush_promise) request.flush_promise->set_value(batch_status);
        }    }

    uint64_t Enqueue(Request request) {
        uint64_t id = 0;
        {
            std::lock_guard lock(mutex);
            if (!accepting_requests || outstanding_requests >= kMaxQueuedRequests) return 0;
            id = ++next_request_id;
            ++outstanding_requests;
            request.id = id;
            requests.push_back(std::move(request));
        }
        queue_cv.notify_one();
        return id;
    }

    void ThreadMain(const std::filesystem::path & path, const std::shared_ptr<OpenResult> & result) {
        mi::SetCurrentThreadType(mi::ThreadType::kArchiveThread);
        InitializePlatformBackgroundThreadContext_Worker();
        const ArchiveStatus open_status = OpenDatabase(path);
        {
            std::lock_guard lock(mutex);
            is_open = open_status == ArchiveStatus::kOk;
            accepting_requests = is_open;
        }
        {
            std::lock_guard lock(result->mutex);
            result->done = true;
            result->status = open_status;
            {
                std::lock_guard error_lock(mutex);
                result->error = last_error;
            }
            result->cv.notify_one();
        }
        if (is_open) {
            while (true) {
                std::vector<Request> batch;
                {
                    std::unique_lock lock(mutex);
                    queue_cv.wait(lock, [&] { return stop_requested || !requests.empty(); });
                    if (stop_requested && requests.empty()) break;
                    const size_t count = std::min(kMaxRequestsPerBatch, requests.size());
                    batch.reserve(count);
                    for (size_t i = 0; i < count; ++i) {
                        batch.push_back(std::move(requests.front()));
                        requests.pop_front();
                    }
                }
                ProcessBatch(batch);
            }
            std::lock_guard lock(mutex);
            is_open = false;
            accepting_requests = false;
        }
        if (db) {
            sqlite3_close(db);
            db = nullptr;
        }
        DestroyPlatformBackgroundThreadContext_Worker();
        mi::SetCurrentThreadType(mi::ThreadType::kUnknown);
    }
};

ChunkArchive::ChunkArchive() : impl_(std::make_unique<Impl>()) {}
ChunkArchive::~ChunkArchive() { Close(); }

ArchiveStatus ChunkArchive::Open(const std::filesystem::path & database_path) {
    auto result = std::make_shared<Impl::OpenResult>();
    {
        std::lock_guard lock(impl_->mutex);
        if (impl_->thread.joinable() || impl_->is_open) return ArchiveStatus::kBusy;
        impl_->last_error.clear();
        impl_->stop_requested = false;
        impl_->accepting_requests = false;
        impl_->thread = std::thread([impl = impl_.get(), database_path, result] {
            impl->ThreadMain(database_path, result);
        });
    }
    std::unique_lock lock(result->mutex);
    result->cv.wait(lock, [&] { return result->done; });
    if (result->status != ArchiveStatus::kOk) {
        lock.unlock();
        Close();
    }
    return result->status;
}

void ChunkArchive::Close() {
    if (!impl_) return;
    {
        std::lock_guard lock(impl_->mutex);
        impl_->accepting_requests = false;
        impl_->stop_requested = true;
        impl_->queue_cv.notify_all();
    }
    if (impl_->thread.joinable()) impl_->thread.join();
}

bool ChunkArchive::IsOpen() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->is_open;
}

std::string ChunkArchive::GetLastError() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->last_error;
}

uint64_t ChunkArchive::RequestExactSave(ChunkCoord coord, ArchiveExactMetadata metadata, TRef<ChunkData> chunk) {
    if (!chunk || chunk->GetCoord() != coord) return 0;
    Impl::Request request;
    request.type = Impl::RequestType::kExactSave;
    request.coord = coord;
    request.exact = metadata;
    request.bytes = EncodeChunk(*chunk);
    return impl_->Enqueue(std::move(request));
}

uint64_t ChunkArchive::RequestExactLoad(ChunkCoord coord, ArchiveIdentity expected_identity) {
    Impl::Request request;
    request.type = Impl::RequestType::kExactLoad;
    request.coord = coord;
    request.expected_identity = expected_identity;
    return impl_->Enqueue(std::move(request));
}

uint64_t ChunkArchive::RequestLodSave(ArchiveLodKey key, ArchiveLodMetadata metadata, TRef<ChunkData> chunk) {
    if (!chunk || chunk->GetCoord() != ChunkCoord{key.x, key.y, key.z}) return 0;
    Impl::Request request;
    request.type = Impl::RequestType::kLodSave;
    request.lod_key = key;
    request.lod = metadata;
    request.bytes = EncodeChunk(*chunk);
    return impl_->Enqueue(std::move(request));
}

uint64_t ChunkArchive::RequestLodLoad(ArchiveLodKey key, ArchiveIdentity expected_identity) {
    Impl::Request request;
    request.type = Impl::RequestType::kLodLoad;
    request.lod_key = key;
    request.expected_identity = expected_identity;
    return impl_->Enqueue(std::move(request));
}

uint64_t ChunkArchive::RequestMetadataSave(std::string key, std::string value) {
    Impl::Request request;
    request.type = Impl::RequestType::kMetadataSave;
    request.key = std::move(key);
    request.value = std::move(value);
    return impl_->Enqueue(std::move(request));
}

uint64_t ChunkArchive::RequestMetadataLoad(std::string key) {
    Impl::Request request;
    request.type = Impl::RequestType::kMetadataLoad;
    request.key = std::move(key);
    return impl_->Enqueue(std::move(request));
}

size_t ChunkArchive::Advance(const std::function<void(ArchiveCompletion)> & consumer) {
    std::deque<ArchiveCompletion> completions;
    {
        std::lock_guard lock(impl_->mutex);
        completions.swap(impl_->completions);
        impl_->outstanding_requests -= completions.size();
    }
    for (auto & completion : completions) consumer(std::move(completion));
    return completions.size();
}

ArchiveStatus ChunkArchive::Flush() {
    Impl::Request request;
    request.type = Impl::RequestType::kFlush;
    auto promise = std::make_shared<std::promise<ArchiveStatus>>();
    auto future = promise->get_future();
    request.flush_promise = promise;
    if (!impl_->Enqueue(std::move(request))) return ArchiveStatus::kBusy;
    return future.get();
}

MACROMC_NAMESPACE_END
