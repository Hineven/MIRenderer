/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

// ChunkArchive public API plus the backend lifecycle, writer thread and request
// dispatch. Storage SQL lives in archive_store.cpp; the shared backend
// declaration and inline helpers live in archive_impl.h.

#include "archive_impl.h"

MACROMC_NAMESPACE_BEGIN

ArchiveStatus ChunkArchive::Impl::OpenDatabase(const std::filesystem::path & path) {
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
        const std::string schema_sql =
            "BEGIN IMMEDIATE;"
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
            " source_kind INTEGER NOT NULL, mesh_rev INTEGER NOT NULL,"
            " source_fingerprint INTEGER NOT NULL, generator_id INTEGER NOT NULL,"
            " registry_id INTEGER NOT NULL, simplifier_ver INTEGER NOT NULL,"
            " child_mask INTEGER NOT NULL DEFAULT 0, format_ver INTEGER NOT NULL, codec INTEGER NOT NULL,"
            " dirty INTEGER NOT NULL DEFAULT 0, content_hash INTEGER NOT NULL,"
            " boundary_air_valid INTEGER NOT NULL DEFAULT 0, boundary_air_hash INTEGER NOT NULL DEFAULT 0,"
            " boundary_air BLOB, payload BLOB NOT NULL, PRIMARY KEY(level, nx, ny, nz));"
            "CREATE INDEX lod_dirty_idx ON lod_node(dirty) WHERE dirty <> 0;"
            + std::string(kMacroTerrainSchema) +
            "PRAGMA user_version=" + std::to_string(kArchiveSchemaVersion) + ";"
            "COMMIT;";
        if (!Exec(schema_sql.c_str())) {
            Exec("ROLLBACK;");
            return ArchiveStatus::kIoError;
        }
    } else if (schema_version != kArchiveSchemaVersion) {
        // No forward compatibility: an older schema is invalid. The caller
        // recreates the database instead of migrating it.
        SetError("Archive schema version is unsupported; recreate the database.");
        return ArchiveStatus::kVersionMismatch;
    }
    // Databases created before the macro terrain tables existed still need them.
    if (!Exec(kMacroTerrainSchema)) return ArchiveStatus::kIoError;
    return ArchiveStatus::kOk;
}

ArchiveStatus ChunkArchive::Impl::ProcessOne(const Request & request, ArchiveCompletion & completion) {
    switch (request.type) {
        case RequestType::kMacroTerrainSave: {
            auto scope = ArchiveProfilingScope("archive.process.macro_terrain_save");
            const auto status = SaveMacroTerrainImpl(request);
            request.macro_result->status = status;
            return status;
        }
        case RequestType::kMacroTerrainLoad: {
            auto scope = ArchiveProfilingScope("archive.process.macro_terrain_load");
            const auto status = LoadMacroTerrainImpl(request);
            request.macro_result->status = status;
            return status;
        }
        case RequestType::kExactSave: {
            auto scope = ArchiveProfilingScope("archive.process.exact_save");
            return SaveExact(request, completion);
        }
        case RequestType::kExactLoad: {
            auto scope = ArchiveProfilingScope("archive.process.exact_load");
            return LoadExact(request, completion);
        }
        case RequestType::kLodSave: {
            auto scope = ArchiveProfilingScope("archive.process.lod_save");
            return SaveLod(request, completion);
        }
        case RequestType::kLodLoad: {
            auto scope = ArchiveProfilingScope("archive.process.lod_load");
            return LoadLod(request, completion);
        }
        case RequestType::kMetadataSave: {
            auto scope = ArchiveProfilingScope("archive.process.metadata_save");
            return SaveMetadata(request, completion);
        }
        case RequestType::kMetadataLoad: {
            auto scope = ArchiveProfilingScope("archive.process.metadata_load");
            return LoadMetadata(request, completion);
        }
        case RequestType::kMeshRevisionFloor: {
            auto scope = ArchiveProfilingScope("archive.process.mesh_revision_floor");
            return QueryMeshRevisionFloor(request);
        }
        case RequestType::kFlush: return ArchiveStatus::kOk;
    }
    return ArchiveStatus::kIoError;
}

void ChunkArchive::Impl::ProcessBatch(std::vector<Request> & batch) {
    auto batch_scope = ArchiveProfilingScope("archive.batch");
    const bool has_write = std::any_of(batch.begin(), batch.end(), [](const Request & request) {
        return request.type == RequestType::kExactSave || request.type == RequestType::kLodSave
            || request.type == RequestType::kMetadataSave || request.type == RequestType::kMacroTerrainSave;
    });
    const bool transaction = has_write && Exec("BEGIN IMMEDIATE;");

    std::vector<ArchiveCompletion> batch_completions;
    batch_completions.reserve(batch.size());
    ArchiveStatus batch_status = has_write && !transaction ? ArchiveStatus::kIoError : ArchiveStatus::kOk;
    if (batch_status == ArchiveStatus::kOk) {
        for (const auto & request : batch) {
            if (auto * profiler = Profiler::GetGlobal()) {
                profiler->RecordTimer(QueueMetricName(request.type),
                    ArchiveNowNs() - request.enqueue_time_ns);
            }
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
    {
        std::lock_guard lock(mutex);
        for (size_t i = 0; i < batch_completions.size(); ++i) {
            if (batch[i].metadata_promise) continue;
            completions.push_back(std::move(batch_completions[i]));
        }
    }
    for (size_t i = 0; i < batch.size(); ++i) {
        const auto & request = batch[i];
        if (request.flush_promise) request.flush_promise->set_value(batch_status);
        if (request.floor_promise) {
            request.floor_promise->set_value(i < batch_completions.size()
                ? batch_completions[i].status : ArchiveStatus::kIoError);
        }
        if (request.metadata_promise) {
            std::pair<ArchiveStatus, std::string> result;
            result.first = i < batch_completions.size()
                ? batch_completions[i].status : ArchiveStatus::kIoError;
            if (result.first == ArchiveStatus::kOk) {
                result.second = std::move(batch_completions[i].metadata_value);
            }
            request.metadata_promise->set_value(std::move(result));
        }
        if (request.macro_promise) {
            MacroTerrainResult result;
            if (batch_status == ArchiveStatus::kOk) {
                result.status = request.macro_result->status;
                result.data = request.macro_result->data;
            } else {
                result.status = ArchiveStatus::kIoError;
            }
            request.macro_promise->set_value(std::move(result));
        }
    }
}

uint64_t ChunkArchive::Impl::Enqueue(Request request) {
    uint64_t id = 0;
    {
        std::lock_guard lock(mutex);
        if (!accepting_requests || outstanding_requests >= kMaxQueuedRequests) {
            if (auto * profiler = Profiler::GetGlobal()) profiler->Increment(RejectedMetricName(request.type));
            return 0;
        }
        id = ++next_request_id;
        ++outstanding_requests;
        request.id = id;
        request.enqueue_time_ns = ArchiveNowNs();
        bool urgent = IsUrgent(request.type);
        switch (request.type) {
            case RequestType::kExactSave:
                pending_exact_saves.insert(request.coord);
                break;
            case RequestType::kLodSave:
                pending_lod_saves.insert(request.lod_key);
                break;
            case RequestType::kExactLoad:
                if (pending_exact_saves.contains(request.coord)) urgent = false;
                break;
            case RequestType::kLodLoad:
                if (pending_lod_saves.contains(request.lod_key)) urgent = false;
                break;
            default:
                break;
        }
        auto & lane = urgent ? urgent_requests : requests;
        lane.push_back(std::move(request));
        if (auto * profiler = Profiler::GetGlobal()) {
            profiler->SetGauge("archive.queued", requests.size() + urgent_requests.size());
            profiler->SetGauge("archive.outstanding", outstanding_requests);
        }
    }
    queue_cv.notify_one();
    return id;
}

void ChunkArchive::Impl::ThreadMain(const std::filesystem::path & path, const std::shared_ptr<OpenResult> & result) {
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
                queue_cv.wait(lock, [&] {
                    return stop_requested || !requests.empty() || !urgent_requests.empty();
                });
                if (stop_requested && requests.empty() && urgent_requests.empty()) break;
                const size_t count = std::min(kMaxRequestsPerBatch,
                                              requests.size() + urgent_requests.size());
                batch.reserve(count);
                for (size_t i = 0; i < count; ++i) {
                    auto & lane = !urgent_requests.empty() ? urgent_requests : requests;
                    batch.push_back(std::move(lane.front()));
                    lane.pop_front();
                    // From here on the save is as good as done for ordering:
                    // a load queued behind it in the normal lane stays there.
                    const Request & request = batch.back();
                    if (request.type == RequestType::kExactSave) pending_exact_saves.erase(request.coord);
                    else if (request.type == RequestType::kLodSave) pending_lod_saves.erase(request.lod_key);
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
    {
        auto scope = ArchiveProfilingScope("archive.encode.exact");
        request.bytes = EncodeChunk(*chunk);
    }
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
    {
        auto scope = ArchiveProfilingScope("archive.encode.lod");
        request.bytes = EncodeChunk(*chunk);
    }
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
        if (auto * profiler = Profiler::GetGlobal()) {
            profiler->SetGauge("archive.queued",
                               impl_->requests.size() + impl_->urgent_requests.size());
            profiler->SetGauge("archive.outstanding", impl_->outstanding_requests);
        }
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

ArchiveStatus ChunkArchive::SaveMacroTerrain(const ArchiveMacroTerrain & record) {
    Impl::Request request;
    request.type = Impl::RequestType::kMacroTerrainSave;
    request.macro = record;
    request.macro_result = std::make_shared<Impl::MacroTerrainResult>();
    auto promise = std::make_shared<std::promise<Impl::MacroTerrainResult>>();
    auto future = promise->get_future();
    request.macro_promise = promise;
    if (!impl_->Enqueue(std::move(request))) return ArchiveStatus::kBusy;
    return future.get().status;
}

ArchiveStatus ChunkArchive::Impl::QueryMeshRevisionFloor(const Request & request) {
    uint64_t largest = 0;
    Statement statement;
    if (!Prepare("SELECT COALESCE(MAX(mesh_rev),0) FROM lod_node;", statement)) {
        return ArchiveStatus::kIoError;
    }
    if (sqlite3_step(statement.value) == SQLITE_ROW) {
        largest = static_cast<uint64_t>(sqlite3_column_int64(statement.value, 0));
    }
    Statement exact;
    if (!Prepare("SELECT COALESCE(MAX(revision),0) FROM chunk_exact;", exact)) {
        return ArchiveStatus::kIoError;
    }
    if (sqlite3_step(exact.value) == SQLITE_ROW) {
        const auto revision = static_cast<uint64_t>(sqlite3_column_int64(exact.value, 0));
        if (revision > largest) largest = revision;
    }
    *request.floor_result = largest;
    return ArchiveStatus::kOk;
}

ArchiveStatus ChunkArchive::LoadMeshRevisionFloor(uint64_t & max_revision) {
    Impl::Request request;
    request.type = Impl::RequestType::kMeshRevisionFloor;
    request.floor_result = std::make_shared<uint64_t>(0);
    const auto result = request.floor_result;
    auto promise = std::make_shared<std::promise<ArchiveStatus>>();
    auto future = promise->get_future();
    request.floor_promise = promise;
    if (!impl_->Enqueue(std::move(request))) return ArchiveStatus::kBusy;
    const auto status = future.get();
    if (status == ArchiveStatus::kOk) max_revision = *result;
    return status;
}

ArchiveStatus ChunkArchive::LoadMetadataValue(std::string key, std::string & value) {
    Impl::Request request;
    request.type = Impl::RequestType::kMetadataLoad;
    request.key = std::move(key);
    auto promise = std::make_shared<std::promise<std::pair<ArchiveStatus, std::string>>>();
    auto future = promise->get_future();
    request.metadata_promise = promise;
    if (!impl_->Enqueue(std::move(request))) return ArchiveStatus::kBusy;
    auto result = future.get();
    if (result.first == ArchiveStatus::kOk) value = std::move(result.second);
    return result.first;
}

ArchiveStatus ChunkArchive::LoadMacroTerrain(uint64_t expected_config_hash,
                                             std::optional<ArchiveMacroTerrain> & record) {
    Impl::Request request;
    request.type = Impl::RequestType::kMacroTerrainLoad;
    request.expected_config_hash = expected_config_hash;
    request.macro_result = std::make_shared<Impl::MacroTerrainResult>();
    auto promise = std::make_shared<std::promise<Impl::MacroTerrainResult>>();
    auto future = promise->get_future();
    request.macro_promise = promise;
    record.reset();
    if (!impl_->Enqueue(std::move(request))) return ArchiveStatus::kBusy;
    auto result = future.get();
    if (result.status == ArchiveStatus::kOk) record = std::move(result.data);
    return result.status;
}

MACROMC_NAMESPACE_END