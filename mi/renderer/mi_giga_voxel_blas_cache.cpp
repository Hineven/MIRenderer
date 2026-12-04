/*
 * Created: 2026/11/30
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_giga_voxel.h>

#include <cstring>

#include <renderer/mi_async_streamer.h>
#include <renderer/mi_renderer_view.h>
#include <rhi/rhi.h>
#include <rhi/rhi_as.h>
#include <rhi/rhi_buffer.h>

MI_NAMESPACE_BEGIN

void GigaVoxel::UpdateBLASCacheStagingBytes() {
    size_t bytes = 0;
    for (const auto & batch : blas_download_batches_) bytes += batch->staging_bytes;
    for (const auto & batch : blas_restore_batches_) bytes += batch.staging_bytes;
    host_cache_.SetStagingBytes(bytes);
}

void GigaVoxel::QueueBLASDownload(ChunkRecord & record, RHIAccelerationStructure * blas) {
    if (!ray_traced_ || !host_cache_.IsEnabled() || !record.cache_entry || !blas) return;
    auto & entry = *record.cache_entry;
    if (!entry.blas_download_dirty) return;
    if (entry.blas_download_pending) {
        blas_deferred_downloads_.insert_or_assign(&entry,
            BLASDownload{&entry, blas, entry.mesh.revision});
        return;
    }
    entry.blas_download_pending = true;
    entry.blas_download_dirty = false;
    ++host_cache_.GetStats().pending_downloads;
    blas_download_queue_.push_back({&entry, blas, entry.mesh.revision});
}

void GigaVoxel::FinishBLASDownload(BLASDownload & download) {
    auto & entry = *download.entry;
    if (!host_cache_.IsEnabled()) {
        blas_deferred_downloads_.erase(&entry);
        entry.blas_download_pending = false;
        entry.blas_download_dirty = false;
        --host_cache_.GetStats().pending_downloads;
        return;
    }
    const auto deferred = blas_deferred_downloads_.find(&entry);
    if (deferred != blas_deferred_downloads_.end()) {
        if (deferred->second.mesh_revision == entry.mesh.revision) {
            blas_download_queue_.push_back(std::move(deferred->second));
            entry.blas_download_pending = true;
            entry.blas_download_dirty = false;
        } else {
            entry.blas_download_pending = false;
            entry.blas_download_dirty = ray_traced_ && host_cache_.IsEnabled();
            --host_cache_.GetStats().pending_downloads;
        }
        blas_deferred_downloads_.erase(deferred);
        return;
    }
    entry.blas_download_pending = false;
    --host_cache_.GetStats().pending_downloads;
}

GigaVoxel::BLASRestoreStatus GigaVoxel::CheckBLASRestore(const ChunkRecord & record) const {
    if (!ray_traced_ || !host_cache_.IsEnabled()
        || !record.cache_entry || !record.cache_entry->HasReadyBLAS()) {
        return BLASRestoreStatus::kUnavailable;
    }
    const auto & entry = *record.cache_entry;
    const auto & config = host_cache_.GetConfig();
    if (blas_restore_ops_this_frame_ >= config.max_restore_ops_per_frame) {
        return BLASRestoreStatus::kDeferred;
    }
    const size_t bytes = entry.serialized_blas.size();
    const size_t download_staging = host_cache_.GetStats().staging_bytes;
    const bool fits_frame = blas_restore_bytes_this_frame_ <= config.max_restore_bytes_per_frame
        && bytes <= config.max_restore_bytes_per_frame - blas_restore_bytes_this_frame_;
    const bool fits_staging = download_staging <= config.staging_budget_bytes
        && bytes <= config.staging_budget_bytes - download_staging;
    const bool exclusive_oversize = blas_restore_bytes_this_frame_ == 0 && download_staging == 0;
    return (fits_frame && fits_staging) || exclusive_oversize
        ? BLASRestoreStatus::kReady : BLASRestoreStatus::kDeferred;
}

bool GigaVoxel::TryRestoreBLAS(ChunkRecord & record, DevicePayload & payload) {
    if (CheckBLASRestore(record) != BLASRestoreStatus::kReady) return false;
    auto & entry = *record.cache_entry;
    const size_t bytes = entry.serialized_blas.size();

    auto blas = RHI::Get().CreateAccelerationStructure(
        RHIAccelerationStructureType::kBottomLevel, entry.blas_storage_size);
    if (!blas) return false;
    auto staging = RHI::Get().CreateBuffer({bytes,
        RHIBufferUsageFlagBits::kStaging | RHIBufferUsageFlagBits::kShaderDeviceAddress});
    std::memcpy(staging->Map(), entry.serialized_blas.data(), bytes);
    staging->Unmap();

    auto & queue = RHI::Get().GetGraphicsCommandQueue();
    RHIAccelerationStructure * structures[] = {blas.Raw()};
    RHIBufferSpan sources[] = {staging->GetSpan()};
    queue.DeserializeAccelerationStructures(structures, sources);
    queue.AccelerationStructureBarrier(blas.Raw(),
        RHIPipelineStageFlagBits::kAccelerationStructureBuild,
        RHIPipelineStageFlagBits::kRayTracing | RHIPipelineStageFlagBits::kAccelerationStructureBuild,
        RHIGPUAccessFlagBits::kAccelerationStructureWrite,
        RHIGPUAccessFlagBits::kAccelerationStructureRW);
    payload.blas = std::move(blas);
    payload.blas_restore_frame = RHI::Get().GetFrameIndex();
    blas_restore_batches_.push_back({std::move(staging), payload.blas_restore_frame, bytes});
    blas_restore_bytes_this_frame_ += bytes;
    ++blas_restore_ops_this_frame_;
    ++host_cache_.GetStats().blas_restores;
    host_cache_.GetStats().blas_restored_bytes += bytes;
    if (blas_cache_cpu_profile_) {
        ++blas_cache_cpu_profile_->giga_voxel_blas_restore_count;
        blas_cache_cpu_profile_->giga_voxel_blas_restore_bytes += bytes;
    }
    host_cache_.Touch(entry);
    UpdateBLASCacheStagingBytes();
    return true;
}

bool GigaVoxel::IsChunkUploadComplete(const ChunkRecord & record) const {
    if (!record.pending || !record.upload || !record.upload->IsReady()) return false;
    return record.pending->blas_restore_frame == UINT64_MAX
        || RHI::Get().IsGraphicsFrameComplete(record.pending->blas_restore_frame);
}

void GigaVoxel::TickBLASCache(RendererViewCpuProfile * cpu_profile) {
    auto & rhi = RHI::Get();
    const uint64_t frame = rhi.GetFrameIndex();
    if (blas_cache_tick_frame_ == frame) return;
    blas_cache_tick_frame_ = frame;
    blas_cache_cpu_profile_ = cpu_profile;
    const auto cpu_begin = std::chrono::steady_clock::now();
    blas_download_bytes_this_frame_ = 0;
    blas_restore_bytes_this_frame_ = 0;
    blas_download_ops_this_frame_ = 0;
    blas_restore_ops_this_frame_ = 0;

    std::erase_if(blas_restore_batches_, [&](const BLASRestoreBatch & batch) {
        return rhi.IsGraphicsFrameComplete(batch.frame);
    });

    for (size_t i = 0; i < blas_download_batches_.size();) {
        auto & batch = *blas_download_batches_[i];
        if (!rhi.IsGraphicsFrameComplete(batch.frame)) {
            ++i;
            continue;
        }
        if (batch.stage == BLASDownloadBatch::Stage::kSizeQuery) {
            const auto * sizes = static_cast<const uint64_t *>(batch.size_readback->Map());
            for (size_t j = 0; j < batch.downloads.size(); ++j) {
                batch.downloads[j].serialization_size = static_cast<size_t>(sizes[j]);
                blas_download_queue_.push_back(std::move(batch.downloads[j]));
            }
            batch.size_readback->Unmap();
        } else {
            for (auto & download : batch.downloads) {
                auto & entry = *download.entry;
                FinishBLASDownload(download);
                if (host_cache_.IsEnabled() && entry.mesh.revision == download.mesh_revision
                    && download.serialization_size != 0) {
                    entry.serialized_blas.resize(download.serialization_size);
                    std::memcpy(entry.serialized_blas.data(), download.readback->Map(),
                        download.serialization_size);
                    entry.blas_mesh_revision = download.mesh_revision;
                    entry.blas_storage_size = download.blas->GetSize();
                    entry.blas_download_dirty = false;
                    ++host_cache_.GetStats().blas_downloads;
                    host_cache_.GetStats().blas_downloaded_bytes += download.serialization_size;
                    if (cpu_profile) {
                        ++cpu_profile->giga_voxel_blas_download_count;
                        cpu_profile->giga_voxel_blas_download_bytes += download.serialization_size;
                    }
                    host_cache_.Touch(entry);
                } else {
                    entry.serialized_blas = std::vector<std::byte> {};
                    entry.blas_mesh_revision = 0;
                    entry.blas_storage_size = 0;
                    entry.blas_download_dirty = !entry.blas_download_pending
                        && ray_traced_ && host_cache_.IsEnabled();
                }
                download.readback->Unmap();
                host_cache_.RefreshAccounting(entry);
            }
        }
        blas_download_batches_.erase(blas_download_batches_.begin() + static_cast<ptrdiff_t>(i));
    }
    UpdateBLASCacheStagingBytes();
    if (!host_cache_.IsEnabled()) {
        for (auto & download : blas_download_queue_) FinishBLASDownload(download);
        blas_download_queue_.clear();
    }

    auto queued = std::move(blas_download_queue_);
    blas_download_queue_.clear();
    std::vector<BLASDownload> serialize;
    std::vector<BLASDownload> query;
    size_t serialize_staging_bytes = 0;
    for (auto & download : queued) {
        auto & entry = *download.entry;
        if (entry.mesh.revision != download.mesh_revision) {
            FinishBLASDownload(download);
            if (!entry.blas_download_pending) {
                entry.blas_download_dirty = ray_traced_ && host_cache_.IsEnabled();
            }
            continue;
        }
        if (download.serialization_size == 0) {
            query.push_back(std::move(download));
            continue;
        }

        const auto & config = host_cache_.GetConfig();
        if (blas_download_ops_this_frame_ >= config.max_download_ops_per_frame) {
            blas_download_queue_.push_back(std::move(download));
            continue;
        }
        const size_t bytes = download.serialization_size;
        const size_t staging_bytes = host_cache_.GetStats().staging_bytes + serialize_staging_bytes;
        const bool fits_frame = blas_download_bytes_this_frame_ <= config.max_download_bytes_per_frame
            && bytes <= config.max_download_bytes_per_frame - blas_download_bytes_this_frame_;
        const bool fits_staging = staging_bytes <= config.staging_budget_bytes
            && bytes <= config.staging_budget_bytes - staging_bytes;
        const bool exclusive_oversize = serialize.empty() && blas_download_bytes_this_frame_ == 0
            && staging_bytes == 0;
        if ((!fits_frame || !fits_staging) && !exclusive_oversize) {
            blas_download_queue_.push_back(std::move(download));
            continue;
        }
        download.readback = rhi.CreateBuffer({bytes,
            RHIBufferUsageFlagBits::kReadback | RHIBufferUsageFlagBits::kShaderDeviceAddress});
        serialize_staging_bytes += bytes;
        blas_download_bytes_this_frame_ += bytes;
        ++blas_download_ops_this_frame_;
        serialize.push_back(std::move(download));
    }
    for (auto & download : query) blas_download_queue_.push_back(std::move(download));

    auto & queue = rhi.GetGraphicsCommandQueue();
    if (!serialize.empty()) {
        const auto count = static_cast<uint32_t>(serialize.size());
        auto * structures = queue.Allocate<RHIAccelerationStructure * []>(count);
        auto * destinations = queue.Allocate<RHIBufferSpan[]>(count);
        auto * before_src_stages = queue.Allocate<RHIPipelineStageFlags[]>(count);
        auto * before_dst_stages = queue.Allocate<RHIPipelineStageFlags[]>(count);
        auto * before_src_access = queue.Allocate<RHIGPUAccessFlags[]>(count);
        auto * before_dst_access = queue.Allocate<RHIGPUAccessFlags[]>(count);
        auto * after_src_stages = queue.Allocate<RHIPipelineStageFlags[]>(count);
        auto * after_dst_stages = queue.Allocate<RHIPipelineStageFlags[]>(count);
        auto * after_src_access = queue.Allocate<RHIGPUAccessFlags[]>(count);
        auto * after_dst_access = queue.Allocate<RHIGPUAccessFlags[]>(count);
        for (uint32_t i = 0; i < count; ++i) {
            structures[i] = serialize[i].blas.Raw();
            destinations[i] = serialize[i].readback->GetSpan();
            before_src_stages[i] = RHIPipelineStageFlagBits::kAccelerationStructureBuild;
            before_dst_stages[i] = RHIPipelineStageFlagBits::kAccelerationStructureBuild;
            before_src_access[i] = RHIGPUAccessFlagBits::kAccelerationStructureWrite;
            before_dst_access[i] = RHIGPUAccessFlagBits::kAccelerationStructureRead;
            after_src_stages[i] = RHIPipelineStageFlagBits::kAccelerationStructureBuild;
            after_dst_stages[i] = RHIPipelineStageFlagBits::kRayTracing
                | RHIPipelineStageFlagBits::kAccelerationStructureBuild;
            after_src_access[i] = RHIGPUAccessFlagBits::kAccelerationStructureRead;
            after_dst_access[i] = RHIGPUAccessFlagBits::kAccelerationStructureRW;
        }
        queue.AccelerationStructureBarriers(count, structures, before_src_stages,
            before_dst_stages, before_src_access, before_dst_access);
        queue.SerializeAccelerationStructures({structures, count}, {destinations, count});
        queue.AccelerationStructureBarriers(count, structures, after_src_stages,
            after_dst_stages, after_src_access, after_dst_access);
        auto batch = std::make_unique<BLASDownloadBatch>();
        batch->stage = BLASDownloadBatch::Stage::kSerialize;
        batch->downloads = std::move(serialize);
        batch->frame = frame;
        batch->staging_bytes = serialize_staging_bytes;
        blas_download_batches_.push_back(std::move(batch));
    }

    if (!blas_download_queue_.empty()) {
        std::vector<BLASDownload> remaining;
        std::vector<BLASDownload> sizes;
        const auto & config = host_cache_.GetConfig();
        size_t query_staging_bytes = 0;
        for (auto & download : blas_download_queue_) {
            if (download.serialization_size != 0) {
                remaining.push_back(std::move(download));
                continue;
            }
            const size_t staging = host_cache_.GetStats().staging_bytes + query_staging_bytes;
            const bool fits = staging <= config.staging_budget_bytes
                && sizeof(uint64_t) <= config.staging_budget_bytes - staging;
            if (blas_download_ops_this_frame_ >= config.max_download_ops_per_frame
                || (!fits && !sizes.empty())) {
                remaining.push_back(std::move(download));
                continue;
            }
            query_staging_bytes += sizeof(uint64_t);
            ++blas_download_ops_this_frame_;
            sizes.push_back(std::move(download));
        }
        blas_download_queue_ = std::move(remaining);
        if (!sizes.empty()) {
            const auto count = static_cast<uint32_t>(sizes.size());
            auto batch = std::make_unique<BLASDownloadBatch>();
            batch->stage = BLASDownloadBatch::Stage::kSizeQuery;
            batch->query = rhi.CreateAccelerationStructureSerializationQuery(count);
            batch->size_readback = rhi.CreateBuffer(count * sizeof(uint64_t),
                RHIBufferUsageFlagBits::kReadback);
            batch->frame = frame;
            batch->staging_bytes = query_staging_bytes;
            auto * structures = queue.Allocate<RHIAccelerationStructure * []>(count);
            for (uint32_t i = 0; i < count; ++i) structures[i] = sizes[i].blas.Raw();
            queue.QueryAccelerationStructureSerializationSizes(batch->query.Raw(),
                {structures, count}, batch->size_readback->GetSpan());
            batch->downloads = std::move(sizes);
            blas_download_batches_.push_back(std::move(batch));
        }
    }
    UpdateBLASCacheStagingBytes();
    if (cpu_profile) {
        cpu_profile->giga_voxel_blas_cache_ms += std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - cpu_begin).count();
    }
}

MI_NAMESPACE_END
