/*
 * Created: 2026/11/30
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_giga_voxel_cache.h>

MI_NAMESPACE_BEGIN

size_t GigaVoxelHostMesh::GetSourceBytes() const {
    return subchunk_vertex_offsets.size() * sizeof(uint32_t)
        + subchunk_index_offsets.size() * sizeof(uint32_t)
        + subchunk_metadata.size() * sizeof(GigaVoxelSubchunkMetadata)
        + vertices.size() * sizeof(GigaVoxelVertex)
        + indices.size() * sizeof(uint32_t)
        + triangle_materials.size() * sizeof(uint32_t);
}

size_t GigaVoxelHostMesh::GetMemoryBytes() const {
    return subchunk_vertex_offsets.capacity() * sizeof(uint32_t)
        + subchunk_index_offsets.capacity() * sizeof(uint32_t)
        + subchunk_metadata.capacity() * sizeof(GigaVoxelSubchunkMetadata)
        + vertices.capacity() * sizeof(GigaVoxelVertex)
        + indices.capacity() * sizeof(uint32_t)
        + triangle_materials.capacity() * sizeof(uint32_t);
}

size_t GigaVoxelHostCacheKeyHash::operator ()(const GigaVoxelHostCacheKey & key) const {
    if (key.type == GigaVoxelHostCacheKey::Type::kExact) {
        return std::hash<GigaVoxelChunkId> {}(key.exact_id) * 2u;
    }
    return GigaVoxelLFCNodeKeyHash {}(key.lfc_key) * 2u + 1u;
}

GigaVoxelHostCache::~GigaVoxelHostCache() {
    Clear();
}

void GigaVoxelHostCache::SetConfig(const GigaVoxelHostCacheConfig & config) {
    config_ = config;
    if (!config_.enabled) Clear();
    else TrimToBudget();
}

bool GigaVoxelHostCache::IsRetained(const GigaVoxelHostCacheEntry & entry) const {
    const auto it = entries_.find(entry.key);
    return it != entries_.end() && it->second.Raw() == &entry;
}

void GigaVoxelHostCache::LinkMRU(GigaVoxelHostCacheEntry & entry) {
    entry.lru_previous = nullptr;
    entry.lru_next = lru_head_;
    if (lru_head_) lru_head_->lru_previous = &entry;
    lru_head_ = &entry;
    if (!lru_tail_) lru_tail_ = &entry;
}

void GigaVoxelHostCache::Unlink(GigaVoxelHostCacheEntry & entry) {
    if (entry.lru_previous) entry.lru_previous->lru_next = entry.lru_next;
    else if (lru_head_ == &entry) lru_head_ = entry.lru_next;
    if (entry.lru_next) entry.lru_next->lru_previous = entry.lru_previous;
    else if (lru_tail_ == &entry) lru_tail_ = entry.lru_previous;
    entry.lru_previous = entry.lru_next = nullptr;
}

TRef<GigaVoxelHostCacheEntry> GigaVoxelHostCache::Acquire(GigaVoxelHostCacheKey key) {
    if (const auto it = entries_.find(key); it != entries_.end()) {
        Touch(*it->second);
        return it->second;
    }
    TRef<GigaVoxelHostCacheEntry> entry(new GigaVoxelHostCacheEntry(key));
    if (!config_.enabled || config_.max_entry_count == 0) return entry;
    if (entries_.size() >= config_.max_entry_count) {
        EvictLRUEntries(1, false);
        // The caller can still use the entry. Keeping it outside the cache
        // bounds retained memory when every cached entry is pinned.
        if (entries_.size() >= config_.max_entry_count) return entry;
    }
    entries_.emplace(key, entry);
    LinkMRU(*entry);
    stats_.entry_count = entries_.size();
    return entry;
}

void GigaVoxelHostCache::Admit(const TRef<GigaVoxelHostCacheEntry> & entry) {
    if (!config_.enabled || !entry || entries_.contains(entry->key)
        || config_.max_entry_count == 0) return;
    if (entries_.size() >= config_.max_entry_count) {
        EvictLRUEntries(1, false);
        if (entries_.size() >= config_.max_entry_count) return;
    }
    entries_.emplace(entry->key, entry);
    LinkMRU(*entry);
    stats_.entry_count = entries_.size();
    RefreshAccounting(*entry);
}

TRef<GigaVoxelHostCacheEntry> GigaVoxelHostCache::Find(GigaVoxelHostCacheKey key) {
    const auto it = entries_.find(key);
    if (it == entries_.end()) return {};
    Touch(*it->second);
    return it->second;
}

void GigaVoxelHostCache::Touch(GigaVoxelHostCacheEntry & entry) {
    if (!IsRetained(entry)) return;
    Unlink(entry);
    LinkMRU(entry);
}

void GigaVoxelHostCache::RefreshAccounting(GigaVoxelHostCacheEntry & entry) {
    if (!IsRetained(entry)) {
        entry.accounted_mesh_bytes = entry.accounted_blas_bytes = 0;
        return;
    }
    const size_t mesh_bytes = entry.mesh.GetMemoryBytes();
    const size_t blas_bytes = entry.serialized_blas.capacity();
    stats_.geometry_bytes -= std::min(stats_.geometry_bytes, entry.accounted_mesh_bytes);
    stats_.blas_bytes -= std::min(stats_.blas_bytes, entry.accounted_blas_bytes);
    entry.accounted_mesh_bytes = mesh_bytes;
    entry.accounted_blas_bytes = blas_bytes;
    stats_.geometry_bytes += mesh_bytes;
    stats_.blas_bytes += blas_bytes;
}

void GigaVoxelHostCache::DiscardAccounting(GigaVoxelHostCacheEntry & entry) {
    stats_.geometry_bytes -= std::min(stats_.geometry_bytes, entry.accounted_mesh_bytes);
    stats_.blas_bytes -= std::min(stats_.blas_bytes, entry.accounted_blas_bytes);
    entry.accounted_mesh_bytes = entry.accounted_blas_bytes = 0;
}

void GigaVoxelHostCache::Invalidate(GigaVoxelHostCacheKey key) {
    const auto it = entries_.find(key);
    if (it == entries_.end()) return;
    DiscardAccounting(*it->second);
    Unlink(*it->second);
    entries_.erase(it);
    stats_.entry_count = entries_.size();
    ++stats_.invalidations;
}

void GigaVoxelHostCache::Clear() {
    for (auto & [key, entry] : entries_) {
        DiscardAccounting(*entry);
        Unlink(*entry);
        entry->serialized_blas = std::vector<std::byte> {};
        entry->blas_mesh_revision = 0;
        entry->blas_storage_size = 0;
        entry->blas_download_dirty = false;
    }
    entries_.clear();
    lru_head_ = lru_tail_ = nullptr;
    stats_.entry_count = 0;
    stats_.geometry_bytes = stats_.blas_bytes = 0;
}

uint32_t GigaVoxelHostCache::EvictLRUEntries(uint32_t max_evictions, bool require_budget_pressure) {
    // Successful evictions and inspected entries need separate limits: a
    // pinned LRU can otherwise turn every insertion at capacity into a full
    // cache scan. Rotating skipped entries lets later calls inspect the rest.
    constexpr uint32_t max_visits_per_call = 256;
    uint32_t evictions = 0;
    uint32_t visits = 0;
    auto * entry = lru_tail_;
    auto * const last_unique = lru_head_;
    while (entry && evictions < max_evictions && visits < max_visits_per_call) {
        if (require_budget_pressure
            && stats_.geometry_bytes + stats_.blas_bytes <= config_.budget_bytes
            && entries_.size() <= config_.max_entry_count) break;
        ++visits;
        const bool last_visit = entry == last_unique;
        auto * previous = entry->lru_previous;
        if (entry->GetRefCount() == 1 && !entry->blas_download_pending) {
            RefreshAccounting(*entry);
            DiscardAccounting(*entry);
            Unlink(*entry);
            entries_.erase(entry->key);
            stats_.entry_count = entries_.size();
            ++stats_.evictions;
            ++evictions;
        } else {
            Unlink(*entry);
            LinkMRU(*entry);
        }
        if (last_visit) break;
        entry = previous;
    }
    return evictions;
}

void GigaVoxelHostCache::TrimToBudget() {
    EvictLRUEntries(config_.max_evictions_per_frame, true);
}

MI_NAMESPACE_END
