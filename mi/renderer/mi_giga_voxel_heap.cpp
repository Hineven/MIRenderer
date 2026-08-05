/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <renderer/mi_giga_voxel_heap.h>

#include <algorithm>
#include <cstring>
#include <unordered_map>

#include <rdg/rdg_helper.h>
#include <rhi/rhi.h>
#include <rhi/rhi_buffer.h>

#include "renderer/mi_buffer_heap.h"
#include "renderer/mi_renderer_view.h"

MI_NAMESPACE_BEGIN
    // Size classes tuned for greedy-meshed subchunk geometry.
// Vertex: a 16^3 subchunk greedy-meshes to tens..low-hundreds of verts; 4096
// covers an extreme fully-distinct subchunk.
static constexpr std::initializer_list<uint32_t> kVertexClasses = {
    32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u
};
// Index count ~= 1.5x vertex count; double the class ceiling to stay safe.
static constexpr std::initializer_list<uint32_t> kIndexClasses = {
    64u, 128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u
};
// Initial capacity of the per-chunk header buffer (rows). Grows on demand.
// ~3000 active chunks per the streaming budget, so 4096 is a comfortable start.
static constexpr size_t kInitialChunkHeaderCapacity = 4096;

GigaVoxelGeometryHeap::GigaVoxelGeometryHeap(RHIBufferUsageFlags vertex_usage,
                                             RHIBufferUsageFlags index_usage,
                                             size_t initial_vertex_capacity,
                                             size_t initial_index_capacity)
    : vertex_usage_(vertex_usage),
      index_usage_(index_usage),
      vertex_allocator_(initial_vertex_capacity, kVertexClasses),
      index_allocator_(initial_index_capacity, kIndexClasses),
      gpu_vertex_capacity_(initial_vertex_capacity),
      gpu_index_capacity_(initial_index_capacity),
      gpu_chunk_header_capacity_(kInitialChunkHeaderCapacity) {
    cpu_vertices_.resize(initial_vertex_capacity);
    cpu_indices_.resize(initial_index_capacity);
    gpu_vertex_buffer_ = RHI::Get().CreateBuffer(
        initial_vertex_capacity * sizeof(VertexT), vertex_usage_);
    gpu_index_buffer_ = RHI::Get().CreateBuffer(
        initial_index_capacity * sizeof(IndexT), index_usage_);
    // Per-chunk header buffer (SRV-bound). Grows on demand.
    // cpu_chunk_headers_ is sized to the initial capacity but slot numbering is
    // owned solely by chunk_header_slot_allocator_ (ExtendableSlotAllocator),
    // which starts from 0 and is decoupled from this vector's size -- so the
    // first allocated chunk correctly lands at index 0.
    cpu_chunk_headers_.resize(kInitialChunkHeaderCapacity);
    gpu_chunk_header_buffer_ = RHI::Get().CreateBuffer(
        {kInitialChunkHeaderCapacity * sizeof(GigaVoxelChunkHeader),
         RHIBufferUsageFlagBits::kStorage});
}

uint32_t GigaVoxelGeometryHeap::AllocateChunkHeaderSlot() {
    uint32_t slot = chunk_header_slot_allocator_.AllocateSlot();
    if (slot == UINT32_MAX) return 0xFFFFFFFFu;
    // Keep the CPU mirror at least as large as the issued slot so indexed
    // writes in UpdateChunkHeader stay in bounds. The allocator is the sole
    // authority on slot numbering; this resize is purely capacity, never
    // affecting which slot the next allocation gets.
    if (cpu_chunk_headers_.size() <= slot) cpu_chunk_headers_.resize(slot + 1);
    return slot;
}

void GigaVoxelGeometryHeap::FreeChunkHeaderSlot(uint32_t slot) {
    if (slot == 0xFFFFFFFFu) return;
    // Clear the row so a stale GPU read returns an empty (zero) chunk rather
    // than the freed chunk's geometry span. (The slot recycler itself does not
    // touch storage.)
    if (slot < cpu_chunk_headers_.size()) {
        cpu_chunk_headers_[slot] = GigaVoxelChunkHeader{};
    }
    chunk_header_slot_allocator_.FreeSlot(slot);
}

GigaVoxelChunkHandle GigaVoxelGeometryHeap::AllocateChunk(uint32_t vertex_count, uint32_t index_count) {
    GigaVoxelChunkHandle h{};
    // A chunk header slot is allocated even for empty chunks so the handle has
    // a valid chunk_header_index the caller can uniformly track; the row just
    // stores zero counts.
    h.chunk_header_index = AllocateChunkHeaderSlot();
    if (vertex_count == 0 || index_count == 0) {
        // Empty chunk: valid handle, zero-range geometry.
        h.valid = true;
        return h;
    }
    size_t v_off = vertex_allocator_.Allocate(vertex_count);
    size_t i_off = index_allocator_.Allocate(index_count);
    if (v_off == SizeClassAllocator::kInvalidOffset || i_off == SizeClassAllocator::kInvalidOffset) {
        if (v_off != SizeClassAllocator::kInvalidOffset) vertex_allocator_.Free(v_off, vertex_count);
        if (i_off != SizeClassAllocator::kInvalidOffset) index_allocator_.Free(i_off, index_count);
        FreeChunkHeaderSlot(h.chunk_header_index);
        h.chunk_header_index = 0xFFFFFFFFu;
        return h; // valid == false
    }
    h.vertex_offset = static_cast<uint32_t>(v_off);
    h.vertex_count  = vertex_count;
    h.index_offset  = static_cast<uint32_t>(i_off);
    h.index_count   = index_count;
    h.valid = true;
    return h;
}

void GigaVoxelGeometryHeap::UpdateChunk_Async(const GigaVoxelChunkHandle & handle,
                                        std::span<const VertexT> vertices,
                                        std::span<const IndexT> indices,
                                        RHICommandQueueGraphics * queue,
                                        BatchedUploadContext * ctx) {
    mi_assert(handle.valid, "UpdateChunk on invalid handle.");
    if (handle.IsEmpty()) {
        mi_assert(vertices.empty() && indices.empty(), "Empty handle but non-empty data.");
        return;
    }
    mi_assert(vertices.size() == handle.vertex_count, "Vertex span size mismatch.");
    mi_assert(indices.size() == handle.index_count, "Index span size mismatch.");

    // Grow CPU mirror if the allocator carved beyond the vector size.
    if (cpu_vertices_.size() < handle.vertex_offset + handle.vertex_count) {
        cpu_vertices_.resize(handle.vertex_offset + handle.vertex_count);
    }
    if (cpu_indices_.size() < handle.index_offset + handle.index_count) {
        cpu_indices_.resize(handle.index_offset + handle.index_count);
    }

    // CPU mirror.
    std::memcpy(cpu_vertices_.data() + handle.vertex_offset, vertices.data(),
                vertices.size_bytes());
    std::memcpy(cpu_indices_.data() + handle.index_offset, indices.data(),
                indices.size_bytes());

    // GPU incremental upload.
    EnsureGPUVertexCapacity(handle.vertex_offset + handle.vertex_count, queue);
    EnsureGPUIndexCapacity(handle.index_offset + handle.index_count, queue);

    if (ctx) {
        // Barrier all stages (shaders, as build)
        ctx->AddWithBarrier(RHIBufferSpan{gpu_vertex_buffer_.Raw(), handle.vertex_offset * sizeof(VertexT),
                          vertices.size_bytes()},
            vertices.data(), vertices.size_bytes());
        ctx->AddWithBarrier(RHIBufferSpan{gpu_index_buffer_.Raw(), handle.index_offset * sizeof(IndexT),
                          indices.size_bytes()},
            indices.data(), indices.size_bytes());
    } else if (queue) {
        Helpers::Upload_Async(*queue,
            RHIBufferSpan{gpu_vertex_buffer_.Raw(), handle.vertex_offset * sizeof(VertexT),
                          vertices.size_bytes()},
            vertices.data(), vertices.size_bytes());
        Helpers::Upload_Async(*queue,
            RHIBufferSpan{gpu_index_buffer_.Raw(), handle.index_offset * sizeof(IndexT),
                          indices.size_bytes()},
            indices.data(), indices.size_bytes());
    }
}

void GigaVoxelGeometryHeap::FreeChunk(const GigaVoxelChunkHandle & handle) {
    if (!handle.valid) {
        // Even invalid handles may carry an allocated header slot (allocate
        // succeeded but geometry allocate failed and was already freed). Best
        // effort: recycle the slot if present.
        if (handle.chunk_header_index != 0xFFFFFFFFu) FreeChunkHeaderSlot(handle.chunk_header_index);
        return;
    }
    if (!handle.IsEmpty()) {
        vertex_allocator_.Free(handle.vertex_offset, handle.vertex_count);
        index_allocator_.Free(handle.index_offset, handle.index_count);
    }
    if (handle.chunk_header_index != 0xFFFFFFFFu) FreeChunkHeaderSlot(handle.chunk_header_index);
}

void GigaVoxelGeometryHeap::UpdateChunkHeader(
    const GigaVoxelChunkHandle & handle,
    DeviceUberBufferArrayAllocation * non_empty_subchunk_metadata_allocation,
    RHICommandQueueGraphics * queue,
    BatchedUploadContext * ctx) {
    if (!handle.valid || handle.chunk_header_index == 0xFFFFFFFFu) return;
    if (handle.chunk_header_index >= cpu_chunk_headers_.size()) return;
    GigaVoxelChunkHeader row{};
    row.VertexOffset = handle.vertex_offset;
    row.IndexOffset  = handle.index_offset;
    row.VertexCount  = handle.vertex_count;
    row.IndexCount   = handle.index_count;
    // Chunk-local -> world translation. Vertices are chunk-local; the raster /
    // visibility path reads this to place them into world space. (The RT path
    // gets the same placement via the per-chunk TLAS instance transform.)
    row.ChunkOrigin = GigaVoxelChunkWorldOrigin(handle.coord);
    // Referring to non-empty subchunk metadata. Useful for raytracing shader decode.
    row.NonEmptySubchunkMetadataListOffset_Count = PackNonEmptySubchunkMetadataListOffset_Count(
        non_empty_subchunk_metadata_allocation->GetElementOffset(), non_empty_subchunk_metadata_allocation->GetElementCount()
    );
    cpu_chunk_headers_[handle.chunk_header_index] = row;
    EnsureGPUChunkHeaderCapacity(handle.chunk_header_index + 1, queue);
    if (ctx) {
        ctx->AddWithBarrier(RHIBufferSpan{gpu_chunk_header_buffer_.Raw(),
                          handle.chunk_header_index * sizeof(GigaVoxelChunkHeader),
                          sizeof(GigaVoxelChunkHeader)},
            &row, sizeof(row), RHIPipelineStageFlagBits::kAllShader);
    } else if (queue) {
        Helpers::Upload_Async(*queue,
            RHIBufferSpan{gpu_chunk_header_buffer_.Raw(),
                          handle.chunk_header_index * sizeof(GigaVoxelChunkHeader),
                          sizeof(GigaVoxelChunkHeader)},
            &row, sizeof(row));
    }
}

std::vector<GigaVoxelGeometryHeap::ChunkRelocation>
GigaVoxelGeometryHeap::Compact(RHICommandQueueGraphics * queue) {
    // Snapshot the vertex/index CPU data BEFORE the allocator moves offsets,
    // so we can replay into the new locations.
    std::vector<VertexT> old_vertices = cpu_vertices_;
    std::vector<IndexT>  old_indices  = cpu_indices_;

    auto v_relocs = vertex_allocator_.Compact();
    auto i_relocs = index_allocator_.Compact();

    // The two allocators move independently; we pair relocations by matching
    // the chunks they belong to via their old offsets. To keep this simple and
    // correct, we drive both compactions as a unit at the GigaVoxel level
    // (which owns chunk handles). Here we apply the data moves for whichever
    // side relocated, keyed on old offset, and emit combined relocations.
    //
    // Build lookup of index relocations by old index_offset for pairing.
    std::unordered_map<size_t, SizeClassAllocator::Relocation *> i_by_old;
    for (auto & r : i_relocs) i_by_old[r.old_offset] = &r;

    std::vector<ChunkRelocation> out;
    // We cannot pair vertex/index relocations reliably from inside the heap
    // (it does not know chunk grouping). Instead emit per-side data moves now
    // and return the union of relocations; the caller pairs them by chunk.
    // Apply vertex data moves.
    for (auto & r : v_relocs) {
        if (r.new_offset != r.old_offset) {
            std::memcpy(cpu_vertices_.data() + r.new_offset,
                        old_vertices.data() + r.old_offset,
                        r.size * sizeof(VertexT));
        }
    }
    for (auto & r : i_relocs) {
        if (r.new_offset != r.old_offset) {
            std::memcpy(cpu_indices_.data() + r.new_offset,
                        old_indices.data() + r.old_offset,
                        r.size * sizeof(IndexT));
        }
    }

    // Re-upload everything that moved (chunk-granular upload would need chunk
    // grouping; for the low-frequency compaction path a single full re-upload
    // of the live range is acceptable).
    if (queue) {
        EnsureGPUVertexCapacity(vertex_allocator_.GetHighWatermark(), queue);
        EnsureGPUIndexCapacity(index_allocator_.GetHighWatermark(), queue);
        size_t v_bytes = vertex_allocator_.GetHighWatermark() * sizeof(VertexT);
        size_t i_bytes = index_allocator_.GetHighWatermark() * sizeof(IndexT);
        if (v_bytes) {
            Helpers::Upload_Async(*queue,
                RHIBufferSpan{gpu_vertex_buffer_.Raw(), 0, v_bytes},
                cpu_vertices_.data(), v_bytes);
        }
        if (i_bytes) {
            Helpers::Upload_Async(*queue,
                RHIBufferSpan{gpu_index_buffer_.Raw(), 0, i_bytes},
                cpu_indices_.data(), i_bytes);
        }
    }

    // Emit combined relocations: pair vertex relocs with their index relocs by
    // position (both allocators were compacted identically in order, but their
    // grouping is unknown here — return vertex relocs with index_offset=0 and
    // let the caller reconcile via its chunk map). For correctness of the
    // common single-heap caller we return vertex-side relocations carrying the
    // matching index relocation when findable.
    for (auto & vr : v_relocs) {
        ChunkRelocation cr{};
        cr.old_h.vertex_offset = static_cast<uint32_t>(vr.old_offset);
        cr.old_h.vertex_count  = static_cast<uint32_t>(vr.size);
        cr.new_h.vertex_offset = static_cast<uint32_t>(vr.new_offset);
        cr.new_h.vertex_count  = static_cast<uint32_t>(vr.size);
        cr.old_h.valid = cr.new_h.valid = true;
        out.push_back(cr);
    }
    (void)i_by_old; // pairing deferred to caller (GigaVoxel owns chunk grouping)
    return out;
}

void GigaVoxelGeometryHeap::EnsureGPUVertexCapacity(size_t needed_elements, RHICommandQueueGraphics * queue) {
    if (needed_elements <= gpu_vertex_capacity_) return;
    size_t new_cap = gpu_vertex_capacity_;
    while (new_cap < needed_elements) new_cap *= 2;
    // Grow the CPU allocator range to match.
    vertex_allocator_.ExpandTo(new_cap);
    if (cpu_vertices_.size() < new_cap) cpu_vertices_.resize(new_cap);
    // Recreate GPU buffer and re-upload the whole live mirror.
    gpu_vertex_buffer_ = RHI::Get().CreateBuffer(new_cap * sizeof(VertexT), vertex_usage_);
    gpu_vertex_capacity_ = new_cap;
    if (queue) {
        size_t bytes = vertex_allocator_.GetHighWatermark() * sizeof(VertexT);
        if (bytes) {
            Helpers::Upload_Async(*queue,
                RHIBufferSpan{gpu_vertex_buffer_.Raw(), 0, bytes},
                cpu_vertices_.data(), bytes);
        }
    }
}

void GigaVoxelGeometryHeap::EnsureGPUIndexCapacity(size_t needed_elements, RHICommandQueueGraphics * queue) {
    if (needed_elements <= gpu_index_capacity_) return;
    size_t new_cap = gpu_index_capacity_;
    while (new_cap < needed_elements) new_cap *= 2;
    index_allocator_.ExpandTo(new_cap);
    if (cpu_indices_.size() < new_cap) cpu_indices_.resize(new_cap);
    gpu_index_buffer_ = RHI::Get().CreateBuffer(new_cap * sizeof(IndexT), index_usage_);
    gpu_index_capacity_ = new_cap;
    if (queue) {
        size_t bytes = index_allocator_.GetHighWatermark() * sizeof(IndexT);
        if (bytes) {
            Helpers::Upload_Async(*queue,
                RHIBufferSpan{gpu_index_buffer_.Raw(), 0, bytes},
                cpu_indices_.data(), bytes);
        }
    }
}

void GigaVoxelGeometryHeap::EnsureGPUChunkHeaderCapacity(size_t needed_rows, RHICommandQueueGraphics * queue) {
    if (needed_rows <= gpu_chunk_header_capacity_) return;
    size_t new_cap = gpu_chunk_header_capacity_;
    while (new_cap < needed_rows) new_cap *= 2;
    if (cpu_chunk_headers_.size() < new_cap) cpu_chunk_headers_.resize(new_cap);
    gpu_chunk_header_buffer_ = RHI::Get().CreateBuffer(
        {new_cap * sizeof(GigaVoxelChunkHeader), RHIBufferUsageFlagBits::kStorage});
    gpu_chunk_header_capacity_ = new_cap;
    if (queue) {
        size_t bytes = cpu_chunk_headers_.size() * sizeof(GigaVoxelChunkHeader);
        if (bytes) {
            Helpers::Upload_Async(*queue,
                RHIBufferSpan{gpu_chunk_header_buffer_.Raw(), 0, bytes},
                cpu_chunk_headers_.data(), bytes);
        }
    }
}

MI_NAMESPACE_END
