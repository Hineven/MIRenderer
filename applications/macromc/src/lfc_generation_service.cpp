/*
 * Created: 2026/11/23
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "lfc_generation_service.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>
#include <utility>

#include <xxhash.h>

#include "core/infra.h"
#include "profiler/profiler.h"
#include "world/chunk_codec.h"
#include "world/chunk_coord.h"

MACROMC_NAMESPACE_BEGIN

namespace {

constexpr std::array<glm::ivec3, 6> kNeighborDirections {{
    {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}
}};
// Direction d addresses the neighbour at kNeighborDirections[d] and reads its
// face d, the one that looks back at the centre. A node's face f is therefore
// read by the node across that face, which is the neighbour in the opposite
// direction.
constexpr std::array<uint32_t, 6> kOppositeDirection {{1, 0, 3, 2, 5, 4}};
// Exact chunks of the envelope arrive in bursts. Meshes that read them are
// re-evaluated at this interval so one burst causes one remesh, not dozens.
constexpr uint64_t kCoverageFlushIntervalTicks = 8;
constexpr uint64_t kRootRegistrationIntervalTicks = 60;
constexpr uint64_t kStuckReplanIntervalTicks = 64;
// Every direction of a node's contact (bit per direction).
constexpr uint8_t kAllDirections = 0x3F;
constexpr size_t kMaxKnownFinal = size_t {1} << 20;
// Class offsets added to a unit's distance key (see kStreamKeyRange).
constexpr StreamKey kCoverageKeyBase = 0;
constexpr StreamKey kRefinementKeyBase = kStreamKeyMax + 1;

uint64_t ProfilingNowNs() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

Profiler::ScopeHandle ProfilingScope(const char* name) {
    auto* profiler = Profiler::GetGlobal();
    return profiler ? profiler->Scope(name) : Profiler::ScopeHandle {};
}

Profiler::ScopeHandle ProfilingLevelScope(uint8_t level, const char* name,
                                          char* buffer, size_t buffer_size) {
    auto* profiler = Profiler::GetGlobal();
    if (!profiler) return {};
    std::snprintf(buffer, buffer_size, "%s.l%u", name, level);
    return profiler->Scope(buffer);
}

void ProfilingIncrement(const char* name, uint64_t delta = 1) {
    if (auto* profiler = Profiler::GetGlobal()) profiler->Increment(name, delta);
}

void ProfilingLevelIncrement(uint8_t level, const char* name, uint64_t delta = 1) {
    auto* profiler = Profiler::GetGlobal();
    if (!profiler) return;
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%s.l%u", name, level);
    profiler->Increment(buffer, delta);
}

void ProfilingLevelTimer(uint8_t level, const char* name, uint64_t elapsed_ns) {
    auto* profiler = Profiler::GetGlobal();
    if (!profiler) return;
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%s.l%u", name, level);
    profiler->RecordTimer(buffer, elapsed_ns);
}

uint32_t UpdateFaceCount(uint32_t count, int delta) {
    if (delta > 0) return count + 1u;
    return count > 0 ? count - 1u : 0u;
}

// Below the full-height level nodes also touch vertically, so ±Y are meshed.
bool HasMeshNeighborDirection(LodNodeKey key, uint32_t direction) {
    return LodHierarchy::HasContactDirection(key.level, direction);
}

LodNodeKey GetNeighborKey(LodNodeKey key, uint32_t direction) {
    const int32_t horizontal_step = static_cast<int32_t>(LodHierarchy::GetLevelScale(key.level));
    const int32_t vertical_step = static_cast<int32_t>(LodHierarchy::GetLevelScale(
        std::min<uint8_t>(key.level, kLodFullHeightLevel)));
    const auto offset = kNeighborDirections[direction];
    key.base_leaf_coord.x += offset.x * horizontal_step;
    key.base_leaf_coord.y += offset.y * vertical_step;
    key.base_leaf_coord.z += offset.z * horizontal_step;
    return key;
}

StreamExtent NodeExtent(LodNodeKey key) {
    const auto & base = key.base_leaf_coord;
    const glm::vec3 origin(static_cast<float>(base.x * static_cast<int32_t>(kChunkSizeX)),
                           static_cast<float>(base.y * static_cast<int32_t>(kChunkSizeY)),
                           static_cast<float>(base.z * static_cast<int32_t>(kChunkSizeZ)));
    const float horizontal = static_cast<float>(LodHierarchy::GetLevelScale(key.level));
    const float vertical = static_cast<float>(LodHierarchy::GetLevelScale(
        std::min<uint8_t>(key.level, kLodFullHeightLevel)));
    return {origin, origin + glm::vec3(horizontal * static_cast<float>(kChunkSizeX),
                                       vertical * static_cast<float>(kChunkSizeY),
                                       horizontal * static_cast<float>(kChunkSizeZ))};
}

// Zero inside the extent, the distance to the nearest point of it outside.
float DistanceToExtent(const glm::vec3& point, const StreamExtent& extent) {
    const glm::vec3 outside = glm::max(
        glm::max(extent.min - point, point - extent.max), glm::vec3(0.0f));
    return glm::length(outside);
}

// Chunk dimensions of the region a node of `level` covers. From the full-height
// level on, a node spans the whole world column.
glm::ivec3 RegionChunkSize(uint8_t level) {
    const int32_t scale = static_cast<int32_t>(LodHierarchy::GetLevelScale(level));
    return {scale, level < kLodFullHeightLevel ? scale : static_cast<int32_t>(kWorldChunkCountY),
            scale};
}

// The level-`level` node whose region contains `coord`.
LodNodeKey ExactRegionOf(const ChunkCoord& coord, uint8_t level) {
    const glm::ivec3 size = RegionChunkSize(level);
    return LodNodeKey {{FloorDiv(coord.x, size.x) * size.x,
                        level < kLodFullHeightLevel ? FloorDiv(coord.y, size.y) * size.y : 0,
                        FloorDiv(coord.z, size.z) * size.z}, level};
}

// Exact chunks on the face of a level-`level` region that direction addresses.
uint32_t ExactFaceChunkCount(uint8_t level, uint32_t direction) {
    const glm::ivec3 size = RegionChunkSize(level);
    const uint32_t axis = direction / 2;
    if (axis == 0) return static_cast<uint32_t>(size.z * size.y);
    if (axis == 1) return static_cast<uint32_t>(size.x * size.z);
    return static_cast<uint32_t>(size.x * size.y);
}

template<typename Fn>
void ForEachChild(LodNodeKey key, Fn&& fn) {
    const uint32_t mask = LodHierarchy::GetFullChildMask(key.level);
    for (uint32_t child = 0; child < kLodChildCount; ++child) {
        if ((mask & (1u << child)) != 0) fn(LodHierarchy::GetChildKey(key, child));
    }
}

// The children of `region` that lie on its face `face`: the layer of its
// octant next to the node that meshes against that face. A face index is
// 2*axis for the positive face and 2*axis+1 for the negative one.
template<typename Fn>
void ForEachFaceChild(LodNodeKey region, uint32_t face, Fn&& fn) {
    const uint32_t axis = face / 2;
    const auto span_of = [axis](uint8_t level) {
        return static_cast<int32_t>(LodHierarchy::GetLevelScale(
            axis == 1 ? std::min<uint8_t>(level, kLodFullHeightLevel) : level));
    };
    const int32_t child_span = span_of(static_cast<uint8_t>(region.level - 1));
    const int32_t region_at = axis == 0 ? region.base_leaf_coord.x
                          : axis == 1 ? region.base_leaf_coord.y : region.base_leaf_coord.z;
    const int32_t contact = (face & 1u) != 0 ? region_at : region_at + span_of(region.level) - child_span;
    ForEachChild(region, [&](LodNodeKey child) {
        const int32_t child_at = axis == 0 ? child.base_leaf_coord.x
                                 : axis == 1 ? child.base_leaf_coord.y : child.base_leaf_coord.z;
        if (child_at == contact) fn(child);
    });
}

// Fills the six boundary masks and the payload fingerprint of a leaf. Runs on
// the worker that produced the leaf: it is about 0.25 ms per chunk, far too
// much for the gameplay thread.
void FinalizeLeaf(LodNodeData& leaf) {
    auto scope = ProfilingScope("chunk.finalize");
    for (uint32_t face = 0; face < 6; ++face) {
        leaf.boundary_air.SetFaceFromChunk(static_cast<BlockFace>(face), *leaf.chunk);
    }
    leaf.source_fingerprint = ComputeChunkPayloadHash(EncodeChunk(*leaf.chunk));
}

// Exact chunks taken over from the registry carry no masks yet: the leaf's
// task finalizes generated chunks only. A reduction only needs the masks, not
// the fingerprint.
void EnsureBoundaryMasks(LodNodeData& node) {
    if (node.boundary_air.IsFaceValid(BlockFace::kPosX)) return;
    for (uint32_t face = 0; face < 6; ++face) {
        node.boundary_air.SetFaceFromChunk(static_cast<BlockFace>(face), *node.chunk);
    }
}

// Face mask of one face of one exact chunk, as the gameplay thread put it in
// the cache before the unit launched (LFCGenerationService::EnsureExactFaceMasks).
// No entry: the chunk left since, or the face was never computed. The caller
// then gives the unit up and it is planned again; folding air instead would
// mesh faces that are not there.
std::optional<LodBoundaryAirMask> CachedExactChunkFace(const ChunkCoord& coord, BlockFace face,
                                                        ExactFaceCache& cache) {
    std::lock_guard lock(cache.mutex);
    const auto it = cache.entries.find(coord);
    if (it == cache.entries.end() || !it->second.IsFaceValid(face)) return std::nullopt;
    // By value: the gameplay thread may prune the entry at any time.
    return it->second;
}

constexpr int32_t kAxisChunkSize[3] = {static_cast<int32_t>(kChunkSizeX),
                                       static_cast<int32_t>(kChunkSizeY),
                                       static_cast<int32_t>(kChunkSizeZ)};

// The exact chunks on face `direction` of the level-`region.level` region:
// the layer of the region along the face normal, the chunks
// BuildExactRegionFace folds. That is ExactFaceChunkCount of them.
template<typename Fn>
void ForEachExactFaceChunk(LodNodeKey region, uint32_t direction, Fn&& fn) {
    const uint32_t axis = direction / 2;
    const uint32_t u_axis = axis == 0 ? 2u : 0u;
    const uint32_t v_axis = axis == 1 ? 2u : 1u;
    int32_t cells[3];
    cells[0] = cells[2] = static_cast<int32_t>(LodHierarchy::GetLevelScale(region.level));
    cells[1] = static_cast<int32_t>(LodHierarchy::GetLevelScale(
        std::min<uint8_t>(region.level, kLodFullHeightLevel)));
    int32_t coord[3] = {region.base_leaf_coord.x, region.base_leaf_coord.y, region.base_leaf_coord.z};
    // The negative face is the region's first layer along the axis, the
    // positive one its last.
    if ((direction & 1u) == 0) coord[axis] += cells[axis] - 1;
    const int32_t base_u = coord[u_axis];
    const int32_t base_v = coord[v_axis];
    for (int32_t v = 0; v < cells[v_axis]; ++v) {
        coord[v_axis] = base_v + v;
        for (int32_t u = 0; u < cells[u_axis]; ++u) {
            coord[u_axis] = base_u + u;
            fn(ChunkCoord{coord[0], coord[1], coord[2]});
        }
    }
}

// Contact mask of one face of `region`, folded from the exact chunks on that
// face. A face cell counts as air unless every exact block on its contact
// plane is solid. The mask bits of a chunk face are tested a word at a time,
// so the cost is per cell row, not per block. A chunk whose mask is not in the
// cache ends the fold with nothing: the unit is planned again.
std::optional<LodNodeData> BuildExactRegionFace(
    LodNodeKey region, uint32_t direction, ExactFaceCache& cache,
    std::unordered_map<ChunkCoord, LodBoundaryAirMask, ChunkCoordHash>& scratch) {
    const BlockFace face = static_cast<BlockFace>(direction);
    const uint32_t axis = direction / 2;
    const uint32_t u_axis = axis == 0 ? 2u : 0u;
    const uint32_t v_axis = axis == 1 ? 2u : 1u;
    const uint32_t u_size = LodBoundaryAirMask::GetFaceUSize(face);
    const uint32_t v_size = LodBoundaryAirMask::GetFaceVSize(face);
    const uint32_t word_offset = LodBoundaryAirMask::GetFaceWordOffset(face);
    const bool positive = (direction & 1u) == 0;

    int32_t cell[3];
    cell[0] = cell[2] = static_cast<int32_t>(LodHierarchy::GetLevelScale(region.level));
    cell[1] = static_cast<int32_t>(LodHierarchy::GetLevelScale(
        std::min<uint8_t>(region.level, kLodFullHeightLevel)));
    const int32_t node_cells[3] = {static_cast<int32_t>(kChunkSizeX),
                                   static_cast<int32_t>(kChunkSizeY),
                                   static_cast<int32_t>(kChunkSizeZ)};
    const glm::ivec3 origin = ChunkCoordToBlockOrigin(region.base_leaf_coord);

    LodNodeData result;
    result.key = region;
    glm::ivec3 local(0);
    local[axis] = positive ? node_cells[axis] - 1 : 0;
    glm::ivec3 world(0);
    // The outermost block layer of the region along the face normal.
    world[axis] = origin[axis] + (positive ? node_cells[axis] * cell[axis] - 1 : 0);
    for (uint32_t v = 0; v < v_size; ++v) {
        local[v_axis] = static_cast<int32_t>(v);
        const int32_t v_begin = origin[v_axis] + static_cast<int32_t>(v) * cell[v_axis];
        const int32_t v_end = v_begin + cell[v_axis];
        for (uint32_t u = 0; u < u_size; ++u) {
            local[u_axis] = static_cast<int32_t>(u);
            const int32_t u_begin = origin[u_axis] + static_cast<int32_t>(u) * cell[u_axis];
            const int32_t u_end = u_begin + cell[u_axis];
            bool contains_air = false;
            for (int32_t cv = v_begin; cv < v_end && !contains_air;) {
                const int32_t chunk_v = FloorDiv(cv, kAxisChunkSize[v_axis]);
                const int32_t row_end = std::min(v_end, (chunk_v + 1) * kAxisChunkSize[v_axis]);
                world[v_axis] = cv;
                for (int32_t cu = u_begin; cu < u_end && !contains_air;) {
                    const int32_t chunk_u = FloorDiv(cu, kAxisChunkSize[u_axis]);
                    const int32_t col_end = std::min(u_end, (chunk_u + 1) * kAxisChunkSize[u_axis]);
                    world[u_axis] = cu;
                    const ChunkCoord coord = BlockWorldToChunkCoord(world);
                    auto masks = scratch.find(coord);
                    if (masks == scratch.end()) {
                        const auto mask = CachedExactChunkFace(coord, face, cache);
                        if (!mask) return std::nullopt;
                        masks = scratch.emplace(coord, *mask).first;
                    }
                    for (int32_t row = cv; row < row_end && !contains_air; ++row) {
                        const int32_t bit_row = (row - chunk_v * kAxisChunkSize[v_axis])
                            * static_cast<int32_t>(u_size);
                        for (int32_t col = cu; col < col_end;) {
                            const int32_t bit = bit_row + (col - chunk_u * kAxisChunkSize[u_axis]);
                            const int32_t span = std::min<int32_t>(64 - bit % 64, col_end - col);
                            const uint64_t word = masks->second.words[word_offset + static_cast<size_t>(bit / 64)]
                                >> (bit % 64);
                            const uint64_t bits = span == 64 ? ~0ull : (1ull << span) - 1ull;
                            if ((word & bits) != 0) {
                                contains_air = true;
                                break;
                            }
                            col += span;
                        }
                    }
                    cu = col_end;
                }
                cv = row_end;
            }
            result.boundary_air.SetContainsAir(face, local.x, local.y, local.z, contains_air);
        }
    }
    result.boundary_air.valid_faces |= 1u << direction;
    return result;
}

mi::GigaVoxelHostMesh MakeHostMesh(const LodNodeData& node,
                                   std::span<const LodNodeData> neighbors,
                                   const BlockRegistry& registry) {
    LodMesher mesher(registry);
    auto mesh = std::make_shared<VoxelMeshJobResult>(mesher.Mesh(node, neighbors));
    auto flat = FlattenLFCMesh(mesh);
    mi::GigaVoxelHostMesh result;
    result.subchunk_vertex_offsets = std::move(flat.subchunk_vertex_offsets);
    result.subchunk_index_offsets = std::move(flat.subchunk_index_offsets);
    result.subchunk_metadata = std::move(flat.subchunk_metadata);
    result.vertices = std::move(flat.vertices);
    result.indices = std::move(flat.indices);
    result.triangle_materials = std::move(flat.triangle_materials);
    return result;
}

// Identity of a host mesh's geometry and per-triangle data. The revision
// field is left out: it is a transport counter, not content.
uint64_t HashHostMesh(const mi::GigaVoxelHostMesh& mesh) {
    uint64_t hash = XXH64(mesh.subchunk_vertex_offsets.data(),
                         mesh.subchunk_vertex_offsets.size() * sizeof(uint32_t), 0);
    hash = XXH64(mesh.subchunk_index_offsets.data(),
                 mesh.subchunk_index_offsets.size() * sizeof(uint32_t), hash);
    hash = XXH64(mesh.subchunk_metadata.data(),
                 mesh.subchunk_metadata.size() * sizeof(mi::GigaVoxelSubchunkMetadata), hash);
    hash = XXH64(mesh.vertices.data(), mesh.vertices.size() * sizeof(mi::GigaVoxelVertex), hash);
    hash = XXH64(mesh.indices.data(), mesh.indices.size() * sizeof(uint32_t), hash);
    return XXH64(mesh.triangle_materials.data(),
                 mesh.triangle_materials.size() * sizeof(uint32_t), hash);
}

// Identity of the contact masks a mesh was built with.
uint64_t ContactFingerprint(const LodBoundaryAirMask& masks) {
    uint64_t fingerprint = XXH64(&masks.valid_faces, sizeof(masks.valid_faces), 0);
    return XXH64(masks.words.data(), sizeof(masks.words), fingerprint);
}

// Copies face `face` of `from` into `to`.
void CopyFaceWords(const LodBoundaryAirMask& from, BlockFace face, LodBoundaryAirMask& to) {
    const uint32_t offset = LodBoundaryAirMask::GetFaceWordOffset(face);
    const uint32_t count = LodBoundaryAirMask::GetFaceWordCount(face);
    std::copy_n(from.words.begin() + offset, count, to.words.begin() + offset);
}

bool SameFaceWords(const LodBoundaryAirMask& a, const LodBoundaryAirMask& b, BlockFace face) {
    const uint32_t offset = LodBoundaryAirMask::GetFaceWordOffset(face);
    const uint32_t count = LodBoundaryAirMask::GetFaceWordCount(face);
    return std::equal(a.words.begin() + offset, a.words.begin() + offset + count,
                      b.words.begin() + offset);
}

// The contact masks a child selection may trust: the ground-truth directions
// of `masks`. Every other direction is null, which keeps the children of that
// side.
std::array<const LodBoundaryAirMask*, 6> GroundTruthContacts(const LodBoundaryAirMask& masks, uint8_t truth) {
    std::array<const LodBoundaryAirMask*, 6> contacts {};
    for (uint32_t direction = 0; direction < 6; ++direction) {
        if ((truth & (1u << direction)) != 0) contacts[direction] = &masks;
    }
    return contacts;
}

} // namespace

LFCGenerationService::~LFCGenerationService() {
    Close();
}

bool LFCGenerationService::Initialize(Config config, ChunkArchive* archive, ChunkRegistry* registry,
                                      BlockRegistry* block_registry,
                                      RenderCommandQueue* command_queue) {
    if (initialized_ || !archive || !archive->IsOpen() || !registry || !block_registry
        || !command_queue || config.shell == kInvalidShellId) return false;
    config_ = std::move(config);
    archive_ = archive;
    registry_ = registry;
    block_registry_ = block_registry;
    command_queue_ = command_queue;
    chunk_reads_ = config_.chunk_reads;
    base_revision_ = std::max<uint64_t>(config_.content_revision, 1);
    // Both tables reach their cap within the first minute of a session. A
    // growth rehash at that size costs tens of milliseconds on the gameplay
    // thread; reserving up front trades that for a few megabytes of buckets.
    nodes_.reserve(2 * config_.max_retained_nodes);
    known_final_.reserve(kMaxKnownFinal);
    initialized_ = true;
    return true;
}

LodNodeKey LFCGenerationService::ToLodKey(mi::GigaVoxelLFCNodeKey key) {
    return {{key.base_leaf_coord.x, key.base_leaf_coord.y, key.base_leaf_coord.z}, key.level};
}

mi::GigaVoxelLFCNodeKey LFCGenerationService::ToRendererKey(LodNodeKey key) {
    return {{key.base_leaf_coord.x, key.base_leaf_coord.y, key.base_leaf_coord.z}, key.level};
}

ArchiveLodKey LFCGenerationService::ToArchiveKey(LodNodeKey key) {
    return {key.base_leaf_coord.x, key.base_leaf_coord.y, key.base_leaf_coord.z, key.level};
}

// =============================================================================
// Node table
// =============================================================================

LFCGenerationService::Node& LFCGenerationService::Materialize(LodNodeKey key) {
    auto [it, inserted] = nodes_.try_emplace(key);
    if (inserted) {
        Node& node = it->second;
        node.key = key;
        node.extent = NodeExtent(key);
        node.required_revision = base_revision_;
    }
    return it->second;
}

bool LFCGenerationService::IsFinal(const Node& node) const {
    return node.data.chunk && node.data.source_kind == LodSourceKind::kChunkDerived
        && node.data.source_revision >= node.required_revision;
}

bool LFCGenerationService::WantsMesh(const Node& node) const {
    return node.seeded || (node.requested && !node.shadowed);
}

bool LFCGenerationService::RequestsFinal(const Node& node) const {
    if (!node.requested || node.shadowed || node.key.level > config_.max_final_level) return false;
    if ((node.request.reason_mask.flags
         & static_cast<uint32_t>(mi::GigaVoxelLFCRequestReasonFlagBits::kRT)) != 0) {
        return true;
    }
    return DistanceToExtent(camera_, node.extent) <= config_.raster_final_distance;
}

// A resident exact chunk serves raster and ray tracing through its own mesh
// and BLAS. Until that BLAS exists the renderer asks for the chunk's L0 node
// for ray tracing only; meshing a second copy for those few frames buys
// nothing. A chunk the registry is loading is about to be resident.
bool LFCGenerationService::IsShadowedByExact(const Node& node) const {
    if (node.key.level != 0
        || (node.request.reason_mask.flags
            & static_cast<uint32_t>(mi::GigaVoxelLFCRequestReasonFlagBits::kRaster)) != 0) {
        return false;
    }
    const ChunkPresence presence = registry_->GetPresence(node.key.base_leaf_coord);
    return presence == ChunkPresence::kReady || presence == ChunkPresence::kLoading;
}

void LFCGenerationService::MarkDirty(Node& node) {
    if (node.in_dirty) return;
    node.in_dirty = true;
    dirty_.push_back(node.key);
}

void LFCGenerationService::SetRequested(Node& node, bool requested) {
    if (node.requested == requested) return;
    node.requested = requested;
    if (requested) {
        ++requested_by_level_[node.key.level];
        if (!node.watched) {
            node.watched = true;
            watched_.push_back(node.key);
        }
        return;
    }
    if (requested_by_level_[node.key.level] > 0) --requested_by_level_[node.key.level];
    // Without a request no final data may come for this node. A neighbour
    // that waited for it can build its final mesh now.
    if (!node.final_data) DirtyMeshNeighbours(node.key);
}

bool LFCGenerationService::SetNodeData(Node& node, LodNodeData data) {
    const bool had_masks = node.data.chunk != nullptr;
    const LodBoundaryAirMask previous_masks = node.data.boundary_air;
    const uint8_t level = node.key.level;
    if (node.data.chunk) {
        if (node.final_data) --final_by_level_[level];
        else --provisional_by_level_[level];
    } else {
        ++retained_nodes_;
    }
    node.data = std::move(data);
    node.final_data = IsFinal(node);
    if (node.data.chunk) {
        if (node.final_data) ++final_by_level_[level];
        else ++provisional_by_level_[level];
    }
    node.data_stamp = next_data_stamp_++;
    node.mesh_dirty = true;
    if (!node.data.chunk) return had_masks;
    return !had_masks || node.data.boundary_air.valid_faces != previous_masks.valid_faces
        || node.data.boundary_air.words != previous_masks.words;
}

void LFCGenerationService::ClearNodeData(Node& node) {
    if (!node.data.chunk) return;
    const uint8_t level = node.key.level;
    if (node.final_data) --final_by_level_[level];
    else --provisional_by_level_[level];
    --retained_nodes_;
    node.data = {};
    node.final_data = false;
    node.mesh = {};
    node.mesh_data_stamp = 0;
    node.mesh_final = false;
    node.contact_masks.reset();
    node.contact_truth = 0;
    node.contact_dirty = 0;
}

void LFCGenerationService::DirtyMesh(LodNodeKey key, uint8_t directions) {
    const auto it = nodes_.find(key);
    if (it == nodes_.end()) return;
    Node& node = it->second;
    if (!WantsMesh(node) || !node.data.chunk) return;
    node.contact_dirty |= directions;
    MarkDirty(node);
}

void LFCGenerationService::DirtyMeshNeighbours(LodNodeKey key) {
    for (uint32_t direction = 0; direction < 6; ++direction) {
        if (!HasMeshNeighborDirection(key, direction)) continue;
        // The neighbour's direction back to `key`.
        DirtyMesh(GetNeighborKey(key, direction),
                  static_cast<uint8_t>(1u << kOppositeDirection[direction]));
    }
}

void LFCGenerationService::Plan(Node& node) {
    if (closing_) return;
    // A node asked for again is planned at once, whatever its place in the
    // deferred buckets.
    if (node.deferred != 0 && (node.requested || node.seeded || node.mesh_users > 0)) {
        WakeDeferred(node);
    }
    node.shadowed = node.requested && IsShadowedByExact(node);
    const bool wants_coverage = node.seeded || node.mesh_users > 0
        || (node.requested && !node.shadowed);
    // A provisional leaf costs as much as an exact one, so level 0 is always
    // produced for real.
    const bool can_provision = node.key.level > 0 && config_.provisional_generator
        && *config_.provisional_generator;
    const bool request_final = RequestsFinal(node);
    // A raster request earns final data within a distance of the camera only.
    // A subtree that started is finished while the request stands: a reduced
    // node is archived, the leaves it reduces from are not.
    const bool needs_final = node.parent_needs
        || (node.key.level == 0 && wants_coverage)
        || request_final
        || (node.expanded && node.requested && !node.shadowed
            && node.key.level <= config_.max_final_level)
        || (node.mesh_users > 0 && !can_provision);
    const bool final = IsFinal(node);
    // A queued mesh would be built only to be refused by Publish.
    if (node.shadowed) node.queued &= ~UnitBit(Unit::kMesh);

    // A request the camera distance gates is planned again when the camera
    // moves the node across the distance (RefreshKeys).
    const bool distance_gated = !final && node.requested && !node.shadowed
        && node.key.level > 0 && node.key.level <= config_.max_final_level
        && (node.request.reason_mask.flags
            & static_cast<uint32_t>(mi::GigaVoxelLFCRequestReasonFlagBits::kRT)) == 0;
    if (distance_gated != node.distance_gated) {
        node.distance_gated = distance_gated;
        if (distance_gated) distance_gated_.insert(node.key);
        else distance_gated_.erase(node.key);
    }
    node.final_earned = request_final;

    if (!final) {
        // The archive may already hold this node: requested nodes from an
        // earlier session, and nodes this session reduced and later dropped.
        // Asking costs one read; expanding costs the whole subtree. So ask
        // first and expand only after the miss.
        if (node.key.level > 0 && !node.load_tried
            && ((node.requested && !node.shadowed) || known_final_.contains(node.key))) {
            Queue(node, Unit::kLoad);
        } else if (needs_final) {
            if (node.key.level == 0) {
                if (config_.chunk_generator) Queue(node, Unit::kChunk);
            } else if (node.expanded && node.missing_children == 0) {
                Queue(node, Unit::kReduce);
            } else {
                Queue(node, Unit::kExpand);
            }
        }
        // Coverage while final data is on its way, or instead of it for
        // nodes this session does not expand.
        if (wants_coverage && !node.data.chunk && can_provision) Queue(node, Unit::kProvisional);
    }

    if (WantsMesh(node) && node.data.chunk) {
        // The node became drawable, or the renderer lost the payload, while
        // its mesh was already current. No unit produces anything then, so
        // the mesh is sent from here.
        if (node.mesh_data_stamp == node.data_stamp) Publish(node);
        if (EnsureMeshMasks(node)) {
            PlanMesh(node);
        } else if (!node.task) {
            // A direction still lacks any source. The source's data arriving
            // flags the direction again.
            node.contact_dirty = 0;
        }
    }

    if (node.requested || node.seeded || node.parent_needs || node.mesh_users > 0) {
        node.retiring = false;
        return;
    }
    Retire(node);
}

StreamKey LFCGenerationService::UnitBias(const Node& node, Unit unit) {
    // Coverage: provisional data always (cheap), any data of a node pinned as
    // a neighbour's mask source (a mesh waits on it), and whatever produces
    // the first publishable state of a node the renderer asked for. Expanding
    // a node schedules its children, which are not what gets drawn.
    const bool coverage = unit != Unit::kExpand
        && (unit == Unit::kProvisional || node.mesh_users > 0
            || ((node.requested || node.seeded) && node.uploaded_data_stamp == 0));
    return coverage ? kCoverageKeyBase : kRefinementKeyBase;
}

void LFCGenerationService::Queue(Node& node, Unit unit) {
    const uint8_t bit = UnitBit(unit);
    if (closing_ || (node.deferred & bit) != 0 || (node.queued & bit) != 0) return;
    // One running task per node. The units it would need next are planned
    // again when its result arrives.
    if (node.task) return;
    const StreamKey bias = UnitBias(node, unit);
    // Keys come from the queue's camera, the one its entries were keyed with.
    const StreamKey key = MakeStreamKey(queue_.GetCamera(), node.extent) + bias;
    const uint32_t bucket = DeferredBucket(key, bias);
    // The queue keeps the nearest units, deferred ones included. A full queue
    // hands the place of its farthest unit to a nearer newcomer. With room to
    // spare, a unit still waits when a deferred one is nearer: expansion
    // discovers units in bursts, and staging those first would keep requested
    // nodes and mask sources at the back for as long as near work arrives.
    if (queue_.size() >= config_.max_staged_units) {
        StreamWorkQueue<UnitRef>::Entry farthest;
        if (queue_.FarthestKey() > key && queue_.PopFarthest(farthest)) {
            const auto it = nodes_.find(farthest.item.key);
            if (it != nodes_.end()) {
                it->second.queued &= ~UnitBit(farthest.item.unit);
                Defer(it->second, farthest.item.unit,
                      DeferredBucket(farthest.key, farthest.item.bias));
            }
        } else {
            Defer(node, unit, bucket);
            return;
        }
    } else if (deferred_bucket_mask_ != 0
               && bucket > static_cast<uint32_t>(std::countr_zero(deferred_bucket_mask_))) {
        Defer(node, unit, bucket);
        return;
    }
    node.queued |= bit;
    queue_.Push(UnitRef {node.key, unit, bias}, node.extent, bias);
}

uint32_t LFCGenerationService::DeferredBucket(StreamKey key, StreamKey bias) {
    const uint32_t class_base = bias == kCoverageKeyBase ? 0u : kDeferredBucketsPerClass;
    // One band spans 1/8 octave of distance, about 9%.
    return class_base + static_cast<uint32_t>(
        std::min<StreamKey>((key - bias) >> 7, kDeferredBucketsPerClass - 1));
}

void LFCGenerationService::Defer(Node& node, Unit unit, uint32_t bucket) {
    if (node.deferred == 0) ++deferred_count_;
    node.deferred |= UnitBit(unit);
    deferred_buckets_[bucket].push_back(node.key);
    deferred_bucket_mask_ |= uint64_t {1} << bucket;
}

void LFCGenerationService::WakeDeferred(Node& node) {
    if (node.deferred == 0) return;
    node.deferred = 0;
    --deferred_count_;
}

void LFCGenerationService::RebandDeferred() {
    if (deferred_bucket_mask_ == 0) return;
    // Buckets are emptied first: a node deferred for several units sits in
    // several of them, and its units are then read once, from the node.
    reband_scratch_.clear();
    for (auto& bucket : deferred_buckets_) {
        for (const LodNodeKey key : bucket) {
            const auto it = nodes_.find(key);
            if (it == nodes_.end() || it->second.deferred == 0) continue;
            reband_scratch_.emplace_back(key, it->second.deferred);
            it->second.deferred = 0;
        }
        bucket.clear();
    }
    deferred_bucket_mask_ = 0;
    deferred_count_ = 0;
    for (const auto& [key, units] : reband_scratch_) {
        Node& node = nodes_.find(key)->second;
        for (uint32_t unit = 0; unit < static_cast<uint32_t>(Unit::kCount); ++unit) {
            if ((units & UnitBit(static_cast<Unit>(unit))) == 0) continue;
            const StreamKey bias = UnitBias(node, static_cast<Unit>(unit));
            const StreamKey key_with_bias = MakeStreamKey(queue_.GetCamera(), node.extent) + bias;
            Defer(node, static_cast<Unit>(unit), DeferredBucket(key_with_bias, bias));
        }
    }
}

void LFCGenerationService::RefillStaged() {
    if (deferred_bucket_mask_ == 0) return;
    // Room goes to the nearest deferred units. They are planned on the next
    // tick, when they compete for the room admission frees here.
    size_t count = config_.max_staged_units > queue_.size()
        ? config_.max_staged_units - queue_.size() : 0;
    while (count > 0 && deferred_bucket_mask_ != 0) {
        const uint32_t bucket = std::countr_zero(deferred_bucket_mask_);
        auto& pending = deferred_buckets_[bucket];
        const LodNodeKey key = pending.front();
        pending.pop_front();
        if (pending.empty()) deferred_bucket_mask_ &= ~(uint64_t {1} << bucket);
        const auto it = nodes_.find(key);
        // Entries of a node woken through another of its buckets.
        if (it == nodes_.end() || it->second.deferred == 0) continue;
        WakeDeferred(it->second);
        MarkDirty(it->second);
        --count;
    }
}

void LFCGenerationService::Expand(Node& node) {
    node.expanded = true;
    node.missing_children = 0;
    ForEachChild(node.key, [&](LodNodeKey child_key) {
        Node& child = Materialize(child_key);
        child.parent_needs = true;
        child.required_revision = std::max(child.required_revision, node.required_revision);
        child.counted_missing = !IsFinal(child);
        if (child.counted_missing) ++node.missing_children;
        Plan(child);
    });
    // Every child was final already, a subtree released and taken up again
    // within the retire grace: no completion will plan the reduction.
    if (node.missing_children == 0) MarkDirty(node);
}

bool LFCGenerationService::FaceChildrenFinal(LodNodeKey region, uint32_t face) const {
    if (region.level == 0) return false;
    bool complete = true;
    ForEachFaceChild(region, face, [&](LodNodeKey child_key) {
        const auto it = nodes_.find(child_key);
        if (it == nodes_.end() || !it->second.final_data) complete = false;
    });
    return complete;
}

// Ground truth first, and among its kinds the cheapest to read. The
// neighbour's provisional data stands in only where no ground truth exists.
// A partial set of children is no source either: a mesh built against it
// would have to be rebuilt for each child that joins the face.
LFCGenerationService::Contact LFCGenerationService::DescribeContact(
    const Node& node, uint32_t direction, bool* pending) const {
    const LodNodeKey region = GetNeighborKey(node.key, direction);
    const auto neighbour = nodes_.find(region);
    if (neighbour != nodes_.end() && neighbour->second.final_data) {
        if (pending) *pending = false;
        return Contact::kNeighbour;
    }
    if (pending) {
        // Final data comes for a node that a request or a parent still needs.
        const Node* source = neighbour == nodes_.end() ? nullptr : &neighbour->second;
        *pending = source != nullptr
            && (source->parent_needs || RequestsFinal(*source));
    }
    if (FaceChildrenFinal(region, direction)) return Contact::kChildren;
    if (HasReadyExactFaceCoverage(region, direction)) return Contact::kExact;
    if (neighbour != nodes_.end() && neighbour->second.data.chunk) return Contact::kProvisional;
    return Contact::kNone;
}

bool LFCGenerationService::FinalContactsReady(const Node& node) const {
    for (uint32_t direction = 0; direction < 6; ++direction) {
        if (!HasMeshNeighborDirection(node.key, direction)) continue;
        bool pending = false;
        if (!IsGroundTruth(DescribeContact(node, direction, &pending)) && pending) return false;
    }
    return true;
}

bool LFCGenerationService::OwnFinalPending(const Node& node) const {
    return !node.final_data && (node.parent_needs || RequestsFinal(node));
}

bool LFCGenerationService::ReadContact(
    const Node& node, uint32_t direction, Contact contact, LodBoundaryAirMask& out) const {
    const LodNodeKey region = GetNeighborKey(node.key, direction);
    switch (contact) {
        case Contact::kNeighbour:
        case Contact::kProvisional:
            out = nodes_.find(region)->second.data.boundary_air;
            return true;
        case Contact::kChildren: {
            std::array<LodNodeData, 4> children;
            size_t count = 0;
            ForEachFaceChild(region, direction, [&](LodNodeKey child_key) {
                children[count++] = nodes_.find(child_key)->second.data;
            });
            out = LodSimplifier::FoldFace(
                region, static_cast<BlockFace>(direction), std::span(children).first(count));
            return true;
        }
        default:
            // Exact chunks are folded block by block, which is work for a task.
            return false;
    }
}

bool LFCGenerationService::MasksReady(const Node& node) const {
    for (uint32_t direction = 0; direction < 6; ++direction) {
        if (HasMeshNeighborDirection(node.key, direction)
            && DescribeContact(node, direction) == Contact::kNone) return false;
    }
    return true;
}

bool LFCGenerationService::EnsureMeshMasks(Node& node) {
    bool ready = true;
    for (uint32_t direction = 0; direction < 6; ++direction) {
        if (!HasMeshNeighborDirection(node.key, direction)) continue;
        if (DescribeContact(node, direction) != Contact::kNone) continue;
        ready = false;
        const uint8_t bit = static_cast<uint8_t>(1u << direction);
        if ((node.mesh_pins & bit) != 0) continue;
        // Nothing can supply this direction yet. Ask the neighbouring node for
        // any data: a provisional node carries a mask consistent with what
        // the renderer shows for it meanwhile.
        node.mesh_pins |= bit;
        Node& source = Materialize(GetNeighborKey(node.key, direction));
        ++source.mesh_users;
        Plan(source);
    }
    return ready;
}

// Examines the flagged directions (bit per direction) against the masks the
// current mesh was built with. True when one of them reads a different mask
// now. Directions that since read a worse source are left as they are: the
// remembered mask is the better one.
bool LFCGenerationService::ContactsChanged(Node& node, uint8_t flagged) {
    if (flagged == 0 || !node.contact_masks) return false;
    LodBoundaryAirMask mask;
    for (uint32_t direction = 0; direction < 6; ++direction) {
        const uint8_t bit = static_cast<uint8_t>(1u << direction);
        if ((flagged & bit) == 0) continue;
        const Contact contact = DescribeContact(node, direction);
        const BlockFace face = static_cast<BlockFace>(direction);
        const bool was_valid = node.contact_masks->IsFaceValid(face);
        if (contact == Contact::kNone) {
            // The source left. The remembered mask still describes the
            // neighbour's data, which did not change.
            continue;
        }
        // A direction that since reads a worse source keeps the better mask
        // its mesh was built with.
        if (was_valid && !IsGroundTruth(contact) && (node.contact_truth & bit) != 0) continue;
        if (!was_valid) return true;
        if (!ReadContact(node, direction, contact, mask)) return true;
        if (!SameFaceWords(mask, *node.contact_masks, face)) return true;
    }
    return false;
}

// When a mesh is built. The flags are consumed here: a mesh that has to wait
// is planned again by the event that ends the wait.
//
// A node whose data changed needs a mesh for it. With provisional data, or
// with final data while nothing of the node is published, that is the mesh
// of the moment, built from whatever contacts exist. Otherwise a node with
// final data waits until every direction reads ground truth or has no final
// data coming: the final mesh is built once, and a neighbour's later switch
// from provisional to final data does not rebuild it.
//
// Without a change of the node's data, a mesh is rebuilt only when a flagged
// direction reads a mask different from the remembered one. The provisional
// mesh of a node that is still to get final data is left alone; the final
// mesh replaces it.
void LFCGenerationService::PlanMesh(Node& node) {
    // Planned again when the running task reports.
    if (node.task) return;
    const uint8_t flagged = node.contact_dirty;
    node.contact_dirty = 0;
    if (node.mesh_data_stamp != node.data_stamp) {
        if (OwnFinalPending(node) || !IsFinal(node) || FinalContactsReady(node)
            || node.uploaded_data_stamp == 0) {
            Queue(node, Unit::kMesh);
        }
        return;
    }
    if (flagged == 0) return;
    if (!IsFinal(node)) {
        if (!OwnFinalPending(node) && ContactsChanged(node, flagged)) Queue(node, Unit::kMesh);
        return;
    }
    if (!node.mesh_final) {
        if (FinalContactsReady(node)) Queue(node, Unit::kMesh);
        return;
    }
    if (ContactsChanged(node, flagged)) Queue(node, Unit::kMesh);
}

void LFCGenerationService::ReleaseMeshPins(Node& node) {
    for (uint32_t direction = 0; direction < 6; ++direction) {
        const uint8_t bit = static_cast<uint8_t>(1u << direction);
        if ((node.mesh_pins & bit) == 0) continue;
        const auto it = nodes_.find(GetNeighborKey(node.key, direction));
        if (it != nodes_.end()) {
            if (it->second.mesh_users > 0) --it->second.mesh_users;
            MarkDirty(it->second);
        }
    }
    node.mesh_pins = 0;
}

void LFCGenerationService::ReleaseChildren(Node& node) {
    node.expanded = false;
    node.missing_children = 0;
    ForEachChild(node.key, [&](LodNodeKey child_key) {
        const auto it = nodes_.find(child_key);
        if (it == nodes_.end()) return;
        it->second.parent_needs = false;
        it->second.counted_missing = false;
        MarkDirty(it->second);
        // No final data comes for this child any more. A neighbour that
        // waited for it can build its final mesh now.
        if (!it->second.final_data) DirtyMeshNeighbours(child_key);
    });
}

void LFCGenerationService::Retire(Node& node) {
    ReleaseMeshPins(node);
    if (node.expanded) ReleaseChildren(node);
    node.queued = 0;  // the queued entries go stale and are skipped on admission
    if (node.retiring) return;
    node.retiring = true;
    node.retire_tick = tick_index_;
    retiring_.push_back(node.key);
}

void LFCGenerationService::Drop(NodeTableIterator it) {
    ClearNodeData(it->second);
    if (it->second.requested) --requested_by_level_[it->second.key.level];
    if (it->second.distance_gated) distance_gated_.erase(it->first);
    nodes_.erase(it);
}

void LFCGenerationService::ExpireRetiring() {
    // Dropping a node frees its chunk and mesh. A subtree retiring at once is
    // tens of thousands of nodes, so the work is spread over a few ticks.
    constexpr auto kDropTimeBudget = std::chrono::milliseconds(2);
    const auto deadline = std::chrono::steady_clock::now() + kDropTimeBudget;
    for (size_t dropped = 0; !retiring_.empty();) {
        if (dropped >= 16 && (dropped & 31u) == 0u
            && std::chrono::steady_clock::now() >= deadline) {
            break;
        }
        const LodNodeKey key = retiring_.front();
        retiring_.pop_front();
        const auto it = nodes_.find(key);
        if (it == nodes_.end() || !it->second.retiring) continue;
        if (tick_index_ - it->second.retire_tick < config_.retire_grace_ticks) {
            // Entries are roughly FIFO. Put a too-young node back and stop;
            // its turn comes again on a later tick.
            retiring_.push_front(key);
            break;
        }
        Drop(it);
        ++dropped;
    }
}

// =============================================================================
// Completion paths
// =============================================================================

void LFCGenerationService::InstallFinal(Node& node, LodNodeData data) {
    data.key = node.key;
    const uint64_t revision = data.source_revision;
    if (revision < node.required_revision
        || (node.data.chunk && revision < node.data.source_revision)) {
        MI_WARN("[lfc-rev] install-regress L{} ({},{},{}) data={} required={} current={}",
                node.key.level, node.key.base_leaf_coord.x, node.key.base_leaf_coord.y,
                node.key.base_leaf_coord.z, revision, node.required_revision,
                node.data.chunk ? node.data.source_revision : 0);
    }
    if (known_final_.size() < kMaxKnownFinal) known_final_[node.key] = revision;
    // Whatever was queued for the missing data is moot now.
    node.queued = 0;
    const bool masks_changed = SetNodeData(node, std::move(data));
    if (node.requested) {
        if (node.final_wait_start_ns != 0) {
            ProfilingLevelTimer(node.key.level, "lfc.final_latency",
                                ProfilingNowNs() - node.final_wait_start_ns);
            node.final_wait_start_ns = 0;
        }
        ProfilingLevelIncrement(node.key.level, "lfc.requested_final");
    }
    OnDataChanged(node, masks_changed);
    // The parent is final now; its children's data is folded into it.
    if (node.key.level > 0 && node.expanded) ReleaseChildren(node);
    MarkDirty(node);
}

void LFCGenerationService::OnDataChanged(Node& node, bool masks_changed) {
    // Only a final child satisfies a parent's dependency.
    if (node.final_data && node.counted_missing && node.key.level < config_.root_level) {
        const auto parent = nodes_.find(LodHierarchy::GetParentKey(node.key));
        if (parent != nodes_.end() && parent->second.expanded) {
            parent->second.missing_children = parent->second.missing_children > 0
                ? static_cast<uint8_t>(parent->second.missing_children - 1) : 0;
            node.counted_missing = false;
            MarkDirty(parent->second);
        }
    }

    // Same-level neighbours read this node. Their plan compares the contact
    // with the mask their meshes were built with, and sees whether final data
    // this node was expected to produce has arrived.
    DirtyMeshNeighbours(node.key);
    if (!masks_changed) return;

    // One level up, the parent's neighbours may read this node among the
    // children on a side of the parent, unless the parent is final and they
    // read the parent instead.
    const uint8_t parent_level = static_cast<uint8_t>(node.key.level + 1);
    if (parent_level > config_.root_level || parent_level > kLodMaxLevel) return;
    const LodNodeKey parent_key = LodHierarchy::GetParentKey(node.key);
    const auto parent = nodes_.find(parent_key);
    if (parent == nodes_.end() || parent->second.final_data) return;
    const int32_t step = static_cast<int32_t>(LodHierarchy::GetLevelScale(node.key.level));
    for (uint32_t axis = 0; axis < 3; ++axis) {
        if (axis == 1 && node.key.level >= kLodFullHeightLevel) break;
        const int32_t child_at = axis == 0 ? node.key.base_leaf_coord.x
                              : axis == 1 ? node.key.base_leaf_coord.y
                                          : node.key.base_leaf_coord.z;
        const int32_t parent_at = axis == 0 ? parent_key.base_leaf_coord.x
                                : axis == 1 ? parent_key.base_leaf_coord.y
                                            : parent_key.base_leaf_coord.z;
        // Face index 2*axis is the parent's positive face, 2*axis+1 its negative one.
        const uint32_t face = 2 * axis + ((child_at - parent_at) / step == 0 ? 1u : 0u);
        if (!HasMeshNeighborDirection(parent_key, face)) continue;
        const uint32_t reader_direction = kOppositeDirection[face];
        DirtyMesh(GetNeighborKey(parent_key, reader_direction),
                  static_cast<uint8_t>(1u << reader_direction));
    }
}

// The node across `face` of `region` meshes against that face: flag its
// contact in that direction. A partially covered face is no exact source;
// the mesher falls back to the neighbouring LOD node for it.
void LFCGenerationService::MarkFaceCoverageDirty(LodNodeKey region, uint32_t face) {
    if (!HasMeshNeighborDirection(region, face)) return;
    const LodNodeKey reader = GetNeighborKey(region, kOppositeDirection[face]);
    const auto it = nodes_.find(reader);
    if (it == nodes_.end()) return;
    Node& node = it->second;
    if (!WantsMesh(node) || !node.data.chunk) return;
    node.contact_dirty |= static_cast<uint8_t>(1u << kOppositeDirection[face]);
    // Exact chunks arrive in bursts. One plan examines the whole burst.
    if (node.coverage_dirty) return;
    node.coverage_dirty = true;
    coverage_dirty_.push_back(reader);
}

void LFCGenerationService::FlushCoverageDirty() {
    if (tick_index_ % kCoverageFlushIntervalTicks != 0) return;
    for (const auto key : coverage_dirty_) {
        const auto it = nodes_.find(key);
        if (it == nodes_.end()) continue;
        it->second.coverage_dirty = false;
        if (WantsMesh(it->second) && it->second.data.chunk) MarkDirty(it->second);
    }
    coverage_dirty_.clear();
}

// =============================================================================
// Exact coverage
// =============================================================================

void LFCGenerationService::NotifyExactInstall(ChunkCoord coord, const mi::TRef<ChunkData>& chunk) {
    if (!initialized_ || !chunk) return;
    exact_pending_installs_.emplace_back(coord, ExactRecord {chunk.Raw(), chunk->GetContentVersion()});
}

void LFCGenerationService::NotifyExactUnload(const ChunkCoord& coord) {
    if (!initialized_) return;
    exact_pending_removals_.push_back(coord);
}

// Every region up to `max_level` that contains the chunk, with each face of
// it the chunk lies on.
template<typename Fn>
void ForEachExactChunkFace(ChunkCoord coord, uint8_t max_level, Fn&& fn) {
    for (uint8_t level = 0; level <= max_level; ++level) {
        const LodNodeKey region = ExactRegionOf(coord, level);
        const glm::ivec3 size = RegionChunkSize(level);
        for (uint32_t axis = 0; axis < 3; ++axis) {
            if (axis == 1 && level >= kLodFullHeightLevel) break;
            const int32_t value = axis == 0 ? coord.x : axis == 1 ? coord.y : coord.z;
            const int32_t base = axis == 0 ? region.base_leaf_coord.x
                                : axis == 1 ? region.base_leaf_coord.y
                                            : region.base_leaf_coord.z;
            const int32_t span = axis == 0 ? size.x : axis == 1 ? size.y : size.z;
            // Side 1 is the region's negative face, side 0 its positive one.
            if (value == base) fn(region, 2 * axis + 1);
            if (value == base + span - 1) fn(region, 2 * axis);
        }
    }
}

void LFCGenerationService::RefreshExactCoverage() {
    auto forget_masks = [this](const ChunkCoord& coord) {
        std::lock_guard lock(exact_face_cache_->mutex);
        exact_face_cache_->entries.erase(coord);
    };
    for (const auto& coord : exact_pending_removals_) {
        if (installed_.erase(coord) == 0) continue;
        UpdateExactCoverage(coord, -1);
        forget_masks(coord);
        exact_save_records_.erase(coord);
        exact_archived_revisions_.erase(coord);
        exact_edit_revisions_.erase(coord);
        // An L0 node shadowed by this chunk may have to stand in for it now.
        if (const auto leaf = nodes_.find(LodNodeKey {coord, 0}); leaf != nodes_.end()) {
            MarkDirty(leaf->second);
        }
    }
    exact_pending_removals_.clear();
    for (const auto& [coord, record] : exact_pending_installs_) {
        // Gone, or replaced by a newer object, since the notification.
        if (registry_->Find(coord) != record.chunk) continue;
        const auto [it, inserted] = installed_.try_emplace(coord, record);
        if (inserted) {
            UpdateExactCoverage(coord, +1);
        } else if (it->second.chunk != record.chunk || it->second.version != record.version) {
            // An edited chunk: the gameplay thread changed it in place. Its
            // masks are brought up to date on the spot, so that a unit in
            // flight reads the new content and not air. The contact of every
            // direction whose face it lies on is examined again; a mesh is
            // rebuilt only if the fold of the face differs from the one it
            // was built with.
            //
            // TODO(block update): this branch covers meshes that read the
            // chunk as exact coverage. The chunk's own L0 node still holds the
            // copy it took at launch, and every final node of a higher level
            // that contains the chunk still holds the data folded from that L0
            // node (a reduction releases the children). Both, and their
            // archived LOD records, need to be re-reduced or invalidated when
            // the edit arrives.
            it->second = record;
            RefreshExactChunkMasks(coord);
            ForEachExactChunkFace(coord, config_.root_level, [this](LodNodeKey region, uint32_t face) {
                MarkFaceCoverageDirty(region, face);
            });
        } else {
            continue;
        }
    }
    exact_pending_installs_.clear();
}

// The six face masks of a resident exact chunk, as they are now.
void LFCGenerationService::RefreshExactChunkMasks(const ChunkCoord& coord) {
    const ChunkData* chunk = registry_->Find(coord);
    if (!chunk) return;
    LodBoundaryAirMask mask;
    for (uint32_t face = 0; face < 6; ++face) {
        mask.SetFaceFromChunk(static_cast<BlockFace>(face), *chunk);
    }
    std::lock_guard lock(exact_face_cache_->mutex);
    exact_face_cache_->entries[coord] = mask;
}

// A tick computes at most this many exact face masks. One is one to five
// microseconds on the gameplay thread, and they come in bursts when the
// camera moves.
constexpr uint32_t kFaceMaskBudget = 256;

bool LFCGenerationService::EnsureExactFaceMasks(LodNodeKey region, uint32_t direction) {
    const BlockFace face = static_cast<BlockFace>(direction);
    bool ready = true;
    ForEachExactFaceChunk(region, direction, [&](const ChunkCoord& coord) {
        if (!ready) return;
        {
            std::lock_guard lock(exact_face_cache_->mutex);
            const auto it = exact_face_cache_->entries.find(coord);
            if (it != exact_face_cache_->entries.end() && it->second.IsFaceValid(face)) return;
        }
        const ChunkData* chunk = registry_->Find(coord);
        // Without the chunk there is no mask, and the fold does not guess:
        // the unit waits until the chunk is there.
        if (!chunk) {
            ready = false;
            return;
        }
        if (face_masks_this_tick_ >= kFaceMaskBudget) {
            ready = false;
            return;
        }
        LodBoundaryAirMask mask;
        mask.SetFaceFromChunk(face, *chunk);
        ++face_masks_this_tick_;
        ProfilingIncrement("lfc.exact_masks.computed", 1);
        std::lock_guard lock(exact_face_cache_->mutex);
        LodBoundaryAirMask& entry = exact_face_cache_->entries[coord];
        const uint32_t offset = LodBoundaryAirMask::GetFaceWordOffset(face);
        for (uint32_t word = 0; word < LodBoundaryAirMask::GetFaceWordCount(face); ++word) {
            entry.words[offset + word] = mask.words[offset + word];
        }
        entry.valid_faces |= mask.valid_faces;
    });
    return ready;
}

bool LFCGenerationService::EnsureContactMasks(LodNodeKey key,
                                              const std::array<Contact, 6>& contacts) {
    auto scope = ProfilingScope("lfc.exact_masks");
    for (uint32_t direction = 0; direction < 6; ++direction) {
        if (contacts[direction] != Contact::kExact) continue;
        if (!EnsureExactFaceMasks(GetNeighborKey(key, direction), direction)) return false;
    }
    return true;
}

void LFCGenerationService::UpdateExactCoverage(const ChunkCoord& coord, int delta) {
    ForEachExactChunkFace(coord, config_.root_level, [&](LodNodeKey region, uint32_t face) {
        auto [it, inserted] = exact_face_counts_.try_emplace(region);
        auto& faces = it->second;
        if (inserted) faces.fill(0);
        const bool was_complete = faces[face] >= ExactFaceChunkCount(region.level, face);
        faces[face] = UpdateFaceCount(faces[face], delta);
        if (was_complete != (faces[face] >= ExactFaceChunkCount(region.level, face))) {
            MarkFaceCoverageDirty(region, face);
        }
        if (delta < 0 && std::all_of(faces.begin(), faces.end(), [](uint32_t count) {
                return count == 0;
            })) {
            exact_face_counts_.erase(it);
        }
    });
}

bool LFCGenerationService::HasReadyExactFaceCoverage(LodNodeKey region, uint32_t direction) const {
    const auto it = exact_face_counts_.find(region);
    return it != exact_face_counts_.end()
        && it->second[direction] >= ExactFaceChunkCount(region.level, direction);
}

// =============================================================================
// Requests and seeds
// =============================================================================

// The renderer can only request nodes it knows. Roots around the camera are
// seeded so its LOD tree always has a top to descend from.
void LFCGenerationService::UpdateSeeds(const glm::vec3& camera) {
    const uint8_t level = config_.root_level;
    const int32_t scale = static_cast<int32_t>(LodHierarchy::GetLevelScale(level));
    const ChunkCoord camera_chunk = BlockWorldToChunkCoord(glm::ivec3(glm::floor(camera)));
    const int32_t base_x = FloorDiv(camera_chunk.x, scale) * scale;
    const int32_t base_y = level >= kLodFullHeightLevel
        ? 0 : FloorDiv(camera_chunk.y, scale) * scale;
    const int32_t base_z = FloorDiv(camera_chunk.z, scale) * scale;
    const int32_t min_y = level >= kLodFullHeightLevel ? 0 : -1;
    const int32_t max_y = level >= kLodFullHeightLevel ? 0 : 1;

    std::vector<LodNodeKey> keys;
    for (int32_t y = min_y; y <= max_y; ++y) {
        for (int32_t z = -config_.root_radius; z <= config_.root_radius; ++z) {
            for (int32_t x = -config_.root_radius; x <= config_.root_radius; ++x) {
                keys.push_back(LodNodeKey {{base_x + x * scale, base_y + y * scale,
                                           base_z + z * scale}, level});
            }
        }
    }

    for (const auto& previous : seed_keys_) {
        if (std::find(keys.begin(), keys.end(), previous) != keys.end()) continue;
        const auto it = nodes_.find(previous);
        if (it != nodes_.end()) {
            it->second.seeded = false;
            MarkDirty(it->second);
        }
    }
    seed_keys_.swap(keys);

    const bool refresh_registration = tick_index_ % kRootRegistrationIntervalTicks == 0;
    for (const auto& key : seed_keys_) {
        Node& node = Materialize(key);
        node.seeded = true;
        if (!node.watched) {
            node.watched = true;
            watched_.push_back(key);
        }
        MarkDirty(node);
        // Renderer registration lifetime is independent of MacroMC host data.
        // Refresh root topology without creating a new mesh revision; a root
        // whose payload the renderer lost requests it through the normal path.
        if (refresh_registration && node.data.chunk) {
            RegisterNode(node, !node.data.IsEmpty() || node.data.child_mask != 0);
        }
    }
}

void LFCGenerationService::MergeRequest(const GigaVoxelLFCRequestEnvelope& envelope) {
    if (envelope.shell != config_.shell) return;
    const LodNodeKey key = ToLodKey(envelope.request.key);
    if (key.level > config_.root_level) return;
    const bool active = envelope.request.reason_mask.flags != 0;
    if (!active && !nodes_.contains(key)) return;
    Node& node = Materialize(key);
    const auto& incoming = envelope.request;
    // A request repeated unchanged needs no plan. Planning is the cost
    // here: a sender that resubmits its whole request set every tick
    // would spend the plan budget on nodes that need nothing.
    if (node.requested == active
        && node.request.reason_mask.flags == incoming.reason_mask.flags
        && node.request.needs_payload == incoming.needs_payload
        && node.request.minimum_revision == incoming.minimum_revision) {
        return;
    }
    const bool needs_new_payload = incoming.needs_payload
        && (!node.request.needs_payload
            || node.request.minimum_revision != envelope.request.minimum_revision);
    node.request = envelope.request;
    SetRequested(node, active);
    node.required_revision = std::max({node.required_revision, node.request.minimum_revision,
                                       base_revision_});
    if (active && !IsFinal(node) && node.final_wait_start_ns == 0) {
        node.final_wait_start_ns = ProfilingNowNs();
    }
    if (!active) node.final_wait_start_ns = 0;
    if (needs_new_payload) {
        // The renderer lost the host payload. Forget what was sent so the
        // current mesh is re-sent; it does not need to be rebuilt.
        node.uploaded_data_stamp = 0;
    }
    MarkDirty(node);
}

// Refreshes the topology the renderer holds of a node whose payload it already
// has. A seed root without a mesh revision goes through here as well.
void LFCGenerationService::RegisterNode(Node& node, bool non_empty) {
    RegisterLFCNodeCmd cmd;
    cmd.shell = config_.shell;
    cmd.key = ToRendererKey(node.key);
    cmd.desc.child_mask = node.data.child_mask;
    cmd.desc.source_revision = node.data.source_revision;
    cmd.desc.source_fingerprint = node.data.source_fingerprint;
    cmd.desc.non_empty = non_empty;
    node.published_revision = std::max(node.published_revision, node.data.source_revision);
    pending_commands_.emplace_back(std::move(cmd));
}

bool LFCGenerationService::Publish(Node& node) {
    if (!WantsMesh(node)) return false;
    // Zero-reason and shadowed nodes keep their data. They become publication
    // candidates again when the renderer asks for them.
    if (!node.data.chunk || node.mesh_data_stamp != node.data_stamp) return false;
    if (node.data.source_revision < node.published_revision) {
        MI_WARN("[lfc-rev] publish-regress L{} ({},{},{}) data={} published={} required={}",
                node.key.level, node.key.base_leaf_coord.x, node.key.base_leaf_coord.y,
                node.key.base_leaf_coord.z, node.data.source_revision,
                node.published_revision, node.required_revision);
    }
    // A node shows its own faces, or what a mesh of one of its children shows.
    const bool non_empty = !node.mesh.IsEmpty() || node.data.child_mask != 0;
    if (node.uploaded_data_stamp == node.data_stamp) {
        // The renderer holds a mesh of this very data.
        if (node.uploaded_source_fingerprint == node.data.source_fingerprint
            && node.uploaded_child_mask == node.data.child_mask
            && node.uploaded_contact_fingerprint == node.mesh_contact_fingerprint) {
            return false;
        }
        if (node.uploaded_mesh_hash == node.mesh_hash) {
            // A remesh that changed nothing. Every re-upload makes the renderer
            // discard the node's in-flight transfer, so only the recorded
            // inputs move on. A child selection that moved is a topology
            // change alone: the renderer keeps the payload.
            node.uploaded_contact_fingerprint = node.mesh_contact_fingerprint;
            if (node.uploaded_child_mask != node.data.child_mask) {
                node.uploaded_child_mask = node.data.child_mask;
                RegisterNode(node, non_empty);
            }
            ProfilingLevelIncrement(node.key.level, "lfc.publish.skipped");
            return false;
        }
    }
    node.uploaded_data_stamp = node.data_stamp;
    node.uploaded_contact_fingerprint = node.mesh_contact_fingerprint;
    node.uploaded_source_fingerprint = node.data.source_fingerprint;
    node.uploaded_child_mask = node.data.child_mask;
    node.uploaded_mesh_hash = node.mesh_hash;
    UploadLFCHostCmd cmd;
    cmd.shell = config_.shell;
    cmd.key = ToRendererKey(node.key);
    cmd.desc.child_mask = node.data.child_mask;
    cmd.desc.source_revision = node.data.source_revision;
    cmd.desc.source_fingerprint = node.data.source_fingerprint;
    cmd.desc.non_empty = non_empty;
    cmd.mesh = node.mesh;
    node.published_revision = std::max(node.published_revision, node.data.source_revision);
    pending_commands_.emplace_back(std::move(cmd));
    ProfilingLevelIncrement(node.key.level, "lfc.publish");
    return true;
}

void LFCGenerationService::FlushCommands() {
    constexpr size_t kMaxCommandsPerTick = 256;
    for (size_t i = 0; i < kMaxCommandsPerTick; ++i) {
        if (pending_commands_.empty()) break;
        if (!command_queue_->Push(std::move(pending_commands_.front()))) break;
        pending_commands_.pop_front();
    }
}

// =============================================================================
// Archive
// =============================================================================

bool LFCGenerationService::RequestExactLoad(ChunkCoord coord, ShellCategory,
                                            mi::TaskPriority priority, uint64_t load_generation) {
    if (!initialized_ || closing_) return false;
    const LodNodeKey leaf_key {coord, 0};
    const auto leaf = nodes_.find(leaf_key);
    if (leaf != nodes_.end() && leaf->second.data.chunk) {
        // A leaf this service holds satisfies the load without a round trip.
        // The registry gets a copy: the chunk it installs is the gameplay
        // thread's to edit in place, which the leaf's data stays clear of.
        ProfilingIncrement("lfc.chunk.handed_over", 1);
        return registry_->CompleteExternalLoad(coord, load_generation, leaf->second.data.chunk->Clone());
    }
    if (leaf != nodes_.end() && leaf->second.task) {
        // The leaf is being produced. Hand it over when its result arrives.
        pending_external_loads_[coord] = load_generation;
        return true;
    }
    const uint64_t id = archive_->RequestExactLoad(coord, config_.identity);
    if (!id) return false;
    exact_loads_[id] = {coord, priority, load_generation};
    return true;
}

void LFCGenerationService::SaveExact(ChunkCoord coord, mi::TRef<ChunkData> chunk, uint64_t revision) {
    if (!initialized_ || !chunk) return;
    const uint64_t effective_revision = std::max(revision, config_.content_revision);
    const auto save_record = std::make_pair(static_cast<const ChunkData*>(chunk.Raw()),
                                            effective_revision);
    const auto previous = exact_save_records_.find(coord);
    if (previous != exact_save_records_.end() && previous->second == save_record) return;
    if (archive_exact_installs_.erase(coord) != 0) {
        // The chunk came from the archive in this very version.
        exact_save_records_[coord] = save_record;
        return;
    }
    LodNodeData node;
    node.key = {coord, 0};
    node.chunk = std::move(chunk);
    node.source_revision = std::max<uint64_t>(revision, 1);
    node.source_kind = LodSourceKind::kChunkDerived;
    QueueSave(std::move(node), true, effective_revision);
    exact_save_records_[coord] = save_record;
}

void LFCGenerationService::SaveExactEdit(ChunkCoord coord, const mi::TRef<ChunkData>& chunk) {
    if (!initialized_ || !chunk) return;
    uint64_t& revision = exact_edit_revisions_[coord];
    revision = std::max({revision, config_.content_revision, exact_archived_revisions_[coord]}) + 1;
    // SaveExact skips a chunk it installed from the archive in this version,
    // because the archive already holds it. After an edit it does not.
    archive_exact_installs_.erase(coord);
    SaveExact(coord, chunk, revision);
}

void LFCGenerationService::QueueSave(LodNodeData node, bool exact, uint64_t exact_revision) {
    if (!initialized_ || !node.chunk) return;
    if (exact) {
        const uint64_t id = archive_->RequestExactSave(node.key.base_leaf_coord,
            {std::max<uint64_t>(exact_revision, 1), config_.identity}, node.chunk);
        if (!id) pending_saves_.push_back({std::move(node), exact_revision, true});
        else inflight_saves_[id] = {std::move(node), exact_revision, true};
        return;
    }
    ArchiveLodMetadata metadata;
    metadata.source_revision = node.source_revision;
    metadata.source_fingerprint = node.source_fingerprint;
    metadata.identity = config_.identity;
    metadata.simplifier_version = kLodSimplifierVersion;
    // The selection of a save is the one its reduction or last mesh made. The
    // solid children ride in the high byte of the same column: a loaded node
    // selects again against the contacts of the session.
    metadata.child_mask = (node.child_mask & 0xFFu) | ((node.solid_child_mask & 0xFFu) << 8);
    metadata.boundary_air_valid_faces = node.boundary_air.valid_faces;
    metadata.boundary_air = node.boundary_air.words;
    metadata.source_kind = static_cast<uint8_t>(node.source_kind);
    const uint64_t id = archive_->RequestLodSave(ToArchiveKey(node.key), metadata, node.chunk);
    if (!id) pending_saves_.push_back({std::move(node), 0, false});
    else inflight_saves_[id] = {std::move(node), 0, false};
}

void LFCGenerationService::HarvestArchive() {
    archive_->Advance([this](ArchiveCompletion completion) {
        const auto save = inflight_saves_.find(completion.request_id);
        if (save != inflight_saves_.end()) {
            if (completion.status == ArchiveStatus::kOk
                || completion.status == ArchiveStatus::kStale) {
                inflight_saves_.erase(save);
            } else {
                MI_WARN("Archive save failed with status {}; retaining payload for retry.",
                        static_cast<int>(completion.status));
                pending_saves_.push_back(std::move(save->second));
                inflight_saves_.erase(save);
            }
            return;
        }
        if (completion.kind == ArchiveArtifactKind::kExact) {
            const auto it = exact_loads_.find(completion.request_id);
            if (it == exact_loads_.end()) return;
            const PendingExactLoad pending = it->second;
            exact_loads_.erase(it);
            if (closing_) return;
            if (completion.status == ArchiveStatus::kOk && completion.chunk) {
                ++exact_hits_;
                // A later edit of this chunk has to be saved above this revision.
                exact_archived_revisions_[pending.coord] = completion.exact_metadata.revision;
                archive_exact_installs_.insert(pending.coord);
                if (!registry_->CompleteExternalLoad(pending.coord, pending.load_generation,
                                                     std::move(completion.chunk))) {
                    archive_exact_installs_.erase(pending.coord);
                }
            } else {
                ++exact_misses_;
                // A record from another generator, registry or codec version
                // is an ordinary miss for this world, like an absent one.
                if (completion.status != ArchiveStatus::kNotFound
                    && completion.status != ArchiveStatus::kVersionMismatch) {
                    MI_WARN("Exact archive load failed at ({}, {}, {}): {}; regenerating.",
                            pending.coord.x, pending.coord.y, pending.coord.z,
                            static_cast<int>(completion.status));
                }
                registry_->ResumeGeneration(pending.coord, pending.load_generation, pending.priority);
            }
            return;
        }
        if (completion.kind != ArchiveArtifactKind::kLod) return;
        const auto load = lod_loads_.find(completion.request_id);
        if (load == lod_loads_.end()) return;
        const LodNodeKey key = load->second;
        lod_loads_.erase(load);
        --units_outstanding_;
        const auto node = nodes_.find(key);
        if (node == nodes_.end()) return;
        node->second.load_pending = false;
        if (closing_) return;
        const auto& metadata = completion.lod_metadata;
        if (completion.status == ArchiveStatus::kOk && completion.chunk
            && metadata.simplifier_version == kLodSimplifierVersion
            && metadata.boundary_air_valid_faces == 0x3Fu
            && metadata.source_kind == static_cast<uint8_t>(LodSourceKind::kChunkDerived)
            && metadata.source_revision >= node->second.required_revision) {
            ++lod_hits_;
            LodNodeData data;
            data.key = key;
            data.chunk = std::move(completion.chunk);
            data.child_mask = metadata.child_mask & 0xFFu;
            data.solid_child_mask = (metadata.child_mask >> 8) & 0xFFu;
            data.source_kind = static_cast<LodSourceKind>(metadata.source_kind);
            data.source_revision = metadata.source_revision;
            data.source_fingerprint = metadata.source_fingerprint;
            data.boundary_air.valid_faces = metadata.boundary_air_valid_faces;
            data.boundary_air.words = metadata.boundary_air;
            MI_WARN("[lfc-rev] archive-install L{} ({},{},{}) data={} required={}",
                    key.level, key.base_leaf_coord.x, key.base_leaf_coord.y,
                    key.base_leaf_coord.z, metadata.source_revision,
                    node->second.required_revision);
            InstallFinal(node->second, std::move(data));
        } else {
            // A readable record can still be stale for the requested content
            // revision or simplifier. That is an ordinary cache miss.
            if (completion.status != ArchiveStatus::kOk
                && completion.status != ArchiveStatus::kNotFound
                && completion.status != ArchiveStatus::kVersionMismatch) {
                MI_WARN("LOD archive load failed at level {} with status {}; regenerating.",
                        key.level, static_cast<int>(completion.status));
            }
            MarkDirty(node->second);
        }
    });
}

void LFCGenerationService::DispatchPending() {
    // Also used while closing, where the save backlog has to drain.
    while (!pending_saves_.empty()) {
        auto& item = pending_saves_.front();
        uint64_t id = 0;
        if (item.exact) {
            id = archive_->RequestExactSave(item.node.key.base_leaf_coord,
                {std::max<uint64_t>(item.exact_revision, 1), config_.identity}, item.node.chunk);
        } else {
            ArchiveLodMetadata metadata;
            metadata.source_revision = item.node.source_revision;
            metadata.source_fingerprint = item.node.source_fingerprint;
            metadata.identity = config_.identity;
            metadata.simplifier_version = kLodSimplifierVersion;
            metadata.child_mask = item.node.child_mask;
            metadata.boundary_air_valid_faces = item.node.boundary_air.valid_faces;
            metadata.boundary_air = item.node.boundary_air.words;
            metadata.source_kind = static_cast<uint8_t>(item.node.source_kind);
            id = archive_->RequestLodSave(ToArchiveKey(item.node.key), metadata, item.node.chunk);
        }
        if (!id) break;
        inflight_saves_[id] = std::move(item);
        pending_saves_.pop_front();
    }
}

// =============================================================================
// Units
// =============================================================================

// Runs `body` as one task at the priority of `key`. The body never checks the
// cancellation token itself: cancelling only happens at shutdown, where a
// task that already started simply completes and has its result discarded.
void LFCGenerationService::Fire(Node& node, StreamKey key, std::function<void()> body) {
    node.task = mi::TaskGraph::Get().CreateTask(std::move(body))
                    .SetPriority(StreamTaskPriority(key))
                    .Done(false);
    node.task_key = key;
    running_.push_back(node.key);
    node.task->Fire();
    ++units_outstanding_;
    // Every launch appends its node; finished tasks leave the list only when
    // it is compacted. Compacting at twice the outstanding budget keeps the
    // list short while the camera stands still, for one pass per few
    // thousand launches.
    if (running_.size() >= 2 * config_.max_outstanding_units) CompactRunning(nullptr);
}

// `resident_copy` is the leaf's copy of a resident exact chunk (see Admit);
// null generates the chunk. The task reads the copy, never the chunk itself.
void LFCGenerationService::LaunchChunk(Node& node, StreamKey key,
                                       mi::TRef<ChunkData> resident_copy) {
    node.queued &= ~UnitBit(Unit::kChunk);
    const LodNodeKey leaf_key = node.key;
    const uint64_t revision = node.required_revision;
    const auto* generator = config_.chunk_generator;
    const bool from_registry = resident_copy != nullptr;
    ProfilingLevelIncrement(0, "lfc.unit.launch");
    Fire(node, key, [leaf_key, revision, generator, source = std::move(resident_copy),
                     from_registry, results = work_results_]() mutable {
        char metric[64];
        auto scope = ProfilingLevelScope(0, "lod.job.total", metric, sizeof(metric));
        auto result = std::make_unique<WorkResult>();
        result->key = leaf_key;
        result->unit = Unit::kChunk;
        result->leaf_from_registry = from_registry;
        result->data.key = leaf_key;
        result->data.chunk = source ? std::move(source)
                                    : RunChunkGenerator(*generator, leaf_key.base_leaf_coord);
        result->data.source_kind = LodSourceKind::kChunkDerived;
        result->data.source_revision = revision;
        FinalizeLeaf(result->data);
        std::lock_guard lock(results->mutex);
        results->results.push_back(std::move(result));
    });
}

void LFCGenerationService::LaunchReduce(Node& node, StreamKey key) {
    std::vector<LodNodeData> children;
    children.reserve(kLodChildCount);
    ForEachChild(node.key, [&](LodNodeKey child_key) {
        const auto it = nodes_.find(child_key);
        if (it != nodes_.end() && IsFinal(it->second)) children.push_back(it->second.data);
    });
    if (children.size() != std::popcount(LodHierarchy::GetFullChildMask(node.key.level))) {
        // The bookkeeping said every child is final, yet one is gone. Let the
        // plan rebuild the dependency instead of reducing against a gap.
        node.queued &= ~UnitBit(Unit::kReduce);
        node.expanded = false;
        MarkDirty(node);
        return;
    }
    // Which children a mesh of the parent can show depends on the air across
    // its sides, so the reduction reads the contacts of the moment.
    std::array<Contact, 6> contacts {};
    std::array<std::vector<LodNodeData>, 6> sources;
    const uint8_t truth = GatherContacts(node, contacts, sources);
    if (!EnsureContactMasks(node.key, contacts)) {
        // The exact faces of a contact are read on this thread (see
        // EnsureExactFaceMasks). The unit waits for a tick with room.
        node.queued &= ~UnitBit(Unit::kReduce);
        MarkDirty(node);
        return;
    }
    node.queued &= ~UnitBit(Unit::kReduce);
    const LodNodeKey parent_key = node.key;
    ProfilingLevelIncrement(parent_key.level, "lfc.unit.launch");
    // The task owns the children's data: copying the entries takes a reference
    // each, so a child dropped meanwhile stays valid for the reduction.
    Fire(node, key, [parent_key, children = std::move(children), contacts, sources = std::move(sources), truth,
                     cache = exact_face_cache_, results = work_results_]() mutable {
        char metric[64];
        auto scope = ProfilingLevelScope(parent_key.level, "lod.reduce", metric, sizeof(metric));
        // Exact chunks taken over from the registry carry no masks yet.
        for (auto& child : children) {
            if (child.key.level == 0) EnsureBoundaryMasks(child);
        }
        auto result = std::make_unique<WorkResult>();
        result->key = parent_key;
        result->unit = Unit::kReduce;
        std::vector<LodNodeData> neighbours;
        std::optional<LodBoundaryAirMask> masks;
        {
            auto contact_scope = ProfilingScope("lod.reduce.contacts");
            // Before the parent is built: an exact chunk of a contact that
            // left since the launch ends the unit here, with nothing built.
            masks = BuildContactMasks(parent_key, contacts, sources, *cache, neighbours);
        }
        if (masks) {
            result->data = LodSimplifier::BuildParent(parent_key, children);
            result->data.child_mask = LodSimplifier::SelectMeshChildren(
                parent_key, result->data.child_mask, result->data.solid_child_mask,
                GroundTruthContacts(*masks, truth));
        } else {
            result->retry = true;
        }
        std::lock_guard lock(results->mutex);
        results->results.push_back(std::move(result));
    });
}

void LFCGenerationService::LaunchProvisional(Node& node, StreamKey key) {
    node.queued &= ~UnitBit(Unit::kProvisional);
    const LodNodeKey node_key = node.key;
    const uint64_t revision = node.required_revision;
    const auto* generator = config_.provisional_generator;
    ProfilingLevelIncrement(node_key.level, "lfc.unit.launch");
    Fire(node, key, [node_key, revision, generator, results = work_results_]() mutable {
        char metric[64];
        auto scope = ProfilingLevelScope(node_key.level, "lod.job.total", metric, sizeof(metric));
        auto result = std::make_unique<WorkResult>();
        result->key = node_key;
        result->unit = Unit::kProvisional;
        result->data.key = node_key;
        result->data.chunk = mi::Create<ChunkData>(node_key.base_leaf_coord);
        {
            auto generate_scope = ProfilingScope("chunk.provisional.generate");
            (*generator)(node_key, result->data.chunk.Raw());
        }
        {
            auto finalize_scope = ProfilingScope("chunk.provisional.finalize");
            for (uint32_t face = 0; face < 6; ++face) {
                result->data.boundary_air.SetFaceFromChunk(
                    static_cast<BlockFace>(face), *result->data.chunk);
            }
            // Provisional data has no per-child occupancy, so every geometric
            // child stays possibly non-empty.
            result->data.child_mask = LodHierarchy::GetFullChildMask(node_key.level);
            result->data.source_kind = LodSourceKind::kProvisional;
            result->data.source_revision = revision;
            result->data.source_fingerprint = ComputeChunkPayloadHash(
                EncodeChunk(*result->data.chunk));
        }
        std::lock_guard lock(results->mutex);
        results->results.push_back(std::move(result));
    });
}

// The contact of every direction a mesh of `node` touches. See the header.
uint8_t LFCGenerationService::GatherContacts(const Node& node, std::array<Contact, 6>& contacts,
                                             std::array<std::vector<LodNodeData>, 6>& sources) const {
    uint8_t truth = 0;
    for (uint32_t direction = 0; direction < 6; ++direction) {
        if (!HasMeshNeighborDirection(node.key, direction)) continue;
        const Contact contact = DescribeContact(node, direction);
        contacts[direction] = contact;
        if (IsGroundTruth(contact)) truth |= static_cast<uint8_t>(1u << direction);
        const LodNodeKey region = GetNeighborKey(node.key, direction);
        if (contact == Contact::kNeighbour || contact == Contact::kProvisional) {
            sources[direction].push_back(nodes_.find(region)->second.data);
        } else if (contact == Contact::kChildren) {
            ForEachFaceChild(region, direction, [&](LodNodeKey child_key) {
                sources[direction].push_back(nodes_.find(child_key)->second.data);
            });
        }
    }
    return truth;
}

std::optional<LodBoundaryAirMask> LFCGenerationService::BuildContactMasks(
    LodNodeKey node_key, const std::array<Contact, 6>& contacts,
    const std::array<std::vector<LodNodeData>, 6>& sources,
    ExactFaceCache& cache, std::vector<LodNodeData>& neighbours) {
    LodBoundaryAirMask masks;
    std::unordered_map<ChunkCoord, LodBoundaryAirMask, ChunkCoordHash> scratch;
    for (uint32_t direction = 0; direction < 6; ++direction) {
        if (contacts[direction] == Contact::kNone) continue;
        LodNodeData contact;
        contact.key = GetNeighborKey(node_key, direction);
        switch (contacts[direction]) {
            case Contact::kExact: {
                const auto face = BuildExactRegionFace(contact.key, direction, cache, scratch);
                if (!face) return std::nullopt;
                contact = std::move(*face);
                break;
            }
            case Contact::kChildren:
                contact.boundary_air = LodSimplifier::FoldFace(
                    contact.key, static_cast<BlockFace>(direction), sources[direction]);
                break;
            default:
                contact.boundary_air = sources[direction][0].boundary_air;
                break;
        }
        const BlockFace face = static_cast<BlockFace>(direction);
        CopyFaceWords(contact.boundary_air, face, masks);
        masks.valid_faces |= static_cast<uint32_t>(1u << direction);
        neighbours.push_back(std::move(contact));
    }
    return masks;
}

// A mesh is built from the node's data and one contact mask per direction.
// The sources are read from the node table here and copied for the task.
void LFCGenerationService::LaunchMesh(Node& node, StreamKey key) {
    node.queued &= ~UnitBit(Unit::kMesh);
    node.mesh_dirty = false;
    node.contact_dirty = 0;
    std::array<Contact, 6> contacts {};
    std::array<std::vector<LodNodeData>, 6> sources;
    const uint8_t truth = GatherContacts(node, contacts, sources);
    if (!EnsureContactMasks(node.key, contacts)) {
        // The exact faces of a contact are read on this thread (see
        // EnsureExactFaceMasks). The unit waits for a tick with room.
        node.queued &= ~UnitBit(Unit::kMesh);
        MarkDirty(node);
        return;
    }
    node.queued &= ~UnitBit(Unit::kMesh);
    node.mesh_dirty = false;
    node.contact_dirty = 0;
    const bool final_mesh = IsFinal(node) && FinalContactsReady(node);
    const LodNodeKey node_key = node.key;
    const uint8_t level = node.key.level;
    const auto* block_registry = block_registry_;
    ProfilingLevelIncrement(level, "lfc.unit.launch");
    ProfilingLevelIncrement(level, final_mesh ? "lfc.mesh.final" : "lfc.mesh.provisional");
    Fire(node, key, [center = node.data, contacts, sources = std::move(sources), truth, final_mesh,
                     node_key, cache = exact_face_cache_, level,
                     data_stamp = node.data_stamp, block_registry, results = work_results_]() mutable {
        char metric[64];
        auto scope = ProfilingLevelScope(level, "lod.mesh", metric, sizeof(metric));
        // Face d of `masks` holds the contact of direction d, laid out on the
        // neighbour's face toward this node. Each contact enters the mesher as
        // a node of the neighbour's key that carries that one mask.
        LodBoundaryAirMask masks;
        std::vector<LodNodeData> neighbours;
        {
            auto exact_scope = ProfilingScope("lfc.mesh.exact_masks");
            const auto built = BuildContactMasks(node_key, contacts, sources, *cache, neighbours);
            if (!built) {
                // An exact chunk of a contact left since the launch. No mesh is
                // built; the gameplay thread plans the unit again.
                auto result = std::make_unique<WorkResult>();
                result->key = node_key;
                result->unit = Unit::kMesh;
                result->retry = true;
                std::lock_guard lock(results->mutex);
                results->results.push_back(std::move(result));
                return;
            }
            masks = *built;
        }
        auto result = std::make_unique<WorkResult>();
        result->key = center.key;
        result->unit = Unit::kMesh;
        result->contact_masks = std::move(masks);
        result->contact_truth = truth;
        result->contact_fingerprint = ContactFingerprint(result->contact_masks);
        result->final_mesh = final_mesh;
        result->data_stamp = data_stamp;
        // The children a mesh can show follow the contacts: a side that since
        // reads ground truth may release its solid children, or keep them.
        result->child_mask = LodSimplifier::SelectMeshChildren(
            node_key, center.child_mask, center.solid_child_mask,
            GroundTruthContacts(result->contact_masks, truth));
        result->mesh = MakeHostMesh(center, neighbours, *block_registry);
        result->mesh_hash = HashHostMesh(result->mesh);
        std::lock_guard lock(results->mutex);
        results->results.push_back(std::move(result));
    });
}

void LFCGenerationService::HarvestWork() {
    {
        std::lock_guard lock(work_results_->mutex);
        harvest_backlog_.insert(harvest_backlog_.end(),
            std::make_move_iterator(work_results_->results.begin()),
            std::make_move_iterator(work_results_->results.end()));
        work_results_->results.clear();
    }
    // Integrating a result costs the gameplay thread about ten microseconds,
    // and the workers return them in bursts as large as the outstanding budget.
    // Harvesting a whole burst in one tick stalls gameplay for tens of
    // milliseconds, so the remainder waits for the next tick. Results left
    // unharvested still count as outstanding, which keeps admission from
    // running ahead of the gameplay thread.
    constexpr auto kHarvestTimeBudget = std::chrono::milliseconds(4);
    constexpr size_t kMinHarvestPerTick = 32;
    const auto deadline = std::chrono::steady_clock::now() + kHarvestTimeBudget;
    size_t harvested = 0;
    while (!harvest_backlog_.empty()) {
        if (harvested >= kMinHarvestPerTick && (harvested & 15u) == 0
            && std::chrono::steady_clock::now() >= deadline) {
            break;
        }
        std::unique_ptr<WorkResult> result = std::move(harvest_backlog_.back());
        harvest_backlog_.pop_back();
        ++harvested;
        --units_outstanding_;
        const auto it = nodes_.find(result->key);
        if (it == nodes_.end()) continue;
        Node& node = it->second;
        node.task = nullptr;
        if (result->retry) {
            // The unit lacked an input (see BuildContactMasks) and built
            // nothing. Planned again, it looks at its contacts afresh: every
            // direction is flagged, so a mesh that is still wanted is queued.
            ProfilingIncrement("lfc.unit.retried", 1);
            if (result->unit == Unit::kMesh) node.contact_dirty = kAllDirections;
            MarkDirty(node);
            continue;
        }
        switch (result->unit) {
            case Unit::kChunk: {
                ++generated_chunks_;
                ProfilingLevelIncrement(node.key.level, "lfc.generated");
                // A registry load waiting for this leaf gets the data now. The
                // install sink then archives it like any exact chunk.
                const ChunkCoord coord = node.key.base_leaf_coord;
                if (const auto pending = pending_external_loads_.find(coord);
                    pending != pending_external_loads_.end()) {
                    const uint64_t generation = pending->second;
                    pending_external_loads_.erase(pending);
                    // The registry gets a copy of its own: the chunk it
                    // installs is the gameplay thread's to edit in place,
                    // which the leaf's data stays clear of.
                    registry_->CompleteExternalLoad(coord, generation,
                        result->data.chunk ? result->data.chunk->Clone() : nullptr);
                    result->leaf_from_registry = true;
                    ProfilingIncrement("lfc.chunk.handed_over", 1);
                }
                if (config_.save_lod_source_chunks && !result->leaf_from_registry) {
                    QueueSave(result->data, true, node.required_revision);
                }
                InstallFinal(node, std::move(result->data));
                break;
            }
            case Unit::kReduce:
                ++generated_nodes_;
                ProfilingLevelIncrement(node.key.level, "lfc.generated");
                QueueSave(result->data, false);
                InstallFinal(node, std::move(result->data));
                break;
            case Unit::kProvisional: {
                // Final data got there first. Nothing changes, but the node
                // still gets its plan below.
                if (!node.data.chunk) {
                    MI_WARN("[lfc-rev] provisional-install L{} ({},{},{}) data={} required={}",
                            node.key.level, node.key.base_leaf_coord.x,
                            node.key.base_leaf_coord.y, node.key.base_leaf_coord.z,
                            result->data.source_revision, node.required_revision);
                    ProfilingLevelIncrement(node.key.level, "lod.job.provisional");
                    const bool masks_changed = SetNodeData(node, std::move(result->data));
                    OnDataChanged(node, masks_changed);
                }
                break;
            }
            case Unit::kMesh:
                node.mesh = std::move(result->mesh);
                node.mesh_hash = result->mesh_hash;
                node.mesh_data_stamp = result->data_stamp;
                node.mesh_contact_fingerprint = result->contact_fingerprint;
                node.mesh_final = result->final_mesh;
                node.contact_truth = result->contact_truth;
                if (!node.contact_masks) node.contact_masks = std::make_unique<LodBoundaryAirMask>();
                *node.contact_masks = std::move(result->contact_masks);
                if (node.mesh_data_stamp == node.data_stamp) {
                    // The selection belongs to the data the mesh was built from.
                    node.data.child_mask = result->child_mask;
                    Publish(node);
                }
                break;
            default:
                break;
        }
        // Planning is refused while a node has a task, so the plan that the
        // result makes necessary happens from here, whatever the result was.
        // A discarded provisional result counts: the node may have become
        // final in the meantime and still needs its mesh.
        MarkDirty(node);
    }
    if (harvested) ProfilingIncrement("lfc.harvested", harvested);
}

// Starts queued units nearest-first while the outstanding budget lasts.
// Expanding is part of the walk: a child is never nearer than its parent, so
// the children pushed by an expansion are reached later in the same pass and
// one pass resolves a whole subtree down to its leaves.
void LFCGenerationService::Admit() {
    if (closing_) return;
    // Refilled nodes are planned on the next tick, when their units compete
    // for the room that admits free here.
    RefillStaged();
    if (queue_.empty()) return;
    const bool growth_open = retained_nodes_ < config_.max_retained_nodes;
    // Starting a unit costs a few microseconds on this thread. Left uncapped,
    // refilling the outstanding budget after a hiccup costs tens of
    // milliseconds and becomes the next hiccup. Workers drain the budget in
    // well over a hundred milliseconds, so a few milliseconds of admission per
    // tick keep it full.
    constexpr auto kAdmitTimeBudget = std::chrono::milliseconds(3);
    constexpr size_t kAdmitBudgetCheckInterval = 64;
    const auto admit_deadline = std::chrono::steady_clock::now() + kAdmitTimeBudget;
    size_t visited_since_check = 0;
    queue_.Visit([&](const StreamWorkQueue<UnitRef>::Entry& entry) -> StreamVisit {
        const Unit unit = entry.item.unit;
        const uint8_t bit = UnitBit(unit);
        const auto it = nodes_.find(entry.item.key);
        if (it == nodes_.end()) return StreamVisit::kConsume;
        Node& node = it->second;
        // A unit queued earlier that the plan has since withdrawn.
        if ((node.queued & bit) == 0) return StreamVisit::kConsume;
        if (units_outstanding_ >= config_.max_outstanding_units) return StreamVisit::kStop;
        if (node.task) return StreamVisit::kKeep;
        if (++visited_since_check >= kAdmitBudgetCheckInterval) {
            visited_since_check = 0;
            if (std::chrono::steady_clock::now() >= admit_deadline) return StreamVisit::kStop;
        }
        node.task_bias = entry.item.bias;
        switch (unit) {
            case Unit::kExpand:
                if (!growth_open) return StreamVisit::kKeep;
                node.queued &= ~bit;
                Expand(node);
                return StreamVisit::kConsume;
            case Unit::kLoad: {
                if (IsFinal(node)) {
                    node.queued &= ~bit;
                    return StreamVisit::kConsume;
                }
                if (!growth_open) return StreamVisit::kKeep;
                // A full archive queue is retried on the next tick.
                const uint64_t id = archive_->RequestLodLoad(ToArchiveKey(node.key), config_.identity);
                if (id == 0) return StreamVisit::kKeep;
                node.queued &= ~bit;
                node.load_pending = true;
                node.load_tried = true;
                lod_loads_[id] = node.key;
                ++units_outstanding_;
                return StreamVisit::kConsume;
            }
            case Unit::kChunk: {
                if (IsFinal(node)) {
                    node.queued &= ~bit;
                    return StreamVisit::kConsume;
                }
                if (!growth_open) return StreamVisit::kKeep;
                const ChunkCoord coord = node.key.base_leaf_coord;
                mi::TRef<ChunkData> source;
                if (chunk_reads_ && installed_.contains(coord)) {
                    // A resident exact chunk: the leaf takes a copy of it. The
                    // copy is asked for in one tick's chunk read stage and
                    // handed over in a later one. Units past the stage's
                    // budget stay queued instead of adding to its requests.
                    if (chunk_reads_->GetPendingCount() >= chunk_reads_->GetBudget()) {
                        return StreamVisit::kKeep;
                    }
                    source = chunk_reads_->Acquire(coord);
                    if (source) ProfilingIncrement("lfc.chunk.adopted", 1);
                    if (!source) return StreamVisit::kKeep;
                } else if (registry_->GetPresence(coord) == ChunkPresence::kLoading) {
                    // The registry is already producing this exact chunk.
                    return StreamVisit::kKeep;
                }
                LaunchChunk(node, entry.key, std::move(source));
                return StreamVisit::kConsume;
            }
            case Unit::kReduce:
                if (IsFinal(node)) {
                    node.queued &= ~bit;
                    return StreamVisit::kConsume;
                }
                if (!growth_open) return StreamVisit::kKeep;
                LaunchReduce(node, entry.key);
                return StreamVisit::kConsume;
            case Unit::kProvisional:
                if (node.data.chunk) {
                    node.queued &= ~bit;
                    return StreamVisit::kConsume;
                }
                LaunchProvisional(node, entry.key);
                return StreamVisit::kConsume;
            case Unit::kMesh:
                // Planning queues a mesh once every direction has a source. A
                // source that is neither pinned nor requested can be dropped
                // before admission. The entry then stays queued, and the
                // directions that lost theirs ask for a source again.
                if (!MasksReady(node)) {
                    EnsureMeshMasks(node);
                    return StreamVisit::kKeep;
                }
                LaunchMesh(node, entry.key);
                return StreamVisit::kConsume;
        }
        return StreamVisit::kConsume;
    });
}

// =============================================================================
// Tick
// =============================================================================

void LFCGenerationService::CompactRunning(const glm::vec3* camera) {
    size_t running = 0;
    for (size_t read = 0; read < running_.size(); ++read) {
        const auto it = nodes_.find(running_[read]);
        if (it == nodes_.end() || !it->second.task) continue;
        if (camera) {
            const StreamKey key = MakeStreamKey(*camera, it->second.extent) + it->second.task_bias;
            if (key != it->second.task_key) {
                it->second.task_key = key;
                it->second.task->UpdatePriority(StreamTaskPriority(key));
            }
        }
        running_[running++] = running_[read];
    }
    running_.resize(running);
}

void LFCGenerationService::RefreshKeys(const glm::vec3& camera) {
    camera_ = camera;
    if (has_key_camera_ && glm::length(camera - last_key_camera_) < kStreamRefreshDistance) return;
    auto scope = ProfilingScope("lfc.tick.refresh");
    last_key_camera_ = camera;
    has_key_camera_ = true;
    queue_.SetCamera(camera);
    // Entries whose unit the plan withdrew are dropped here; a visit consumes
    // them only as far as it gets.
    queue_.Refresh([this](const UnitRef& ref) {
        const auto it = nodes_.find(ref.key);
        return it != nodes_.end() && (it->second.queued & UnitBit(ref.unit)) != 0;
    });
    // Deferred units are banded by distance to the previous camera.
    RebandDeferred();
    CompactRunning(&camera);
    // The gate of a raster request is the camera distance. A node whose
    // request earns final data again queues the work at its next plan.
    for (const auto key : distance_gated_) {
        const auto it = nodes_.find(key);
        if (it != nodes_.end() && RequestsFinal(it->second) != it->second.final_earned) {
            MarkDirty(it->second);
        }
    }
}

void LFCGenerationService::Tick(const glm::vec3& camera,
                                std::span<const GigaVoxelLFCRequestEnvelope> requests) {
    if (!initialized_) return;
    auto tick_scope = ProfilingScope("lfc.tick");
    ++tick_index_;
    camera_ = camera;
    face_masks_this_tick_ = 0;
    {
        auto scope = ProfilingScope("lfc.tick.exact");
        RefreshExactCoverage();
    }
    {
        auto scope = ProfilingScope("lfc.tick.requests");
        UpdateSeeds(camera);
        for (const auto& request : requests) MergeRequest(request);
    }
    {
        auto scope = ProfilingScope("lfc.tick.harvest_archive");
        HarvestArchive();
    }
    {
        auto scope = ProfilingScope("lfc.tick.harvest_work");
        HarvestWork();
    }
    {
        auto scope = ProfilingScope("lfc.tick.dispatch_saves");
        DispatchPending();
    }
    RefreshKeys(camera);
    {
        auto scope = ProfilingScope("lfc.tick.plan");
        // Planning a node can dirty others. A large harvest leaves tens of
        // thousands of entries, more than one gameplay tick can afford, so
        // entries beyond the budget stay flagged and open the next tick.
        constexpr auto kPlanTimeBudget = std::chrono::milliseconds(3);
        const auto deadline = std::chrono::steady_clock::now() + kPlanTimeBudget;
        size_t index = 0;
        for (; index < dirty_.size(); ++index) {
            if (index >= 64 && (index & 31u) == 0u
                && std::chrono::steady_clock::now() >= deadline) {
                break;
            }
            const auto it = nodes_.find(dirty_[index]);
            if (it == nodes_.end()) continue;
            it->second.in_dirty = false;
            Plan(it->second);
        }
        dirty_.erase(dirty_.begin(), dirty_.begin() + static_cast<std::ptrdiff_t>(index));
    }
    {
        auto scope = ProfilingScope("lfc.tick.retire");
        ExpireRetiring();
        FlushCoverageDirty();
    }
    {
        auto scope = ProfilingScope("lfc.tick.admit");
        Admit();
    }
    {
        auto scope = ProfilingScope("lfc.tick.flush_commands");
        FlushCommands();
    }
    if (debug_node_info_pending_.exchange(false, std::memory_order_acq_rel)) {
        PublishNodeDebugInfo();
    }
    PublishProfiling();
    ReplanStuckWatched();
}

// Safety net for the one-task-per-node rule. Planning a node that has a task
// is refused, and every result plans its node again. Should a path ever miss
// that, two states would persist: a built mesh that never reaches the
// renderer, and a flagged contact that no plan examines. A mesh that waits
// for its inputs is not one of them. The check needs no lookups, so it runs
// over the watched nodes at a low rate.
void LFCGenerationService::ReplanStuckWatched() {
    if (tick_index_ % kStuckReplanIntervalTicks != 0) return;
    for (const auto key : watched_) {
        const auto it = nodes_.find(key);
        if (it == nodes_.end()) continue;
        Node& node = it->second;
        if (!WantsMesh(node) || !node.data.chunk || node.task || node.queued != 0
            || node.deferred != 0) {
            continue;
        }
        const bool unpublished = node.mesh_data_stamp == node.data_stamp
            && node.uploaded_data_stamp != node.data_stamp;
        if (node.contact_dirty != 0 || unpublished) {
            ProfilingIncrement("lfc.replan_stuck");
            MarkDirty(node);
        }
    }
}

// =============================================================================
// Diagnostics and shutdown
// =============================================================================

void LFCGenerationService::PublishNodeDebugInfo() {
    std::lock_guard lock(debug_node_info_mutex_);
    debug_node_info_.clear();
    for (const auto key : watched_) {
        const auto it = nodes_.find(key);
        if (it == nodes_.end()) continue;
        const Node& node = it->second;
        if (!node.requested && !node.seeded) continue;
        debug_node_info_.emplace(key, NodeDebugInfo {
            node.data.source_kind,
            node.data.source_revision,
            node.data.chunk != nullptr,
            node.requested,
            node.requested && !IsFinal(node),
            node.uploaded_data_stamp == node.data_stamp && node.data.chunk != nullptr,
            node.mesh_dirty,
            node.mesh_final,
            node.task != nullptr,
            node.retiring,
            WantsMesh(node),
            MasksReady(node),
            node.in_dirty,
            node.deferred != 0,
            node.data_stamp,
            node.uploaded_data_stamp,
            node.mesh_data_stamp,
            node.queued,
            node.contact_dirty,
            node.mesh_pins,
        });
    }
}

void LFCGenerationService::PublishProfiling() {
    auto* profiler = Profiler::GetGlobal();
    if (!profiler) return;
    char name[64];
    for (uint8_t level = 0; level <= kLodMaxLevel; ++level) {
        std::snprintf(name, sizeof(name), "lfc.level.requested.l%u", level);
        profiler->SetGauge(name, requested_by_level_[level]);
        std::snprintf(name, sizeof(name), "lfc.level.final.l%u", level);
        profiler->SetGauge(name, final_by_level_[level]);
        std::snprintf(name, sizeof(name), "lfc.level.provisional.l%u", level);
        profiler->SetGauge(name, provisional_by_level_[level]);
    }
    profiler->SetGauge("lfc.nodes", nodes_.size());
    profiler->SetGauge("lfc.retained_nodes", retained_nodes_);
    profiler->SetGauge("lfc.queue", queue_.size());
    profiler->SetGauge("lfc.deferred", deferred_count_);
    profiler->SetGauge("lfc.outstanding_units", units_outstanding_);
    profiler->SetGauge("lfc.retiring_nodes", retiring_.size());
    profiler->SetGauge("lfc.generated_chunks", generated_chunks_);
    profiler->SetGauge("lfc.generated_nodes", generated_nodes_);
    profiler->SetGauge("lfc.pending_lod_loads", lod_loads_.size());
    profiler->SetGauge("lfc.pending_exact_loads", exact_loads_.size());
    profiler->SetGauge("lfc.pending_saves", pending_saves_.size() + inflight_saves_.size());
    profiler->SetGauge("lfc.pending_commands", pending_commands_.size());
}

std::optional<LFCGenerationService::NodeDebugInfo>
LFCGenerationService::GetNodeDebugInfo(LodNodeKey key) const {
    std::lock_guard lock(debug_node_info_mutex_);
    const auto it = debug_node_info_.find(key);
    return it == debug_node_info_.end() ? std::nullopt : std::optional {it->second};
}

void LFCGenerationService::Close() {
    if (!initialized_) return;
    closing_ = true;
    // Queued tasks are skipped; tasks that already started run to completion
    // so their data can still be archived below.
    for (const auto key : running_) {
        const auto it = nodes_.find(key);
        if (it != nodes_.end() && it->second.task) it->second.task->Cancel();
    }
    for (const auto key : running_) {
        const auto it = nodes_.find(key);
        if (it != nodes_.end() && it->second.task) it->second.task->GetFuture().wait();
    }
    // Shutdown drains without the per-tick budget.
    while (!harvest_backlog_.empty()) HarvestWork();
    while (!pending_saves_.empty() || !inflight_saves_.empty()) {
        HarvestArchive();
        DispatchPending();
        const auto status = archive_->Flush();
        HarvestArchive();
        if (status == ArchiveStatus::kBusy) {
            std::this_thread::yield();
            continue;
        }
        if (status != ArchiveStatus::kOk) {
            MI_LOG(mi::MIInfraLogType::kError,
                "Archive flush failed during close with status {}.", static_cast<int>(status));
            break;
        }
    }
    // The application owns the archive and closes it after the service drains.
    HarvestArchive();
    if (!pending_saves_.empty() || !inflight_saves_.empty()) {
        MI_LOG(mi::MIInfraLogType::kError,
            "Archive flush left {} queued and {} in-flight unsaved payloads.",
            pending_saves_.size(), inflight_saves_.size());
    }
    archive_ = nullptr;
    registry_ = nullptr;
    initialized_ = false;
    closing_ = false;
    // Cancelled tasks never report, so the outstanding count is reset rather
    // than drained.
    units_outstanding_ = 0;
    nodes_.clear();
    retained_nodes_ = 0;
    final_by_level_.fill(0);
    provisional_by_level_.fill(0);
    requested_by_level_.fill(0);
    queue_.clear();
    for (auto& bucket : deferred_buckets_) bucket.clear();
    deferred_bucket_mask_ = 0;
    deferred_count_ = 0;
    reband_scratch_.clear();
    dirty_.clear();
    harvest_backlog_.clear();
    running_.clear();
    retiring_.clear();
    coverage_dirty_.clear();
    watched_.clear();
    distance_gated_.clear();
    seed_keys_.clear();
    known_final_.clear();
    lod_loads_.clear();
    exact_loads_.clear();
    pending_external_loads_.clear();
    archive_exact_installs_.clear();
    exact_save_records_.clear();
    exact_archived_revisions_.clear();
    exact_edit_revisions_.clear();
    installed_.clear();
    exact_face_cache_ = std::make_shared<ExactFaceCache>();
    face_masks_this_tick_ = 0;
    exact_pending_installs_.clear();
    exact_pending_removals_.clear();
    exact_face_counts_.clear();
    pending_saves_.clear();
    inflight_saves_.clear();
    pending_commands_.clear();
    {
        std::lock_guard lock(debug_node_info_mutex_);
        debug_node_info_.clear();
    }
}

MACROMC_NAMESPACE_END
