/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "meshing/greedy_mesher.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <vector>

MACROMC_MESHING_NAMESPACE_BEGIN

// ============================================================================
// SingleChunkVoxelSource
// ============================================================================

SingleChunkVoxelSource::SingleChunkVoxelSource(const ChunkData& chunk, const ChunkCoord& chunk_coord)
    : chunk_(chunk), chunk_coord_(chunk_coord),
      origin_(ChunkCoordToBlockOrigin(chunk_coord)) {}

BlockId SingleChunkVoxelSource::GetBlockIdAtWorld(int32_t bx, int32_t by, int32_t bz) const {
    // Outside this chunk => air (conservative).
    int32_t lx = bx - origin_.x;
    int32_t ly = by - origin_.y;
    int32_t lz = bz - origin_.z;
    if (lx < 0 || lx >= static_cast<int32_t>(kChunkSizeX)) return kAirBlockId;
    if (ly < 0 || ly >= static_cast<int32_t>(kChunkSizeY)) return kAirBlockId;
    if (lz < 0 || lz >= static_cast<int32_t>(kChunkSizeZ)) return kAirBlockId;
    return chunk_.GetBlockId(static_cast<uint32_t>(lx), static_cast<uint32_t>(ly), static_cast<uint32_t>(lz));
}

// ============================================================================
// GreedyMesher
// ============================================================================

GreedyMesher::GreedyMesher(const BlockRegistry& registry, GreedyMaskedBlockMode masked_blocks,
                           GreedyModelMode model_blocks)
    : registry_(registry), masked_blocks_(masked_blocks), model_blocks_(model_blocks) {}

uint32_t GreedyMesher::GetTextureIndex(BlockId block_id, uint16_t state, BlockFace face) const {
    const BlockDefinition* def = registry_.GetDefinition(block_id);
    if (!def) return 0;
    return def->GetFaceTexture(face, state);
}

bool GreedyMesher::IsFaceSolid(BlockId block_id, BlockFace face, bool masked_opaque) const {
    const BlockDefinition* def = registry_.GetDefinition(block_id);
    if (!def) return false; // unknown => not solid => keep neighbor's face (conservative)
    if (masked_opaque && def->alpha_mask) return def->IsFaceRendered(face);
    if (model_blocks_ == GreedyModelMode::kUnitCube && def->shape_set != kNoBlockShapeSet) {
        return def->IsFaceRendered(face);
    }
    return def->IsFaceSolid(face);
}

bool GreedyMesher::HidesFace(BlockId owner, BlockId front, BlockFace front_face,
                             bool masked_opaque) const {
    if (IsFaceSolid(front, front_face, masked_opaque)) return true;
    const BlockDefinition* def = registry_.GetDefinition(owner);
    return def && def->mergeable && front == owner;
}

BlockClass GreedyMesher::GetMeshClass(BlockId block_id, bool masked_opaque) const {
    const BlockDefinition* def = registry_.GetDefinition(block_id);
    // LFC folds non-liquid content into its binary draw. Liquid keeps a separate
    // group so the shared surface, reflection and refraction passes still run.
    if (masked_blocks_ == GreedyMaskedBlockMode::kOpaqueExceptLiquid) {
        return def && def->block_class == BlockClass::kLiquid ? BlockClass::kLiquid : BlockClass::kOpaque;
    }
    if (masked_opaque) return BlockClass::kOpaque;
    return def ? def->block_class : BlockClass::kOpaque;
}

bool GreedyMesher::IsRenderable(BlockId block_id) const {
    if (block_id == kAirBlockId) return false;
    const BlockDefinition* def = registry_.GetDefinition(block_id);
    if (!def) return false;
    return def->render;
}

BlockId GreedyMesher::BlockAt(const ChunkData& chunk, const VoxelSource& source,
                              const glm::ivec3& local) const {
    if (local.x >= 0 && local.x < static_cast<int>(kChunkSizeX) &&
        local.y >= 0 && local.y < static_cast<int>(kChunkSizeY) &&
        local.z >= 0 && local.z < static_cast<int>(kChunkSizeZ)) {
        return chunk.GetBlockId(static_cast<uint32_t>(local.x), static_cast<uint32_t>(local.y),
                                static_cast<uint32_t>(local.z));
    }
    const glm::ivec3 world = ChunkCoordToBlockOrigin(chunk.GetCoord()) + local;
    return source.GetBlockIdAtWorld(world.x, world.y, world.z);
}

LiquidCell GreedyMesher::LiquidCellAt(const ChunkData& chunk, const VoxelSource& source,
                                      const glm::ivec3& local) const {
    const BlockDefinition* def = registry_.GetDefinition(BlockAt(chunk, source, local));
    if (!def || def->block_class != BlockClass::kLiquid) return LiquidCell::kNone;
    if (model_blocks_ == GreedyModelMode::kUnitCube) return LiquidCell::kFull;
    glm::ivec3 above(local);
    ++above.y;
    const BlockDefinition* above_def = registry_.GetDefinition(BlockAt(chunk, source, above));
    return above_def && above_def->block_class == BlockClass::kLiquid ? LiquidCell::kFull
                                                                      : LiquidCell::kSurface;
}

bool GreedyMesher::ShowsLiquidStrip(const ChunkData& chunk, const VoxelSource& source,
                                    BlockId owner, LiquidCell owner_shape, BlockId front,
                                    const glm::ivec3& front_cell) const {
    return owner_shape == LiquidCell::kFull && front == owner
        && LiquidCellAt(chunk, source, front_cell) == LiquidCell::kSurface;
}

namespace {
// Which block owns a visible face of the mask, the atlas tile the face shows,
// the class its triangles belong to, and how much of the cell's face it covers.
// Cells merge into one quad only when all four agree. kAirBlockId (0) as the
// owner means no face.
enum class FaceExtent : uint8_t {
    kFull,     // the whole face of the cell
    kSurface,  // from the bottom of the cell to liquid_surface_height
    kStrip,    // from liquid_surface_height to the top of the cell
};

struct MaskEntry {
    BlockId owner = kAirBlockId;
    uint32_t texture = 0;
    BlockClass mesh_class = BlockClass::kOpaque;
    FaceExtent extent = FaceExtent::kFull;

    bool operator==(const MaskEntry&) const = default;
};

// Pack a chunk-local block corner into a weld key. x/z lie in [0,32] and y in
// [0,64], including positive face planes. The bits from 19 up stay free: they
// tell which cell a vertex that lies at the height of a liquid inside a cell
// belongs to instead of on the corner.
FORCEINLINE uint32_t PackWeldKey(const glm::ivec3 & p) {
    return (static_cast<uint32_t>(p.y) << 12)
         | (static_cast<uint32_t>(p.x) << 6)
         |  static_cast<uint32_t>(p.z);
}

// The step from a cell to the neighbor it looks at through `face`.
inline glm::ivec3 FaceStep(BlockFace face) {
    // BlockFace lists the positive face of an axis before its negative one.
    static constexpr int kAxis[static_cast<int>(BlockFace::kCount)] = {0, 0, 1, 1, 2, 2};
    glm::ivec3 step(0);
    const int index = static_cast<int>(face);
    step[kAxis[index]] = (index & 1) ? -1 : 1;
    return step;
}
} // namespace

bool GreedyMesher::IsUniformSubchunkHidden(const ChunkData& chunk, uint8_t subchunk_index,
                                           const VoxelSource& source, bool masked_opaque) const {
    const SubChunk& sub = chunk.GetSubChunk(subchunk_index);
    if (!sub.IsUniform()) return false;
    const BlockId block = chunk.GetPalette().GetBlockData(sub.GetUniformIndex()).id;
    if (!IsRenderable(block)) return true;
    const BlockDefinition* def = registry_.GetDefinition(block);
    if (!def) return true;

    static constexpr BlockFace kPositive[3] = {BlockFace::kPosX, BlockFace::kPosY, BlockFace::kPosZ};
    static constexpr BlockFace kNegative[3] = {BlockFace::kNegX, BlockFace::kNegY, BlockFace::kNegZ};
    constexpr int n = static_cast<int>(kSubChunkSize);
    const int size[3] = {static_cast<int>(kChunkSizeX), static_cast<int>(kChunkSizeY),
                         static_cast<int>(kChunkSizeZ)};
    const glm::ivec3 origin = SubChunkIndexToChunkLocalOrigin(subchunk_index);
    const glm::ivec3 world_origin = ChunkCoordToBlockOrigin(chunk.GetCoord());
    // The side of a liquid cell can show a strip above a surface cell of the
    // same liquid. That rule needs the two cells.
    const bool liquid = def->block_class == BlockClass::kLiquid;
    for (int axis = 0; axis < 3; ++axis) {
        const int u = (axis + 1) % 3;
        const int v = (axis + 2) % 3;
        for (int sign = 0; sign < 2; ++sign) {
            const bool positive = sign == 0;
            const BlockFace owner_face = positive ? kPositive[axis] : kNegative[axis];
            if (!def->IsFaceRendered(owner_face)) continue;
            const BlockFace front_face = OppositeFace(owner_face);
            // Interior cells face the block the subchunk itself is made of.
            // Side by side, the two have the same shape.
            if (!HidesFace(block, block, front_face, masked_opaque)) return false;

            // The boundary layer. Inside the chunk it is the outermost layer of
            // the adjacent subchunk, which is usually empty or uniform itself.
            const int shell = origin[axis] + (positive ? n : -1);
            const bool inside = shell >= 0 && shell < size[axis];
            const bool liquid_sides = liquid && axis != 1;
            // Where the loops over the boundary layer start along u and v.
            int a_begin = 0;
            int b_begin = 0;
            if (inside) {
                glm::ivec3 neighbour_origin(0);
                neighbour_origin[axis] = shell;
                neighbour_origin[u] = origin[u];
                neighbour_origin[v] = origin[v];
                const SubChunk& neighbour = chunk.GetSubChunk(ChunkLocalToSubChunkIndex(
                    static_cast<uint32_t>(neighbour_origin.x),
                    static_cast<uint32_t>(neighbour_origin.y),
                    static_cast<uint32_t>(neighbour_origin.z)));
                if (neighbour.IsEmpty()) return false;
                if (neighbour.IsUniform()) {
                    const BlockId front = chunk.GetPalette().GetBlockData(
                        neighbour.GetUniformIndex()).id;
                    if (!HidesFace(block, front, front_face, masked_opaque)) return false;
                    if (!liquid_sides || front != block) continue;
                    // Below its top row every cell of the neighbour has the
                    // uniform liquid above it and is full, as the cells of
                    // this subchunk in front of them: only the top row can
                    // show a strip. Y is u for the X sides and v for the Z sides.
                    if (axis == 0) a_begin = n - 1;
                    else b_begin = n - 1;
                }
            }
            for (int a = a_begin; a < n; ++a) {
                for (int b = b_begin; b < n; ++b) {
                    glm::ivec3 local(0);
                    local[axis] = shell;
                    local[u] = origin[u] + a;
                    local[v] = origin[v] + b;
                    BlockId front;
                    if (inside) {
                        front = chunk.GetBlockId(static_cast<uint32_t>(local.x),
                                                  static_cast<uint32_t>(local.y),
                                                  static_cast<uint32_t>(local.z));
                    } else {
                        const glm::ivec3 world = world_origin + local;
                        front = source.GetBlockIdAtWorld(world.x, world.y, world.z);
                    }
                    if (!HidesFace(block, front, front_face, masked_opaque)) return false;
                    if (liquid_sides) {
                        glm::ivec3 owner_cell(local);
                        owner_cell[axis] += positive ? -1 : 1;
                        if (ShowsLiquidStrip(chunk, source, block,
                                             LiquidCellAt(chunk, source, owner_cell), front, local)) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

void GreedyMesher::MeshSubChunk(const ChunkData& chunk,
                                const ChunkCoord& chunk_coord,
                                uint8_t subchunk_index,
                                const VoxelSource& source,
                                VoxelMesh& out_mesh) const {
    (void) chunk_coord; // Neighbor lookup uses chunk.GetCoord(); kept for API symmetry.
    out_mesh.Clear();
    out_mesh.opaque = true;
    const bool masked_opaque = masked_blocks_ != GreedyMaskedBlockMode::kCutout;
    // Below the surface a terrain node is uniform stone subchunks that show
    // nothing. The full sweep probes all 4096 cells of each six times to find
    // that out; this test reads six neighbour layers.
    if (IsUniformSubchunkHidden(chunk, subchunk_index, source, masked_opaque)) return;

    constexpr int kUnit = static_cast<int>(kSubChunkSize);
    const glm::ivec3 subchunk_origin = SubChunkIndexToChunkLocalOrigin(subchunk_index);

    // Axis orderings for (sweep d, transverse u, transverse v).
    struct Axis { int d, u, v; };
    constexpr std::array<Axis, 3> kAxes = {{
        {0, 1, 2}, // sweep X, transverse (Y,Z)
        {1, 0, 2}, // sweep Y, transverse (X,Z)
        {2, 0, 1}, // sweep Z, transverse (X,Y)
    }};

    std::unordered_map<uint32_t, uint32_t> weld_map;
    MeshSink sink {out_mesh, {}};
    MeshBlockModels(chunk, source, subchunk_origin, glm::ivec3(kUnit, kUnit, kUnit), masked_opaque, sink);
    for (const auto& ax : kAxes) {
        MeshFaceDirection(chunk, source, ax.d, ax.u, ax.v,
                          subchunk_origin[ax.u], kUnit,
                          subchunk_origin[ax.v], kUnit,
                          subchunk_origin[ax.d], kUnit,
                          +1, masked_opaque, sink);
        MeshFaceDirection(chunk, source, ax.d, ax.u, ax.v,
                          subchunk_origin[ax.u], kUnit,
                          subchunk_origin[ax.v], kUnit,
                          subchunk_origin[ax.d], kUnit,
                          -1, masked_opaque, sink);
    }

    EmitGreedyQuads(sink, weld_map);
    GroupTrianglesByClass(sink);

    assert(out_mesh.triangle_materials.size() == out_mesh.indices.size() / 3
           && "triangle material table must be parallel to the index buffer");
}

void GreedyMesher::MeshChunk(const ChunkData& chunk,
                             const ChunkCoord& chunk_coord,
                             const VoxelSource& source,
                             VoxelMesh& out_mesh) const {
    (void) chunk_coord;
    out_mesh.Clear();
    const bool masked_opaque = masked_blocks_ != GreedyMaskedBlockMode::kCutout;

    struct Axis { int d, u, v; };
    constexpr std::array<Axis, 3> kAxes = {{
        {0, 1, 2}, // sweep X, transverse (Y,Z)
        {1, 0, 2}, // sweep Y, transverse (X,Z)
        {2, 0, 1}, // sweep Z, transverse (X,Y)
    }};

    std::unordered_map<uint32_t, uint32_t> weld_map;
    MeshSink sink {out_mesh, {}};
    const auto axis_count = [](int axis) -> int {
        if (axis == 0) return static_cast<int>(kChunkSizeX);
        if (axis == 1) return static_cast<int>(kChunkSizeY);
        return static_cast<int>(kChunkSizeZ);
    };
    MeshBlockModels(chunk, source, glm::ivec3(0),
                    glm::ivec3(axis_count(0), axis_count(1), axis_count(2)), masked_opaque, sink);
    for (const auto& ax : kAxes) {
        MeshFaceDirection(chunk, source, ax.d, ax.u, ax.v,
                          0, axis_count(ax.u), 0, axis_count(ax.v), 0, axis_count(ax.d),
                          +1, masked_opaque, sink);
        MeshFaceDirection(chunk, source, ax.d, ax.u, ax.v,
                          0, axis_count(ax.u), 0, axis_count(ax.v), 0, axis_count(ax.d),
                          -1, masked_opaque, sink);
    }

    EmitGreedyQuads(sink, weld_map);
    GroupTrianglesByClass(sink);

    assert(out_mesh.triangle_materials.size() == out_mesh.indices.size() / 3
           && "triangle material table must be parallel to the index buffer");
}

void GreedyMesher::EmitGreedyQuads(MeshSink& sink,
                                   std::unordered_map<uint32_t, uint32_t>& weld_map) const {
    if (sink.greedy_quads.empty()) return;

    auto get_corners = [](const GreedyQuad& q) {
        glm::ivec3 p00(0), p10(0), p11(0), p01(0);
        p00[q.d] = q.depth; p10[q.d] = q.depth; p11[q.d] = q.depth; p01[q.d] = q.depth;
        p00[q.u] = q.u0;      p00[q.v] = q.v0;
        p10[q.u] = q.u0 + q.h; p10[q.v] = q.v0;
        p11[q.u] = q.u0 + q.h; p11[q.v] = q.v0 + q.w;
        p01[q.u] = q.u0;      p01[q.v] = q.v0 + q.w;
        return std::array<glm::ivec3, 4> {p00, p10, p11, p01};
    };
    auto line_key = [](int axis, const glm::ivec3& p) {
        const int a = (axis + 1) % 3;
        const int b = (axis + 2) % 3;
        return (static_cast<uint32_t>(axis) << 14)
             | (static_cast<uint32_t>(p[a]) << 7)
             | static_cast<uint32_t>(p[b]);
    };

    // Every quad corner on an edge cuts that edge, including corners of perpendicular faces.
    std::unordered_map<uint32_t, std::vector<int>> corner_lines;
    for (const GreedyQuad& q : sink.greedy_quads) {
        for (const glm::ivec3& p : get_corners(q)) {
            for (int axis = 0; axis < 3; ++axis) {
                corner_lines[line_key(axis, p)].push_back(p[axis]);
            }
        }
    }

    auto append_cuts = [&](int axis, const glm::ivec3& line, int begin, int end,
                           std::vector<int>& cuts) {
        const auto it = corner_lines.find(line_key(axis, line));
        if (it == corner_lines.end()) return;
        for (const int coordinate : it->second) {
            if (coordinate > begin && coordinate < end) cuts.push_back(coordinate);
        }
    };

    auto sort_unique = [](std::vector<int>& values) {
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
    };
    auto get_cuts = [&](const GreedyQuad& q) {
        std::vector<int> u_cuts {q.u0, q.u0 + q.h};
        std::vector<int> v_cuts {q.v0, q.v0 + q.w};
        for (const int v_edge : {q.v0, q.v0 + q.w}) {
            glm::ivec3 line(0);
            line[q.d] = q.depth;
            line[q.v] = v_edge;
            append_cuts(q.u, line, q.u0, q.u0 + q.h, u_cuts);
        }
        for (const int u_edge : {q.u0, q.u0 + q.h}) {
            glm::ivec3 line(0);
            line[q.d] = q.depth;
            line[q.u] = u_edge;
            append_cuts(q.v, line, q.v0, q.v0 + q.w, v_cuts);
        }
        sort_unique(u_cuts);
        sort_unique(v_cuts);
        return std::pair {std::move(u_cuts), std::move(v_cuts)};
    };

    // Cutting one edge also creates corners on the opposite edge. Propagate
    // those corners until every incident quad shares the same cuts.
    bool changed;
    do {
        changed = false;
        auto extend_line = [&](int axis, const glm::ivec3& line, const std::vector<int>& cuts) {
            auto& values = corner_lines[line_key(axis, line)];
            for (const int coordinate : cuts) {
                if (std::find(values.begin(), values.end(), coordinate) == values.end()) {
                    values.push_back(coordinate);
                    changed = true;
                }
            }
        };
        for (const GreedyQuad& q : sink.greedy_quads) {
            const auto [u_cuts, v_cuts] = get_cuts(q);
            for (const int v_edge : {q.v0, q.v0 + q.w}) {
                glm::ivec3 line(0);
                line[q.d] = q.depth;
                line[q.v] = v_edge;
                extend_line(q.u, line, u_cuts);
            }
            for (const int u_edge : {q.u0, q.u0 + q.h}) {
                glm::ivec3 line(0);
                line[q.d] = q.depth;
                line[q.u] = u_edge;
                extend_line(q.v, line, v_cuts);
            }
        }
    } while (changed);

    for (const GreedyQuad& q : sink.greedy_quads) {
        const auto [u_cuts, v_cuts] = get_cuts(q);
        for (size_t ui = 0; ui + 1 < u_cuts.size(); ++ui) {
            for (size_t vi = 0; vi + 1 < v_cuts.size(); ++vi) {
                GreedyQuad sub = q;
                sub.u0 = u_cuts[ui];
                sub.v0 = v_cuts[vi];
                sub.h = u_cuts[ui + 1] - sub.u0;
                sub.w = v_cuts[vi + 1] - sub.v0;
                const auto corners = get_corners(sub);

                const bool partial = sub.extent != static_cast<uint8_t>(FaceExtent::kFull);
                int bottom_y = sub.depth - (sub.normal_sign > 0 ? 1 : 0);
                if (sub.d == 0) bottom_y = sub.u0;
                else if (sub.d == 2) bottom_y = sub.v0;
                const int top_y = bottom_y + 1;
                const bool top_at_liquid = sub.extent == static_cast<uint8_t>(FaceExtent::kSurface);
                float liquid_height = 1.0f;
                uint32_t liquid_key = 0;
                if (partial) {
                    const BlockDefinition* shape_def = registry_.GetDefinition(sub.owner);
                    if (shape_def) liquid_height = shape_def->liquid_surface_height;
                    liquid_key = static_cast<uint32_t>(sub.owner) << 20
                               | (top_at_liquid ? 0u : (1u << 19));
                }

                auto weld = [&](const glm::ivec3& p) -> uint32_t {
                    const bool at_liquid = partial && p.y == (top_at_liquid ? top_y : bottom_y);
                    const uint32_t key = PackWeldKey(p) | (at_liquid ? liquid_key : 0u);
                    auto it = weld_map.find(key);
                    if (it != weld_map.end()) return it->second;
                    const uint32_t idx = static_cast<uint32_t>(sink.mesh.vertices.size());
                    glm::vec3 position(p);
                    if (at_liquid) position.y = static_cast<float>(bottom_y) + liquid_height;
                    sink.mesh.vertices.emplace_back(position);
                    weld_map.emplace(key, idx);
                    return idx;
                };
                const uint32_t i00 = weld(corners[0]);
                const uint32_t i10 = weld(corners[1]);
                const uint32_t i11 = weld(corners[2]);
                const uint32_t i01 = weld(corners[3]);

                const bool flip_winding = (sub.d == 1) ? (sub.normal_sign > 0) : (sub.normal_sign < 0);
                const uint8_t mesh_class = static_cast<uint8_t>(sub.mesh_class);
                auto emit = [&](uint32_t a, uint32_t b, uint32_t c) {
                    sink.mesh.indices.push_back(a);
                    sink.mesh.indices.push_back(b);
                    sink.mesh.indices.push_back(c);
                    sink.mesh.triangle_materials.push_back(sub.texture);
                    sink.triangle_classes.push_back(mesh_class);
                };
                if (!flip_winding) {
                    emit(i00, i10, i11);
                    emit(i00, i11, i01);
                } else {
                    emit(i00, i11, i10);
                    emit(i00, i01, i11);
                }
            }
        }
    }
}

void GreedyMesher::GroupTrianglesByClass(MeshSink& sink) {
    VoxelMesh& mesh = sink.mesh;
    constexpr int kClassCount = static_cast<int>(BlockClass::kCount);
    const size_t triangle_count = sink.triangle_classes.size();

    // Counting sort: first[c] is where the triangles of class c start.
    uint32_t first[kClassCount + 1] = {};
    for (const uint8_t cls : sink.triangle_classes) {
        assert(cls < kClassCount);
        ++first[cls + 1];
    }
    for (int c = 0; c < kClassCount; ++c) {
        first[c + 1] += first[c];
        mesh.triangle_class_counts[c] = first[c + 1] - first[c];
    }
    // Only an opaque block draws fully opaque.
    mesh.opaque = first[1] == triangle_count;

    if (std::is_sorted(sink.triangle_classes.begin(), sink.triangle_classes.end())) {
        sink.triangle_classes.clear();
        return;
    }

    uint32_t cursor[kClassCount];
    std::copy(first, first + kClassCount, cursor);
    std::vector<uint32_t> indices(mesh.indices.size());
    std::vector<uint32_t> materials(mesh.triangle_materials.size());
    for (size_t t = 0; t < triangle_count; ++t) {
        const size_t dst = cursor[sink.triangle_classes[t]]++;
        indices[dst * 3] = mesh.indices[t * 3];
        indices[dst * 3 + 1] = mesh.indices[t * 3 + 1];
        indices[dst * 3 + 2] = mesh.indices[t * 3 + 2];
        materials[dst] = mesh.triangle_materials[t];
    }
    mesh.indices = std::move(indices);
    mesh.triangle_materials = std::move(materials);
    sink.triangle_classes.clear();
}

void GreedyMesher::MeshFaceDirection(const ChunkData& chunk,
                                     const VoxelSource& source,
                                     int d, int u, int v,
                                     int u_base, int u_count,
                                     int v_base, int v_count,
                                     int sweep_base, int sweep_count,
                                     int8_t normal_sign,
                                     bool masked_opaque,
                                     MeshSink& sink) const {
    // One sweep layer at a time over the (u,v) transverse plane; visibility
    // rule as documented on the class. Within-chunk neighbors (including
    // across subchunk boundaries) query the chunk; out-of-chunk neighbors go
    // through the VoxelSource.
    const int n_u = u_count;
    const int n_v = v_count;
    const size_t cell_count = static_cast<size_t>(n_u) * static_cast<size_t>(n_v);
    std::vector<MaskEntry> mask(cell_count);

    using F = BlockFace;
    F owner_face;
    if (d == 0) {
        owner_face = (normal_sign > 0) ? F::kPosX : F::kNegX;
    } else if (d == 1) {
        owner_face = (normal_sign > 0) ? F::kPosY : F::kNegY;
    } else {
        owner_face = (normal_sign > 0) ? F::kPosZ : F::kNegZ;
    }
    const F neighbor_face = OppositeFace(owner_face);

    const glm::ivec3 chunk_origin = ChunkCoordToBlockOrigin(chunk.GetCoord());
    // Scratch for one sweep layer, reused across the layers.
    std::vector<uint8_t> merged(cell_count);

    for (int L = 0; L < sweep_count; ++L) {
        for (int iu = 0; iu < n_u; ++iu) {
            for (int iv = 0; iv < n_v; ++iv) {
                glm::ivec3 local(0);
                local[d] = sweep_base + L;
                local[u] = u_base + iu;
                local[v] = v_base + iv;

                const BlockData owner = chunk.GetBlock(
                    static_cast<uint32_t>(local.x),
                    static_cast<uint32_t>(local.y),
                    static_cast<uint32_t>(local.z));

                MaskEntry& me = mask[static_cast<size_t>(iu) * n_v + iv];
                me = MaskEntry {};

                if (!IsRenderable(owner.id)) continue;
                const BlockDefinition* odef = registry_.GetDefinition(owner.id);
                if (!odef || !odef->IsFaceRendered(owner_face)) continue;
                // In the model mode a block with a shape set is drawn by
                // MeshBlockModels instead.
                if (model_blocks_ == GreedyModelMode::kModel && odef->shape_set != kNoBlockShapeSet) continue;

                glm::ivec3 nlp = local;
                nlp[d] += normal_sign;

                BlockId front_id;
                if (nlp.x >= 0 && nlp.x < static_cast<int>(kChunkSizeX) &&
                    nlp.y >= 0 && nlp.y < static_cast<int>(kChunkSizeY) &&
                    nlp.z >= 0 && nlp.z < static_cast<int>(kChunkSizeZ)) {
                    front_id = chunk.GetBlockId(
                        static_cast<uint32_t>(nlp.x),
                        static_cast<uint32_t>(nlp.y),
                        static_cast<uint32_t>(nlp.z));
                } else {
                    const glm::ivec3 world = chunk_origin + nlp;
                    front_id = source.GetBlockIdAtWorld(world.x, world.y, world.z);
                }

                // The shape of a liquid cell. The side of a full one shows
                // above a surface cell of the same liquid.
                const LiquidCell owner_shape = odef->block_class == BlockClass::kLiquid
                    ? LiquidCellAt(chunk, source, local) : LiquidCell::kNone;

                if (HidesFace(owner.id, front_id, neighbor_face, masked_opaque)) {
                    if (d == 1 || !ShowsLiquidStrip(chunk, source, owner.id, owner_shape, front_id, nlp)) {
                        continue;
                    }
                    me.extent = FaceExtent::kStrip;
                } else if (owner_shape == LiquidCell::kSurface && !(d == 1 && normal_sign < 0)) {
                    // The top and the sides of a surface cell end at its
                    // height; its bottom face lies on the bottom of the cell.
                    me.extent = FaceExtent::kSurface;
                }
                me.owner = owner.id;
                me.texture = GetTextureIndex(owner.id, owner.state, owner_face);
                me.mesh_class = GetMeshClass(owner.id, masked_opaque);
            }
        }

        // Greedy merge of the mask: merge contiguous cells of one owner that
        // show the same tile into quads.
        std::fill(merged.begin(), merged.end(), 0);
        for (int iu = 0; iu < n_u; ++iu) {
            for (int iv = 0; iv < n_v; ++iv) {
                const size_t cell = static_cast<size_t>(iu) * n_v + iv;
                if (merged[cell]) continue;
                const MaskEntry entry = mask[cell];
                if (entry.owner == kAirBlockId) continue;

                // Translucent solids keep unit quads. Opaque mode changes
                // their mesh class, so LFC meshes still merge greedily.
                const bool expand = entry.mesh_class != BlockClass::kTranslucentSolid;
                int w = 1;
                while (expand && iv + w < n_v) {
                    const size_t c2 = static_cast<size_t>(iu) * n_v + iv + w;
                    if (merged[c2] || mask[c2] != entry) break;
                    ++w;
                }
                int h = 1;
                bool done = !expand;
                while (!done) {
                    if (iu + h >= n_u) break;
                    for (int k = 0; k < w; ++k) {
                        const size_t c2 = static_cast<size_t>(iu + h) * n_v + iv + k;
                        if (merged[c2] || mask[c2] != entry) {
                            done = true;
                            break;
                        }
                    }
                    if (!done) ++h;
                }

                for (int a = 0; a < h; ++a)
                    for (int b = 0; b < w; ++b)
                        merged[static_cast<size_t>(iu + a) * n_v + iv + b] = 1;

                const int depth = sweep_base + L + (normal_sign > 0 ? 1 : 0);
                sink.greedy_quads.push_back({
                    d, u, v, depth, u_base + iu, v_base + iv, w, h, normal_sign,
                    entry.owner, entry.texture, entry.mesh_class,
                    static_cast<uint8_t>(entry.extent)
                });
            }
        }
    }
}

void GreedyMesher::MeshBlockModels(const ChunkData& chunk, const VoxelSource& source,
                                   const glm::ivec3& origin, const glm::ivec3& size,
                                   bool masked_opaque, MeshSink& sink) const {
    if (model_blocks_ != GreedyModelMode::kModel || !registry_.HasModelledBlocks()) return;
    // Only a chunk whose palette holds a block with a shape set holds one.
    const Palette& palette = chunk.GetPalette();
    bool holds_modelled = false;
    for (uint32_t i = 0; i < palette.GetSize() && !holds_modelled; ++i) {
        holds_modelled = registry_.IsModelled(palette.GetEntries()[i].id);
    }
    if (!holds_modelled) return;

    const glm::ivec3 chunk_size(static_cast<int>(kChunkSizeX), static_cast<int>(kChunkSizeY),
                                static_cast<int>(kChunkSizeZ));
    const glm::ivec3 chunk_origin = ChunkCoordToBlockOrigin(chunk.GetCoord());
    // The block of the cell `local`, which may lie outside of the chunk.
    const auto neighbor = [&](const glm::ivec3& local) -> BlockId {
        const bool inside = local.x >= 0 && local.x < chunk_size.x && local.y >= 0
                            && local.y < chunk_size.y && local.z >= 0 && local.z < chunk_size.z;
        if (inside) {
            return chunk.GetBlockId(static_cast<uint32_t>(local.x), static_cast<uint32_t>(local.y),
                                    static_cast<uint32_t>(local.z));
        }
        const glm::ivec3 world = chunk_origin + local;
        return source.GetBlockIdAtWorld(world.x, world.y, world.z);
    };

    for (int x = origin.x; x < origin.x + size.x; ++x) {
        for (int y = origin.y; y < origin.y + size.y; ++y) {
            for (int z = origin.z; z < origin.z + size.z; ++z) {
                const glm::ivec3 local(x, y, z);
                const BlockId block = chunk.GetBlockId(static_cast<uint32_t>(x),
                                                       static_cast<uint32_t>(y),
                                                       static_cast<uint32_t>(z));
                if (!registry_.IsModelled(block)) continue;
                const uint8_t shape_key = registry_.ComputeShapeKey(block,
                    neighbor(local + FaceStep(BlockFace::kNegZ)),
                    neighbor(local + FaceStep(BlockFace::kPosX)),
                    neighbor(local + FaceStep(BlockFace::kPosZ)),
                    neighbor(local + FaceStep(BlockFace::kNegX)));
                const BlockModel* model = registry_.GetBlockModel(block, shape_key);
                if (!model) continue;
                const uint8_t mesh_class = static_cast<uint8_t>(GetMeshClass(block, masked_opaque));
                for (const BlockModelQuad& quad : model->quads) {
                    // A face on the cell boundary looks at the neighbor in
                    // front of it, which may hide it.
                    const int axis = static_cast<int>(quad.face) / 2;
                    const uint8_t plane = quad.corners[0][axis];
                    if (plane == 0 || plane == static_cast<uint8_t>(kBlockModelUnits)) {
                        const BlockId front = neighbor(local + FaceStep(quad.face));
                        if (HidesFace(block, front, OppositeFace(quad.face), masked_opaque)) continue;
                    }
                    // One quad is four vertices of its own: nothing welds them.
                    const uint32_t base = static_cast<uint32_t>(sink.mesh.vertices.size());
                    for (const std::array<uint8_t, 3>& corner : quad.corners) {
                        glm::vec3 position(local);
                        for (int c = 0; c < 3; ++c) {
                            position[c] += corner[c] / float(kBlockModelUnits);
                        }
                        sink.mesh.vertices.emplace_back(position);
                    }
                    for (const uint32_t index : {base, base + 1, base + 2, base, base + 2, base + 3}) {
                        sink.mesh.indices.push_back(index);
                    }
                    sink.mesh.triangle_materials.push_back(quad.texture);
                    sink.mesh.triangle_materials.push_back(quad.texture);
                    sink.triangle_classes.push_back(mesh_class);
                    sink.triangle_classes.push_back(mesh_class);
                }
            }
        }
    }
}

MACROMC_MESHING_NAMESPACE_END
