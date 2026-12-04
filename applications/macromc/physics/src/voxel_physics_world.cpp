/*
 * Created: 2026/12/04
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "physics/voxel_physics_world.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

#include <Jolt/Jolt.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/Memory.h>
#include <Jolt/Geometry/IndexedTriangle.h>
#include <Jolt/Math/Float3.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayerInterfaceTable.h>
#include <Jolt/Physics/Collision/BroadPhase/ObjectVsBroadPhaseLayerFilterTable.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/ObjectLayer.h>
#include <Jolt/Physics/Collision/ObjectLayerPairFilterTable.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/Shape.h>
#include <Jolt/Physics/EActivation.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include "core/infra.h"
#include "world/chunk_coord.h"
#include "world/shell_data.h"

MACROMC_NAMESPACE_BEGIN

namespace {

namespace jph = JPH;

#ifdef _WIN32
// Jolt's default allocator takes every block from the C runtime heap, which
// the streaming workers allocate from on all of their threads. A shape built
// on the gameplay thread then waits for the heap lock: with sixteen threads
// allocating, a two-triangle shape took 23 us instead of 2 in a probe. Jolt
// therefore gets a heap of its own. It lives as long as the process, like
// Jolt's registrations.
HANDLE PrivateHeap() {
    static HANDLE heap = HeapCreate(0, 0, 0);
    return heap;
}

// Every block carries the heap's pointer in the word before it, so that a
// block can be freed without knowing its alignment.
void* HeapAlignedAllocate(size_t size, size_t alignment) {
    uint8_t* base = static_cast<uint8_t*>(HeapAlloc(PrivateHeap(), 0, size + alignment + sizeof(void*)));
    if (base == nullptr) return nullptr;
    const uintptr_t aligned = (reinterpret_cast<uintptr_t>(base) + sizeof(void*) + alignment - 1)
        & ~static_cast<uintptr_t>(alignment - 1);
    reinterpret_cast<void**>(aligned)[-1] = base;
    return reinterpret_cast<void*>(aligned);
}

void HeapAlignedFree(void* block) {
    if (block != nullptr) HeapFree(PrivateHeap(), 0, reinterpret_cast<void**>(block)[-1]);
}

void* HeapAllocate(size_t size) { return HeapAlignedAllocate(size, 16); }

void HeapFree(void* block) { HeapAlignedFree(block); }

// Jolt may move a block that came from either allocate function.
void* HeapReallocate(void* block, size_t old_size, size_t new_size) {
    if (block == nullptr) return HeapAllocate(new_size);
    void* moved = HeapAllocate(new_size);
    if (moved != nullptr) {
        std::memcpy(moved, block, std::min(old_size, new_size));
        HeapFree(block);
    }
    return moved;
}
#endif

void InstallJoltAllocator() {
#ifdef _WIN32
    jph::Allocate = &HeapAllocate;
    jph::Reallocate = &HeapReallocate;
    jph::Free = &HeapFree;
    jph::AlignedAllocate = &HeapAlignedAllocate;
    jph::AlignedFree = &HeapAlignedFree;
#else
    jph::RegisterDefaultAllocator();
#endif
}

constexpr int kClassCount = static_cast<int>(BlockClass::kCount);
constexpr uint32_t kMaxBodies = 65536;

// The broad phase optimization policy, see VoxelPhysicsWorld::Maintain. Jolt
// scans every body added since the last optimization on each query, and an
// optimization costs time in proportion to all bodies.
constexpr uint32_t kOptimizeFreshBodies = 8192;
constexpr std::chrono::seconds kOptimizeWait {5};

// Broad phase trees: one for the classes that block movement, which a query
// walks unless it names other classes, and one shared by the other classes.
constexpr jph::BroadPhaseLayer::Type kSolidTree = 0;
constexpr jph::BroadPhaseLayer::Type kOtherTree = 1;
constexpr uint32_t kTreeCount = 2;

// One object layer per block class; the layer number is the class number.
constexpr jph::ObjectLayer LayerOf(BlockClass cls) {
    return static_cast<jph::ObjectLayer>(static_cast<int>(cls));
}

constexpr jph::BroadPhaseLayer TreeOf(BlockClass cls) {
    return jph::BroadPhaseLayer(BlocksMovement(cls) ? kSolidTree : kOtherTree);
}

constexpr bool Names(BlockClassMask classes, BlockClass cls) {
    return (classes & MakeBlockClassMask(cls)) != 0;
}

// A query visits the trees, and tests the layers, of the classes it names.
class ClassMaskBroadPhaseFilter final : public jph::BroadPhaseLayerFilter {
public:
    explicit ClassMaskBroadPhaseFilter(BlockClassMask classes) : classes_(classes) {}

    bool ShouldCollide(jph::BroadPhaseLayer tree) const override {
        for (int c = 0; c < kClassCount; ++c) {
            const BlockClass cls = static_cast<BlockClass>(c);
            if (Names(classes_, cls) && TreeOf(cls) == tree) return true;
        }
        return false;
    }

private:
    BlockClassMask classes_;
};

class ClassMaskObjectLayerFilter final : public jph::ObjectLayerFilter {
public:
    explicit ClassMaskObjectLayerFilter(BlockClassMask classes) : classes_(classes) {}

    bool ShouldCollide(jph::ObjectLayer layer) const override {
        return (classes_ & (BlockClassMask {1} << layer)) != 0;
    }

private:
    BlockClassMask classes_;
};

// What a body's user data says: which chunk and subchunk its shape meshes and
// which block class the triangles are. Chunk x and z lie within +-2^20 and
// chunk y within [0, 256).
constexpr int64_t kChunkXZBias = int64_t {1} << 20;
constexpr uint32_t kChunkYLimit = 256;

struct ShapeOwner {
    ChunkCoord coord {};
    uint32_t subchunk {0};
    BlockClass block_class {BlockClass::kOpaque};
};

bool ChunkCoordFitsUserData(const ChunkCoord& coord) {
    return std::abs(static_cast<int64_t>(coord.x)) < kChunkXZBias
        && std::abs(static_cast<int64_t>(coord.z)) < kChunkXZBias
        && coord.y >= 0 && coord.y < static_cast<int>(kChunkYLimit);
}

uint64_t PackUserData(const ShapeOwner& owner) {
    const uint64_t x = static_cast<uint64_t>(static_cast<int64_t>(owner.coord.x) + kChunkXZBias);
    const uint64_t z = static_cast<uint64_t>(static_cast<int64_t>(owner.coord.z) + kChunkXZBias);
    return (x << 36) | (z << 15) | (static_cast<uint64_t>(owner.coord.y) << 7)
        | (static_cast<uint64_t>(owner.subchunk) << 3)
        | static_cast<uint64_t>(static_cast<int>(owner.block_class));
}

ShapeOwner UnpackUserData(uint64_t data) {
    ShapeOwner owner;
    owner.coord = ChunkCoord(static_cast<int>(static_cast<int64_t>((data >> 36) & 0x1FFFFF) - kChunkXZBias),
                             static_cast<int>((data >> 7) & 0xFF),
                             static_cast<int>(static_cast<int64_t>((data >> 15) & 0x1FFFFF) - kChunkXZBias));
    owner.subchunk = static_cast<uint32_t>((data >> 3) & 0xF);
    owner.block_class = static_cast<BlockClass>(data & 0x7);
    return owner;
}

// The triangles [first, first + count) of a subchunk mesh as one mesh shape.
// The vertices are rebased on the subchunk origin, so the shape has small
// local coordinates. Returns null when Jolt rejects the mesh.
jph::Ref<jph::Shape> BuildClassShape(const VoxelMesh& mesh, uint32_t first, uint32_t count,
                                     const glm::ivec3& subchunk_origin) {
    jph::VertexList vertices;
    jph::IndexedTriangleList triangles;
    triangles.resize(count);
    std::vector<int32_t> remap(mesh.vertices.size(), -1);
    uint32_t vertex_count = 0;
    for (uint32_t t = 0; t < count; ++t) {
        jph::IndexedTriangle& triangle = triangles[t];
        for (int k = 0; k < 3; ++k) {
            const uint32_t index = mesh.indices[static_cast<size_t>(first + t) * 3 + static_cast<size_t>(k)];
            if (remap[index] < 0) {
                remap[index] = static_cast<int32_t>(vertex_count++);
                const glm::vec3 p = mesh.vertices[index].position - glm::vec3(subchunk_origin);
                vertices.push_back(jph::Float3(p.x, p.y, p.z));
            }
            triangle.mIdx[k] = static_cast<uint32_t>(remap[index]);
        }
    }
    // Active edges serve contact simulation; a query never reads them.
    jph::MeshShapeSettings settings(std::move(vertices), std::move(triangles));
    settings.mActiveEdgeCosThresholdAngle = -1.0f;
    jph::Shape::ShapeResult result = settings.Create();
    if (result.HasError()) {
        MI_WARN("VoxelPhysicsWorld: mesh shape build failed: {}", result.GetError().c_str());
        return {};
    }
    return result.Get();
}

} // namespace

// The static bodies of one chunk, per subchunk and block class.
struct ChunkBodies {
    std::vector<jph::Ref<jph::Shape>> shapes;
    std::vector<jph::BodyID> bodies;
};

struct VoxelPhysicsWorld::Impl {
    // Jolt needs the three tables for the lifetime of the system, so the
    // system is declared last and destroyed first.
    std::unique_ptr<jph::BroadPhaseLayerInterfaceTable> broad_phase_layers;
    std::unique_ptr<jph::ObjectLayerPairFilterTable> layer_pairs;
    std::unique_ptr<jph::ObjectVsBroadPhaseLayerFilterTable> layer_filter;
    std::unique_ptr<jph::PhysicsSystem> system;

    std::unordered_map<ChunkCoord, ChunkBodies, ChunkCoordHash> chunks;
    uint32_t body_count {0};
    // Bodies added since the last broad phase optimization, and when the
    // oldest of them was added.
    uint32_t fresh_bodies {0};
    std::chrono::steady_clock::time_point first_fresh_time {};
    bool body_limit_warned {false};
    // The longest build of a chunk and of a single shape.
    uint32_t slowest_chunk_micros {0};
    uint32_t slowest_chunk_triangles {0};
    uint32_t slowest_shape_micros {0};
    uint32_t slowest_shape_triangles {0};

    void RemoveBodies(ChunkBodies& chunk) {
        jph::BodyInterface& bodies = system->GetBodyInterface();
        for (const jph::BodyID& id : chunk.bodies) {
            bodies.RemoveBody(id);
            bodies.DestroyBody(id);
        }
        body_count -= static_cast<uint32_t>(chunk.bodies.size());
        chunk.bodies.clear();
        chunk.shapes.clear();
    }
};

mi::TRef<VoxelPhysicsWorld> VoxelPhysicsWorld::Create() {
    return mi::TRef<VoxelPhysicsWorld>(new VoxelPhysicsWorld());
}

VoxelPhysicsWorld::VoxelPhysicsWorld() : impl_(std::make_unique<Impl>()) {
    impl_->first_fresh_time = std::chrono::steady_clock::now();
    // The startup order Jolt documents: allocator, factory, types.
    InstallJoltAllocator();
    jph::Factory::sInstance = new jph::Factory;
    jph::RegisterTypes();

    const uint32_t class_count = static_cast<uint32_t>(kClassCount);
    impl_->broad_phase_layers = std::make_unique<jph::BroadPhaseLayerInterfaceTable>(class_count, kTreeCount);
    for (int c = 0; c < kClassCount; ++c) {
        const BlockClass cls = static_cast<BlockClass>(c);
        impl_->broad_phase_layers->MapObjectToBroadPhaseLayer(LayerOf(cls), TreeOf(cls));
    }
    impl_->layer_pairs = std::make_unique<jph::ObjectLayerPairFilterTable>(class_count);
    impl_->layer_filter = std::make_unique<jph::ObjectVsBroadPhaseLayerFilterTable>(
        *impl_->broad_phase_layers, kTreeCount, *impl_->layer_pairs, class_count);
    impl_->system = std::make_unique<jph::PhysicsSystem>();
    // No body pairs or contact constraints: nothing is simulated.
    impl_->system->Init(kMaxBodies, 1, 0, 0, *impl_->broad_phase_layers, *impl_->layer_filter, *impl_->layer_pairs);
}

VoxelPhysicsWorld::~VoxelPhysicsWorld() {
    for (auto& [coord, chunk] : impl_->chunks) {
        impl_->RemoveBodies(chunk);
    }
    impl_->chunks.clear();
    impl_->system.reset();
    impl_->layer_filter.reset();
    impl_->layer_pairs.reset();
    impl_->broad_phase_layers.reset();
    jph::UnregisterTypes();
    delete jph::Factory::sInstance;
    jph::Factory::sInstance = nullptr;
}

void VoxelPhysicsWorld::SetChunkMesh(const ChunkCoord& coord, const VoxelMeshJobResult& mesh) {
    if (!ChunkCoordFitsUserData(coord)) {
        MI_WARN("VoxelPhysicsWorld: chunk ({}, {}, {}) is out of the range a body can name", coord.x, coord.y,
                coord.z);
        return;
    }

    // The previous bodies go first, so the new ones never share the trees
    // with stale geometry.
    const auto old = impl_->chunks.find(coord);
    if (old != impl_->chunks.end()) {
        impl_->RemoveBodies(old->second);
        impl_->chunks.erase(old);
    }

    ChunkBodies replacement;
    const auto build_start = std::chrono::steady_clock::now();
    uint32_t chunk_triangles = 0;
    uint32_t slowest_shape = 0;
    uint32_t slowest_shape_triangles = 0;
    jph::BodyInterface& bodies = impl_->system->GetBodyInterface();
    const glm::ivec3 chunk_origin = ChunkCoordToBlockOrigin(coord);
    for (uint32_t s = 0; s < mesh.subchunk_meshes.size() && s < kSubChunksPerChunk; ++s) {
        // The limit stays below Jolt's own, which it reports with an
        // assertion only. The chunk keeps the bodies built so far.
        if (impl_->body_count + static_cast<uint32_t>(replacement.bodies.size()) >= kMaxBodies) {
            if (!impl_->body_limit_warned) {
                MI_WARN("VoxelPhysicsWorld: {} bodies is the limit; chunks get no collision geometry "
                        "until others unload",
                        kMaxBodies);
                impl_->body_limit_warned = true;
            }
            break;
        }
        const VoxelMesh& subchunk = mesh.subchunk_meshes[s];
        if (subchunk.IsEmpty()) continue;
        const glm::ivec3 subchunk_origin = SubChunkIndexToChunkLocalOrigin(static_cast<uint8_t>(s));
        const glm::ivec3 world_position = chunk_origin + subchunk_origin;
        for (int c = 0; c < kClassCount; ++c) {
            const BlockClass cls = static_cast<BlockClass>(c);
            const uint32_t count = subchunk.GetTriangleCount(cls);
            if (count == 0) continue;
            const auto shape_start = std::chrono::steady_clock::now();
            jph::Ref<jph::Shape> shape = BuildClassShape(subchunk, subchunk.GetFirstTriangle(cls), count,
                                                         subchunk_origin);
            const auto shape_micros = static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - shape_start).count());
            if (shape_micros > slowest_shape) {
                slowest_shape = shape_micros;
                slowest_shape_triangles = count;
            }
            if (shape.GetPtr() == nullptr) continue;
            chunk_triangles += count;

            // A whole number of blocks, so Jolt holds the position exactly.
            jph::BodyCreationSettings settings(
                shape, jph::RVec3(world_position.x, world_position.y, world_position.z),
                jph::Quat::sIdentity(), jph::EMotionType::Static, LayerOf(cls));
            ShapeOwner owner;
            owner.coord = coord;
            owner.subchunk = s;
            owner.block_class = cls;
            settings.mUserData = PackUserData(owner);
            replacement.shapes.push_back(std::move(shape));
            replacement.bodies.push_back(bodies.CreateAndAddBody(settings, jph::EActivation::DontActivate));
        }
    }

    const auto chunk_micros = static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - build_start).count());
    if (chunk_micros > impl_->slowest_chunk_micros) {
        impl_->slowest_chunk_micros = chunk_micros;
        impl_->slowest_chunk_triangles = chunk_triangles;
    }
    if (slowest_shape > impl_->slowest_shape_micros) {
        impl_->slowest_shape_micros = slowest_shape;
        impl_->slowest_shape_triangles = slowest_shape_triangles;
    }
    if (replacement.bodies.empty()) return;
    const auto now = std::chrono::steady_clock::now();
    if (impl_->fresh_bodies == 0) impl_->first_fresh_time = now;
    impl_->fresh_bodies += static_cast<uint32_t>(replacement.bodies.size());
    impl_->body_count += static_cast<uint32_t>(replacement.bodies.size());
    impl_->chunks.emplace(coord, std::move(replacement));
}

void VoxelPhysicsWorld::RemoveChunk(const ChunkCoord& coord) {
    const auto it = impl_->chunks.find(coord);
    if (it == impl_->chunks.end()) return;
    impl_->RemoveBodies(it->second);
    impl_->chunks.erase(it);
}

bool VoxelPhysicsWorld::RayCast(const glm::dvec3& origin, const glm::vec3& direction, float max_distance,
                                BlockClassMask classes, VoxelPickHit& hit) const {
    const jph::RVec3 jolt_origin(origin.x, origin.y, origin.z);
    // The ray is as long as the reach; Jolt reports the hit as a fraction of it.
    const jph::Vec3 jolt_direction(direction.x * max_distance, direction.y * max_distance,
                                   direction.z * max_distance);
    jph::RayCastSettings settings;
    settings.mBackFaceModeTriangles = jph::EBackFaceMode::IgnoreBackFaces;
    jph::ClosestHitCollisionCollector<jph::CastRayCollector> collector;
    ClassMaskBroadPhaseFilter broad_phase_filter(classes);
    ClassMaskObjectLayerFilter layer_filter(classes);
    impl_->system->GetNarrowPhaseQuery().CastRay(jph::RRayCast(jolt_origin, jolt_direction), settings, collector,
                                                 broad_phase_filter, layer_filter);
    if (!collector.HadHit()) return false;

    // The world changes only between queries, so the body is still there.
    jph::BodyLockRead lock(impl_->system->GetBodyLockInterface(), collector.mHit.mBodyID);
    if (!lock.Succeeded()) return false;
    const jph::Body& body = lock.GetBody();
    const jph::RRayCast ray(jolt_origin, jolt_direction);
    const jph::Vec3 surface_normal =
        body.GetWorldSpaceSurfaceNormal(collector.mHit.mSubShapeID2, ray.GetPointOnRay(collector.mHit.mFraction));
    const ShapeOwner owner = UnpackUserData(body.GetUserData());

    // The hit point relative to the subchunk origin, in double. Jolt's bodies
    // are not rotated, so the surface normal is the local one.
    const glm::ivec3 subchunk_world =
        ChunkCoordToBlockOrigin(owner.coord) + SubChunkIndexToChunkLocalOrigin(static_cast<uint8_t>(owner.subchunk));
    const glm::dvec3 subchunk_origin = glm::dvec3(subchunk_world);
    const float fraction = collector.mHit.mFraction;
    glm::ivec3 local {};
    for (int a = 0; a < 3; ++a) {
        const double component = jolt_origin[a]
            + static_cast<double>(fraction) * static_cast<double>(jolt_direction[a]) - subchunk_origin[a];
        // Step back into the block the face belongs to before flooring.
        int block = static_cast<int>(std::floor(component - 1e-3 * surface_normal[a]));
        if (std::abs(surface_normal[a]) < 0.5f) {
            // A ray over an edge of the subchunk lands on the boundary of the
            // face it hit. That face lies inside the subchunk, so the block is
            // the first or the last one along this axis.
            block = std::clamp(block, 0, static_cast<int>(kSubChunkSize) - 1);
        }
        local[a] = block;
    }
    const int unit = static_cast<int>(kSubChunkSize);
    if (local.x < 0 || local.x >= unit || local.y < 0 || local.y >= unit || local.z < 0 || local.z >= unit) {
        MI_WARN("VoxelPhysicsWorld: hit block ({}, {}, {}) of subchunk {} lies outside the subchunk", local.x, local.y,
                local.z, owner.subchunk);
        return false;
    }

    hit.block = subchunk_world + local;
    hit.normal = glm::ivec3(glm::round(surface_normal.GetX()), glm::round(surface_normal.GetY()),
                            glm::round(surface_normal.GetZ()));
    hit.block_class = owner.block_class;
    hit.distance = fraction * max_distance;
    return true;
}

void VoxelPhysicsWorld::Maintain() {
    if (impl_->fresh_bodies == 0) return;
    const auto now = std::chrono::steady_clock::now();
    if (impl_->fresh_bodies < kOptimizeFreshBodies && now - impl_->first_fresh_time < kOptimizeWait) return;
    impl_->system->OptimizeBroadPhase();
    impl_->fresh_bodies = 0;
}

uint32_t VoxelPhysicsWorld::GetChunkCount() const {
    return static_cast<uint32_t>(impl_->chunks.size());
}

uint32_t VoxelPhysicsWorld::GetBodyCount() const {
    return impl_->body_count;
}

VoxelPhysicsWorld::BuildStats VoxelPhysicsWorld::GetBuildStats() const {
    return {impl_->slowest_chunk_micros, impl_->slowest_chunk_triangles, impl_->slowest_shape_micros,
            impl_->slowest_shape_triangles};
}

uint32_t VoxelPhysicsWorld::GetUnoptimizedBodyCount() const {
    return impl_->fresh_bodies;
}

MACROMC_NAMESPACE_END
