/*
 * Created: 2026/12/04
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_PHYSICS_VOXEL_PHYSICS_WORLD_H
#define MACROMC_PHYSICS_VOXEL_PHYSICS_WORLD_H

#include <memory>

#include <glm/glm.hpp>

#include "core/refcounted.h"
#include "macromc/macromc.h"
#include "meshing/types.h"
#include "registry/types.h"
#include "world/chunk_coord.h"

MACROMC_NAMESPACE_BEGIN

// A hit of a ray cast against the block world.
struct VoxelPickHit {
    // The block the ray reached, in world block coordinates.
    glm::ivec3 block {};
    // Outward normal of the hit face. block + normal is the block in front
    // of it.
    glm::ivec3 normal {};
    // Class of the block the hit face belongs to.
    BlockClass block_class {BlockClass::kOpaque};
    // Distance from the ray origin, in meters.
    float distance {0.0f};
};

// =============================================================================
// VoxelPhysicsWorld: static block geometry for CPU ray queries (Jolt Physics).
//
// The world holds the meshed chunks of the streaming envelope. Per subchunk
// and block class with triangles it keeps one static mesh shape. The classes
// that block movement sit in the broad phase tree that every query walks by
// default; the other classes share a second tree, which only a query naming
// them visits (see BlockClassMask).
//
// Coordinates: the methods take world positions in double. Jolt is built with
// JPH_DOUBLE_PRECISION (the build checks for it), so body positions and ray
// origins keep that precision however far the player is from the world
// origin. The vertices of a shape lie relative to its subchunk, in float.
//
// Nothing is simulated: PhysicsSystem::Update is never called, and a body
// answers queries from the moment it is added.
//
// Thread contract: every method runs on the gameplay thread (the main thread
// in bypass mode), like the streaming that feeds it.
// =============================================================================
class VoxelPhysicsWorld : public mi::RefCounted<> {
public:
    // Jolt registers its allocator and types process-wide, so one world
    // exists at a time.
    static mi::TRef<VoxelPhysicsWorld> Create();
    ~VoxelPhysicsWorld() override;

    // Drops what the world held for the chunk, then builds a static body from
    // the triangles of every subchunk and block class of `mesh`.
    void SetChunkMesh(const ChunkCoord& coord, const VoxelMeshJobResult& mesh);

    void RemoveChunk(const ChunkCoord& coord);

    // Casts a ray from `origin` along the unit vector `direction`. Returns
    // true when the ray reaches a triangle of a class in `classes` within
    // `max_distance` meters, and `hit` names the block of the nearest such
    // triangle. A face is hit from the side it looks at only.
    bool RayCast(const glm::dvec3& origin, const glm::vec3& direction, float max_distance,
                 BlockClassMask classes, VoxelPickHit& hit) const;

    // Runs the broad phase optimization that is due, if any. Jolt scans every
    // body added since the last one on each query, while an optimization
    // costs time in proportion to all bodies, so one runs once enough bodies
    // accumulated or when the oldest has waited for a while. Call it once per
    // tick, after the chunks of the tick were set.
    void Maintain();

    uint32_t GetChunkCount() const;
    uint32_t GetBodyCount() const;
    // Bodies added since the last broad phase optimization. Every query
    // scans them.
    uint32_t GetUnoptimizedBodyCount() const;

    // How long the longest builds took, since the world was created.
    struct BuildStats {
        uint32_t chunk_micros = 0;
        uint32_t chunk_triangles = 0;
        uint32_t shape_micros = 0;
        uint32_t shape_triangles = 0;
    };
    BuildStats GetBuildStats() const;

private:
    VoxelPhysicsWorld();

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

MACROMC_NAMESPACE_END

#endif // MACROMC_PHYSICS_VOXEL_PHYSICS_WORLD_H
