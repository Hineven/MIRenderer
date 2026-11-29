/*
 * Created: 2025/4/14
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_RENDERABLE_H
#define MI_RENDERABLE_H

#include <core/base.h>
#include <core/common.h>
#include <core/infra.h>
#include <core/refcounted.h>
#include <rhi/rhi_fwd.h>
#include <rhi/rhi_as_types.h>

#include <span>

#include <renderer/mi_renderer_fwd.h>
#include <renderer/mi_renderer_types.h>
#include <renderer/mi_transform.h>
#include <renderer/mi_aabb.h>
#include <renderer/mi_delayed_destruction.h>

#include "../../shaders/shared/SharedRenderable.hlsl"

MI_NAMESPACE_BEGIN

// One BLAS instance's full description for TLAS/PTLAS gathering. PTLAS instance
// requires BLAS device address + transform + customIndex + mask + SBT offset +
// partitionIndex + explicitAABB. The legacy single-BLAS path (GetBLAS +
// GetInstanceCustomIndex) is equivalent to one global-partition instance.
struct RenderableBLASInstance {
    // Non-owning. DeviceScene's PTLAS reference set extends this BLAS lifetime
    // across build and trace submissions after the renderer gathers instances.
    RHIAccelerationStructure * blas {nullptr};
    WorldBaseTransform transform {};   // integer world base + local-to-base transform
    uint32_t  instance_custom_index {0};
    uint8_t   instance_mask {0xFF};
    uint32_t  instance_contribution_to_hit_group_index {0};  // SBT offset
    uint32_t  partition_index {0};   // non-global: allocator-assigned; global: special value
    WorldAABB explicit_aabb {};      // authoritative world-space bounds (PTLAS converts per render base)
};

enum class RenderableFlagBits : uint32_t {
    kNone = 0,
    kVisible = 1 << 0,
    kRayTraced = 1 << 1,
};

MAKE_FLAGS(Renderable);

// Note: Renderable instances are created by the Scene, but the scene does not own them. They are owned by TRef pointers.
// Once the reference count drops to zero, the renderable will unregister itself from the scene and delete itself automatically.
// Keep a list of renderable handles if you wish to make them stay alive.
class Renderable : public DelayedDestructionResource {
public:
    friend Scene;

    virtual ~Renderable();

    // Invisible renderables wont be rendered & taken into consideration by lighting.
    FORCEINLINE bool IsVisible() const { return flags_ & RenderableFlagBits::kVisible; }
    FORCEINLINE void SetVisible(bool visible) {
        if (visible) {
            flags_ |= RenderableFlagBits::kVisible;
        } else {
            flags_ &= ~RenderableFlagBits::kVisible;
        }
    }
    // Dirty means that the renderer will make a call to Update before rendering.
    FORCEINLINE bool IsDirty () const { return dirty_; }
    FORCEINLINE void SetDirty (bool dirty = true) { dirty_ = dirty; }

    // If the renderable is ray-traced. Ray traced renderables must override GetBLAS() and GetInstanceCustomIndex().
    FORCEINLINE bool IsRayTraced () const { return flags_ & RenderableFlagBits::kRayTraced; }
    FORCEINLINE void SetRayTraced (bool ray_traced) {
        if (ray_traced != IsRayTraced()) {
            if (ray_traced) {
                flags_ |= RenderableFlagBits::kRayTraced;
            } else {
                flags_ &= ~RenderableFlagBits::kRayTraced;
            }
            SetDirty();
        }
    }

    // **Deprecated**: Legacy renderables that only have 1 non-partitioned BLAS per renderable implement this function.
    virtual RHIAccelerationStructure * GetBLAS () const { return nullptr; }

    // Override the functions if the renderable can be ray-traced.
    virtual RHIASGeometryInstanceFlags GetASGeometryInstanceFlags () const { return RHIASGeometryInstanceFlagBits::kNone; }

    // ---- Multi-BLAS instance gathering (TLAS/PTLAS) ----
    // A renderable contributes zero or more BLAS instances to the TLAS/PTLAS.
    // Two categories:
    //   - Global partition instances: each is an independent dynamic instance
    //     (does not occupy a partition slot). The legacy single-BLAS renderables
    //     (StaticMesh etc.) use this with one element.
    //   - Partitioned instances: each belongs to an allocator-assigned partition
    //     (supports PTLAS partial rebuild). GigaVoxel (per-chunk BLAS) uses this.
    // The returned span must remain valid until the next Update(); renderables
    // that override these must maintain a stable backing buffer.
    // Default: no instances (subclasses provide via GetBLAS legacy path or these).
    virtual std::span<const RenderableBLASInstance> GetGlobalBLASInstances () const { return {}; }
    virtual std::span<const RenderableBLASInstance> GetPartitionedBLASInstances () const { return {}; }

    constexpr static uint32_t kInvalidRenderableIndex = 0xFFFFFFFFu;
    // GetInstanceCustomIndex returns the value packed into the RT
    // instance_custom_index (24-bit). The contract is PER-RENDERABLE-TYPE:
    //   - StaticMesh / VolumeGrid: the full 24 bits are the plain RenderableIndex.
    //   - GigaVoxel: [RTHeaderIndex:8][chunk_header_index:16] (encoded in
    //     GigaVoxelInstance::RebuildCachedInstances; GetInstanceCustomIndex is
    //     only used by the legacy single-BLAS path and returns the plain index).
    // Renderable type is determined by the SBT hit group, not by any bits here.
    virtual uint32_t GetInstanceCustomIndex () const { return kInvalidRenderableIndex; }

    // Returns the ray-traced renderable class index for SBT hit group selection.
    // Must be overridden by all ray-traced renderable types. Returns the index
    // matching RayTracedRenderableClassRegistry registration order.
    virtual uint32_t GetRayTracedClassIndex () const { return kInvalidRenderableIndex; }

    FORCEINLINE uint32_t GetHash() const { return hash_; }

    virtual bool IsEmpty () const ;

    FORCEINLINE bool IsTransformDirty () const { return transform_dirty_; }
    FORCEINLINE void SetTransformDirty (bool dirty = true) { transform_dirty_ = dirty; }
    FORCEINLINE bool ClearTransformDirty () {
        bool was_dirty = transform_dirty_;
        transform_dirty_ = false;
        return was_dirty;
    }
    FORCEINLINE RenderableType GetType() const { return type_; }

    // Called for dirty renderables before rendering each frame by the renderer.
    virtual void Update (RendererView * view, RenderGraphBuilder& builder) = 0;

    FORCEINLINE void SetTransform (const Transform& transform) {
        transform_dirty_ = true;
        base_transform_dirty_ = true;
        transform_ = transform;
    }
    FORCEINLINE const Transform& GetTransform () const {
        return transform_;
    }

    FORCEINLINE const WorldBaseTransform & GetBaseTransform () const {
        if (base_transform_dirty_) {
            base_transform_ = WorldBaseTransform::FromTransform(transform_);
            base_transform_dirty_ = false;
        }
        return base_transform_;
    }

    FORCEINLINE Transform & EditTransform () {
        transform_dirty_ = true;
        base_transform_dirty_ = true;
        return transform_;
    }

    // Index of the renderable within its world
    FORCEINLINE uint32_t GetIndex () const {
        mi_assert(index_keeper_ && index_keeper_->Get() != UINT32_MAX, "Index is not set.");
        return index_keeper_ ? index_keeper_->Get() : UINT32_MAX;
    }

    template<typename T>
    FORCEINLINE T* As () {
        if (type_ == T::kRenderableType) {
            return static_cast<T*>(this);
        }
        return nullptr;
    }

    virtual RenderableHeader GetDeviceRenderableHeader () const ;

    FORCEINLINE bool IsValid () const {
        return index_keeper_ && (index_keeper_->Get() != UINT32_MAX);
    }

    FORCEINLINE const AABB & GetAABB () const {
        return aabb_;
    }

    FORCEINLINE virtual WorldAABB GetWorldAABB () const {
        return aabb_.Transformed(transform_);
    }

    FORCEINLINE RenderableFlags GetRenderableFlags () const { return flags_; }

    FORCEINLINE bool IsBLASUpdated () const { return blas_updated_; }
    FORCEINLINE void SetBLASUpdated (bool updated = true) { blas_updated_ = updated; }

protected:

    Transform transform_ {};
    mutable WorldBaseTransform base_transform_ {};
    mutable bool base_transform_dirty_ {true};
    Scene * scene_;

    // Keep the index of the renderable in the scene, delayed release.
    TRef<TDelayedReleaseKeeper<Scene>> index_keeper_;

    uint32_t hash_ {0};

    RenderableFlags flags_ {RenderableFlagBits::kVisible | RenderableFlagBits::kRayTraced};

    // Axis-aligned bounding box of the renderable in object space, used for culling & bounds calculation
    // Should be updated in Update().
    AABB aabb_ {};

    // Dirty means the data associated with the renderable (except transform) needs to be updated on device.
    bool dirty_ {true};

    // Is BLAS updated? If it is updated at some point, this should be set to true to notify the renderer to rebuild TLAS.
    bool blas_updated_ {true};

    // Transform dirty means the transform has changed.
    bool transform_dirty_ {true};

    RenderableType type_ {RenderableType::kStaticMeshInstance};

    Renderable(RenderableType type, Scene * scene);

    void QueueForDestruction() const override;

};

MI_NAMESPACE_END

#endif //MI_RENDERABLE_H
