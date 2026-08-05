/*
 * Created: 2025/4/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_WORLD_H
#define MI_WORLD_H

#include <set>
#include <stack>
#include <vector>
#include <random>
#include <core/base.h>
#include <core/refcounted.h>
#include <core/util/slot_allocator.h>
#include <core/infra.h>
#include <rhi/rhi_fwd.h>

#include <renderer/mi_renderer_fwd.h>
#include <renderer/mi_renderable.h>
#include <renderer/mi_lights.h>
#include <renderer/mi_aabb.h>

MI_NAMESPACE_BEGIN
// Integrated class managing the rendering world. This class is not for general use and should only be used
// for rendering. Scene management is not its responsibility.
// It is responsible for holding renderables and rendering resources of a scene.
class DeviceScene : public NonCopyable, public NonMovable, public RefCounted<true> {
public:
    friend class Renderable;
    friend struct RendererView;
    friend class Renderer;
    friend class Scene;

protected:

    DeviceScene();
    ~DeviceScene();

    // Indexed with renderable index.
    TRef<RHIBuffer> d_renderable_transforms_; // Array of float3x4 matrices (to world)
    TRef<RHIBuffer> d_renderable_inverse_transforms_; // Array of float3x4 matrices (to local)
    TRef<RHIBuffer> d_renderable_normal_transforms_;
    TRef<RHIBuffer> d_renderable_headers_;

    // Top level acceleration structure for ray-traced objects
    TRef<RHIAccelerationStructure> TLAS_;
    // Keep a hash value for TLAS update / rebuild decision.
    // The hash value is updated within the renderer when the TLAS is built.
    uint32_t TLAS_vrt_hash_ {};

    // Partitioned TLAS for per-partition rebuilds (GigaVoxel per-chunk instances).
    // Single-buffered, mirroring the legacy KHR TLAS approach: the same PTLAS is
    // both the source (previous frame's state) and the destination of an update
    // build. The NV PTLAS spec permits src == dst (in-place update); an initial
    // build uses src == nullptr. Capacity is tracked below to decide Build vs Update.
    TRef<RHIPartitionedTLAS> PTLAS_;
    bool ptlas_allocated_ {false};  // whether PTLAS backing buffers exist
    uint32_t ptlas_partition_count_ {0};  // capacity tracking for rebuild decisions
    uint32_t ptlas_instance_count_ {0};

    // Track last built TLAS instance count to decide Build vs Update.
    // Vulkan requires the number of primitives (instances) to remain the same for Update mode.
    // Initialize to an invalid value to force a Build on first use.
    uint32_t tlas_instance_count_ = UINT32_MAX;
};

// Device light structure used for light sampling. Held by the scene and organizes all lights.
class DeviceLightStructure : public NonMovable, public NonCopyable, public RefCounted<true> {
public:
    TRef<DeviceUberBufferInterface> lights_uber_buffer_; // A list of all area lights

};

class Scene : public NonMovable, public NonCopyable, public IDeferredFreeOwner {
public:
    friend class Renderable;

    // Visibility buffer x-channel reserves 20 bits for the renderable index
    // (DrawStaticMeshes.hlsl DecodeVisibility: RenderableIndex = x & 0xFFFFFu).
    // The remaining 12 bits of x carry the renderable type. Note the RT
    // instance_custom_index is a separate 24-bit field and is NOT bit-width
    // aligned with this (StaticMesh/VolumeGrid use the full 24 bits there).
    constexpr static uint32_t kMaxNumRenderablesMax = 1 << 20;
    // Limit to a smaller number for memory efficiency. This can be increased if needed.
    constexpr static uint32_t kMaxNumRenderables = 4096;

    static_assert(kMaxNumRenderables <= kMaxNumRenderablesMax,
        "Max number of renderables exceeds visibility buffer design limit.");

    Scene();
    ~Scene();

    FORCEINLINE const std::vector<Renderable*> & GetRenderables () const {
        return renderables_;
    }
    FORCEINLINE Renderable * GetRenderableByIndex (uint32_t index) const {
        if (index >= renderables_.size()) return nullptr;
        return renderables_[index];
    }

    void SetSkyCube (Texture * texture) ;

    FORCEINLINE Texture * GetSkyTexture () const {
        return sky_cube_.Raw();
    }

    FORCEINLINE DeviceScene * GetDeviceScene () const {
        return device_scene_.Raw();
    }

    // Create the scene on the device.
    // Unlike geometry & material, device static mesh & device scene are manually
    // updated in the renderer. See renderer implementation for details.
    void CreateOnDevice () ;

    FORCEINLINE const AABB & GetAABB () const {
        return aabb_;
    }

    void UpdateAABB () ;

    // Implement IDeferredFreeOwner for delayed destruction of renderable indices
    void EnqueueForDelayedDestruction(DelayedDestructionResource *obj) override;

    void AdvanceFrameForDelayedDestruction() override;

    // Force-delete all delayed destruction objects immediately.
    // Intended for shutdown path where no more frames will be advanced.
    void ForceFlushDelayedDestruction();

    DirectionalLight directional_light_{};

    FORCEINLINE void SetStructuralHash (uint32_t hash) {
        structural_hash_ = hash;
    }

    FORCEINLINE uint32_t GetStructuralHash () const {
        return structural_hash_;
    }

protected:

    AABB aabb_;

    TRef<Texture> sky_cube_;

    std::vector<Renderable*> renderables_;
    std::mt19937 renderable_hash_generator {12345};

    // The scene structural hash value. If any structural change happens (e.g. renderable added/removed,
    // geometry insertion / modification, visibility change, material flag change, etc.), this value should be updated.
    // It is updated externally by the renderer.
    uint32_t structural_hash_ {};

    DelayedDestructionQueue delayed_destruction_;

    TRef<TDelayedReleaseKeeper<Scene>> AllocateRenderableSlot () ;
    uint32_t NextRenderableHash () {
        return renderable_hash_generator();
    }
    // De-allocate the renderable slot at the given index.
    // This is deferred to the next frame after the renderable is removed from the scene.
    FORCEINLINE void FreeRenderabeIndex (uint32_t index) {
        renderable_slots_.FreeSlot(index);
    }

    // Register the renderable at the given index. This is executed immediately after allocation by the Renderble constructor.
    FORCEINLINE void RegisterRenderableAtIndex (uint32_t index, Renderable * renderable) {
        mi_check(index < kMaxNumRenderables, "Renderable index exceeds maximum number of renderables.");
        if (renderables_.size() <= index) {
            renderables_.resize(index + 1);
        }
        renderables_[index] = renderable;
    }
    // Un-register the renderable at the given index without freeing the slot.
    // This is executed immediately after the reference count of a renderable approaches zero.
    FORCEINLINE void UnregisterRenderableAtIndex (uint32_t index) {
        if (index < renderables_.size()) {
            renderables_[index] = nullptr;
        }
    }

    SlotAllocator renderable_slots_;

    TRef<DeviceScene> device_scene_;

};

MI_NAMESPACE_END

#endif //MI_WORLD_H
