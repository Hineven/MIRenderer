/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_DRAW_REGISTRY_ADAPTER_H
#define MI_DRAW_REGISTRY_ADAPTER_H

#include <vector>

#include <core/base.h>
#include <core/refcounted.h>
#include <renderer/mi_renderer_fwd.h>

MI_NAMESPACE_BEGIN

class DrawRegistry;
class DeviceBindlessResourceAllocator;

// Translates scene and GigaVoxel content changes into persistent draw records.
// Sync runs on the render thread after renderable updates and before draw emission.
class DrawRegistryAdapter : public RefCounted<>, public NonCopyable, public NonMovable {
public:
    struct Stats {
        uint64_t sync_count = 0;
        uint64_t giga_voxel_dirty_chunks = 0;
        uint64_t giga_voxel_initial_nodes = 0;
        uint64_t static_mesh_refreshes = 0;
        uint64_t removed_items = 0;
        uint64_t content_revision = 0;
    };

    explicit DrawRegistryAdapter(DrawRegistry & registry, DeviceBindlessResourceAllocator * device_allocator);
    ~DrawRegistryAdapter();

    void Sync(const std::vector<Renderable *> & renderables);
    const Stats & GetStats() const;

private:
    struct Impl;
    TRef<Impl> impl_;
};

MI_NAMESPACE_END

#endif // MI_DRAW_REGISTRY_ADAPTER_H
