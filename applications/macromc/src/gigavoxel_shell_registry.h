/*
 * Created: 2026/06/18
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_GIGAVOXEL_SHELL_REGISTRY_H
#define MACROMC_GIGAVOXEL_SHELL_REGISTRY_H

#include <unordered_map>

#include "core/base.h"
#include "core/refcounted.h"
#include "renderer/mi_giga_voxel.h"
#include "world/types.h"

#include "render_command.h"

MACROMC_NAMESPACE_BEGIN

// =============================================================================
// GigaVoxelShellRegistry — render-thread-side owner of GigaVoxel shells.
//
// Maps each ShellId to its GigaVoxelInstance (one instance per shell; the shell
// is the data source, the instance is the render projection). Lives INSIDE the
// RenderThreadContext and is driven by RenderCommand dispatch — it never sees
// the gameplay thread.
//
// Ownership: the registry owns the TRef<GigaVoxelInstance> per shell. Each
// instance owns its TRef<GigaVoxel> asset (mirrors StaticMesh/StaticMeshInstance:
// the asset knows nothing about its instance). Destroying a shell drops the
// instance, which delayed-frees via the render thread's recycle queue and in
// turn releases the asset.
//
// Threading: all methods are render-thread-only (called from
// RenderThreadContext::ApplyCommand / the render loop).
// =============================================================================
class GigaVoxelShellRegistry : public mi::NonCopyable, public mi::NonMovable {
public:
    explicit GigaVoxelShellRegistry(mi::Scene * scene);
    ~GigaVoxelShellRegistry();

    // Command handlers (one per shell-level RenderCommand). Idempotent where it
    // makes sense: Create on an existing shell replaces it; Destroy on an
    // unknown shell is a no-op.
    void HandleCommand(const CreateGigaVoxelShellCmd & cmd);
    void HandleCommand(const DestroyGigaVoxelShellCmd & cmd);
    // Returns false only when the upload should be retried with the same payload.
    // Missing shells and malformed commands are terminal for that command.
    bool HandleCommand(UploadChunkMeshCmd & cmd, bool log_failure = true);
    void HandleCommand(UpdateSubchunkMeshCmd & cmd);
    void HandleCommand(const DestroyChunkMeshCmd & cmd);

    bool Has(ShellId shell) const { return shells_.count(shell) > 0; }
    size_t GetShellCount() const { return shells_.size(); }
    void DumpDebugInfo() const;

private:
    // Stable, injective 2D key; the renderer only uses it as an opaque map key.
    // NOTE: unrelated to the renderer-side per-chunk indexing (header index /
    // RT customIndex) despite the similar names.
    static mi::GigaVoxelChunkId EncodeChunkId(const ChunkCoord & c) {
        constexpr uint32_t kAxisMask = 0xFFFFFFu;
        return (static_cast<mi::GigaVoxelChunkId>(static_cast<uint32_t>(c.x) & kAxisMask) << 24)
             |  static_cast<mi::GigaVoxelChunkId>(static_cast<uint32_t>(c.z) & kAxisMask);
    }

    mi::Scene * scene_ = nullptr;
    std::unordered_map<ShellId, mi::TRef<mi::GigaVoxelInstance>> shells_;
    // Dense shell index allocator (0..255, the low 8 bits of instance customIndex).
    // One per shell that has a GigaVoxel asset. Recycled on shell destroy.
    // Stored alongside the asset so HandleCommand(Create/Destroy) manages it.
    std::unordered_map<ShellId, uint8_t> shell_indices_;
    std::vector<uint8_t> shell_index_free_;
};

MACROMC_NAMESPACE_END

#endif // MACROMC_GIGAVOXEL_SHELL_REGISTRY_H
