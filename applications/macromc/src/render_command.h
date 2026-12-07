/*
 * Created: 2026/06/18
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_RENDER_COMMAND_H
#define MACROMC_RENDER_COMMAND_H

#include <variant>
#include <vector>

#include "core/util/queue.h"
#include "renderer/mi_giga_voxel.h"
#include "world/types.h"

MACROMC_NAMESPACE_BEGIN

// =============================================================================
// RenderCommand — gameplay → render thread cross-thread commands.
//
// The gameplay thread is the single producer; the render thread is the single
// consumer. Commands flow through a lock-free SPSC ring (RenderCommandQueue)
// and are drained at the start of each render frame. See THREAD_MODEL.md §4.
//
// The gameplay thread NEVER touches RHI. Anything that needs to happen on the
// GPU is expressed as a command here and executed by the render thread.
//
// Payloads carry only plain data (coords, flattened mesh vectors, host-data) —
// never TRef<RHIResource>. The render thread owns all RHI resources exclusively.
//
// ShellId tags every chunk-level command so the render-side
// GigaVoxelShellRegistry routes it to the right GigaVoxel asset (one asset per
// shell; see THREAD_MODEL.md §7).
// =============================================================================

// Per-frame camera state goes through RenderThreadContext::PublishView
// (latest-wins); this queue carries discrete commands.

// Create a GigaVoxel asset for a shell and register it in the scene. The atlas
// is a global config (set once at app init via GigaVoxel::SetGlobalAtlas), so
// no atlas data is carried here. One shell maps to one GigaVoxel asset.
struct CreateGigaVoxelShellCmd {
    ShellId shell = kInvalidShellId;
    ShellCategory category = ShellCategory::kEmpty;
};

// Destroy a shell's GigaVoxel asset + instance (releases GPU resources via the
// render thread's delayed-free path).
struct DestroyGigaVoxelShellCmd {
    ShellId shell = kInvalidShellId;
};

// Upload / refresh a chunk's mesh data into the shell's GigaVoxel asset. The
// completed result is flattened and converted on the gameplay thread, then this
// command transfers ownership to the render thread. Indices are subchunk-local.
struct UploadChunkMeshCmd {
    ShellId shell = kInvalidShellId;
    ChunkCoord coord {};
    // Per non-empty subchunk, ascending; counts are derived from the next offset.
    std::vector<uint32_t> subchunk_vertex_offsets;
    std::vector<uint32_t> subchunk_index_offsets;
    std::vector<mi::GigaVoxelSubchunkMetadata> subchunk_metadata;
    std::vector<mi::GigaVoxelVertex> vertices;
    std::vector<uint32_t> indices;
    // One entry per triangle (indices.size() / 3), chunk index-buffer order.
    std::vector<uint32_t> triangle_materials;
    // Streaming/worldgen chunks go cold; actively edited chunks go hot.
    mi::GigaVoxelChunkResidency residency = mi::GigaVoxelChunkResidency::kCold;
};

// Apply one subchunk edit to an existing chunk; a cold chunk is promoted to
// hot. Indices are subchunk-local.
struct UpdateSubchunkMeshCmd {
    ShellId shell = kInvalidShellId;
    ChunkCoord coord {};
    uint32_t subchunk_index = 0;
    bool opaque = true;
    // The triangles of the subchunk after the opaque ones, by class.
    mi::GigaVoxelSubchunkTriangleGroups triangle_groups;
    std::vector<mi::GigaVoxelVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> triangle_materials;
};

// Explicitly remove a chunk's render-side mesh data (host record + geometry
// heap slot). Sent during shell teardown, and after gameplay streaming's grace
// unload actually drops a chunk — the gameplay side must retire its host record
// so stale meshes don't accumulate. Device-side residency timing stays owned by
// the renderer (delayed frees); gameplay voxel lifetime and renderer device
// residency remain independent lifecycles. Idempotent on the render side.
struct DestroyChunkMeshCmd {
    ShellId shell = kInvalidShellId;
    ChunkCoord coord {};
};

struct RegisterLFCNodeCmd {
    ShellId shell = kInvalidShellId;
    mi::GigaVoxelLFCNodeKey key {};
    mi::GigaVoxelLFCNodeDesc desc {};
};

struct UploadLFCHostCmd {
    ShellId shell = kInvalidShellId;
    mi::GigaVoxelLFCNodeKey key {};
    mi::GigaVoxelLFCNodeDesc desc {};
    mi::GigaVoxelHostMesh mesh {};
};

struct GigaVoxelLFCRequestEnvelope {
    ShellId shell = kInvalidShellId;
    mi::GigaVoxelLFCRequest request {};
};

using RenderCommand = std::variant<
    CreateGigaVoxelShellCmd,
    DestroyGigaVoxelShellCmd,
    UploadChunkMeshCmd,
    UpdateSubchunkMeshCmd,
    DestroyChunkMeshCmd,
    RegisterLFCNodeCmd,
    UploadLFCHostCmd>;

// SPSC lock-free ring. gameplay = single producer, render = single consumer.
// Budget 16384 matches the RHI resource-recycle queue (rhi.h) — generous for a
// per-tick command stream at 60 TPS. If Push ever returns false (ring full),
// the gameplay thread should retry next tick rather than drop (commands must
// not be lost: a dropped UploadChunkMesh leaks a chunk visually).
using RenderCommandQueue = mi::TLockFreeQueue<
    RenderCommand, mi::LockFreeQueueUserType::kOne, mi::LockFreeQueueUserType::kOne, 16384>;

MACROMC_NAMESPACE_END

#endif // MACROMC_RENDER_COMMAND_H
