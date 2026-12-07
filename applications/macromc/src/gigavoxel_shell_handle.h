/*
 * Created: 2026/06/18
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_GIGAVOXEL_SHELL_HANDLE_H
#define MACROMC_GIGAVOXEL_SHELL_HANDLE_H

#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "renderer/mi_giga_voxel.h"
#include "world/types.h"

#include "render_command.h"

MACROMC_NAMESPACE_BEGIN

// =============================================================================
// GigaVoxelShellHandle — game-thread-side logical handle for one shell's
// GigaVoxel render projection.
//
// The gameplay thread holds one of these per shell it wants rendered. The
// handle is PURE LOGICAL STATE: it holds no RHI resources, no GigaVoxel asset.
// Every operation is translated into a RenderCommand pushed into the
// RenderCommandQueue (the SPSC bridge to the render thread, where the real
// GigaVoxelShellRegistry owns the asset).
//
// It tracks which chunk coords it has uploaded so it can batch-destroy them
// when the shell goes away (ShellId tags every command).
//
// Threading: gameplay-thread-only. The queue pointer is set at construction and
// must outlive the handle.
// =============================================================================
class GigaVoxelShellHandle {
public:
    GigaVoxelShellHandle(ShellId shell, RenderCommandQueue * queue)
        : shell_(shell), queue_(queue) {}

    // Request creation of the render-side GigaVoxel asset for this shell.
    void Create(ShellCategory category) {
        if (!queue_) return;
        CreateGigaVoxelShellCmd cmd;
        cmd.shell = shell_;
        cmd.category = category;
        Push(std::move(cmd));
    }

    // Transfer one completed chunk mesh to the render thread. The command and
    // its payload remain intact when the queue is full, allowing the producer
    // to retry the same command on a later tick. Indices are subchunk-local.
    bool UploadChunk(RenderCommand& command) {
        if (!queue_) return false;
        auto* cmd = std::get_if<UploadChunkMeshCmd>(&command);
        if (!cmd) return false;
        cmd->shell = shell_;
        const ChunkCoord coord = cmd->coord;
        if (!Push(std::move(command))) return false;
        uploaded_.insert(coord);
        return true;
    }

    // Apply one subchunk edit. Indices are subchunk-local.
    void UpdateSubchunk(ChunkCoord coord, uint32_t subchunk_index, bool opaque,
                        mi::GigaVoxelSubchunkTriangleGroups triangle_groups,
                        std::vector<mi::GigaVoxelVertex> vertices,
                        std::vector<uint32_t> indices,
                        std::vector<uint32_t> triangle_materials) {
        if (!queue_) return;
        UpdateSubchunkMeshCmd cmd;
        cmd.shell = shell_;
        cmd.coord = coord;
        cmd.subchunk_index = subchunk_index;
        cmd.opaque = opaque;
        cmd.triangle_groups = triangle_groups;
        cmd.vertices = std::move(vertices);
        cmd.indices = std::move(indices);
        cmd.triangle_materials = std::move(triangle_materials);
        Push(std::move(cmd));
    }

    // Destroy one chunk's GPU mesh (host record). Returns false when the
    // command queue is full so the caller can retry next tick; uploaded_ book-
    // keeping is only updated once the command is actually queued.
    bool DestroyChunk(ChunkCoord coord) {
        if (!queue_) return false;
        DestroyChunkMeshCmd cmd;
        cmd.shell = shell_;
        cmd.coord = coord;
        if (!Push(std::move(cmd))) return false;
        uploaded_.erase(coord);
        return true;
    }

    // Tear down the whole shell: destroy every uploaded chunk, then the asset.
    void Destroy() {
        if (!queue_) return;
        for (const auto & coord : uploaded_) {
            DestroyChunkMeshCmd cmd;
            cmd.shell = shell_;
            cmd.coord = coord;
            Push(std::move(cmd));
        }
        uploaded_.clear();
        DestroyGigaVoxelShellCmd cmd;
        cmd.shell = shell_;
        Push(std::move(cmd));
    }

    ShellId GetShellId() const { return shell_; }

private:
    template<typename T>
    bool Push(T&& cmd) {
        if constexpr (std::is_same_v<std::remove_cvref_t<T>, RenderCommand>) {
            return queue_->Push(std::forward<T>(cmd));
        } else {
            return queue_->Push(RenderCommand(std::forward<T>(cmd)));
        }
    }

    ShellId shell_ = kInvalidShellId;
    RenderCommandQueue * queue_ = nullptr;
    std::unordered_set<ChunkCoord, ChunkCoordHash> uploaded_;
};

MACROMC_NAMESPACE_END

#endif // MACROMC_GIGAVOXEL_SHELL_HANDLE_H
