/*
 * Created: 2026/11/25
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_WORLD_CHUNK_LEASE_H
#define MACROMC_WORLD_CHUNK_LEASE_H

#include "world/common.h"
#include "world/types.h"

MACROMC_WORLD_NAMESPACE_BEGIN

class ChunkRegistry;

// Residency lease on a registry chunk, orthogonal to TRef<ChunkData>: TRef keeps
// the data object alive (WorldShellData owns it), a ChunkLease keeps the chunk
// installed and Find-able. The registry unloads a chunk once its lease count hits
// zero and grace expires. Camera, LOD source and meshing are symmetric holders.
//
// Acquire/release are gameplay-thread only — the registry map is unlocked.
class ChunkLease {
public:
    ChunkLease() = default;
    ChunkLease(const ChunkLease&) = delete;
    ChunkLease& operator=(const ChunkLease&) = delete;
    ChunkLease(ChunkLease&& other) noexcept;
    ChunkLease& operator=(ChunkLease&& other) noexcept;
    ~ChunkLease();

    bool IsValid() const { return registry_ != nullptr; }
    const ChunkCoord& GetCoord() const { return coord_; }
    // Release early (idempotent); the destructor calls this too.
    void Reset();

private:
    friend class ChunkRegistry;
    ChunkLease(ChunkRegistry* registry, const ChunkCoord& coord)
        : registry_(registry), coord_(coord) {}

    ChunkRegistry* registry_ = nullptr;
    ChunkCoord coord_ {};
};

MACROMC_WORLD_NAMESPACE_END

#endif // MACROMC_WORLD_CHUNK_LEASE_H