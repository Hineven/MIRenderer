/*
 * Created: 2026/06/15
 * Author:  hineven
 * See LICENSE for licensing.
 */

// GigaVoxel bring-up bridge for the 3d_viewer.
//
// CreateGigaVoxelBringUp() generates a small voxel terrain in-process (worldgen
// over a small chunk grid -> greedy meshing -> flatten to GigaVoxelVertex),
// builds a placeholder block atlas, uploads everything into a GigaVoxel asset
// and returns a GigaVoxelInstance registered into the given scene. The mesh
// flattening and the placeholder atlas are shared with macromc_app through
// macromc_gigavoxel_bridge; the macromc libraries themselves stay free of
// renderer deps.

#ifndef VIEWER_GIGA_VOXEL_H
#define VIEWER_GIGA_VOXEL_H

#include <core/refcounted.h>
#include <renderer/mi_renderer_fwd.h>

MI_NAMESPACE_BEGIN

class ViewerApp;

// Create a GigaVoxel terrain bring-up instance and register it with the scene.
// Returns null on failure. The instance owns its GigaVoxel asset (mirrors
// StaticMeshInstance owning its StaticMesh), so keeping the returned instance
// alive keeps the asset alive — no separate asset handle is needed.
mi::TRef<class GigaVoxelInstance> CreateGigaVoxelBringUp(
    class Scene * scene,
    class DeviceBindlessResourceAllocator * allocator,
    bool use_tfc = false
);

// Synthetic direct-color hierarchy for renderer-only LFC validation. It does
// not initialize MacroMC worldgen, meshing, archive or the block atlas.
mi::TRef<class GigaVoxelInstance> CreateGigaVoxelLFCTest(
    class Scene * scene,
    class DeviceBindlessResourceAllocator * allocator
);

MI_NAMESPACE_END

#endif // VIEWER_GIGA_VOXEL_H
