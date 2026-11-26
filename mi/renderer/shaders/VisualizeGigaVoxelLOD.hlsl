// Visualizes the LOD level of the raster GigaVoxel node that produced each pixel.
// The sorted row table is derived from the current frame's draw list; it does not
// retain selection or streaming state.

#include "shared/SharedView.hlsl"
#include "shared/SharedRenderable.hlsl"
#include "headers/Camera.hlsl"
#include "headers/Conventions.hlsl"

struct VisualizeGigaVoxelLODUB {
    uint RowCount;
    uint ShowNodeBoundaries;
    uint2 Padding;
};

ConstantBuffer<VisualizeGigaVoxelLODUB> UB;

Texture2D<float> G_Depth;
Texture2D<uint4> G_Visibility;
StructuredBuffer<uint2> GigaVoxelLODRows;

[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWDebugOutputTexture;

uint GetGigaVoxelChunkIndex(int2 PixelCoords) {
    CameraParameters C = GetActiveCamera();
    if(any(PixelCoords < 0) || any(PixelCoords >= C.FilmDimensions)) return INVALID_UINT;
    if(G_Depth.Load(int3(PixelCoords, 0)).x == 0) return INVALID_UINT;
    uint4 Visibility = G_Visibility.Load(int3(PixelCoords, 0));
    uint RenderableType = (Visibility.x >> 20) & 0xFFFu;
    return RenderableType == MI_RENDERABLE_TYPE_GigaVoxel ? Visibility.y : INVALID_UINT;
}

uint FindGigaVoxelLODLevel(uint ChunkHeaderIndex) {
    uint Low = 0;
    uint High = UB.RowCount;
    while(Low < High) {
        uint Middle = (Low + High) / 2;
        uint RowChunkIndex = GigaVoxelLODRows[Middle].x;
        if(RowChunkIndex < ChunkHeaderIndex) Low = Middle + 1;
        else High = Middle;
    }
    if(Low < UB.RowCount && GigaVoxelLODRows[Low].x == ChunkHeaderIndex) {
        return GigaVoxelLODRows[Low].y;
    }
    return INVALID_UINT;
}

float3 GetGigaVoxelLODColor(uint Level) {
    static const float3 Colors[13] = {
        float3(0.88, 0.20, 0.16), float3(0.95, 0.43, 0.12),
        float3(0.95, 0.72, 0.14), float3(0.64, 0.82, 0.20),
        float3(0.20, 0.72, 0.28), float3(0.12, 0.72, 0.58),
        float3(0.12, 0.62, 0.88), float3(0.20, 0.38, 0.92),
        float3(0.42, 0.28, 0.82), float3(0.65, 0.28, 0.84),
        float3(0.88, 0.28, 0.62), float3(0.94, 0.42, 0.48),
        float3(0.72, 0.78, 0.88)
    };
    if(Level < 13) return Colors[Level];
    if(Level == 0xF) return 0.9.xxx; // Exact VC/TFC.
    return float3(1, 0, 1); // Missing rows indicate an incomplete debug table.
}

[numthreads(8, 8, 1)]
void VisualizeGigaVoxelLOD(uint2 DispatchID : SV_DispatchThreadID) {
    CameraParameters C = GetActiveCamera();
    if(any(DispatchID >= C.FilmDimensions)) return;
    int2 PixelCoords = int2(DispatchID);
    uint ChunkHeaderIndex = GetGigaVoxelChunkIndex(PixelCoords);
    if(IsInvalid(ChunkHeaderIndex)) {
        RWDebugOutputTexture[DispatchID] = float4(0.025.xxx, 1);
        return;
    }

    float3 Color = GetGigaVoxelLODColor(FindGigaVoxelLODLevel(ChunkHeaderIndex));
    if(UB.ShowNodeBoundaries != 0) {
        uint Right = GetGigaVoxelChunkIndex(PixelCoords + int2(1, 0));
        uint Down = GetGigaVoxelChunkIndex(PixelCoords + int2(0, 1));
        if(Right != ChunkHeaderIndex || Down != ChunkHeaderIndex) Color *= 0.12;
    }
    RWDebugOutputTexture[DispatchID] = float4(Color, 1);
}
