/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "headers/GeometryBuffers.hlsl"
#include "shared/SharedCulling.hlsl"

struct DrawItemCullData {
    float4 RenderBoundsMin;
    float4 RenderBoundsMax;
    uint CandidatePassMask;
    uint Active;
    uint Generation;
    uint Padding;
};

struct DrawRangeCullData {
    uint IndexCount;
    uint InstanceCount;
    uint FirstIndex;
    uint VertexOffset;
    uint FirstInstance;
    uint Padding0;
    uint Padding1;
    uint Padding2;
    uint ItemId;
    uint Active;
    uint RangePadding0;
    uint RangePadding1;
};

struct DrawIndexedIndirectCommand {
    uint IndexCount;
    uint InstanceCount;
    uint FirstIndex;
    uint VertexOffset;
    uint FirstInstance;
    uint Padding0;
    uint Padding1;
    uint Padding2;
};

StructuredBuffer<DrawItemCullData> InItems;
StructuredBuffer<DrawRangeCullData> InRanges;
RWStructuredBuffer<DrawIndexedIndirectCommand> RWOutCommands;
RWStructuredBuffer<uint> RWOutCommandCounts;
Texture2D<float> InHistoryHiZ;
Texture2D<uint> InHistoryOrFlags;

bool IsFinite4(float4 Value) {
    return !any(isnan(Value)) && !any(isinf(Value));
}

bool IsAABBVisible(float3 BoundsMin, float3 BoundsMax, float4x4 WorldToNDC) {
    if (any(BoundsMin > BoundsMax)) return true;
    bool Outside[6] = {true, true, true, true, true, true};
    for (uint Corner = 0; Corner < 8; ++Corner) {
        float3 Point = float3(
            (Corner & 1) ? BoundsMax.x : BoundsMin.x,
            (Corner & 2) ? BoundsMax.y : BoundsMin.y,
            (Corner & 4) ? BoundsMax.z : BoundsMin.z);
        float4 Clip = mul(WorldToNDC, float4(Point, 1.0f));
        if (!IsFinite4(Clip) || Clip.w <= 0.0f) return true;
        float3 NDC = Clip.xyz / Clip.w;
        if (any(isnan(NDC)) || any(isinf(NDC))) return true;
        Outside[0] = Outside[0] && NDC.x < -1.0f;
        Outside[1] = Outside[1] && NDC.x > 1.0f;
        Outside[2] = Outside[2] && NDC.y < -1.0f;
        Outside[3] = Outside[3] && NDC.y > 1.0f;
        Outside[4] = Outside[4] && NDC.z < 0.0f;
        Outside[5] = Outside[5] && NDC.z > 1.0f;
    }
    for (uint Plane = 0; Plane < 6; ++Plane) {
        if (Outside[Plane]) return false;
    }
    return true;
}

bool IsFullyOccludedByHistory(float3 BoundsMin, float3 BoundsMax) {
    if (!CullView.HistoryValid || any(BoundsMin > BoundsMax)) return false;
    float2 NDCMin = float2(1.0f, 1.0f);
    float2 NDCMax = float2(-1.0f, -1.0f);
    float NearestZ = 0.0f;
    for (uint Corner = 0; Corner < 8; ++Corner) {
        float3 Point = float3(
            (Corner & 1) ? BoundsMax.x : BoundsMin.x,
            (Corner & 2) ? BoundsMax.y : BoundsMin.y,
            (Corner & 4) ? BoundsMax.z : BoundsMin.z);
        float4 Clip = mul(CullView.HistoryRenderToNDCReversedZ, float4(Point, 1.0f));
        if (!IsFinite4(Clip) || Clip.w <= 0.0f) return false;
        float3 NDC = Clip.xyz / Clip.w;
        if (any(isnan(NDC)) || any(isinf(NDC))
            || any(NDC.xy < -1.0f) || any(NDC.xy > 1.0f)
            || NDC.z < 0.0f || NDC.z > 1.0f) return false;
        NDCMin = min(NDCMin, NDC.xy);
        NDCMax = max(NDCMax, NDC.xy);
        NearestZ = max(NearestZ, NDC.z);
    }

    float2 UVMIn = float2(NDCMin.x * 0.5f + 0.5f, 0.5f - NDCMax.y * 0.5f);
    float2 UVMax = float2(NDCMax.x * 0.5f + 0.5f, 0.5f - NDCMin.y * 0.5f);
    uint2 BaseDimensions = max((CullView.HistoryFilmDimensions + 1) / 2, uint2(1, 1));
    float2 PixelMin = UVMIn * BaseDimensions;
    float2 PixelMax = UVMax * BaseDimensions;
    if (PixelMax.x - PixelMin.x < 2.0f || PixelMax.y - PixelMin.y < 2.0f) return false;

    int2 Begin = max(int2(floor(PixelMin)) - 1, int2(0, 0));
    int2 End = min(int2(ceil(PixelMax)) + 1, int2(BaseDimensions));
    uint Level = 0;
    uint2 ActiveDimensions = BaseDimensions;
    while (Level + 1 < CullView.HistoryMipLevels && (End.x - Begin.x > 2 || End.y - Begin.y > 2)) {
        Begin /= 2;
        End = (End + 1) / 2;
        ActiveDimensions = (ActiveDimensions + 1) / 2;
        ++Level;
    }
    uint2 TextureDimensions = max(CullView.HistoryHZBDimensions >> Level, uint2(1, 1));
    uint2 ValidDimensions = min(ActiveDimensions, TextureDimensions);
    End = min(End, int2(ValidDimensions));
    if (any(Begin >= End)) return false;

    float RegionFarthestZ = 1.0f;
    for (int Y = Begin.y; Y < End.y; ++Y) {
        for (int X = Begin.x; X < End.x; ++X) {
            uint3 Coord = uint3(X, Y, Level);
            float Depth = InHistoryHiZ.Load(Coord).r;
            uint Flags = InHistoryOrFlags.Load(Coord).r;
            if (isnan(Depth) || isinf(Depth) || (Flags & FLAG_BITS_TEXTURE_INVALID_FOR_SSRT) != 0) {
                return false;
            }
            RegionFarthestZ = min(RegionFarthestZ, Depth);
        }
    }
    return NearestZ + 1e-6f < RegionFarthestZ;
}

[numthreads(64, 1, 1)]
void CullDrawBatch(uint DispatchID : SV_DispatchThreadID) {
    if (DispatchID >= Batch.RangeCount || Batch.OutputCommandOffset > Batch.OutputCapacity
        || DispatchID >= Batch.OutputCapacity - Batch.OutputCommandOffset) return;
    DrawRangeCullData Range = InRanges[DispatchID];
    DrawIndexedIndirectCommand Command = (DrawIndexedIndirectCommand)0;

    bool Valid = Range.Active != 0 && Range.ItemId < Batch.ItemCount
        && Range.InstanceCount > 0 && Range.InstanceCount <= Batch.MaxInstanceCount
        && Range.IndexCount > 0 && Range.IndexCount <= Batch.MaxIndexCount
        && Range.VertexOffset <= 0x7FFFFFFFu;
    if (Valid) {
        Valid = Range.FirstIndex <= Batch.MaxIndexCount - Range.IndexCount;
    }
    if (Valid) {
        DrawItemCullData Item = InItems[Range.ItemId];
        Valid = Item.Active != 0 && (Item.CandidatePassMask & Batch.PassMask) != 0
            && IsAABBVisible(Item.RenderBoundsMin.xyz, Item.RenderBoundsMax.xyz,
                CullView.CurrentRenderToNDCReversedZ);
        if (Valid && CullView.HistoryValid) {
            Valid = !IsFullyOccludedByHistory(Item.RenderBoundsMin.xyz, Item.RenderBoundsMax.xyz);
        }
    }
    uint FirstInstance = 0;
    if (Valid) {
        Valid = Range.FirstInstance <= 0xFFFFFFFFu - Batch.OutputFirstInstance;
        if (Valid) {
            FirstInstance = Batch.OutputFirstInstance + Range.FirstInstance;
            Valid = FirstInstance < Batch.OutputCapacity;
        }
    }
    if (Valid) {
        Command.IndexCount = Range.IndexCount;
        Command.InstanceCount = Range.InstanceCount;
        Command.FirstIndex = Range.FirstIndex;
        Command.VertexOffset = Range.VertexOffset;
        Command.FirstInstance = FirstInstance;
    }

    // Every active lane reaches the wave operations. Valid only supplies the predicate.
    const uint WaveCommandCount = WaveActiveCountBits(Valid);
    const uint WaveCommandPrefix = WavePrefixCountBits(Valid);
    uint WaveCommandBase = 0;
    if (WaveIsFirstLane()) {
        InterlockedAdd(RWOutCommandCounts[Batch.OutputCommandCountOffset], WaveCommandCount, WaveCommandBase);
    }
    WaveCommandBase = WaveReadLaneFirst(WaveCommandBase);
    if (Valid) {
        const uint OutputSlot = Batch.OutputCommandOffset + WaveCommandBase + WaveCommandPrefix;
        RWOutCommands[OutputSlot] = Command;
    }
}
