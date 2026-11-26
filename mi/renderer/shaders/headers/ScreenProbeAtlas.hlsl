#ifndef SCREEN_PROBE_ATLAS_HLSL
#define SCREEN_PROBE_ATLAS_HLSL

// Shared description of the screen probe atlas (see DiffuseIndirectLighting.hlsl for the
// update passes): one probe header per 8x8 screen tile, and an 8x8 radiance + hit depth
// hemisphere (equal-area octahedron around the probe normal) per probe in the atlas.

#include "Conventions.hlsl"

#ifndef TILE_SIZE
    #define TILE_SIZE 8
#endif

struct ScreenProbeHeader {
    bool bValid;
    bool bTemporalBlendable;
    bool bNeedFiltering;
    uint2 PixelCoords;
};

ScreenProbeHeader UnpackProbeHeader (uint PackedProbeHeader) {
    ScreenProbeHeader Header;
    Header.bValid = !(PackedProbeHeader & 0x80000000u); // Make INVALID_UINT unpacks to an invalid probe
    Header.bTemporalBlendable = (PackedProbeHeader & 0x40000000u) != 0;
    Header.bNeedFiltering = (PackedProbeHeader & 0x8000u) != 0;
    Header.PixelCoords = uint2(PackedProbeHeader & 0x7FFFu, (PackedProbeHeader >> 16) & 0x3FFFu);
    return Header;
}

uint PackProbeHeader (ScreenProbeHeader Header) {
    uint ProbeHeader = 0;
    ProbeHeader |= Header.bValid ? 0 : 0x80000000u;
    ProbeHeader |= Header.bTemporalBlendable ? 0x40000000u : 0;
    ProbeHeader |= Header.bNeedFiltering ? 0x8000u : 0;
    ProbeHeader |= (Header.PixelCoords.x | (Header.PixelCoords.y << 16)) & 0x3FFFFFFF;
    return ProbeHeader;
}

uint ProbeHeaderMarkTemporalBlendable (uint Packed) {
    return Packed | 0x40000000u;
}

// Finds the closest probe to the specified location on the probe grid.
// Here, we start at the highest mip level in the probe mask and fall back
// to lower mips if failing to find a valid probe seed.
// This allows for very large probe search (up to the entire screen) very
// efficiently and is particularly useful to find the neighbor probes in
// disoccluded regions during the final radiance interpolation.
uint FindClosestScreenProbeHeader (
    uint2 PixelCoords, int2 Offset,
    Texture2D<uint> ProbeHeaderTexture,
    uint2 TileDimensions, uint HeaderTileDimension, uint MipLevelCount
)
{
    uint2 TileIndex = min(PixelCoords / TILE_SIZE, TileDimensions - 1);
    uint2 MipTileDimensions = HeaderTileDimension;

    for (uint i = 0; i < MipLevelCount; ++i)
    {
        int2 Location = int2(TileIndex) + Offset;
        if(any(Location < 0) || any(Location >= int2(MipTileDimensions)))
        {
            break; // No need for further searches
        }
        uint PackedHeader = ProbeHeaderTexture.Load(int3(Location, i));
        ScreenProbeHeader Header = UnpackProbeHeader(PackedHeader);

        if (Header.bValid)
        {
            return PackedHeader;   // found a close-by probe :)
        }

        MipTileDimensions = max(MipTileDimensions >> 1, 1);

        TileIndex = min(TileIndex >> 1, MipTileDimensions - 1);
    }

    return INVALID_UINT;
}

#endif
