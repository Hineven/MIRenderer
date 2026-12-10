/*
 * Created: 2026/12/08
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef AUTO_EXPOSURE_BIN_COUNT
#define AUTO_EXPOSURE_BIN_COUNT 128
#endif
#ifndef AUTO_EXPOSURE_MIN_LOG
#define AUTO_EXPOSURE_MIN_LOG -16.0f
#endif
#ifndef AUTO_EXPOSURE_LOG_RANGE
#define AUTO_EXPOSURE_LOG_RANGE 32.0f
#endif
#ifndef TILE_SIZE
#define TILE_SIZE 16
#endif

Texture2D<float4> InTexture;
RWStructuredBuffer<uint> RWHistogram;

groupshared uint LocalHistogram[AUTO_EXPOSURE_BIN_COUNT];

// A small log-luminance histogram keeps delayed CPU exposure independent of
// linear HDR outliers. Local reduction avoids one global atomic per pixel.
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void BuildAutoExposureHistogram(
    uint3 DispatchID : SV_DispatchThreadID,
    uint3 GroupThreadID : SV_GroupThreadID)
{
    const uint LocalIndex = GroupThreadID.y * TILE_SIZE + GroupThreadID.x;
    if (LocalIndex < AUTO_EXPOSURE_BIN_COUNT) {
        LocalHistogram[LocalIndex] = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint Width, Height;
    InTexture.GetDimensions(Width, Height);
    if (DispatchID.x < Width && DispatchID.y < Height) {
        const float3 Color = InTexture.Load(uint3(DispatchID.xy, 0)).rgb;
        if (!any(isnan(Color)) && !any(isinf(Color))) {
            const float Luminance = dot(max(Color, 0.0f.xxx),
                float3(0.21263901f, 0.71516868f, 0.07219232f));
            const float LogLuminance = log2(max(Luminance, exp2(AUTO_EXPOSURE_MIN_LOG)));
            const int Bin = clamp(int(floor((LogLuminance - AUTO_EXPOSURE_MIN_LOG)
                * (AUTO_EXPOSURE_BIN_COUNT / AUTO_EXPOSURE_LOG_RANGE))),
                0, AUTO_EXPOSURE_BIN_COUNT - 1);
            InterlockedAdd(LocalHistogram[Bin], 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (LocalIndex < AUTO_EXPOSURE_BIN_COUNT) {
        const uint Count = LocalHistogram[LocalIndex];
        if (Count != 0) {
            InterlockedAdd(RWHistogram[LocalIndex], Count);
        }
    }
}
