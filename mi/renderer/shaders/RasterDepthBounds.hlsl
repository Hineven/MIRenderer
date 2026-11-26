/*
 * Created: 2026/11/25
 * Author:  hineven
 * See LICENSE for licensing.
 */

Texture2D<float> InDepthBuffer;
RWStructuredBuffer<float2> RWOutDepthBounds;

[numthreads(16, 16, 1)]
void ComputeRasterDepthBounds(uint2 dispatch_id : SV_DispatchThreadID)
{
    uint depth_width, depth_height;
    InDepthBuffer.GetDimensions(depth_width, depth_height);
    if (dispatch_id.x >= (depth_width + 3) / 4 || dispatch_id.y >= (depth_height + 3) / 4) return;

    float hi_z = 0.0f;
    float low_z = 1.0f;
    bool valid = true;
    for (uint y = 0; y < 4; ++y) {
        for (uint x = 0; x < 4; ++x) {
            const uint2 coord = dispatch_id * 4 + uint2(x, y);
            if (coord.x >= depth_width || coord.y >= depth_height) {
                valid = false;
                continue;
            }
            const float depth = InDepthBuffer.Load(uint3(coord, 0));
            hi_z = max(hi_z, depth);
            low_z = min(low_z, depth);
        }
    }
    const uint output_index = dispatch_id.y * ((depth_width + 3) / 4) + dispatch_id.x;
    RWOutDepthBounds[output_index] = valid ? float2(hi_z, low_z) : float2(0.0f, 0.0f);
}
