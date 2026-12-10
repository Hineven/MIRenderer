/*
 * Shared direction and distance coordinates of the aerial-perspective LUTs.
 * The camera table covers the full sphere; the liquid reflection table covers
 * the upper hemisphere from a fixed sea-level origin.
 */
#ifndef MI_AERIAL_PERSPECTIVE_LUT_HLSL
#define MI_AERIAL_PERSPECTIVE_LUT_HLSL

#include "OctahedronMapping.hlsl"

static const float kCameraAerialDirectionSize = 64.0f;
static const float kLiquidReflectionAerialDirectionSize = 32.0f;
static const float kAerialPerspectiveDepthSize = 32.0f;
static const float kAerialPerspectiveMaxDistance = 65536.0f;

float2 EncodeCameraAerialDirection(float3 direction) {
    return UnitVectorToOctahedron01(direction);
}

float3 DecodeCameraAerialDirection(float2 uv) {
    return Octahedron01ToUnitVector(uv);
}

// The shared equal-area hemisphere mapping uses local +Z as its axis; the
// liquid reflection LUT uses world +Y instead.
float2 EncodeLiquidReflectionAerialDirection(float3 direction) {
    return UnitVectorToHemiOctahedron01A(float3(direction.x, direction.z, direction.y));
}

float3 DecodeLiquidReflectionAerialDirection(float2 uv) {
    float3 local = HemiOctahedron01ToUnitVectorA(uv);
    return float3(local.x, local.z, local.y);
}

float EncodeAerialPerspectiveDistance(float distance) {
    return sqrt(saturate(distance / kAerialPerspectiveMaxDistance));
}

float DecodeAerialPerspectiveDistance(float coordinate) {
    return kAerialPerspectiveMaxDistance * coordinate * coordinate;
}

#endif // MI_AERIAL_PERSPECTIVE_LUT_HLSL
