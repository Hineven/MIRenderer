#ifndef TRANSFORM_HLSL
#define TRANSFORM_HLSL

float3x3 BuildRotationMatrix(float4 Quaterion) {
    return float3x3(
        1 - 2 * (Quaterion.y * Quaterion.y + Quaterion.z * Quaterion.z), 2 * (Quaterion.x * Quaterion.y - Quaterion.w * Quaterion.z), 2 * (Quaterion.x * Quaterion.z + Quaterion.w * Quaterion.y),
        2 * (Quaterion.x * Quaterion.y + Quaterion.w * Quaterion.z), 1 - 2 * (Quaterion.x * Quaterion.x + Quaterion.z * Quaterion.z), 2 * (Quaterion.y * Quaterion.z - Quaterion.w * Quaterion.x),
        2 * (Quaterion.x * Quaterion.z - Quaterion.w * Quaterion.y), 2 * (Quaterion.y * Quaterion.z + Quaterion.w * Quaterion.x), 1 - 2 * (Quaterion.x * Quaterion.x + Quaterion.y * Quaterion.y)
    );
}

float2 RotateVector2D(float2 Vector, float Angle) {
    float2x2 Rotation = float2x2(
        cos(Angle), -sin(Angle),
        sin(Angle), cos(Angle)
    );
    return mul(Rotation, Vector);
}

float3 TransformPoint(float3x4 Transform, float3 Point) {
    return mul(Transform, float4(Point, 1)).xyz;
}

float3 TransformPoint(float4x4 Transform, float3 Point) {
    float4 PointW = mul(Transform, float4(Point, 1));
    return PointW.xyz / PointW.w;
}

float3 TransformVector(float3x4 Transform, float3 Vector) {
    return mul(Transform, float4(Vector, 0)).xyz;
}

float3 TransformVector(float3x3 Transform, float3 Vector) {
    return mul(Transform, Vector);
}

void GetOrthoVectors (float3 Normal, out float3 Tangent, out float3 Bitangent) {
    float3 t;
    if (abs(Normal.x) > abs(Normal.z)) {
        t = float3(-Normal.y, Normal.x, 0);
    } else {
        t = float3(0, -Normal.z, Normal.y);
    }
    float tLen2 = dot(t, t);
    Tangent = (tLen2 > 1e-12f) ? t * rsqrt(tLen2) : float3(1, 0, 0);
    Bitangent = cross(Normal, Tangent);
}

float3x3 BuildRotationScaleMatrix (float4 Rotation, float3 Scale) {
    // Rotation matrix
    float3x3 R = BuildRotationMatrix(Rotation);
    // Scaling matrix
    float3x3 S = {
        Scale.x, 0, 0,
        0, Scale.y, 0,
        0, 0, Scale.z
    };
    return mul(R, S);
}

#endif