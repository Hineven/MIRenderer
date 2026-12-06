#ifndef SHARED_VIEW_HLSL
#define SHARED_VIEW_HLSL

#include "SharedCommon.hlsl"

MI_SHARED_HLSL_BEGIN

struct CameraParameters {
    float3 Position;
    float  NearPlane;

    float3 RenderPosition;
    float  PaddingRenderPosition;

    float3 Direction;
    float  FarPlane;

    float3 Up;
    float  FoVY; // Radians

    float TanFoVY; // tan(FoVY / 2) * 2
    float TanFoVY_2; // tan(FoVY / 2)
    float2 Padding;

    float3 Right;
    // Camera type
    uint  Type;

    float3 NormalizedRight;
    float Padding0;

    float3 NormalizedUp;
    float Padding1;

    uint2  FilmDimensions;
    // Aspect ratio is the viewport width / height
    float2 FilmAspectRatioAndInvAspectRatio;

    uint2 HZBDimensions;
    // Film pixel size in world space (on the LinearDepth == 1 plane).
    // It shold have two identical values if the viewport is not stretched. 
    // (i.e. aspect ratio == FilmDimensions.x / FilmDimensions.y)
    float2 FilmPixelWorldSize;

    float2 InvFilmDimensions;
    float2 UVToHZBScale;

    float2 HZBBaseTexelSize; // 1 / HZBDimensions
    float2 HZBToUVScale;

    // Perspective-View matrix
    float4x4 WorldToNDC;
    // View matrix
    float4x4 WorldToView;
    // Projection matrix
    float4x4 ViewToNDC;

    // Perspective-View matrix with reversed Z (used for rasterization)
    float4x4 WorldToNDC_ReversedZ;
    // Projection matrix with reversed Z
    float4x4 ViewToNDC_ReversedZ;

    // Current render-space transforms. PreviousCamera uses the current frame's
    // render base as well, so motion vectors remain continuous across re-snap.
    float4x4 RenderToNDC;
    float4x4 RenderToView;
    float4x4 RenderToNDC_ReversedZ;

    float4x4 Reprojection; // current NDC -> previous frame NDC (normal z)

    // TAA jitter values (in NDC units per-axis). Current is applied to this frame, Previous belongs to the last frame.
    float2 Jitter;
    float2 PrevJitter;
};

struct ViewCommonShaderParameters {
    // Current camera
    CameraParameters Camera;
    // Main camera of the previous frame
    CameraParameters PreviousCamera;

    uint FrameIndex;
    float3 SnapPosition; // World-space origin of the current RT render space.
    int3 RenderBase;
    uint RenderBasePadding;
    // The origin of the render space of the previous frame, in the current render space: the
    // previous SnapPosition minus the current one. A position kept from frame to frame in the
    // render space moves by it in a frame that changes the origin (RenderPosition += PreviousSnapOffset).
    float3 PreviousSnapOffset;
    float PreviousSnapOffsetPadding;
};

struct DirectionalLightForShadowMap
{
    float4x4 LightWorldToNDC;
    float3 LightDirWS;
};

#define CAMERA_TYPE_PERSPECTIVE 0u
#define CAMERA_TYPE_ORTHOGRAPHIC 1u

#ifdef __cplusplus
enum class CameraType : uint32_t {
    ePerspective = CAMERA_TYPE_PERSPECTIVE,
    eOrthographic = CAMERA_TYPE_ORTHOGRAPHIC
};
#else
typedef uint CameraType;
#endif


SHADERONLY(ConstantBuffer<ViewCommonShaderParameters> View;)

MI_SHARED_HLSL_END

#endif