/*
 * Created: 2026/11/20
 * Author:  hineven
 * See LICENSE for licensing.
 */

// Replays the last scene-only backbuffer while suspended and marks the viewport
// with camera-style corner brackets. ImGui is composited by a subsequent pass.

struct SuspendedDisplayUB {
    float2 OutputDimensions;
    float2 Padding;
};
ConstantBuffer<SuspendedDisplayUB> UB;

Texture2D<float4> InTexture;
SamplerState LinearEdgeSampler;

float4 VS_Main (uint VertexIndex : SV_VERTEXID) : SV_POSITION {
    return float4(
        VertexIndex == 1 ? 3.0 : -1.0,
        VertexIndex == 2 ? 3.0 : -1.0,
        0,
        1
    );
}

// Size: 17x7
float SYS_Mask(float2 p)
{
    if (p.x < 0 || p.x >= 17 || p.y < 0 || p.y >= 7)
        return 0.0;
    p = floor(p);

    int data[119] = {
        0,1,1,1,1,0, 1,0,0,0,1,0, 0,1,1,1,0,
        1,0,0,0,0,0, 1,0,0,0,1,0, 1,0,0,0,0,
        1,0,0,0,0,0, 1,0,0,0,1,0, 1,0,0,0,0,
        0,1,1,1,0,0, 0,1,0,1,0,0, 0,1,1,1,0,
        0,0,0,0,1,0, 0,0,1,0,0,0, 0,0,0,0,1,
        0,0,0,0,1,0, 0,0,1,0,0,0, 0,0,0,0,1,
        1,1,1,1,0,0, 0,0,1,0,0,0, 1,1,1,1,0
    };

    return float(data[p.y * 17 + p.x]);
}

float4 PS_Main (float4 Position : SV_POSITION) : SV_TARGET {
    float2 UV = Position.xy / UB.OutputDimensions;
    float3 Color = InTexture.SampleLevel(LinearEdgeSampler, UV, 0).rgb;

    float ShortSide = min(UB.OutputDimensions.x, UB.OutputDimensions.y);
    float Margin = 0.f * clamp(ShortSide / 1080.0f, 0.75f, 2.0f);
    float Thickness = 24.0f * clamp(ShortSide / 1080.0f, 0.75f, 2.0f);
    float Length = 96.0f * clamp(ShortSide / 1080.0f, 0.75f, 2.0f);

    float2 Corner = min(Position.xy, UB.OutputDimensions - Position.xy);
    float Horizontal =
        step(Margin, Corner.x) * step(Corner.x, Margin + Length) *
        step(Margin, Corner.y) * step(Corner.y, Margin + Thickness);
    float Vertical =
        step(Margin, Corner.x) * step(Corner.x, Margin + Thickness) *
        step(Margin, Corner.y) * step(Corner.y, Margin + Length);
    float Bracket = max(Horizontal, Vertical);
    float TextPixels = 8.0f * clamp(ShortSide / 1080.0f, 0.75f, 2.0f);
    float DotMargin = Thickness * 1;
    float DotSize = TextPixels * 5;
    float TextHeight = TextPixels * 7;
    float2 DotCenter = float2(Margin + Thickness + DotMargin + DotSize/2, Margin + Thickness * 1.5 + TextHeight / 2);
    float2 TextPosition = float2(Margin + Thickness + DotMargin * 2 + DotSize * 1.5, Margin + Thickness * 1.5);
    float SuspendedText = SYS_Mask((Position.xy - TextPosition) / TextPixels);
    float Dot = (length(Position.xy - DotCenter) < DotSize * 0.5) ? 1.0f : 0.0f;
    Bracket = max(Bracket, SuspendedText);
    Bracket = max(Bracket, Dot);
    Color = lerp(Color, float3(1.f, 0.f, 0.f), Bracket);
    return float4(Color, 1.0f);
}
