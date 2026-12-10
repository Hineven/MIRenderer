#include "headers/RadiometryAndColorSpace.hlsl"
#include "headers/FidelityFXLPM.hlsl"
#include "resources/CommonSamplerResources.hlsl"

struct DrawToOutputUB {
    float2 InTextureDimensions;
    float  Exposure;
    uint   MappingType;
    uint   OverrideAlphaMaskTo1;
    uint   TonemapType;
    uint   PurkinjeEnabled;
    float  PurkinjeAdaptationLuminance;
};
ConstantBuffer<DrawToOutputUB> UB;

Texture2D<float4> InTexture;

float3 ACEStonemap(float3 color) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((color * (a * color + b)) / (color * (c * color + d) + e));
}

// Kirk & O'Brien 2011, equations 5.3-5.6 and 5.9, with Cao's cone-Troland
// gain normalization. The RGB-to-LMSR approximation was fitted with the
// noncommercial UEF Munsell Matte dataset and Smith-Pokorny cone fundamentals.
// LMSR contains photopic/scotopic Trolands at unit pupil area. Both matrices
// use linear Rec.709 with a (10, 9.5, 9) AM0 solar anchor.
static const float3x4 OutputRGBToLMSR = {
    { 2608.220257f, 507.0190585f, 3.204231379f, -985.888262f },
    { 6019.42608f, 3755.834877f, 11.0653918f, 20160.2436f },
    { 563.4355676f, 522.4011258f, 102.0220326f, 15552.50547f }
};

static const float3x3 OutputLMSToRGB = {
    { 0.0005548703925f, -7.385468975e-05f, -3.71323996e-06f },
    { -0.000894130545f, 0.0003896648552f, -2.738281622e-05f },
    { 0.001569859418f, -0.001657505793f, 0.0105111761f }
};

// A neutral view-wide adapting field controls receptor gain and the mesopic
// factor. Each pixel still provides its own cone and rod stimulus.
float3 EvaluatePurkinjeColor(float3 InputRGB, float AdaptationLuminance) {
    float4 Q = max(mul(max(InputRGB, 0.0f.xxx), OutputRGBToLMSR), 0.0f.xxxx);
    float4 AdaptationQ = max(mul(max(AdaptationLuminance, 0.0f).xxx,
        OutputRGBToLMSR), 0.0f.xxxx);
    const float Kappa1 = 0.25f;
    const float Kappa2 = 0.4f;
    float GL = rsqrt(max(1.0f + 0.33f * (AdaptationQ.x + Kappa1 * AdaptationQ.w) / 0.63721f, 1e-6f));
    float GM = rsqrt(max(1.0f + 0.33f * (AdaptationQ.y + Kappa1 * AdaptationQ.w) / 0.39242f, 1e-6f));
    float GS = rsqrt(max(1.0f + 0.33f * (AdaptationQ.z + Kappa2 * AdaptationQ.w) / 1.6064f, 1e-6f));
    float NormalizedL = GL / 0.63721f;
    float NormalizedM = GM / 0.39242f;
    float NormalizedS = GS / 1.6064f;

    float DeltaRG = 15.0f * Kappa1
        * (1.111f * NormalizedM - 0.939f * NormalizedL) * Q.w;
    float DeltaBY = 15.0f * (0.4f * NormalizedS
        - 0.15f * (0.6189f * NormalizedL + 0.3811f * NormalizedM)) * Q.w;
    float MesopicFactor = 0.6189f * NormalizedL + 0.3811f * NormalizedM;
    float DeltaLuminance = 5.0f * MesopicFactor * Q.w;
    float3 ShiftedLMS = Q.xyz + float3(
        0.5f * (DeltaLuminance - DeltaRG),
        0.5f * (DeltaLuminance + DeltaRG),
        DeltaBY + DeltaLuminance
    );
    float3 MappedRGB = max(mul(ShiftedLMS, OutputLMSToRGB), 0.0f.xxx);
    // The existing tone mapper owns dynamic-range compression. Keep this stage
    // color-only instead of also applying the paper's brightness expansion.
    const float3 LuminanceWeights = float3(0.21263901f, 0.71516868f, 0.07219232f);
    float InputLuminance = dot(max(InputRGB, 0.0f.xxx), LuminanceWeights);
    float MappedLuminance = dot(MappedRGB, LuminanceWeights);
    MappedRGB = MappedLuminance > 1e-6f
        ? MappedRGB * (InputLuminance / MappedLuminance) : InputRGB;
    return lerp(InputRGB, MappedRGB, saturate(MesopicFactor));
}

float4 VS_Main (uint VertexIndex : SV_VERTEXID) : SV_POSITION {
    return float4(
        VertexIndex == 1 ? 3.0 : -1.0,
        VertexIndex == 2 ? 3.0 : -1.0,
        0,
        1
    );
}

float4 PS_Main (float4 Position : SV_POSITION) : SV_TARGET {
    float2 UV = Position.xy / UB.InTextureDimensions;
    float4 InValue = InTexture.SampleLevel(LinearEdgeSampler, UV, 0);
    float3 Mapped = 0;
    if(UB.MappingType == 0) {
        float3 Radiance = InValue.rgb;
        if(UB.PurkinjeEnabled != 0)
            Radiance = EvaluatePurkinjeColor(Radiance, UB.PurkinjeAdaptationLuminance);
        float3 Exposed = Radiance * exp(UB.Exposure);
        if(UB.TonemapType == 1) Mapped = LPMTonemap709(Exposed);
        else Mapped = ACEStonemap(Exposed);
    }
    else if(UB.MappingType == 1) Mapped = InValue.rgb; // Mapped automatically by specifying SRGB format on the output target
    float Alpha = UB.OverrideAlphaMaskTo1 == 1 ? 1.0f : InValue.a;
    return float4(Mapped, saturate(Alpha));
}
