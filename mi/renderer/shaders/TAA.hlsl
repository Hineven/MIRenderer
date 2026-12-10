// Temporal anti-aliasing of the composed radiance of a view. Liquid supplies
// the nearest front-surface depth and motion; translucent coverage reduces the
// history weight where no equally reliable transparent motion is available.
#include "headers/Camera.hlsl"
#include "headers/Conversions.hlsl"
#include "headers/RadiometryAndColorSpace.hlsl"
#include "resources/CommonSamplerResources.hlsl"

struct TAAUB {
    float2 FilmDimensions;
    uint   Reset;    // 1 = history is invalid (first frame / resize / TAA toggled on): bypass history
    uint   DebugMode;// 0=off, 1=jitter magnitude, 2=current raw, 3=history raw, 4=NaN/Inf/neg heatmap
};
ConstantBuffer<TAAUB> UB;

Texture2D<float4> CurrentRadianceTexture; // linear radiance
Texture2D<float4> PreviousRadianceTexture; // linear radiance (history)
Texture2D<float2> G_MotionVector; // NDC delta (current - prev)
Texture2D<float>  G_Depth;
Texture2D<float4> G_Normal; // packed in 0..1
Texture2D<float4> ReactiveUnderTexture;
Texture2D<float4> ReactiveFrontTexture;

[[vk::image_format("rgba16f")]]
RWTexture2D<float4> RWRadianceTexture;

float3 Map(float3 color) {
    // Reinhard tone mapping
    return color / (dot(color, float3(0.2126f, 0.7152f, 0.0722f)) + 1.0f);
}

float3 ReverseMap(float3 color) {
    // Reverse Reinhard tone mapping. Clamp the denominator away from 0: clamp/blend in
    // Reinhard space can push luma to >= 1, which would make this divide by zero (or go
    // negative) and produce NaN/Inf. Those spread through the history feedback loop and
    // show up as permanent black specks at bright pixels (sun, emission, HDR sky).
    float luma = dot(color, float3(0.2126f, 0.7152f, 0.0722f));
    float denom = max(1.0f - luma, 1e-3f);
    return color / denom;
}

float4 ClampHistory(float4 hist, float2 uv, float2 jitterUV, float stiffness) {
    // Gather 3x3 neighborhood statistics. Two subtleties, both required to keep the clamp
    // stable frame-over-frame under camera jitter (otherwise thin sub-pixel features - e.g.
    // a silhouette line seen at grazing angle - are only rasterized on SOME jitter phases;
    // on the phases where the feature misses the whole 3x3, the stats collapse to the
    // background and the clamp destroys the accumulated history, producing a strong
    // jitter-periodic flicker far worse than no TAA at all):
    //  - Sample with a LINEAR filter, so a sub-pixel feature contributes partially instead
    //    of all-or-nothing.
    //  - Compensate the jitter offset, so the stats footprint is anchored to the un-jittered
    //    grid like the reconstructed current sample, instead of sliding with the jitter.
    float3 m1 = 0, m2 = 0;
    float min_a = 1.0f, max_a = 0.0f; // Use Min/Max for Alpha (AABB)

    [unroll]
    for(int j=-1;j<=1;j++) {
        [unroll]
        for(int i=-1;i<=1;i++) {
            // Texel t holds the scene evaluated at un-jittered position (t - JitterPx), so to
            // gather stats AT un-jittered offset positions we sample at (target + jitter).
            float2 uvn = uv + jitterUV + float2(i,j) / UB.FilmDimensions;
            float4 Sample = CurrentRadianceTexture.SampleLevel(LinearEdgeSampler, uvn, 0);
            float3 c = Map(Sample.rgb);
            float3 yc = RGBToYCoCg(c.rgb);
            m1 += yc;
            m2 += yc * yc;
            
            // For Alpha, strict Min/Max is often more stable than Variance for binary masks
            min_a = min(min_a, Sample.w);
            max_a = max(max_a, Sample.w);
        }
    }
    float3 mu = m1 / 9.0f;
    float3 sigma = sqrt(abs(m2 / 9.0f - mu * mu));
    
    float gamma = 2.5f;
    float3 minN = mu - gamma * sigma;
    float3 maxN = mu + gamma * sigma;

    // Soft clamp: a HARD clamp destroys the accumulated history in a single frame whenever a
    // sub-pixel feature (grazing-angle silhouette stripe) fails to rasterize on this jitter
    // phase - the neighborhood stats collapse to the background (sigma ~ 0) and the history is
    // snapped to it, so the pixel swings at full input amplitude with the jitter period.
    // Instead, pull the out-of-bounds excess back only partially ('stiffness'), letting the
    // history retain cross-phase memory. Stiffness is driven by motion: static pixels get a
    // forgiving clamp (flicker matters, ghosting cannot build up), moving pixels get the
    // original hard clamp (ghosting matters).
    float4 clamped;
    float3 lo = clamp(hist.rgb, minN, maxN);
    clamped.rgb = lerp(hist.rgb, lo, stiffness);
    clamped.w = clamp(hist.w, min_a, max_a);
    return clamped;
}

float2 GetClosestDepthMotionVector(int2 tid) {
    float MaxDepth = 0.f;
    float2 bestMV = float2(0.0f, 0.0f);
    int2 dims = int2(UB.FilmDimensions);

    [unroll]
    for(int j=-1; j<=1; ++j) {
        [unroll]
        for(int i=-1; i<=1; ++i) {
            int2 p = tid + int2(i,j);
            if(any(p < 0) || any(p >= dims)) continue;

            float d = G_Depth.Load(uint3(p, 0));
            // Pick closest (largest) depth motion vector (using reversed-Z)
            if(d > MaxDepth) {
                MaxDepth = d;
                bestMV = G_MotionVector.Load(uint3(p, 0));
            }
        }
    }
    return bestMV;
}


// Source: https://gist.github.com/TheRealMJP/c83b8c0f46b63f3a88a5986f4fa982b1
// License: https://gist.github.com/TheRealMJP/bc503b0b87b643d3505d41eab8b332ae
float4 SampleHistoryCatmullRom(in float2 uv, in float2 texelSizeUV)
{
    // We're going to sample a a 4x4 grid of texels surrounding the target UV coordinate. We'll do this by rounding
    // down the sample location to get the exact center of our "starting" texel. The starting texel will be at
    // location [1, 1] in the grid, where [0, 0] is the top left corner.
    float2 samplePos = uv / texelSizeUV;
    float2 texPos1   = floor(samplePos - 0.5f) + 0.5f;

    // Compute the fractional offset from our starting texel to our original sample location, which we'll
    // feed into the Catmull-Rom spline function to get our filter weights.
    float2 f = samplePos - texPos1;

    // Compute the Catmull-Rom weights using the fractional offset that we calculated earlier.
    // These equations are pre-expanded based on our knowledge of where the texels will be located,
    // which lets us avoid having to evaluate a piece-wise function.
    float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    float2 w3 = f * f * (-0.5f + 0.5f * f);

    // Work out weighting factors and sampling offsets that will let us use bilinear filtering to
    // simultaneously evaluate the middle 2 samples from the 4x4 grid.
    float2 w12      = w1 + w2;
    float2 offset12 = w2 / (w1 + w2);

    // Compute the final UV coordinates we'll use for sampling the texture
    float2 texPos0  = texPos1 - 1.0f;
    float2 texPos3  = texPos1 + 2.0f;
    float2 texPos12 = texPos1 + offset12;

    texPos0  *= texelSizeUV;
    texPos3  *= texelSizeUV;
    texPos12 *= texelSizeUV;

    float4 result = 0;

    result += PreviousRadianceTexture.SampleLevel(LinearEdgeSampler, float2(texPos0.x,  texPos0.y),  0.0f) * w0.x  * w0.y;
    result += PreviousRadianceTexture.SampleLevel(LinearEdgeSampler, float2(texPos12.x, texPos0.y),  0.0f) * w12.x * w0.y;
    result += PreviousRadianceTexture.SampleLevel(LinearEdgeSampler, float2(texPos3.x,  texPos0.y),  0.0f) * w3.x  * w0.y;

    result += PreviousRadianceTexture.SampleLevel(LinearEdgeSampler, float2(texPos0.x,  texPos12.y), 0.0f) * w0.x  * w12.y;
    result += PreviousRadianceTexture.SampleLevel(LinearEdgeSampler, float2(texPos12.x, texPos12.y), 0.0f) * w12.x * w12.y;
    result += PreviousRadianceTexture.SampleLevel(LinearEdgeSampler, float2(texPos3.x,  texPos12.y), 0.0f) * w3.x  * w12.y;

    result += PreviousRadianceTexture.SampleLevel(LinearEdgeSampler, float2(texPos0.x,  texPos3.y),  0.0f) * w0.x  * w3.y;
    result += PreviousRadianceTexture.SampleLevel(LinearEdgeSampler, float2(texPos12.x, texPos3.y),  0.0f) * w12.x * w3.y;
    result += PreviousRadianceTexture.SampleLevel(LinearEdgeSampler, float2(texPos3.x,  texPos3.y),  0.0f) * w3.x  * w3.y;

    return max(result, 0.0f);
}

[numthreads(8,8,1)]
void TAA_Main(uint2 tid: SV_DispatchThreadID)
{
    CameraParameters C = GetActiveCamera();
    if(any(tid >= C.FilmDimensions)) return;
    float2 UV = (tid + 0.5f) * C.InvFilmDimensions;
    float4 RawCurrentSample = CurrentRadianceTexture.Load(uint3(tid, 0));

    // Sky and the clouds composed over it are already evaluated on the unjittered pixel
    // grid. They bypass TAA history, so reconstructing their current sample with the
    // raster-jitter kernel below would only reintroduce the Halton-phase displacement.
    if (RawCurrentSample.w == 0.0f) {
        RWRadianceTexture[tid] = float4(RawCurrentSample.rgb, 1.0f);
        return;
    }

    // Reconstruct the current-frame sample AT THE UN-JITTERED PIXEL CENTER by resampling the
    // 3x3 neighborhood with a (truncated, renormalized) Catmull-Rom kernel. Rationale:
    //  - A raw point Load feeds the jittered sample straight into the 7/8 feedback loop; the
    //    converged history is then a recency-weighted sum of differently-shifted frames whose
    //    effective sample center wanders with the jitter cycle. Invisible on textured geometry,
    //    but on smooth gradients (sky) the subpixel wander modulates the banding contours into
    //    visibly crawling color bands, and a non-zero-mean jitter sequence adds a constant
    //    image shift.
    //  - A bilinear "un-jitter" resample of the HISTORY (the pre-2026/07 code) compounds a tent
    //    filter through the feedback loop into unbounded blur. Filtering only the CURRENT term
    //    does not compound: each frame contributes one fixed reconstruction kernel.
    //  - Catmull-Rom (vs a gaussian/tent) keeps sharpness via its negative lobes and is
    //    interpolating: at zero jitter the weights collapse to an exact point sample.
    // JitterPx = subpixel offset (in texels) the jittered projection moved the image contents by.
    float2 JitterPx = 0.5f * float2(C.Jitter.x, -C.Jitter.y) * UB.FilmDimensions;
    float4 CurrentSample = 0.0f;
    float  KernelWeightSum = 0.0f;
    float4 NeighborhoodMin = 1e30f, NeighborhoodMax = -1e30f;
    int2 FilmMax = int2(UB.FilmDimensions) - 1;
    [unroll]
    for (int fj = -1; fj <= 1; ++fj) {
        [unroll]
        for (int fi = -1; fi <= 1; ++fi) {
            int2 p = clamp(int2(tid) + int2(fi, fj), int2(0, 0), FilmMax);
            // Texel (tid + o) holds the scene evaluated at un-jittered position (tid + o - JitterPx);
            // Catmull-Rom weight by its (per-axis) distance to the reconstruction target (tid).
            float2 d = abs(float2(fi, fj) - JitterPx); // |d| <= 1.5 within the 3x3 support
            float2 k = select(d < 1.0f, (1.5f * d - 2.5f) * d * d + 1.0f,
                              ((-0.5f * d + 2.5f) * d - 4.0f) * d + 2.0f);
            float w = k.x * k.y;
            float4 Tap = CurrentRadianceTexture.Load(uint3(p, 0));
            CurrentSample += w * Tap;
            KernelWeightSum += w;
            NeighborhoodMin = min(NeighborhoodMin, Tap);
            NeighborhoodMax = max(NeighborhoodMax, Tap);
        }
    }
    // Anti-ringing: Catmull-Rom negative lobes overshoot at high-contrast edges (grazing-angle
    // silhouettes easily have 10x radiance contrast); clamp to the raw tap range.
    CurrentSample = clamp(CurrentSample / KernelWeightSum, NeighborhoodMin, NeighborhoodMax);
    float3 CurrRadiance  = CurrentSample.rgb;

    // Use velocity dilation to find the most prominent motion in the neighborhood.
    // Motion vectors are jitter-free (see DrawStaticMeshes.hlsl: velocity subtracts both C.Jitter
    // and C.PrevJitter), so for static pixels mv == 0 even while jitter is active.
    float2 mv = GetClosestDepthMotionVector(int2(tid)); // NDC space motion vector

    // History reset: on the first frame, after a resize, or when TAA was just toggled on, the
    // previous-frame texture holds uninitialized/recycled GPU memory. Reading it spreads NaN/Inf
    // through the feedback loop. Bypass history entirely and seed it with the current sample.
    if (UB.Reset != 0) {
        RWRadianceTexture[tid] = float4(CurrentSample.rgb, 1.f);
        return;
    }

    // Reproject to the previous frame. Because motion vectors exclude jitter, no jitter term is
    // needed here: history is kept on the un-jittered grid by the current-sample un-jittering above.
    float2 PrevUV = UV - 0.5f * float2(mv.x, -mv.y);

    // Reject if history is off-screen
    if(any(PrevUV < 0.0f) || any(PrevUV > 1.0f)) {
        RWRadianceTexture[tid] = CurrentSample;
        return;
    }

    // Get the anti-aliased results from the previous frame
    float4 PrevSample = SampleHistoryCatmullRom(PrevUV, C.InvFilmDimensions);
    float3 PrevRadiance = PrevSample.rgb;
    // Compress to tone-mapped space for better clamping and ghosting removal for bright areas
    float3 PrevRGB = Map(PrevRadiance);
    float3 CurrRGB = Map(CurrRadiance);

    // Simple neighborhood clamp in YCoCg
    float3 CurrYCoCg = RGBToYCoCg(CurrRGB);
    float3 PrevYCoCg = RGBToYCoCg(PrevRGB);
    
    // Combine YCoCg and Alpha into one vector for clamping
    float4 HistVec = float4(PrevYCoCg, PrevSample.w);
    // Clamp stiffness from screen-space motion: hard for moving pixels, soft for static ones.
    float MotionPx = length(0.5f * mv * float2(UB.FilmDimensions));
    float MotionFactor = saturate(MotionPx / 2.0f); // 0 = static, 1 = moving fast
    float ClampStiffness = lerp(0.2f, 1.0f, MotionFactor);
    float4 ClampedHist = ClampHistory(HistVec, UV, JitterPx * C.InvFilmDimensions, ClampStiffness);

    float4 TargetVec = float4(CurrYCoCg, CurrentSample.w);
    // Anti-flicker: a fixed 1/8 blend still passes amplitude/8 of the input oscillation.
    // Sub-pixel features at grazing angles flip their raster coverage with the jitter phase,
    // so the pre-TAA radiance genuinely alternates between extremes and the residual 1/8
    // leak-through is very visible. Scale the current-frame contribution down when the
    // temporal contrast against the (already clamped) history is large. Motion-gated like the
    // clamp stiffness: moving pixels keep the responsive 1/8 blend.
    float TemporalContrast = abs(CurrYCoCg.x - ClampedHist.x)
                           / max(max(CurrYCoCg.x, ClampedHist.x), 0.2f);
    float MaxHistoryWeight = lerp(1.0f - 1.0f / 32.0f, 1.0f - 1.0f / 8.0f, MotionFactor);
    float HistoryWeight = lerp(1.0f - 1.0f / 8.0f, MaxHistoryWeight,
                               smoothstep(0.1f, 0.5f, TemporalContrast));
    // The liquid front surface supplies motion. Lower-coverage translucents use
    // their alpha to make the final history responsive when no equally reliable
    // front-layer motion exists for their contribution.
    float Reactive = max(saturate(ReactiveUnderTexture.Load(uint3(tid, 0)).a),
                         saturate(ReactiveFrontTexture.Load(uint3(tid, 0)).a));
    HistoryWeight *= 1.0f - Reactive;
    float4 OutVec = lerp(TargetVec, ClampedHist, HistoryWeight);

    float3 OutRGB = YCoCgToRGB(OutVec.rgb);
    float3 OutRadiance = ReverseMap(OutRGB);

    // --- Debug visualization (r.taa.debug_mode) ---
    if (UB.DebugMode == 1) {
        // Jitter magnitude: R=G=jitter.x scaled, B=jitter.y scaled. Should be non-zero and
        // change every frame if jitter reaches the shader. All-black = jitter is 0 (B2 is a no-op).
        float jx = C.Jitter.x * float(C.FilmDimensions.x) + 0.5f;
        float jy = C.Jitter.y * float(C.FilmDimensions.y) + 0.5f;
        RWRadianceTexture[tid] = float4(jx, jx, jy, 1);
        return;
    } else if (UB.DebugMode == 2) {
        // Current sample raw (tone-mapped for display).
        RWRadianceTexture[tid] = float4(Map(CurrRadiance), 1);
        return;
    } else if (UB.DebugMode == 3) {
        // History sample raw (tone-mapped for display). If this is blurry while mode 2 is sharp,
        // the blur is in the history feedback, not the current frame.
        RWRadianceTexture[tid] = float4(Map(PrevRadiance), 1);
        return;
    } else if (UB.DebugMode == 4) {
        // NaN/Inf/negative heatmap. Red = current has bad value, Green = history has bad value,
        // Yellow = final output has bad value. Pure black = all clean. This finds where bad
        // values originate regardless of which TAA stage produces them.
        bool badCur = any(isnan(CurrRadiance)) || any(isinf(CurrRadiance)) || any(CurrRadiance < 0);
        bool badHist = any(isnan(PrevRadiance)) || any(isinf(PrevRadiance)) || any(PrevRadiance < 0);
        bool badOut = any(isnan(OutRadiance)) || any(isinf(OutRadiance)) || any(OutRadiance < 0);
        RWRadianceTexture[tid] = float4(badCur ? 1 : 0, badHist ? 1 : 0, badOut ? 1 : 0, 1);
        return;
    }

    RWRadianceTexture[tid] = float4(OutRadiance, OutVec.w);
}

