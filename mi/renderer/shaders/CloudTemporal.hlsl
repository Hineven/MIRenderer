/*
 * Created: 2026/08/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// Cloud temporal accumulation (half-resolution): every pixel marches every frame; the
// history blends with weight max(1/(count+1), TemporalAlpha) — a reciprocal average that
// converges to the true sample mean at rest (no fixed-alpha noise floor) with a small
// tracking floor for slow drift (wind / sun changes). Ghost protection is ONE
// variance-dilated neighborhood clip: the box grows with the pixel's stored sample
// variance, so noise-level deviations pass while genuinely stale history (disocclusion)
// is rejected. Ping-pong A/B history pairs (no RW hazard).
// Debug: TemporalForceBlend -2 = pure running mean (no clip).

#include "resources/CommonSamplerResources.hlsl"
#include "shared/SharedView.hlsl"
#include "headers/Camera.hlsl"
// CloudParameters + the `Cloud` cbuffer + helper functions. Only the resources statically
// used in THIS shader are bound; the rest are stripped by the compiler.
#include "Cloud.hlsl"

Texture2D<float4> CurrentRadiance;
Texture2D<float>  CurrentDepth;      // march output (R32): radiance-weighted centroid t
Texture2D<float4> HistoryRadiance;   // prev-frame accumulated radiance + transmittance
Texture2D<float4> HistoryDepth;      // R=depth, G=count, B=rgb-luma variance, A=base blend weight (see w_base)

RWTexture2D<float4> OutputRadiance;
RWTexture2D<float4> OutputDepth;     // R=depth, G=count, B=luma variance, A=base blend weight

static const float kMaxAccumCount = 2047.0f; // fp16-integer-exact domain
static const float kClipSigma     = 2.0f;   // clip box dilation, in sample sigmas
static const float kVarEma        = 0.15f;  // running-variance update rate

// --- YCoCg helpers (color-space neighborhood clamp) ---
float3 RGBToYCoCg (float3 RGB) {
    float Y  = 0.25f * RGB.r + 0.5f * RGB.g + 0.25f * RGB.b;
    float Co = 0.5f * RGB.r - 0.5f * RGB.b;
    float Cg = -0.25f * RGB.r + 0.5f * RGB.g - 0.25f * RGB.b;
    return float3(Y, Co, Cg);
}
float3 YCoCgToRGB (float3 YCoCg) {
    float Y = YCoCg.x, Co = YCoCg.y, Cg = YCoCg.z;
    return float3(Y + Co - Cg, Y + Cg, Y - Co - Cg);
}

// Directional clip-to-edge of the history color into a (variance-dilated) box.
// Returns the clip SEVERITY (0 = history inside the box; >0 = how many box-lengths
// outside it was) — the caller boosts the blend weight with it (clip-and-boost:
// mismatched history under motion/disocclusion tracks fast, matching history at
// rest keeps the tiny reciprocal-average weight).
float ClipHistoryToRegion (inout float4 history, float3 ycocgMin, float3 ycocgMax) {
    float3 center = 0.5f * (ycocgMax + ycocgMin);
    float3 extents = 0.5f * (ycocgMax - ycocgMin);
    float3 offset = RGBToYCoCg(history.rgb) - center;
    float3 safeExtents = max(extents, 1e-4f.xxx);
    float maxUnit = max(max(abs(offset.x) / safeExtents.x,
                            abs(offset.y) / safeExtents.y),
                            abs(offset.z) / safeExtents.z);
    if (maxUnit > 1.0f)
        history.rgb = YCoCgToRGB(center + offset / maxUnit);
    return max(maxUnit - 1.0f, 0.0f);
}

[numthreads(8, 8, 1)]
void CloudTemporalMain (uint2 tid : SV_DispatchThreadID) {
    CameraParameters C = GetActiveCamera();
    uint2 HalfDims = uint2(Cloud.HalfFilmDimensions_X, Cloud.HalfFilmDimensions_Y);
    if (any(tid >= HalfDims)) return;

    float4 CurrentSample = CurrentRadiance.Load(uint3(tid, 0));
    float  CurrentCloudDepth = CurrentDepth.Load(uint3(tid, 0));
    bool   bCurrentIsSky = (CurrentSample.a >= 0.999f) || (CurrentCloudDepth > 1e8f);

    if (Cloud.TemporalReset != 0u) {
        OutputRadiance[tid] = CurrentSample;
        OutputDepth[tid] = float4(CurrentCloudDepth, 1.0f, 0.0f, 0.0f);
        return;
    }
    // NOTE: sky samples (transmittance sentinel) flow through the SAME blend path as
    // cloud samples — thin-edge pixels whose raw alpha jitters around the sky threshold
    // then average cloud/sky samples over time (the correct Monte-Carlo estimate); a
    // binary early-return made them oscillate full-swing every frame.

    // [diagnostic] TemporalForceBlend -2: pure identity running mean, no clip
    // (convergence ground truth, accumulated on-GPU).
    if (Cloud.TemporalForceBlend == -2.0f) {
        float4 H = HistoryRadiance.Load(uint3(tid, 0));
        float count = max(HistoryDepth.Load(uint3(tid, 0)).g, 0.0f);
        float w = 1.0f / (count + 1.0f);
        OutputRadiance[tid] = lerp(H, CurrentSample, w);
        OutputDepth[tid] = float4(CurrentCloudDepth, count + 1.0f, 0.0f, 0.0f);
        return;
    }

    // ---- 3x3 current-frame neighborhood stats (dense: every tap is a real sample) ----
    float3 YCoCgMin = 1e9f.xxx;
    float3 YCoCgMax = -1e9f.xxx;
    float aSum = 0.0f, aSumSq = 0.0f, ySum = 0.0f, ySumSq = 0.0f;
    float3 NbCloudRgb = 0.0f.xxx;      // cloud-only mean (seed source)
    float  NbCloudW = 0.0f;
    [unroll]
    for (int dy = -1; dy <= 1; dy++) {
        [unroll]
        for (int dx = -1; dx <= 1; dx++) {
            uint2 sc = clamp(int2(tid) + int2(dx, dy), int2(0, 0), int2(HalfDims) - 1);
            float4 n = CurrentRadiance.Load(uint3(sc, 0));
            // Clip statistics use ALL taps (sky included): a cloud-only mean
            // underestimates mixed haze/sky neighborhoods and crushed correct
            // sky-history transmittance ~10% under motion. The SEED color stays
            // cloud-only (a revealed pixel should seed cloud, not sky).
            float3 ny = RGBToYCoCg(n.rgb);
            YCoCgMin = min(YCoCgMin, ny);
            YCoCgMax = max(YCoCgMax, ny);
            ySum += ny.x; ySumSq += ny.x * ny.x;
            aSum += n.a;  aSumSq += n.a * n.a;
            if (n.a < 0.9999f) {
                NbCloudRgb += n.rgb; NbCloudW += 1.0f;
            }
        }
    }
    if (NbCloudW < 1.0f) { NbCloudRgb = CurrentSample.rgb; NbCloudW = 1.0f; }
    NbCloudRgb /= NbCloudW;
    float invN = 1.0f / 9.0f;   // all taps feed the clip statistics
    float yVar = max(ySumSq * invN - (ySum * invN) * (ySum * invN), 0.0f);
    float aMean = aSum * invN;
    float aVar = max(aSumSq * invN - aMean * aMean, 0.0f);

    // Seed (disocclusion / first cloud sample): the neighborhood cloud mean with the
    // spatial variance as prior — count=1 restarts the reciprocal average.
    float4 Result = float4(NbCloudRgb, CurrentSample.a);
    float  ResultDepth = CurrentCloudDepth;
    float  ResultCount = 1.0f;
    float2 ResultVar = float2(yVar, aVar);
    // Base blend weight carried in OutputDepth.A (see the write at the end): the alpha
    // m-boost reads it (via HVar.y) as its sigma floor. This is deliberate, NOT the
    // alpha variance the texture layout comment suggests — storing the true alpha
    // variance here lets sA collapse on bimodal edge pixels and the alpha boost fires
    // spuriously (measured 2026-08-20: edge ALPHA temporal p90 0.0053 -> 0.0131).
    float w_base = -1.0f;

    // ---- Reprojection (wind-compensated; one fixed-point depth refinement) ----
    float2 CurrentUV = (float2(tid) + 0.5f) / float2(HalfDims);
    float2 CurrentNDC = UVToNDC2(CurrentUV);
    // Jitter-free motion hop (translation-ghost fix): the raw world-position hop carries
    // the TAA jitter difference (PrevJitter - Jitter, up to ~0.5 half-res texels at rest),
    // which forced every motion gate behind a 0.75-texel deadzone — a SUSTAINED
    // sub-deadzone camera drift fell into all blind spots at once (identity taps, clip
    // disarmed, alpha-floor blending) and built a motion-blur ghost over the EMA time
    // constant. Subtracting the known jitters leaves the true camera/content motion: ~0
    // at rest, persistent under drift. The SKY path needs no correction:
    // ReprojectToPreviousNDC applies the UN-jittered reprojection matrix.
    float2 JitterHop = (NDC2ToUV(GetPreviousCamera().Jitter) - NDC2ToUV(C.Jitter)) * float2(HalfDims);
    float2 PreviousUV;
    if (CurrentCloudDepth > 1e8f) {
        float3 prevNDC = ReprojectToPreviousNDCFromNDC(C, float3(CurrentNDC, 1.0f));
        PreviousUV = NDC2ToUV(prevNDC.xy);
    } else {
        float3 world = RecoverWorldPositionNDC2(C, CurrentNDC, CurrentCloudDepth);
        world -= Cloud.WindVelocityWorld * Cloud.WindDeltaTime;
        float3 prevNDC = TransformPoint(GetPreviousCamera().WorldToNDC, world);
        float2 uv0 = NDC2ToUV(prevNDC.xy);
        // The fixed-point refinement reads the history depth at a JITTERED tap — at
        // rest its |d1 - depth| > 1 wobble moved PreviousUV across the identity/bilinear
        // tap-policy boundary every frame. Refine under any real (jitter-free) motion;
        // the identity rest case never enters here.
        float2 hop0_off = (uv0 - CurrentUV) * float2(HalfDims) - JitterHop;
        if (dot(hop0_off, hop0_off) >= 0.05f * 0.05f &&
            all(uv0 >= 0.0f) && all(uv0 <= 1.0f)) {
            uint2 hp0 = clamp(uint2(round(uv0 * float2(HalfDims) - 0.5f)), uint2(0, 0), HalfDims - 1);
            float d1 = HistoryDepth.Load(uint3(hp0, 0)).r;
            if (d1 < 1e8f && abs(d1 - CurrentCloudDepth) > 1.0f) {
                world = RecoverWorldPositionNDC2(C, CurrentNDC, d1);
                world -= Cloud.WindVelocityWorld * Cloud.WindDeltaTime;
                prevNDC = TransformPoint(GetPreviousCamera().WorldToNDC, world);
            }
        }
        PreviousUV = NDC2ToUV(prevNDC.xy);
    }

    bool bOnScreen = all(PreviousUV >= 0.0f) && all(PreviousUV <= 1.0f);
    if (bOnScreen) {
        // Tap policy by motion state: AT REST (jitter-free hop ~ 0) read the IDENTITY
        // texel for everything — a jittered bilinear read mixes different neighbors
        // each frame and that mixing alone moved the output (the rest L1 floor under
        // deep accumulation). In ANY real motion (jump or sustained drift), color
        // transports bilinear (smooth) while depth/count/variance point-read (bilinear
        // would mix the 1e9 sky sentinel into cloud depth).
        float2 hop_off = (PreviousUV - CurrentUV) * float2(HalfDims);
        float hop_len = length(hop_off);
        float2 hop_dj_off = (CurrentCloudDepth > 1e8f) ? hop_off : (hop_off - JitterHop);
        float hop_len_dj = length(hop_dj_off);
        float4 HistorySample;
        float4 HD;
        if (hop_len_dj < 0.05f) {
            HistorySample = HistoryRadiance.Load(uint3(tid, 0));
            HD = HistoryDepth.Load(uint3(tid, 0));
        } else {
            HistorySample = HistoryRadiance.SampleLevel(LinearEdgeSampler, PreviousUV, 0);
            uint2 hp = clamp(uint2(round(PreviousUV * float2(HalfDims) - 0.5f)), uint2(0, 0), HalfDims - 1);
            HD = HistoryDepth.Load(uint3(hp, 0));
        }
        float  HDepth = HD.r;
        float  HCount = max(HD.g, 0.0f);
        float2 HVar = max(HD.ba, 0.0f.xx);
        // NO history sky-classification: re-seeding "history is sky" pixels pinned every
        // thin-edge pixel whose converged alpha straddles ~1 at count<5, rendering the
        // per-frame jitter raw (flickering edge specks). The accumulator's job is
        // precisely to average that bimodal cloud/sky distribution; on-screen pixels
        // ALWAYS blend. The sentinel depth stays excluded via the HDepth guards below.
        {
            // Variance-dilated clip + alpha clamp run while a pixel is still
            // accumulating (count<=64) OR while the history is in MOTION: the clip is
            // instantaneous (bypasses the slow blend weight), and at REST the current
            // 3x3 stats of far/grazing pixels are themselves per-frame noisy, so an
            // unconditional clip YANKED converged histories by +-0.3 alpha in single
            // frames (yellow flicker patches at thin edges).
            bool bMotion = hop_len >= 0.75f;
            // Sustained sub-deadzone drift (jitter-free hop above float noise but below
            // the jump threshold): arm the clip so the lagging history is pulled toward
            // the CURRENT neighborhood every frame — the primary smear killer under slow
            // translation.
            bool bDrift = hop_len_dj >= 0.05f;
            // DEEP post-motion count cap (ghost fix): after an instant camera move the
            // clip gate above fires only on the jump frame itself; the reciprocal
            // average's post-motion residual then telescopes as ~(C+1)/(C+1+N) after N
            // frames, so capping the carried count to C=4 on the jump frame keeps the
            // clip armed ~32 frames and re-engages the reciprocal ramp (w = 1/5..).
            // Steady-state grain is unaffected (w is pinned at the TemporalAlpha floor
            // either way once HCount rebuilds past 50).
            if (bMotion) HCount = min(HCount, 4.0f);
            if (HCount <= 64.0f || bMotion || bDrift) {
                // NOTE (measured): dilating the clip with CURRENT yVar only (dropping
                // HVar) made the pan-ghost tail WORSE.
                float sigY = sqrt(max(HVar.x, yVar));
                float3 dil = kClipSigma * sigY * float3(1.0f, 0.5f, 0.5f);
                ClipHistoryToRegion(HistorySample, YCoCgMin - dil, YCoCgMax + dil);
                float sigA = sqrt(max(HVar.y, aVar));
                // Clamp alpha only when the neighborhood actually HAS cloud taps: an
                // all-sky 3x3 leaves aMean = 0, which would crush a thin-cloud history's
                // alpha toward 0 (mislabeling sky as opaque cloud -> black specks).
                if (NbCloudW >= 1.0f) {
                    float aBand = kClipSigma * max(sigA, 0.f);
                    HistorySample.a = clamp(HistorySample.a, aMean - aBand, aMean + aBand);
                }
            }

            // Reciprocal average with a tracking floor + OUTLIER-BOOST: is the fresh
            // sample from the same distribution as the accumulated history? m =
            // |fresh - hist| / (k * sigma), with sigma floors RELATIVE to both values
            // (the variance EMA forgets rare modes — an absolute floor let grazing
            // pixels score m ~ 6-14 and the boost kicked them full-range). Sentinel-
            // fresh frames skip the test entirely: the sentinel<->cloud alternation on
            // grazing pixels IS the bimodal distribution the accumulator is averaging —
            // testing it only kicked the history between modes (self-trapping).
            float m = 0.0f;
            if (!bCurrentIsSky) {
                // NOTE (measured): tightening these sigmas / dropping HVar in a cold
                // window never fired through a pan tail — the ghost is SUB-SIGMA at
                // every single pixel, so no per-pixel sigma test can see it. The count
                // cap above (deterministic camera-moved signal) is the mechanism that
                // engages.
                float lumaRef = max(RGBToYCoCg(CurrentSample.rgb).x, RGBToYCoCg(HistorySample.rgb).x);
                float sY = max(sqrt(HVar.x), max(sqrt(yVar), 0.25f * lumaRef + 0.005f));
                float sA = max(sqrt(HVar.y), 0.25f * max(CurrentSample.a, HistorySample.a) * 0.3f + 0.02f);
                float dy = abs(RGBToYCoCg(CurrentSample.rgb).x - RGBToYCoCg(HistorySample.rgb).x);
                float da = abs(CurrentSample.a - HistorySample.a);
                m = max(dy / (4.0f * sY), da / (4.0f * sA));
            }
            float w = max(1.0f / (HCount + 1.0f), Cloud.TemporalAlpha);
            w_base = w;
            // Drift tracking floor (translation-ghost fix): scale the blend weight with
            // the jitter-free hop so the EMA lag ((1-w)/w * hop per frame) stays
            // sub-texel during sustained sub-deadzone camera motion. At rest hop_dj
            // ~ 1e-4 -> no contribution.
            w = max(w, min(2.0f * hop_len_dj, 0.25f));
            // NOTE: a variance-adaptive divisor on w was REMOVED (measured): its motion
            // branch divided w by up to 5x on the jump frame itself — exactly where the
            // count cap needs w ~ 0.2 to start the post-motion ramp.
            // Quadratic m-boost: borderline m ~ 1.1 contributes nothing; real mismatches
            // (m >> 1) engage fully.
            w = max(w, 0.35f * saturate(m - 1.0f) * saturate(m - 1.0f));
            // NOTE (measured): a 3x3 cloud-only neighborhood-MEAN mismatch boost made
            // BOTH the coherent ghost and the grain worse — the post-pan coherent shift
            // is at or below the 3x3 grain floor (sigma/3), so no spatial statistic at
            // this kernel size can see it without also seeing grain.
            // REPROJECTION CONFIDENCE: history transported over many texels is motion-
            // blurred superposition (NOT a statistical outlier) — let the hop distance
            // itself raise the tracking rate. <0.75 texel (rest jitter) keeps the deep
            // accumulation.
            w = max(w, saturate(hop_len - 0.75f) * 0.15f);
            if (Cloud.TemporalForceBlend >= 0.0f) w = saturate(Cloud.TemporalForceBlend);
            Result.rgb = lerp(HistorySample.rgb, CurrentSample.rgb, w);
            Result.a   = lerp(HistorySample.a,  CurrentSample.a,  w);
            // NEVER blend the 1e9 sky-sentinel depth (and never lerp FROM it toward a
            // real depth). SUSTAINED REVEALS must also drain a stale cloud depth: the
            // composite's aerial perspective keys off a non-sentinel cloud depth, so a
            // pixel whose cloud left kept atmospheric-tinting as if the cloud were still
            // there. Decay toward the sentinel only once the accumulated alpha itself
            // says essentially-sky — bimodal thin pixels (alpha<0.999) keep a real depth.
            ResultDepth = bCurrentIsSky
                ? ((HistorySample.a > 0.999f) ? lerp(HDepth, 1e9f, 0.2f) : HDepth)
                : ((HDepth > 1e8f) ? CurrentCloudDepth : lerp(HDepth, CurrentCloudDepth, w));
            // A mismatched pixel re-seeds its confidence: cap the carried count so the
            // ramp re-engages once the content settles.
            ResultCount = min(HCount + 1.0f, kMaxAccumCount);
            // Running sample-variance (slow EMA of the squared deviation from the mean).
            float devY = abs(RGBToYCoCg(CurrentSample.rgb).x - RGBToYCoCg(Result.rgb).x);
            float devA = abs(CurrentSample.a - Result.a);
            ResultVar = lerp(HVar, float2(devY * devY, devA * devA), kVarEma);
        }
    }
    // else off-screen: keep the seed.

    OutputRadiance[tid] = Result;
    OutputDepth[tid] = float4(ResultDepth, ResultCount, ResultVar.x, max(w_base, 0.0f));
}
