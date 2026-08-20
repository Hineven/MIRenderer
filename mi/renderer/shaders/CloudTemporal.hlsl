/*
 * Created: 2026/08/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// Cloud temporal accumulation (half-resolution): DENSE march + variance-aware
// accumulation ("cloud Kalman"). Every pixel marches every frame; the history
// blends with weight max(1/(count+1), alpha_track) — a reciprocal average that
// converges to the true sample mean at rest (no fixed-alpha noise floor) with a
// small tracking floor for slow drift (wind / sun changes). Ghost protection is
// ONE variance-dilated neighborhood clip: the box grows with the pixel's stored
// sample variance, so noise-level deviations pass while genuinely stale history
// (disocclusion) is rejected. Ping-pong A/B history pairs (no RW hazard).
// Debug: TemporalForceBlend -2 = pure running mean (no clip); DebugMode 8 =
// reprojection offset visualization.

#include "resources/CommonSamplerResources.hlsl"
#include "shared/SharedView.hlsl"
#include "headers/Camera.hlsl"
// CloudParameters + the `Cloud` cbuffer + helper functions. Only the resources statically
// used in THIS shader are bound; the rest are stripped by the compiler.
#include "Cloud.hlsl"

Texture2D<float4> CurrentRadiance;
Texture2D<float>  CurrentDepth;      // march output (R32): radiance-weighted centroid t
Texture2D<float4> HistoryRadiance;   // prev-frame accumulated radiance + transmittance
Texture2D<float4> HistoryDepth;      // R=depth, G=count, B=rgb-luma variance, A=alpha variance

RWTexture2D<float4> OutputRadiance;
RWTexture2D<float4> OutputDepth;     // R=depth, G=count, B/A=variances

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
    // cloud samples — no hard classification. Thin-edge pixels whose raw alpha jitters
    // around the sky threshold then average cloud/sky samples over time (the correct
    // Monte-Carlo estimate); a binary early-return made them oscillate full-swing
    // every frame (rest L1 0.05, all of it the boundary band).

    // [diagnostic] DebugMode 7 / ForceBlend -2: pure identity running mean, no clip
    // (convergence ground truth, accumulated on-GPU).
    if (Cloud.DebugMode == 7 || Cloud.TemporalForceBlend == -2.0f) {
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
            // systematically underestimates mixed haze/sky neighborhoods and the alpha
            // clamp then crushed correct sky-history transmittance ~10% in one frame
            // under motion (the "sky turns blue on camera move" artifact). The SEED
            // color stays cloud-only (a revealed pixel should seed cloud, not sky).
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
    float w_debug = -1.0f; //AB_DIAG

    // ---- Reprojection (wind-compensated; one fixed-point depth refinement) ----
    float2 CurrentUV = (float2(tid) + 0.5f) / float2(HalfDims);
    float2 CurrentNDC = UVToNDC2(CurrentUV);
    // Jitter-free motion hop (2026-08-20, translation-ghost fix): the raw reprojection
    // hop of the world-position path includes the TAA jitter difference
    // (PrevJitter - Jitter, up to ~0.5 half-res texels at rest — RecoverWorldPositionNDC2
    // un-jitters the current NDC while the previous WorldToNDC carries PrevJitter).
    // That wobble forced every motion gate behind a 0.75-texel deadzone, so a SUSTAINED
    // sub-deadzone camera drift (e.g. 30 m/s descent ~ 0.09 texel/frame at 3 km) fell
    // into all blind spots at once: identity taps (no spatial transport), clip disarmed,
    // alpha-floor blending — the screen-anchored history averaged a sliding window of
    // world positions, and the motion-blur ghost built up over the EMA time constant
    // (measured: L1_cloud 0.0068 -> 0.0090 saturating over 2-3 s of descent vs the
    // 0.0034 static floor). Subtracting the known jitters leaves the true camera/content
    // motion: ~0 at rest, persistent under drift. The SKY path needs no correction:
    // ReprojectToPreviousNDC applies the UN-jittered reprojection to the jittered-frame
    // NDC, so its rest hop is already exactly 0.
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
        // tap-policy boundary every frame (mid-transmittance band flicker). Refine under
        // any real (jitter-free) motion; the identity rest case never enters here.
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

    // [diagnostic] DebugMode 8: reprojection tap displacement in texels
    // ((0.5,0.5) = zero offset; 1/128 per texel).
    if (Cloud.DebugMode == 8) {
        float2 off = (PreviousUV - CurrentUV) * float2(HalfDims);
        OutputRadiance[tid] = float4(saturate(0.5f + off * (1.0f / 128.0f)),
                                     saturate(CurrentCloudDepth / 8000.0f), 1.0f);
        OutputDepth[tid] = float4(CurrentCloudDepth, ResultCount, 0.0f, 0.0f);
        return;
    }

    bool bOnScreen = all(PreviousUV >= 0.0f) && all(PreviousUV <= 1.0f);
    if (bOnScreen) {
        // Tap policy by motion state: AT REST (jitter-free hop ~ 0; the camera is
        // literally static and the raw hop is pure jitter wobble) read the IDENTITY
        // texel for everything — the jittered bilinear read mixes different neighbors
        // each frame and that mixing alone moved the output (the L1 floor under deep
        // accumulation). In ANY real motion (jump or sustained drift), color transports
        // bilinear (smooth) while depth/count/variance point-read (bilinear would mix
        // the 1e9 sky sentinel into cloud depth).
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
        // NO history sky-classification: a "history is sky" early-out to the seed path
        // (count=1, neighborhood-mean color) made every thin-edge pixel whose converged
        // alpha straddles ~1 re-seed EVERY frame — 18% of rim pixels and >50% of the
        // thin band pinned at count<5, rendering the per-frame jitter raw (flickering
        // black edge specks). The accumulator's job is precisely to average that
        // bimodal cloud/sky distribution; on-screen pixels ALWAYS blend. The sentinel
        // depth stays excluded via the explicit HDepth guards below.
        {
            // Variance-dilated clip + alpha clamp run while a pixel is still
            // accumulating (count<=64) OR while the history is in MOTION
            // (hop>=0.75 texel): the clip is instantaneous (bypasses the slow blend
            // weight), and at REST the CURRENT 3x3 stats of far/grazing pixels are
            // themselves per-frame noisy (raw march dither), so an unconditional clip
            // YANKED converged histories by +-0.3 alpha in single frames (the yellow
            // flicker patches at thin edges). But under motion the clip is the PRIMARY
            // stale-content puller: with it gated off, slow pans (hop<0.75: no hop
            // boost; relative sigma floors keep m<1: no boost) left converged thin-haze
            // pixels tracking at w~0.0008 — full-screen ghosting. Motion OR cold pixel
            // -> clip; rest + converged -> plain reciprocal average.
            bool bMotion = hop_len >= 0.75f;
            // Sustained sub-deadzone drift (jitter-free hop above float noise but below
            // the jump threshold): arm the clip so the lagging history is pulled toward
            // the CURRENT neighborhood every frame — this is the primary smear killer
            // under slow translation, where the blend-weight floor alone still lets the
            // (spatially transported but value-lagged) history ride ~0.5 texel behind.
            bool bDrift = hop_len_dj >= 0.05f;
            // Post-motion clip window (2026-08-20, ghost fix): the clip gate below needs
            // (HCount <= 64 || bMotion), but after an INSTANT camera move bMotion fires
            // only on the jump frame itself; from the next frame hop ~= 0 and the pixel
            // is a deeply-accumulated rest pixel again, so the ghost tail decayed at the
            // alpha floor (measured: x0.56 of the frame-1 error still present at k=24
            // after a 3 deg pan). Capping the carried count on motion frames keeps the
            // clip (the primary stale-content puller) armed for ~32 frames after motion
            // stops and re-engages the reciprocal ramp (w = 1/33 > alpha floor) while it
            // lasts. Rest pixels are untouched (hop < 0.75 covers the TAA jitter wobble).
            // DEEP post-motion count cap (2026-08-20, ghost fix): the reciprocal
            // average's post-motion residual telescopes — capping the carried count to C
            // on the jump frame leaves ghost residual ~(C+1)/(C+1+N) after N frames.
            // C=32 was measured NEUTRAL (residual 33/57 = 0.58 ~ base 0.53, matching
            // clipwin's k24 0.00127 vs base 0.00133); the pan ghost needs C ~ 4
            // (residual 5/29 = 0.17 at k=24). Steady-state grain is UNAFFECTED: w is
            // pinned at the TemporalAlpha floor either way once HCount rebuilds past 50;
            // the only cost is transient grain (w ~ 0.2 -> 0.05) for ~10 frames after a
            // camera jump, which motion masking covers (standard TAA practice).
            if (bMotion) HCount = min(HCount, 4.0f);
            if (HCount <= 64.0f || bMotion || bDrift) {
                // NOTE (2026-08-20, measured): dilating the window clip with CURRENT
                // yVar only (dropping HVar) made the pan-ghost tail WORSE (k=24 coherent
                // 0.00151 vs 0.00137). The sub-sigma coherent ghost is handled by the
                // neighborhood-mean boost below, not by this box.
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

            // Reciprocal average with a tracking floor (rest: converges to the true
            // mean) + variance-adaptive divisor (noisy pixels accumulate harder) +
            // OUTLIER-BOOST (variance-aware validity): is the fresh sample from the same
            // distribution as the accumulated history? m = |fresh - hist| / (k * sigma).
            // At rest even local-extrema pixels keep |fresh - hist| ~ their own noise
            // sigma (no boost — the plain clip-severity variant churned them forever);
            // under motion the new content deviates far beyond sigma -> boost.
            // Sigma floor is RELATIVE to both values: the variance EMA forgets rare
            // modes (a mostly-sentinel grazing pixel's variance collapses during the
            // sentinel run, so the occasional cloud sample scored m ~ 6-14 and the
            // boost kicked it full-range). With dev bounded by the values' own scale,
            // same-content pixels cannot reach m > 1; genuine disocclusion (value ->
            // very different value) still can.
            // Sentinel-fresh frames (ray missed everything) skip the outlier test
            // entirely: the sentinel<->cloud alternation on grazing pixels IS the
            // bimodal distribution the accumulator is averaging — testing it against
            // sigma only ever kicked the history between modes (self-trapping: a
            // kicked-black history shrinks the relative floor, re-firing the boost).
            float m = 0.0f;
            if (!bCurrentIsSky) {
                // NOTE (2026-08-20, measured): a cold-window variant that dropped HVar
                // from these sigmas, tightened the relative floors and halved mK never
                // fired through a 3 deg pan tail either — the ghost is SUB-SIGMA at every
                // single pixel, so no per-pixel sigma test can see it. The neighborhood-
                // mean boost below is the mechanism that actually engages.
                float lumaRef = max(RGBToYCoCg(CurrentSample.rgb).x, RGBToYCoCg(HistorySample.rgb).x);
                float sY = max(sqrt(HVar.x), max(sqrt(yVar), 0.25f * lumaRef + 0.005f));
                float sA = max(sqrt(HVar.y), 0.25f * max(CurrentSample.a, HistorySample.a) * 0.3f + 0.02f);
                float dy = abs(RGBToYCoCg(CurrentSample.rgb).x - RGBToYCoCg(HistorySample.rgb).x);
                float da = abs(CurrentSample.a - HistorySample.a);
                m = max(dy / (4.0f * sY), da / (4.0f * sA));
            }
            float w = max(1.0f / (HCount + 1.0f), Cloud.TemporalAlpha);
            w_debug = w; //AB_DIAG (pre-boost value in blends; 0 elsewhere)
            // Drift tracking floor (translation-ghost fix): scale the blend weight with
            // the jitter-free hop so the EMA lag ((1-w)/w * hop per frame) stays
            // sub-texel during sustained sub-deadzone camera motion (w = 2*hop -> lag
            // ~0.5 texel). At rest hop_dj ~ 1e-4 -> no contribution: the deep
            // accumulation, eval and jitter baselines are bitwise unaffected.
            w = max(w, min(2.0f * hop_len_dj, 0.25f));
            // Variance-adaptive divisor REMOVED entirely (2026-08-20, measured): the
            // rest-branch was already gated off in the fringe-froth fix (the reciprocal
            // average is the optimal static estimator; the divisor made bimodal fringe
            // variance decay as k^2/N). The remaining motion-branch divided w by up to
            // 5x ON THE JUMP FRAME ITSELF — exactly where the deep count cap needs
            // w ~ 0.2 to start the post-motion ramp — and measurably blunted the pan
            // ghost fix (cap4 k=1 showed zero improvement with it, 0.00748 -> k2 without
            // it). Post-motion grain is bounded by the ramp itself (w decays 1/5, 1/6..).
            // Quadratic: borderline m ~ 1.1 (single-sample tests always have such
            // frames) contributes nothing; real mismatches (m >> 1) engage fully.
            w = max(w, 0.35f * saturate(m - 1.0f) * saturate(m - 1.0f));
            // NOTE (2026-08-20, measured): a 3x3 cloud-only neighborhood-MEAN mismatch
            // boost (grain-averaging coherent-shift detector) was tried and made BOTH
            // the coherent ghost (k24 0.00162 vs 0.00133) and the grain (0.00409 vs
            // 0.00362) worse — the post-pan coherent shift (0.003-0.006 luma) is at or
            // below the 3x3 grain floor (sigma/3), so no spatial statistic at this
            // kernel size can see it without also seeing grain. The ghost is attacked
            // instead by the deep post-motion count cap above (deterministic camera-
            // moved signal, no per-pixel detection needed).
            // REPROJECTION CONFIDENCE: history transported over many texels is motion-
            // blurred superposition (NOT a statistical outlier — the boost above can't
            // catch it) — let the hop distance itself raise the tracking rate. Per-pixel
            // and continuous: <0.75 texel (rest jitter) keeps the deep accumulation.
            w = max(w, saturate(hop_len - 0.75f) * 0.15f);
            if (Cloud.TemporalForceBlend >= 0.0f) w = saturate(Cloud.TemporalForceBlend);
            Result.rgb = lerp(HistorySample.rgb, CurrentSample.rgb, w);
            Result.a   = lerp(HistorySample.a,  CurrentSample.a,  w);
            // NEVER blend the 1e9 sky-sentinel depth (and never lerp FROM it toward a
            // real depth). SUSTAINED REVEALS must also drain a stale cloud depth: the
            // composite's aerial perspective keys off a non-sentinel cloud depth, so a
            // pixel whose cloud left kept atmospheric-tinting as if the cloud were still
            // there (looked like "atmosphere ghosting"). Decay toward the sentinel only
            // once the accumulated alpha itself says essentially-sky — bimodal thin
            // pixels (alpha<0.999) keep a real depth.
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
    OutputDepth[tid] = float4(ResultDepth, ResultCount, ResultVar.x, w_debug); //AB_DIAG w in A
}
