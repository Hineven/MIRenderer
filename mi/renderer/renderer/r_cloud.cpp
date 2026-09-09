/*
 * Created: 2026/8/5
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include "r_cloud.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

#include <core/rounding.h>
#include <rdg/rdg_shader.h>
#include <rdg/rdg_builder.h>
#include <rdg/rdg_helper.h>
#include <renderer/mi_cvar.h>
#include <renderer/mi_noise.h>
#include <renderer/mi_renderer.h>
#include <renderer/mi_renderer_view.h>
#include <renderer/mi_scene.h>

#include "r_sky.h" // kSolarIrradianceTOA
#include "r_view_common.h"
#include "renderer/r_geometry_buffer.h"

MI_NAMESPACE_BEGIN

CVar<bool> CVar_EnableCloud("r.cloud.enable", "Enable procedural volumetric cloud rendering", false);
// Cumulus recipe defaults follow the validated Python prototype (cloud_prototype/).
CVar<float> CVar_CloudDensityTileSize("r.cloud.density.tile_size", "Horizontal Worley cell size (m): one shape feature spans this extent. Nubis cumulus recipe: 2000m = cumulus-scale discrete clouds; tile period = tile_size * frequency = 16km", 2000.0f);
CVar<float> CVar_CloudDensityFrequency("r.cloud.density.frequency", "Shape feature cells per texture period (x / z, clamped [4, 32]); controls the tiling period (tile_size * frequency), not the feature size. 6.0 (2026-08-18 appearance pass): fewer, larger cumulus masses read far better than 8.", 6.0f);
CVar<int> CVar_CloudDensitySeed("r.cloud.density.seed", "Noise seed. Changing this triggers a re-bake of the 256^3 density texture next frame.", 0);
CVar<int> CVar_CloudDensityOctaves("r.cloud.density.octaves", "Worley octaves combined at march time (1..3); applies live, no re-bake", 3);
CVar<float> CVar_CloudDensityScale("r.cloud.density.scale", "Global density multiplier. Rebalanced 0.9 -> 1.15 with the preintegrated CloudLightingLUT lighting (the old BeerPowder+ms_octave hand terms had a different energy balance; 0.9 under the LUT rendered thin milky bodies).", 1.15f);
CVar<float> CVar_CloudDensityHeightFloor("r.cloud.density.height_floor", "Cloud layer base height (m)", 1000.0f);
CVar<float> CVar_CloudDensityHeightCeil("r.cloud.density.height_ceil", "Cloud layer top height (m)", 3000.0f);
CVar<float> CVar_CloudDensityCoverage("r.cloud.density.coverage", "Coverage amount [0,1]: baked into the coverage map via cov_bias (re-bakes on change, like coverage.seed — one-frame delay, no march-time cost). ~0.30 = neutral scattered cumulus; 0.5 = many clouds; 0.65+ saturates to a connected deck. Default 0.34 (2026-08-18 appearance pass: broken field with sky gaps between masses).", 0.34f);
CVar<bool> CVar_CloudCoverageMap("r.cloud.coverage.enable_map", "Use the low-frequency coverage field (2km Worley patches + 8km Perlin drift) with threshold remap", true);
CVar<float> CVar_CloudCoverageMapScale("r.cloud.coverage.map_scale", "Coverage patch (Worley cell) scale (m)", 2000.0f);
CVar<float> CVar_CloudCoverageDriftScale("r.cloud.coverage.drift_scale", "Coverage drift (Perlin density modulation) scale (m)", 8000.0f);
CVar<int> CVar_CloudCoverageSeed("r.cloud.coverage.seed", "Coverage field noise seed (march-time procedural field; the drift seed derives as seed + 31; default 7 reproduces the validated look)", 7);
CVar<float> CVar_CloudCoverageBias("r.cloud.coverage.bias", "Additive coverage-envelope offset extending r.cloud.density.coverage beyond [0,1]: ~-0.6 = empty sky, ~+0.5 = full overcast, 0 = no change. Re-bakes the coverage map on change (one-frame delay, no march-time cost).", 0.0f);
CVar<int> CVar_CloudMarchSteps("r.cloud.march.steps", "Max ray march steps. The march now uses a view-stable ADAPTIVE step (step_dt = kMinStep + t*growth, clamped to kMaxStep, see Cloud.hlsl), so a step here is NOT a fixed world distance. Rough budget: ~32 (performance), ~42 (high quality, default; 44 measured 6.19 ms wall-clock on the cloud-filling view), ~64 (ultra). Empty-space skipping + temporal accumulation fill in below the Nyquist rate, so fewer steps than the worst-case horizon path is fine. The loop exits early at t_far / transmittance cutoff regardless.", 42);
CVar<float> CVar_CloudMarchExtinction("r.cloud.march.extinction", "Extinction coefficient per unit density (1/m); lower lets light penetrate deeper into cloud bodies (less pancake / flat look). 0.020: with the preintegrated LUT lighting, 0.012 left clouds translucent and flat (weak top-lit / base-shadow separation)", 0.020f);
CVar<float> CVar_CloudMarchPowder("r.cloud.march.powder", "Wrenninge 2nd-order experiment hook (shader-only, default 0 = off): tau falloff a in exp(-light_tau * a) on the added octave. Paired with cone_mip_scale as the octave weight. See Cloud.hlsl [WRENNINGE 2ND-ORDER EXPERIMENT]; the A/B concluded negative (REPORT.md 2026-08-19).", 0.0f);
CVar<bool> CVar_CloudDetailEnable("r.cloud.detail.enable", "Enable detail erosion (wispy base / billowy top, core protected)", true);
CVar<float> CVar_CloudDetailTileSize("r.cloud.detail.tile_size", "Detail erosion feature scale (m); 300 (2026-08-18 appearance pass) gives the larger default clouds enough surface texture", 300.0f);
CVar<float> CVar_CloudDetailErosion("r.cloud.detail.erosion", "Detail erosion amount; 1.0 = full-strength Worley erosion (user request 2026-08-18; the old 0.25 left bodies too smooth/cottony)", 1.0f);
CVar<bool> CVar_CloudDensityCumulusProfile("r.cloud.density.use_cumulus_profile", "Prototype cumulus recipe: asymmetric flat-base profile, per-cloud tops, prototype erosion ordering", true);
CVar<bool> CVar_CloudDensityPWShape("r.cloud.density.use_pw_shape", "Perlin-Worley shape channel (GPU Pro 7 style, needs re-bake of the A channel)", true);
CVar<int> CVar_CloudDebugMode("r.cloud.debug.mode", "Debug output mode (0 normal; 1 density, 2 transmittance, 3 density slice; 11/12/14 fit diagnostics; 100-163 LUT basis probes; 300/301/302 direct-basis probes)", 0);
CVar<float> CVar_CloudDebugSliceHeight("r.cloud.debug.slice_height", "Density slice debug height (m)", 1800.0f);
// Lighting / temporal pipeline CVars.
CVar<int> CVar_CloudRenderScale("r.cloud.render.scale", "Render downsample factor (1 = full res, 2 = half res, 4 = quarter res)", 2);
CVar<float> CVar_CloudMarchPhaseG("r.cloud.march.phase_g", "Henyey-Greenstein phase anisotropy g of the WATER (low band) forward lobe (-1 back, 0 isotropic, +1 forward). 0.6 matches HZD. The full per-band phase model: low band = dual-lobe lerp(HG(phase_g), HG(phase_g_back), phase_back_weight); high band (ice) = lerp(HG(phase_g_ice), HG(phase_g_ice_back), phase_ice_back_weight).", 0.6f);
CVar<float> CVar_CloudPhaseGBack("r.cloud.march.phase_g_back", "Water-cloud (low band) BACKWARD-lobe HG g. -0.2: the HZD back lobe — lifts back-lit cloud bodies and rounds out the silver lining.", -0.2f);
CVar<float> CVar_CloudPhaseBackWeight("r.cloud.march.phase_back_weight", "Water-cloud backward-lobe mixture weight [0,1]. 0 = legacy single-lobe HG(phase_g) (bit-exact). 0.25 default: production dual-lobe (HZD/UE5-style) backscatter share.", 0.25f);
CVar<float> CVar_CloudPhaseGIce("r.cloud.march.phase_g_ice", "Ice-crystal (high band, cirrus family) forward-lobe HG g. 0.85: narrow diffraction peak — cirrus glare flares tight around the sun.", 0.85f);
CVar<float> CVar_CloudPhaseGIceBack("r.cloud.march.phase_g_ice_back", "Ice-crystal broad-base-lobe HG g (the halo plateau — hexagonal columns scatter broadly off the peak). Still forward-biased: 0.2.", 0.2f);
CVar<float> CVar_CloudPhaseIceBackWeight("r.cloud.march.phase_ice_back_weight", "Ice-crystal broad-base mixture weight [0,1]. 0.5: half the cirrus energy sits in the broad plateau. 0 with phase_g_ice == phase_g reproduces the legacy single-lobe model.", 0.5f);
CVar<float> CVar_CloudTypeStrength("r.cloud.type.strength", "Cloud-type morphing strength [0,2]. The coverage map G channel (0 = stratus .. 0.5 = cumulus .. 1 = Cb) morphs the low-band shape: top height, coverage height-contraction, detail erosion and the Cb anvil widening. 0 = legacy type-agnostic density field (bit-exact); 1 = full authored/procedural type response. Density-only change: the reference path tracer shares EvaluateCloudDensity, so ground truth tracks automatically.", 1.0f);
CVar<float> CVar_CloudMarchAmbient("r.cloud.march.ambient", "Ambient/sky scattering scale inside the cloud. Default 2.2 (2026-08-18 appearance pass): the env-cube ambient at 0.15 left bodies pitch-gray and flat; 2.2 restores directional shading contrast. NOTE: the eval harness pins its own per-condition fitted values — this default is the interactive look only.", 2.2f);
// Lighting-condition generalization: the ambient source must track the sky state (sun
// direction, atmosphere parameters) instead of a baked constant fitted on one condition.
CVar<bool> CVar_CloudAmbientUseEnv("r.cloud.march.ambient_use_env", "Sky-dome ambient integrates the DYNAMIC sky cubemap (8 stratified upper-hemisphere taps) instead of the legacy hard-fitted tint mean(SunIrradiance)*(0.388,0.572,0.802). The cube re-integrates every frame from the atmosphere state, so ANY sun-direction / atmosphere-parameter change flows into the cloud ambient automatically (lighting-condition generalization). Keep ON; OFF is only for A/B against the legacy tint.", true);
CVar<int> CVar_CloudAmbientShape("r.cloud.march.ambient_shape", "Ambient occlusion shape: 0 = full sun-march transmittance (legacy; collapses at low sun elevations), 1 = diffusion-form exp(-1.2*sqrt(tau)) sky-light occlusion (default; measured ambient-term L1 -19% vs Beer and direction-robust). The eval harness pins 1.", 1);
CVar<bool> CVar_CloudTemporalEnable("r.cloud.temporal.enable", "Enable temporal accumulation (depth reprojection denoiser) at half resolution", true);
CVar<float> CVar_CloudTemporalAlpha("r.cloud.temporal.alpha", "Floor on the per-frame current-frame blend weight for temporal accumulation. The actual current weight is max(this, 1/(count+1)) so the history grows toward (1 - this) as a pixel accumulates. Lower = stronger denoising but more lag. 0.02: the steady-state noise floor scales with this floor — 0.035 left visible frozen grain, 0.02 halves it at the cost of ~2x slower settling after resets/motion.", 0.02f);
CVar<float> CVar_CloudTemporalForceBlend("r.cloud.temporal.force_blend", "DEBUG: override the temporal history blend weight (-1 = off, 0..1 = force this value regardless of dynamic/confidence terms; -2 = pure running mean without clip).", -1.0f);
CVar<bool> CVar_CloudTemporalReset("r.cloud.temporal.reset", "Trigger a temporal history reset next frame (one-shot)", false);
// Self-shadowing / multi-scatter light CVars.
CVar<int> CVar_CloudLightSteps("r.cloud.light.steps", "Number of samples along the light direction for per-sample self-shadowing (0 = cheap vertical approximation). 6 steps = ~11% shading error vs a fine 24x64m reference (slightly over-bright shadows); 7-8 narrow it but cost 0.4-0.9 ms/frame — over the 6 ms budget on the cloud-filling view.", 6);
CVar<float> CVar_CloudLightStepSize("r.cloud.light.step_size", "Light-march step length (m); with step_growth = 1 the light march covers steps * step_size meters toward the sun. 125 (B default) pairs with step_growth 1.6 (6 steps, ~3.2 km reach); the A reference regime is 24x125 uniform.", 125.0f);
CVar<float> CVar_CloudLightStepGrowth("r.cloud.light.step_growth", "Light-march geometric step growth ratio (1 = uniform steps). Default 1.6 (B route): concentrates samples in the near veil and reaches a longer tail — march 3.5 -> 1.2 ms on cloud-filling views, headroom required for the multi-cloud-type bands. The B correction tables (kDirectTauCorrB/kAmbientTauCorrB/kFitted3DB) are refit for exactly 6x125 g1.6 mip_clamp=99 (eval8 sunset 0.00237 vs A 0.00183 — the residual is an 8-frame accumulation variance wall, not refittable bias). The shader selects B tables whenever growth > 1; 1.0 + steps 24 + step_size 125 reproduces the A reference regime.", 1.6f);
CVar<float> CVar_CloudLightMipClamp("r.cloud.light.mip_clamp", "Max density mip sampled by the light march (large = off). Coarse mips OVERESTIMATE tau (mean-prefiltered shape feeds the convex coverage remap); clamping trades that bias for undersampling.", 99.0f);
// --- High band (cirrus family): thin baked 2D slab, Photon-style recipes ---
CVar<float> CVar_CloudHighBandFloor("r.cloud.highband.floor", "High band (cirrus family) base height (m)", 9000.0f);
CVar<float> CVar_CloudHighBandCeil("r.cloud.highband.ceil", "High band top height (m). 9300 = 300 m slab (2026-09-10): the slab thickness sets both the optical depth and the length of the grazing line integral, so a thin slab drastically reduces the smearing/streaking that a 2 km slab produced. Pair with r.cloud.highband.density_scale ~12 (tau ~ density * thickness). 11000 = the old 2 km slab.", 9300.0f);
CVar<float> CVar_CloudHighBandExtent("r.cloud.highband.extent", "World extent tiled by the baked high-band map (m). 32 km: cirrus is seen from below at grazing angles, covering far more ground than the 16 km low-band map. Re-bakes on change.", 32000.0f);
CVar<int> CVar_CloudHighBandSeed("r.cloud.highband.seed", "High-band bake noise seed (re-bakes on change)", 11);
CVar<float> CVar_CloudHighBandCcAmount("r.cloud.highband.cirrocumulus", "Cirrocumulus amount [0,1] (march-time threshold — no rebake). 0 = off.", 0.0f);
CVar<float> CVar_CloudHighBandCiAmount("r.cloud.highband.cirrus", "Cirrus streak amount [0,1] (march-time threshold — no rebake). 0.3 = the validated look: coverage 91% of the field is above threshold... at amount 0.15-0.2 the sky breaks into discrete bands (25-50% coverage) like the reference photographs. 0 = off.", 0.3f);
CVar<float> CVar_CloudHighBandDensityScale("r.cloud.highband.density_scale", "High-band density multiplier. Scales with 1/slab-thickness to keep the cloud opacity: 1.2 was tuned for the 2 km slab, 12 matches the 300 m slab (9300 ceil). Must stay well below the low band's DensityScale (the PT delta-tracking majorant is the low band's).", 12.0f);
CVar<float> CVar_CloudHighBandDetailStrength("r.cloud.highband.detail_strength", "Cirrus detail strength (base field: 0.45*strength per octave). 0.25 keeps the fibers wide with the 300 m slab and the coarse lattice; 0.6 was tuned for the 2 km slab.", 0.25f);
CVar<float> CVar_CloudHighBandMinStep("r.cloud.highband.min_step", "March min step inside the high band (m): the 2D field is smooth, so far/grazing crossings can take big steps.", 200.0f);
CVar<float> CVar_CloudLightIntensity("r.cloud.light.intensity", "Global multiplier on the sun in-scatter term. 1.0 = physical: the fitted CloudLightingLUT carries the sun energy (the legacy 8.0 was a pre-LUT eyeball calibration and 8x overdrives the fitted response — it also 8x-amplifies the tau-dither noise).", 1.0f);
// Multi-scatter source mode: the analytic Schneider octave series (production-industry
// standard, HZD/Nubis/UE5) as an alternative to the fitted CloudLightingLUT tap.
// March-time parameters only — no rebake on change (the series never reads the LUT).
CVar<int> CVar_CloudMsMode("r.cloud.light.ms_mode", "Multi-scatter energy source: 0 = fitted CloudLightingLUT tap (default), 1 = analytic Schneider octave series (orders k=1..N over attenuation/contribution/eccentricity), 2 = canonical-slab Monte Carlo table (sun-elevation aware, re-bakes on sun move; underfills lateral transport through broken coverage at grazing sun). Single scattering is NOT part of any mode — it lives in the analytic direct term.", 0);
CVar<int> CVar_CloudMsOctaves("r.cloud.light.ms_octaves", "Series mode: scattering orders k=1..N summed (1..4). 2 is the production standard (HZD/Nubis).", 2);
CVar<float> CVar_CloudMsAttenuation("r.cloud.light.ms_attenuation", "Series mode: per-order extinction falloff a — order k transmittance is exp(-tau * a^k) (higher orders see a thinner veil).", 0.5f);
CVar<float> CVar_CloudMsContribution("r.cloud.light.ms_contribution", "Series mode: per-order energy weight c — order k carries c^k of the sun energy.", 0.5f);
CVar<float> CVar_CloudMsEccentricity("r.cloud.light.ms_eccentricity", "Series mode: per-order phase falloff — order k phase g * e^k (higher orders isotropize).", 0.5f);
CVar<float> CVar_CloudMsSideWeight("r.cloud.light.ms_side_weight", "Slab-MC mode: side-entry table blend scale [0,2]. The sun-elevation-driven share cz/(sy+cz) of the vertical-wall side-entry MC table is blended into the top-entry slab table (re-bakes the lighting LUT). 0 = legacy top-only table; 1 = projected-area blend of a convex cloud body (fixes the dark sun-facing sides at low sun). Default 1.1: +10% over the convex-body share — broken fields expose more side area than a convex hull (cross-validated on two low-sun user views against 512spp PT).", 1.1f);
CVar<float> CVar_CloudDetailInvertRate("r.cloud.detail.invert_rate", "Detail-carve inversion rate: detail_mod = lerp(detail_fbm, 1-detail_fbm, saturate(h_global * rate)). The legacy 10 completes the inversion 200 m above the layer base, which is INSIDE a typical cloud (median height ~330 m) — the carve flips sign mid-body and punches a hole through 20% of cloud columns (measured runs>1: 20.4% at 10, 1.0% at 4). Lower rates push the inversion above the body so small clouds stay solid. 10 = legacy.", 10.0f);
CVar<float> CVar_CloudMsPhaseG("r.cloud.light.ms_phase_g", "Slab-MC mode (ms_mode 2) angular weight [0,1]: e_ms *= 1 + MsPhaseG * cos_theta. The slab table supplies only the multi-scatter ENERGY (achromatic, baked isotropic), but PT's MS term correlates +0.95 with cos_theta while the march's correlates -0.68 (sign inverted: forward configs sit at higher light_tau where the table falls steeply). The measured PT swing is only ~25% of the mean, so a LINEAR weight is used — an HG lobe swings 3x and overcorrects. Scoped to ms_mode 2: the fitted LUT already bakes the angular dependence (re-weighting it regresses eval2 0.00465 -> 0.00481). 0 = legacy (bit-exact). Default 0.15: nulls the measured angular bias (corr(cos_t, march/PT ratio) -0.826 -> +0.038) and improves eval2 ms_mode 2 from 0.00503/0.00592 to 0.00480/0.00523.", 0.15f);
CVar<float> CVar_CloudSilverLiningG("r.cloud.march.silver_lining_g", "Silver-lining spike lobe anisotropy (Photon uses KleinNishina(2600), which a high-g HG lobe approximates well: HG(0.9) tracks it within a few percent out to ~25 deg). HG alone has no narrow forward peak, so a back-lit cloud rim never lights up; this blends a spike lobe into the cloud phase's forward lobe: phase = w*HG(g_sl) + (1-w)*HG(g_fwd). Normalized mixture (not max()) so the PT's HG mixture sampler matches it exactly and stays unbiased. 0 = legacy (bit-exact). Default 0.95: Photon uses KleinNishina(2600), which a high-g HG lobe approximates (HG(0.9) tracks it within a few percent out to ~25 deg); 0.95 gives the closest match to Photon's forward-peak height at the measured user view.", 0.95f);
CVar<float> CVar_CloudSilverLiningWeight("r.cloud.march.silver_lining_weight", "Share of the cloud phase's forward lobe carried by the silver-lining spike [0,1]. Only used when r.cloud.march.silver_lining_g > 0. Photon's single-scatter phase puts 0.8 of the forward lobe in the spike; 0.8 matches Photon's single-scatter forward weight (0.8 of the forward lobe in the spike).", 0.8f);
CVar<float> CVar_CloudEdgeGate("r.cloud.density.edge_gate", "Coverage-edge soft-gate width: density *= smoothstep(0, edge_gate, cov). The legacy 0.04 spans 88-158 m of world distance (measured on the coverage field), which at 3 km is 15-26 half-res pixels — an alpha-like linear fade where a real cumulus edge falls within tens of metres. Narrow it for crisper edges; too narrow reintroduces per-sample binary jumps at jittered boundaries (the reason the gate exists). 0.04 = legacy (bit-exact).", 0.04f);
CVar<float> CVar_CloudFringeErosion("r.cloud.detail.fringe_erosion", "Erosion floor at the cloud fringe [0,1]: erosion *= lerp(fringe_erosion, 1, smoothstep(0.04, 0.40, full_density)). The legacy 0.15 keeps only 15% of the detail carve where the density is thin, so cloud boundaries are smooth alpha-like blobs instead of the ragged eroded silhouette of a real cumulus. Raising it toward 1.0 lets the carve reach the edge (crisper, more natural boundaries; too high can shatter thin fringes into detached shreds — that is what the gate was added for). 0.15 = legacy (bit-exact).", 0.15f);
CVar<float> CVar_CloudUpscaleColorSigma("r.cloud.upscale.color_sigma", "Bilateral-upscale color-similarity sigma floor. The legacy max(luma*2, 0.5) is 12x the local luma variation inside a cloud (~0.04), so all 16 taps of the 4x4 footprint get weight ~1 and the upscale degenerates to a box blur — the cloud interior loses the fine density structure the path-traced reference resolves. Lower it to preserve interior detail (too low re-introduces grain at edges). 0.5 = legacy (bit-exact).", 0.5f);
CVar<float> CVar_CloudHighBandShear("r.cloud.highband.shear", "Altitude shear of the high-band 2D field, in units of the band extent [0,0.2]. Without shear the SAME pattern sits at every altitude, so a grazing ray crosses 1.8-2.7 pattern features vertically while the field only varies horizontally: each cloud column projects to a long vertical streak (measured: density correlates +0.99 between altitudes 800 m apart, and the rendered T std is 0.050). Real cirrus/altostratus are wind-sheared layers; Photon advects each detail octave 0.3*wind*age more than the last for the same reason. With the 300 m slab the shear displacement (shear*extent) already dwarfs the slab's own horizontal travel, so 0.05 is enough; 0 = legacy (bit-exact).", 0.05f);
CVar<int> CVar_CloudHighBandDetailOctaves("r.cloud.highband.detail_octaves", "Cirrus fine-detail octaves added to the high-band bake (0..4). The base FBM carries all its energy at 1-8 km wavelengths, so without detail the band reads as smooth repetitive blobs instead of wispy cirrus. Each octave subtracts CENTERED noise ((det-0.5)*amp, so the mean is not shifted below the march threshold) at lattice 24*2^o cells (1333 m down to 167 m), amplitude 0.45*detail_strength*0.6^o, with a progressively larger curl offset (1.5*2^o) for per-octave wind shear (Photon's recipe). Re-bakes on change. Default 4; 0 = legacy (bit-exact).", 4);
CVar<int> CVar_CloudHighBandWindShear("r.cloud.highband.wind_shear", "Wind-aligned fiber shear of the high-band bake lattice (integer, -8..8). The bake samples p = (uv.x*C, uv.y*C + k*uv.x*C); because the matrix [[1,0],[k,1]] is integer it maps the lattice onto itself, so the field stays exactly tileable while its features are elongated ~sqrt(1+k^2) along (1,-k). Why: the field is isotropic ~300-800 m blobs, and a grazing view (3-25 deg elevation across a 2 km slab) smears every blob into a short radial streak, producing a fan-shaped comb over the sky. Fibers pre-elongated along the wind project to coherent parallel bands instead. Re-bakes on change. 0 = legacy (bit-exact).", 8);
CVar<float> CVar_CloudHighBandBaseCells("r.cloud.highband.base_cells", "Base lattice cells per high-band tile. 2 = 16 km features at the 32 km extent (large cirrus masses); 6 = legacy 5333 m. Re-bakes on change.", 2.0f);
CVar<float> CVar_CloudHighBandShearVary("r.cloud.highband.shear_vary", "Meandering of the high-band altitude-shear direction (march-time, 0..2). A single global shear direction makes the slab integral a directional filter, so the whole sky fills with parallel bands; letting the direction drift with a ~30 km wavelength (2-sine rotation) makes the fibers meander like a real non-uniform cirrus wind. 0 = fixed direction (bit-exact).", 0.0f);
CVar<float> CVar_CloudHighBandContrast("r.cloud.highband.contrast", "High-band field contrast expansion about the mean, applied in the bake (0.5 + (ci-0.5)*contrast). The FBM std is only ~0.074, so the march's threshold ramp spans ~8 sigma and the cirrus reads as a uniform veil; expanding the contrast makes the ramp span 2-3 sigma, producing discrete bright masses with feathered edges (as in real cirrus). 1.0 = legacy (bit-exact).", 2.0f);
CVar<float> CVar_CloudHighBandWarp("r.cloud.highband.warp", "Curl-warp magnitude of the high-band bake. The warp displacement is ~warp*|curl|*extent (~12 km at the 1.2 default), i.e. >2x the base feature size: it swirls the wind-aligned fibers back into isotropic turbulence and is the main destroyer of the fibrous cirrus morphology (measured on the bake: warp 1.2 = isotropic swirls, 0.3 = natural meandering fibers). 1.2 = legacy (bit-exact).", 0.3f);
CVar<float> CVar_CloudHighBandDetailCells("r.cloud.highband.detail_cells", "Detail-octave lattice cells per high-band tile. 8 = 4 km fibers at the 32 km extent (the reference cirrus bands are 1-5 km wide); 24 = legacy 1333 m. Re-bakes on change.", 8.0f);
// Cone / mip sampling. NOTE: cone_mip_scale is NOT a cone-mip parameter — it is the
// Wrenninge 2nd-order experiment's octave weight (hijacked field, default 0 = off, see
// Cloud.hlsl). There is no cone-mip-max cvar; the light march caps its mip with
// r.cloud.light.mip_clamp and the view march caps at 4 internally.
CVar<float> CVar_CloudConeMipScale("r.cloud.march.cone_mip_scale", "Wrenninge 2nd-order experiment hook (shader-only, default 0 = off): octave weight w in the added term w * HG(cos, g*0.5) * exp(-light_tau * powder). NOT a cone-mip control. Paired with r.cloud.march.powder. The A/B concluded negative (REPORT.md 2026-08-19).", 0.0f);
CVar<float> CVar_CloudWindVelX("r.cloud.wind.velocity_x", "Cloud advection wind velocity X (m/s). History reprojection offsets by this to keep long history aligned with drifting clouds (anti-ghost). 0 = static.", 0.0f);
CVar<float> CVar_CloudWindVelY("r.cloud.wind.velocity_y", "Cloud advection wind velocity Y (m/s, usually 0 for horizontal cumulus advection).", 0.0f);
CVar<float> CVar_CloudWindVelZ("r.cloud.wind.velocity_z", "Cloud advection wind velocity Z (m/s).", 0.0f);
// Authored weather map: RAW RGBA8 file, kCloudCoverageMapRes^2 texels, R = coverage
// [0,1]. When non-empty, its content REPLACES the procedural coverage bake (uploaded
// once on change through the staging path — see Render_UpdateCloudDensity). This is the
// hand-painted weather-map channel from the Nubis talks: authored cloud distribution
// (clusters, clear lanes, per-region density) that procedural noise fields cannot
// express. Generate with tmp/make_weather_map.py (writes the .raw next to a .png preview).
CVar<std::string> CVar_CloudCoverageMapFile("r.cloud.coverage.map_file", "RAW RGBA8 1024x1024 weather map file (R=coverage 0-1, G=cloud type 0-1). Replaces the procedural coverage bake when set. Upload fires once per change.", "");
// Authored 3D shape texture: RAW RGBA8, kCloudDensityRes^3, RGBA = the same channel layout
// the procedural bake produces (RGB center-high billow octaves, A Perlin-Worley-like base).
// Replaces the GPU Worley bake; the mip chain is regenerated after upload. Generate with
// tmp/make_shape_texture.py (varied-size soft puff primitives — reads as cotton clusters,
// not the uniform isotropic Worley grain the procedural bake produces).
CVar<std::string> CVar_CloudShapeFile("r.cloud.density.shape_file", "RAW RGBA8 256x256x256 shape texture file. Replaces the procedural density bake when set; mips regenerate after upload.", "");
// Authored detail texture: RAW RGBA8, kCloudDetailRes^3. Channel layout matches the bake:
// RG = 2 erosion octaves, BA = curl (finite-difference of a potential — must be reproduced
// by the offline generator, see tmp/make_detail_texture.py).
CVar<std::string> CVar_CloudDetailFile("r.cloud.detail.file", "RAW RGBA8 64x64x64 detail texture file (RG erosion octaves, BA curl). Replaces the procedural detail bake when set; mips regenerate after upload.", "");


class CloudDensityBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(RWTexture3D, CloudDensityOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudDensityBakeShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudDensity")

class CloudDetailBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(RWTexture3D, CloudDetailOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudDetailBakeShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudDetail")

// 3D mip chain generation: 2x2x2 box filter from level i-1 into level i. The kernel is
// generic over the bound views (the pass binds the SAME texture twice — read UAV at mip
// i-1, write UAV at mip i, the same in-place downsample pattern the GI tile-header
// pyramid uses; see Render_UpdateCloudDensity for the per-level dispatch loop).
class CloudTextureMipGenShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_RESOURCE_PARAMETER(RWTexture3D, SourceMip)
        SHADER_RESOURCE_PARAMETER(RWTexture3D, DestMip)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudTextureMipGenShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudTextureMips")

class CloudLightingLUTBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(RWTexture3D, CloudLightingLUTOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudLightingLUTBakeShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudLightingLUT")

class CloudCoverageBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, CloudCoverageOutput)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, CloudAuxFieldOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudCoverageBakeShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudCoverage")

// High band (cirrus family): bakes the 2D slab field (R = cirrocumulus cell base,
// G = cirrus streak base, B = coverage patches, A = cc detail erosion). Re-baked on
// seed/extent changes only — the weather amounts are march-time thresholds.
class CloudHighBandBakeShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, CloudHighBandOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudHighBandBakeShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudHighBand")

// 2D variant of the in-place mip chain downsample (for the high-band map).
class CloudTextureMipGen2DShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, SourceMip2D)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, DestMip2D)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudTextureMipGen2DShader, "mi/renderer/shaders/Cloud.hlsl", "BakeCloudTextureMips2D")

class CloudRayMarchShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(Texture3D, CloudDensity)
        SHADER_RESOURCE_PARAMETER(Texture3D, CloudDetail)
        SHADER_RESOURCE_PARAMETER(Texture2D, CloudCoverageMap)
        SHADER_RESOURCE_PARAMETER(Texture2D, CloudAuxField)
        SHADER_RESOURCE_PARAMETER(Texture2D, CloudHighBand)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)
        SHADER_RESOURCE_PARAMETER(TextureCube, EnvironmentMap)    // dynamic sky cube: sky-dome ambient
        SHADER_RESOURCE_PARAMETER(Texture3D, CloudLightingLUT)      // preintegrated sun energy E(cos, tau, density)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearWrapSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, PointEdgeSampler)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)   // CloudLightingLUT tap
        SHADER_RESOURCE_PARAMETER(RWTexture2D, CloudOutput)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, CloudDepthOutput)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudRayMarchShader, "mi/renderer/shaders/Cloud.hlsl", "CloudRayMarch")

class CloudTemporalShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(Texture2D, CurrentRadiance)  // noisy half-res radiance+transmittance (sampled read)
        SHADER_RESOURCE_PARAMETER(Texture2D, CurrentDepth)     // noisy half-res cloud depth (sampled read)
        SHADER_RESOURCE_PARAMETER(Texture2D, HistoryRadiance)  // prev-frame denoised half-res (sampled read, ping-pong)
        SHADER_RESOURCE_PARAMETER(Texture2D, HistoryDepth)     // prev-frame half-res depth (sampled read, ping-pong)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        // Storage write target — a distinct physical texture from the read pair (ping-pong),
        // so each texture is purely sampled-read OR storage-write within this pass.
        SHADER_RESOURCE_PARAMETER(RWTexture2D, OutputRadiance)  // this frame's denoised radiance (storage write)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, OutputDepth)     // this frame's denoised depth (storage write)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudTemporalShader, "mi/renderer/shaders/CloudTemporal.hlsl", "CloudTemporalMain")

class CloudUpscaleShader : public RDGShader {
public:
    DECLARE_SHADER()
    BEGIN_SHADER_PARAMETERS(Parameters)
        SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)
        SHADER_UNIFORM_BUFFER(CloudUB, Cloud)
        SHADER_RESOURCE_PARAMETER(Texture2D, HalfRadiance)     // temporally denoised half-res radiance+transmittance
        SHADER_RESOURCE_PARAMETER(Texture2D, HalfDepth)        // half-res cloud depth (.x)
        SHADER_RESOURCE_PARAMETER(Texture2D, G_Depth)          // full-res reversed-Z geometry depth (.x)
        SHADER_RESOURCE_PARAMETER(SamplerState, LinearEdgeSampler)
        SHADER_RESOURCE_PARAMETER(RWTexture2D, FullRadiance)   // full-res output consumed by composition
        SHADER_RESOURCE_PARAMETER(RWTexture2D, FullDepth)      // full-res cloud depth (aerial perspective in composition)
    END_SHADER_PARAMETERS()
    RDG_SHADER_USE_PARAMETERS(Parameters)
};

IMPLEMENT_RDG_COMPUTE_SHADER(CloudUpscaleShader, "mi/renderer/shaders/CloudUpscale.hlsl", "CloudUpscaleMain")

void CloudLightingData::Allocate(RenderGraphBuilder &builder, RendererView *view) {
    // March runs at the downsampled resolution; the temporal pass ping-pongs between the two
    // persistent history pairs (read one, write the other — no transient denoised pair
    // needed); the upscale pass writes the full-resolution result consumed by composition.
    uint32_t hs = std::max(1u, (uint32_t)CVar_CloudRenderScale.Get());
    uint32_t half_w = std::max(1u, (view->film_width_  + hs - 1u) / hs);
    uint32_t half_h = std::max(1u, (view->film_height_ + hs - 1u) / hs);
    radiance = builder.CreateTexture2D(
        half_w, half_h, PixelFormatType::kR16G16B16A16_FLOAT
    );
    radiance->SetName("CloudRadianceTransmittance");
    depth = builder.CreateTexture2D(
        half_w, half_h, PixelFormatType::kR32_FLOAT
    );
    depth->SetName("CloudDepth");
    radiance_full = builder.CreateTexture2D(
        view->film_width_, view->film_height_, PixelFormatType::kR16G16B16A16_FLOAT,
        RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess
        | RHITextureUsageFlagBits::kTransferSrc
    );
    radiance_full->SetName("CloudRadianceTransmittanceFull");
    depth_full = builder.CreateTexture2D(
        view->film_width_, view->film_height_, PixelFormatType::kR32_FLOAT
    );
    depth_full->SetName("CloudDepthFull");
}

// Fill the per-frame cloud parameters shared by the bake / march / path-tracing passes
// (declaration in r_cloud.h; the reference path tracer binds the same medium definition).
void FillCloudUB(CloudUB & cloud, RendererView *view) {
    // Direction TOWARD the sun (same convention as the atmosphere, see r_sky.cpp
    // FillAtmosphereUB: the directional light's direction is the light's *travel*
    // direction, so the sun lives in the opposite direction). The cloud light path goes
    // from the layer top down to the sample.
    glm::vec3 to_sun = glm::vec3(0.0f, 1.0f, 0.0f);
    glm::vec3 sun_color = glm::vec3(1.0f);
    float sun_intensity = 1.0f;
    bool sun_enabled = true;
    if (view->scene_) {
        to_sun = -view->scene_->directional_light_.direction;
        sun_color = view->scene_->directional_light_.color;
        sun_intensity = view->scene_->directional_light_.intensity;
        sun_enabled = view->scene_->directional_light_.enabled;
    }
    if (glm::length(to_sun) < 1e-6f) to_sun = glm::vec3(0.0f, 1.0f, 0.0f);

    cloud.SunDirection = glm::normalize(to_sun);
    // Atmosphere-coupled sun irradiance: attenuate the TOA spectrum by the clear-sky
    // transmittance along the sun ray AT THE CLOUD LAYER'S MID ALTITUDE (matching the
    // direct-light path, which uses the ground-level variant — see r_directional_light.h).
    // Zeroed when the light is disabled — the march must respect the switch like the
    // reference path tracer's NEE does (caught by the sun-off decomposition experiment).
    const float cloud_alt = 0.5f * (CVar_CloudDensityHeightFloor.Get() + CVar_CloudDensityHeightCeil.Get());
    cloud.SunIrradiance = sun_enabled
        ? kSolarIrradianceTOA * ComputeAtmosphereSunTransmittance(to_sun, cloud_alt)
              * sun_color * sun_intensity
        : glm::vec3(0.0f);
    cloud.DensityTileSize = CVar_CloudDensityTileSize.Get();
    cloud.DensityFrequency = CVar_CloudDensityFrequency.Get();
    cloud.DensityScale = CVar_CloudDensityScale.Get();
    cloud.DensitySeed = (uint32_t)CVar_CloudDensitySeed.Get();
    cloud.HeightFloor = CVar_CloudDensityHeightFloor.Get();
    cloud.HeightCeil = CVar_CloudDensityHeightCeil.Get();
    cloud.Coverage = CVar_CloudDensityCoverage.Get();
    cloud.CoverageMapScale = CVar_CloudCoverageMapScale.Get();
    cloud.UseCoverageMap = CVar_CloudCoverageMap.Get() ? 1u : 0u;
    cloud.DensityOctaves = (uint32_t)CVar_CloudDensityOctaves.Get();
    cloud.MarchSteps = (uint32_t)CVar_CloudMarchSteps.Get();
    cloud.DebugMode = (uint32_t)CVar_CloudDebugMode.Get();
    cloud.Extinction = CVar_CloudMarchExtinction.Get();
    cloud.Powder = CVar_CloudMarchPowder.Get();
    cloud.DebugSliceHeight = CVar_CloudDebugSliceHeight.Get();
    cloud.DensityRes = kCloudDensityRes;
    cloud.DetailTileSize = CVar_CloudDetailTileSize.Get();
    cloud.DetailErosion = CVar_CloudDetailErosion.Get();
    cloud.UseDetail = CVar_CloudDetailEnable.Get() ? 1u : 0u;
    cloud.DetailRes = kCloudDetailRes;
    cloud.CoverageDriftScale = CVar_CloudCoverageDriftScale.Get();
    cloud.UsePWShape = CVar_CloudDensityPWShape.Get() ? 1u : 0u;
    cloud.UseCumulusProfile = CVar_CloudDensityCumulusProfile.Get() ? 1u : 0u;
    cloud.CoverageSeed = (uint32_t)CVar_CloudCoverageSeed.Get();
    // Lighting / temporal extensions.
    cloud.PhaseG = CVar_CloudMarchPhaseG.Get();
    cloud.Ambient = CVar_CloudMarchAmbient.Get();
    cloud.TemporalAlpha = CVar_CloudTemporalAlpha.Get();
    cloud.TemporalReset = CVar_CloudTemporalReset.Get() ? 1u : 0u;
    // Half-resolution film dimensions for the march dispatch and downstream passes.
    uint32_t hs = std::max(1u, (uint32_t)CVar_CloudRenderScale.Get());
    cloud.HalfFilmDimensions_X = std::max(1u, (uint32_t)((view->film_width_ + hs - 1u) / hs));
    cloud.HalfFilmDimensions_Y = std::max(1u, (uint32_t)((view->film_height_ + hs - 1u) / hs));
    // Self-shadowing / multi-scatter light extensions.
    cloud.LightSteps = (uint32_t)std::max(0, CVar_CloudLightSteps.Get());
    cloud.LightStepSize = CVar_CloudLightStepSize.Get();
    cloud.LightStepGrowth = std::max(1.0f, CVar_CloudLightStepGrowth.Get());
    cloud.LightMipClamp = CVar_CloudLightMipClamp.Get();
    cloud.LightIntensity = CVar_CloudLightIntensity.Get();
    cloud.TemporalForceBlend = CVar_CloudTemporalForceBlend.Get();
    cloud.ConeMipScale = CVar_CloudConeMipScale.Get();
    // Wind advection (reprojection offset in the temporal pass).
    cloud.WindVelocityWorld = glm::vec3(CVar_CloudWindVelX.Get(),
                                        CVar_CloudWindVelY.Get(),
                                        CVar_CloudWindVelZ.Get());
    // TODO: pull real frame delta time from the view (HZD uses actual dt for advection).
    // 1/60 placeholder — wind velocity is calibrated for 60 fps.
    cloud.WindDeltaTime = 1.0f / 60.0f;
    cloud.CoverageExtent = kCloudCoverageMapExtent;
    cloud.CoverageRes = kCloudCoverageMapRes;
    cloud.AuthoredCoverageMap = 0u; // the coverage bake pass overrides this from the active state
    // Ambient generalization flags (see the CVars above).
    cloud.AmbientFlags = (CVar_CloudAmbientUseEnv.Get() ? 1u : 0u)
                       | (CVar_CloudAmbientShape.Get() != 0 ? 2u : 0u);
    cloud.CoverageBias = CVar_CloudCoverageBias.Get();
    // High band (cirrus family): separate sun irradiance at the band's mid altitude —
    // at 10 km the atmosphere attenuates the sun far less than at the cumulus mid level
    // (high clouds stay lit pink long after the low band goes dark at sunset).
    const float high_alt = 0.5f * (CVar_CloudHighBandFloor.Get() + CVar_CloudHighBandCeil.Get());
    cloud.SunIrradianceHigh = sun_enabled
        ? kSolarIrradianceTOA * ComputeAtmosphereSunTransmittance(to_sun, high_alt)
              * sun_color * sun_intensity
        : glm::vec3(0.0f);
    cloud.HighBandExtent = CVar_CloudHighBandExtent.Get();
    cloud.HighBandFloor = CVar_CloudHighBandFloor.Get();
    cloud.HighBandCeil = CVar_CloudHighBandCeil.Get();
    cloud.HighBandDensityScale = CVar_CloudHighBandDensityScale.Get();
    cloud.HighBandDetailStrength = CVar_CloudHighBandDetailStrength.Get();
    cloud.HighBandCcAmount = CVar_CloudHighBandCcAmount.Get();
    cloud.HighBandCiAmount = CVar_CloudHighBandCiAmount.Get();
    cloud.HighBandMinStep = CVar_CloudHighBandMinStep.Get();
    cloud.HighBandSeed = (uint32_t)CVar_CloudHighBandSeed.Get();
    // Multi-scatter source mode (march-time only; the LUT bake is unaffected).
    cloud.MsMode = (uint32_t)std::max(0, std::min(2, CVar_CloudMsMode.Get()));
    cloud.MsOctaves = (uint32_t)std::max(1, std::min(4, CVar_CloudMsOctaves.Get()));
    cloud.MsAttenuation = CVar_CloudMsAttenuation.Get();
    cloud.MsContribution = CVar_CloudMsContribution.Get();
    cloud.MsEccentricity = CVar_CloudMsEccentricity.Get();
    // Slab-MC side-entry blend (LUT bake input; the dirty check re-keys the bake).
    cloud.MsSideWeight = std::clamp(CVar_CloudMsSideWeight.Get(), 0.0f, 2.0f);
    cloud.MsPhaseG = std::clamp(CVar_CloudMsPhaseG.Get(), 0.0f, 0.95f);
    cloud.SilverLiningG = std::clamp(CVar_CloudSilverLiningG.Get(), 0.0f, 0.999f);
    cloud.SilverLiningWeight = std::clamp(CVar_CloudSilverLiningWeight.Get(), 0.0f, 1.0f);
    cloud.EdgeGate = std::clamp(CVar_CloudEdgeGate.Get(), 0.0005f, 0.2f);
    cloud.FringeErosion = std::clamp(CVar_CloudFringeErosion.Get(), 0.0f, 1.0f);
    cloud.UpscaleColorSigma = std::clamp(CVar_CloudUpscaleColorSigma.Get(), 0.01f, 4.0f);
    cloud.HighBandShear = std::clamp(CVar_CloudHighBandShear.Get(), 0.0f, 0.2f);
    cloud.HighBandDetailOctaves = (uint32_t)std::clamp(CVar_CloudHighBandDetailOctaves.Get(), 0, 4);
    cloud.HighBandWindShear = std::clamp(CVar_CloudHighBandWindShear.Get(), -8, 8);
    cloud.HighBandBaseCells = std::clamp(CVar_CloudHighBandBaseCells.Get(), 1.0f, 32.0f);
    cloud.HighBandDetailCells = std::clamp(CVar_CloudHighBandDetailCells.Get(), 2.0f, 256.0f);
    cloud.HighBandShearVary = std::clamp(CVar_CloudHighBandShearVary.Get(), 0.0f, 2.0f);
    cloud.HighBandContrast = std::clamp(CVar_CloudHighBandContrast.Get(), 0.5f, 6.0f);
    cloud.HighBandWarp = std::clamp(CVar_CloudHighBandWarp.Get(), 0.0f, 2.0f);
    cloud.CloudDetailInvertRate = std::clamp(CVar_CloudDetailInvertRate.Get(), 1.0f, 20.0f);
    // Per-band phase model (water low band / ice high band). March-time only; the LUT
    // bake and its fitted tables are NOT re-keyed (the LUT carries the multi-scatter
    // residual fitted at the legacy g=0.6 — the phase change shifts it slightly, which
    // the eval tolerance absorbs; MsMode 1 bypasses the LUT entirely).
    cloud.PhaseGBack = CVar_CloudPhaseGBack.Get();
    cloud.PhaseBackWeight = std::clamp(CVar_CloudPhaseBackWeight.Get(), 0.0f, 1.0f);
    cloud.PhaseGIce = CVar_CloudPhaseGIce.Get();
    cloud.PhaseGIceBack = CVar_CloudPhaseGIceBack.Get();
    cloud.PhaseIceBackWeight = std::clamp(CVar_CloudPhaseIceBackWeight.Get(), 0.0f, 1.0f);
    // Cloud-type morphing (density-only; the LUT's fitted multi-scatter residual is
    // re-keyed via the bake dirty check when this changes).
    cloud.TypeStrength = std::clamp(CVar_CloudTypeStrength.Get(), 0.0f, 2.0f);
}

static void GenerateCloudTextureMips (RenderGraphBuilder &builder, RDGTexture *density, RDGTexture *detail);
static void GenerateCloudTextureMips2D (RenderGraphBuilder &builder, RDGTexture *tex, uint32_t res, uint32_t mips);

void Renderer::Render_UpdateCloudDensity(RendererView *view, RenderGraphBuilder &builder) {
    auto & cloud = view->persistent_data_->cloud_;

    // Re-bake when any *shape* CVar changed (snapshot comparison; the first frame
    // bakes unconditionally). Coverage / height / scale / octave-mix are march-time
    // parameters and deliberately NOT in the snapshot, so they apply live without a
    // re-bake.
    CloudDensityParams current {
        CVar_CloudDensityTileSize.Get(), CVar_CloudDensityFrequency.Get(),
        CVar_CloudDensitySeed.Get(),
        CVar_CloudDensityHeightFloor.Get(), CVar_CloudDensityHeightCeil.Get(),
        CVar_CloudDensityPWShape.Get() ? 1 : 0,
    };
    if (!cloud.params_valid_ || !(cloud.baked_params_ == current)) {
        cloud.need_bake_ = true;
        cloud.baked_params_ = current;
        cloud.params_valid_ = true;
    }

    // Lighting LUT (B1): baked once, and re-baked when the octave parameters change
    // (PhaseG drives the per-octave eccentricity progression). The sum itself is
    // parameter-free otherwise (E(cos, tau)).
    // DebugMode is also a bake input: the probe/basis modes (100+, 300/301) bake basis
    // bumps / the analytic direct term instead of the fitted table. Including it in the
    // dirty check kills the sweep scripts' toggle dance (and the stale-LUT footgun when
    // switching probes). MsMode selects the LUT content (fitted bumps vs slab-MC table);
    // the slab table's sun-elevation axis is resolved at bake time, so a sun move while
    // in slab mode must re-bake (tracked via lut_baked_sun_y_).
    const float lut_sun_y = view->scene_ ? -view->scene_->directional_light_.direction.y : 1.0f;
    if (!cloud.lighting_lut_valid_ || CVar_CloudMarchPhaseG.IsDirty()
        || CVar_CloudDebugMode.IsDirty() || CVar_CloudLightStepGrowth.IsDirty()
        || CVar_CloudMsMode.IsDirty() || CVar_CloudTypeStrength.IsDirty()
        || CVar_CloudMsSideWeight.IsDirty()
        || (CVar_CloudMsMode.Get() == 2 && lut_sun_y != cloud.lut_baked_sun_y_)) {
        CVar_CloudMarchPhaseG.ClearDirty();
        CVar_CloudDebugMode.ClearDirty();
        CVar_CloudLightStepGrowth.ClearDirty();
        CVar_CloudMsMode.ClearDirty();
        CVar_CloudTypeStrength.ClearDirty();
        CVar_CloudMsSideWeight.ClearDirty();
        cloud.lut_baked_sun_y_ = lut_sun_y;
        cloud.lighting_lut_valid_ = true;
        cloud.need_lighting_lut_bake_ = true;
    }
    if (cloud.need_lighting_lut_bake_) {
        auto lut_shader = RDGShaderLibrary::Get().GetShader<CloudLightingLUTBakeShader>();
        auto lut_params = builder.Allocate<CloudLightingLUTBakeShader::ShaderParameters>();
        auto lut_ub = builder.Allocate<CloudUB>();
        FillCloudUB(*lut_ub, view);
        lut_params->Cloud = lut_ub;
        lut_params->CloudLightingLUTOutput = cloud.lighting_lut_.Raw();
        // 3D bake: 64 cos x 16 tau x 16 density texels, 8x8x8 workgroups.
        Helpers::AddComputePass(builder, lut_shader, lut_params,
            64 / 8, 16 / 8, 16 / 8, RDGPassFlagBits::kNeverCull);
        cloud.need_lighting_lut_bake_ = false;
    }

    // Coverage map: baked on the GPU by BakeCloudCoverage (R = coverage; one texture fetch
    // replaces the old per-sample procedural Worley+Perlin evaluation in the march). Re-baked
    // on the first frame, whenever the coverage seed changes, OR whenever the coverage AMOUNT
    // (r.cloud.density.coverage) changes — the amount is baked in via cov_bias in
    // EvaluateCoverageField, so it only takes effect on a re-bake. Treating it like the seed
    // (dirty-check -> re-bake) makes it live-ish (one-frame delay) WITHOUT a per-pixel
    // march-time remap (which was a performance regression).
    if (CVar_CloudCoverageSeed.IsDirty() || CVar_CloudDensityCoverage.IsDirty()
        || CVar_CloudDensitySeed.IsDirty() || CVar_CloudDetailTileSize.IsDirty()
        || CVar_CloudCoverageBias.IsDirty()) {
        CVar_CloudCoverageSeed.ClearDirty();
        CVar_CloudDensityCoverage.ClearDirty();
        CVar_CloudDensitySeed.ClearDirty();
        CVar_CloudDetailTileSize.ClearDirty();
        CVar_CloudCoverageBias.ClearDirty();
        cloud.need_coverage_update_ = true;
    }

    // Authored weather map upload (CPU texture upload path): when map_file is set/changed,
    // read the RAW RGBA8 file and upload it over the coverage texture through the staging
    // path (Helpers::Upload_Async handles the staging buffer + transfer barriers; the
    // immediate-queue upload completes before this frame's graph executes, same pattern as
    // the GigaVoxel header uploads). The authored map REPLACES the procedural bake until
    // the cvar is cleared — procedural re-bakes are suppressed so they cannot overwrite it.
    if (CVar_CloudCoverageMapFile.IsDirty()) {
        CVar_CloudCoverageMapFile.ClearDirty();
        auto path = CVar_CloudCoverageMapFile.Get();
        cloud.coverage_map_active_ = false;
        if (!path.empty()) {
            std::ifstream file(path, std::ios::binary);
            std::vector<uint8_t> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            constexpr size_t kExpectedSize = size_t(kCloudCoverageMapRes) * kCloudCoverageMapRes * 4;
            RHITexture * coverage_texture = cloud.coverage_->GetRHI();
            if (data.size() == kExpectedSize && coverage_texture) {
                Helpers::Upload_Async(RHI::Get().GetGraphicsCommandQueue(), coverage_texture,
                    data.data(), data.size(), RHITextureLayoutType::kGeneral, RHIGPUAccessFlagBits::kShaderRW);
                cloud.coverage_map_active_ = true;
                MI_LOG(MIInfraLogType::kInfo, "Cloud coverage map uploaded from {}", path);
            } else {
                MI_LOG(MIInfraLogType::kWarning, "Cloud coverage map file rejected (size {}, expected {}): {}",
                    data.size(), kExpectedSize, path);
            }
        }
    }
    if (cloud.coverage_map_active_) {
        // Authored map owns the texture; suppress the procedural bake for this frame.
        cloud.need_coverage_update_ = false;
    }

    // Authored detail texture upload: same staging path over the detail texture mip 0.
    if (CVar_CloudDetailFile.IsDirty()) {
        auto path = CVar_CloudDetailFile.Get();
        cloud.detail_file_active_ = false;
        cloud.need_shape_mips_ = false;
        if (!path.empty()) {
            std::ifstream file(path, std::ios::binary);
            std::vector<uint8_t> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            constexpr size_t kExpectedDetailSize = size_t(kCloudDetailRes) * kCloudDetailRes * kCloudDetailRes * 4;
            RHITexture * detail_texture = cloud.detail_->GetRHI();
            if (data.size() == kExpectedDetailSize && detail_texture) {
                Helpers::Upload_Async(RHI::Get().GetGraphicsCommandQueue(), detail_texture,
                    data.data(), data.size(), RHITextureLayoutType::kGeneral, RHIGPUAccessFlagBits::kShaderRW);
                cloud.detail_file_active_ = true;
                cloud.need_shape_mips_ = true;
                CVar_CloudDetailFile.ClearDirty();
                MI_LOG(MIInfraLogType::kInfo, "Cloud detail texture uploaded from {} ({} bytes)", path, data.size());
            } else if (!detail_texture && data.size() == kExpectedDetailSize) {
                // RHI texture not yet allocated this early in startup: keep the cvar dirty
                // so the upload retries next frame (this exact transient rejected both
                // asset uploads after a restart and silently fell back to procedural).
                MI_LOG(MIInfraLogType::kInfo, "Cloud detail texture not yet allocated, retrying next frame");
            } else {
                CVar_CloudDetailFile.ClearDirty();
                MI_LOG(MIInfraLogType::kWarning, "Cloud detail file rejected (size {}, expected {}): {}",
                    data.size(), kExpectedDetailSize, path);
            }
        }
    }

    // Authored 3D shape texture upload: same staging path, over the density texture mip 0.
    // The mip chain must be REGENERATED after the upload (the march cone-LODs read it), so
    // set need_shape_mips_ — the mipgen loop below runs for (need_bake_ || need_shape_mips_)
    // while the procedural bake itself is skipped while a shape file is active.
    if (CVar_CloudShapeFile.IsDirty()) {
        auto path = CVar_CloudShapeFile.Get();
        cloud.shape_file_active_ = false;
        cloud.need_shape_mips_ = false;
        if (!path.empty()) {
            std::ifstream file(path, std::ios::binary);
            std::vector<uint8_t> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            constexpr size_t kExpectedShapeSize = size_t(kCloudDensityRes) * kCloudDensityRes * kCloudDensityRes * 4;
            RHITexture * density_texture = cloud.density_->GetRHI();
            if (data.size() == kExpectedShapeSize && density_texture) {
                Helpers::Upload_Async(RHI::Get().GetGraphicsCommandQueue(), density_texture,
                    data.data(), data.size(), RHITextureLayoutType::kGeneral, RHIGPUAccessFlagBits::kShaderRW);
                cloud.shape_file_active_ = true;
                cloud.need_shape_mips_ = true;
                CVar_CloudShapeFile.ClearDirty();
                MI_LOG(MIInfraLogType::kInfo, "Cloud shape texture uploaded from {} ({} bytes)", path, data.size());
            } else if (!density_texture && data.size() == kExpectedShapeSize) {
                MI_LOG(MIInfraLogType::kInfo, "Cloud shape texture not yet allocated, retrying next frame");
            } else {
                CVar_CloudShapeFile.ClearDirty();
                MI_LOG(MIInfraLogType::kWarning, "Cloud shape file rejected (size {}, expected {}): {}",
                    data.size(), kExpectedShapeSize, path);
            }
        }
    }

    auto & lib = RDGShaderLibrary::Get();

    if (cloud.need_coverage_update_) {
        auto cov_shader = lib.GetShader<CloudCoverageBakeShader>();
        auto cov_params = builder.Allocate<CloudCoverageBakeShader::ShaderParameters>();
        auto cov_ub = builder.Allocate<CloudUB>();
        FillCloudUB(*cov_ub, view);
        cov_params->Cloud = cov_ub;
        cov_ub->AuthoredCoverageMap = cloud.coverage_map_active_ ? 1u : 0u;
        cov_params->CloudCoverageOutput = cloud.coverage_.Raw();
        cov_params->CloudAuxFieldOutput = cloud.aux_field_.Raw();
        Helpers::AddComputePass(builder, cov_shader, cov_params,
            kCloudCoverageMapRes / 8, kCloudCoverageMapRes / 8, 1,
            RDGPassFlagBits::kNeverCull);
        cloud.need_coverage_update_ = false;
    }

    // High band (cirrus family) 2D field: baked on the first frame and re-baked only on
    // seed/extent changes — the weather amounts are march-time thresholds in
    // EvaluateHighBandDensity and deliberately do NOT trigger a re-bake.
    if (CVar_CloudHighBandSeed.IsDirty() || CVar_CloudHighBandExtent.IsDirty()
        || CVar_CloudHighBandFloor.IsDirty() || CVar_CloudHighBandCeil.IsDirty()
        || CVar_CloudHighBandDetailOctaves.IsDirty()) {
        CVar_CloudHighBandSeed.ClearDirty();
        CVar_CloudHighBandExtent.ClearDirty();
        CVar_CloudHighBandFloor.ClearDirty();
        CVar_CloudHighBandCeil.ClearDirty();
        CVar_CloudHighBandDetailOctaves.ClearDirty();
        cloud.need_high_band_update_ = true;
    }
    if (CVar_CloudHighBandWindShear.IsDirty() || CVar_CloudHighBandBaseCells.IsDirty()
        || CVar_CloudHighBandDetailCells.IsDirty() || CVar_CloudHighBandContrast.IsDirty()
        || CVar_CloudHighBandWarp.IsDirty()) {
        CVar_CloudHighBandWindShear.ClearDirty();
        CVar_CloudHighBandBaseCells.ClearDirty();
        CVar_CloudHighBandDetailCells.ClearDirty();
        CVar_CloudHighBandContrast.ClearDirty();
        CVar_CloudHighBandWarp.ClearDirty();
        cloud.need_high_band_update_ = true;
    }
    if (cloud.need_high_band_update_) {
        auto hb_shader = lib.GetShader<CloudHighBandBakeShader>();
        auto hb_params = builder.Allocate<CloudHighBandBakeShader::ShaderParameters>();
        auto hb_ub = builder.Allocate<CloudUB>();
        FillCloudUB(*hb_ub, view);
        hb_params->Cloud = hb_ub;
        hb_params->CloudHighBandOutput = cloud.high_band_.Raw();
        Helpers::AddComputePass(builder, hb_shader, hb_params,
            kCloudHighBandRes / 8, kCloudHighBandRes / 8, 1, RDGPassFlagBits::kNeverCull);
        GenerateCloudTextureMips2D(builder, cloud.high_band_.Raw(), kCloudHighBandRes, kCloudHighBandMips);
        cloud.need_high_band_update_ = false;
    }

    if (!cloud.need_bake_ && !cloud.need_shape_mips_) return;
    bool run_procedural_bake = cloud.need_bake_ && !cloud.shape_file_active_;
    cloud.need_bake_ = false;
    cloud.need_shape_mips_ = false;
    if (!run_procedural_bake) {
        // Authored shape file owns mip 0 — jump straight to the mip chain regeneration.
        GenerateCloudTextureMips(builder, cloud.density_.Raw(), cloud.detail_.Raw());
        return;
    }

    auto shader = lib.GetShader<CloudDensityBakeShader>();
    auto params = builder.Allocate<CloudDensityBakeShader::ShaderParameters>();
    auto ub = builder.Allocate<CloudUB>();
    FillCloudUB(*ub, view);
    params->Cloud = ub;
    params->CloudDensityOutput = cloud.density_.Raw();
    Helpers::AddComputePass(
        builder, shader, params,
        kCloudDensityRes / 4, kCloudDensityRes / 4, kCloudDensityRes / 4,
        RDGPassFlagBits::kNeverCull
    );

    // Detail field: depends only on the seed (fixed cell count), so it is re-baked
    // together with the shape field whenever the snapshot fires — UNLESS an authored
    // detail file owns the texture (r.cloud.detail.file).
    if (!cloud.detail_file_active_) {
        auto detail_shader = lib.GetShader<CloudDetailBakeShader>();
        auto detail_params = builder.Allocate<CloudDetailBakeShader::ShaderParameters>();
        detail_params->Cloud = ub;
        detail_params->CloudDetailOutput = cloud.detail_.Raw();
        Helpers::AddComputePass(
            builder, detail_shader, detail_params,
            kCloudDetailRes / 4, kCloudDetailRes / 4, kCloudDetailRes / 4,
            RDGPassFlagBits::kNeverCull
        );
    }

    GenerateCloudTextureMips(builder, cloud.density_.Raw(), cloud.detail_.Raw());
}

// Regenerate the 3D mip chains. One dispatch per level: the read UAV binds level i-1 and
// the write UAV binds level i (per-mip binding is supported end-to-end by RDG/RHI:
// RDGShaderTextureParameter::mip_level) — the in-place downsample pattern from the GI
// tile-header pyramid. Runs after every procedural bake AND after an authored shape
// texture upload (the march cone-LODs read the mips).
static void GenerateCloudTextureMips (RenderGraphBuilder &builder, RDGTexture *density, RDGTexture *detail) {
    auto & lib = RDGShaderLibrary::Get();
    auto mip_shader = lib.GetShader<CloudTextureMipGenShader>();
    if (!mip_shader) return;
    for (uint32_t mip = 1; mip < kCloudDensityMips; mip++) {
        uint32_t src = kCloudDensityRes >> (mip - 1);
        auto p = builder.Allocate<CloudTextureMipGenShader::ShaderParameters>();
        p->SourceMip = density;
        p->SourceMip.mip_level = mip - 1;
        p->DestMip = density;
        p->DestMip.mip_level = mip;
        Helpers::AddComputePass(
            builder, mip_shader, p,
            DivideAndRoundUp(src, 4u), DivideAndRoundUp(src, 4u), DivideAndRoundUp(src, 4u),
            RDGPassFlagBits::kNeverCull
        );
    }
    for (uint32_t mip = 1; mip < kCloudDetailMips; mip++) {
        uint32_t src = kCloudDetailRes >> (mip - 1);
        auto p = builder.Allocate<CloudTextureMipGenShader::ShaderParameters>();
        p->SourceMip = detail;
        p->SourceMip.mip_level = mip - 1;
        p->DestMip = detail;
        p->DestMip.mip_level = mip;
        Helpers::AddComputePass(
            builder, mip_shader, p,
            DivideAndRoundUp(src, 4u), DivideAndRoundUp(src, 4u), DivideAndRoundUp(src, 4u),
            RDGPassFlagBits::kNeverCull
        );
    }
}

// 2D variant of the above for the high-band map: same in-place per-mip binding pattern,
// one dispatch per level.
static void GenerateCloudTextureMips2D (RenderGraphBuilder &builder, RDGTexture *tex, uint32_t res, uint32_t mips) {
    auto & lib = RDGShaderLibrary::Get();
    auto mip_shader = lib.GetShader<CloudTextureMipGen2DShader>();
    if (!mip_shader) return;
    for (uint32_t mip = 1; mip < mips; mip++) {
        uint32_t src = res >> (mip - 1);
        auto p = builder.Allocate<CloudTextureMipGen2DShader::ShaderParameters>();
        p->SourceMip2D = tex;
        p->SourceMip2D.mip_level = mip - 1;
        p->DestMip2D = tex;
        p->DestMip2D.mip_level = mip;
        Helpers::AddComputePass(
            builder, mip_shader, p,
            DivideAndRoundUp(src, 8u), DivideAndRoundUp(src, 8u), 1u,
            RDGPassFlagBits::kNeverCull
        );
    }
}

void Renderer::Render_CloudRayMarch(RendererView *view, RenderGraphBuilder &builder) {
    if (!CVar_EnableCloud.Get()) {
        // No cloud resources: downstream passes (composition) bind them as nullptr,
        // which RDG treats as a pure-black texture.
        view->cloud_lighting_ = nullptr;
        return;
    }

    view->cloud_lighting_.Recreate()->Allocate(builder, view);

    auto & lib = RDGShaderLibrary::Get();
    auto shader = lib.GetShader<CloudRayMarchShader>();
    auto params = builder.Allocate<CloudRayMarchShader::ShaderParameters>();
    params->View = view->view_common_params_;
    auto ub = builder.Allocate<CloudUB>();
    FillCloudUB(*ub, view);
    params->Cloud = ub;
    params->CloudDensity = view->persistent_data_->cloud_.density_.Raw();
    params->CloudDetail = view->persistent_data_->cloud_.detail_.Raw();
    params->CloudCoverageMap = view->persistent_data_->cloud_.coverage_.Raw();
    params->CloudAuxField = view->persistent_data_->cloud_.aux_field_.Raw();
    params->CloudHighBand = view->persistent_data_->cloud_.high_band_.Raw();
    params->G_Depth = view->g_buffer_->G_depth_.Raw();
    // Dynamic sky cubemap (or scene env): the cloud ambient integrates the ACTUAL sky, so
    // cloud shadows follow the sky's real colors (sunset warms the undersides automatically)
    // instead of the old hand-tinted constant. See the ambient section in Cloud.hlsl.
    params->EnvironmentMap = GetSceneEnvironmentMap(view->scene_, view, builder);
    params->CloudLightingLUT = view->persistent_data_->cloud_.lighting_lut_.Raw();
    params->LinearWrapSampler = RHI::Get().GetGlobalSamplers().linear_wrap;
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    params->PointEdgeSampler = RHI::Get().GetGlobalSamplers().point_edge;
    params->CloudOutput = view->cloud_lighting_->radiance.Raw();
    params->CloudDepthOutput = view->cloud_lighting_->depth.Raw();
    // Dispatch at the (downsampled) march resolution. FilmDimensions in the shader is set
    // to the half-res dimensions so the pixel guard matches the output texture.
    constexpr uint32_t kTileSize = 8;
    auto half_w = ub->HalfFilmDimensions_X;
    auto half_h = ub->HalfFilmDimensions_Y;
    auto groups_x = DivideAndRoundUp(half_w, kTileSize);
    auto groups_y = DivideAndRoundUp(half_h, kTileSize);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);
}

void Renderer::Render_CloudTemporal(RendererView *view, RenderGraphBuilder &builder) {
    // No-op if clouds disabled this frame (cloud_lighting_ was nulled by the march).
    if (!view->cloud_lighting_) return;

    auto & cloud = view->persistent_data_->cloud_;
    uint32_t half_w = view->cloud_lighting_->radiance->GetDesc().dimensions.width;
    uint32_t half_h = view->cloud_lighting_->radiance->GetDesc().dimensions.height;

    // If temporal is disabled, skip the pass entirely — the upscale pass will consume the
    // raw noisy march output directly. Invalidate history so a later re-enable seeds cleanly.
    if (!CVar_CloudTemporalEnable.Get()) {
        cloud.temporal_valid_ = false;
        view->cloud_lighting_->use_denoised = false;
        return;
    }

    // NO camera-motion trigger: the temporal pipeline is count-driven end to end
    // (off-screen reseed, per-pixel accumulation count, neighborhood clip for stale
    // history). A speed-thresholded motion warm-up was tried and removed (binary-armed
    // a full-screen grain burst during fast rotation while slow rotation never engaged).

    // A reset is forced on the first valid frame, on explicit CVar request, or when the
    // history resolution no longer matches the half-res film.
    bool reset = CVar_CloudTemporalReset.Get() || !cloud.temporal_valid_
              || cloud.history_w_ != half_w || cloud.history_h_ != half_h
              || !cloud.history_radiance_ || !cloud.history_depth_
              || !cloud.history_radiance_write_ || !cloud.history_depth_write_;


    // Ensure both ping-pong pairs exist at the current half resolution AND the expected
    // format. Created once with SetExport so the RDG pool keeps the physical textures alive
    // across frames; the TRefs hold them between frames. Recreated on resolution change, first
    // run, or format change (e.g. depth history migrated from R32 to R16G16B16A16 to carry
    // the accumulation count). The depth history is R16G16B16A16 (R=depth, G=accum count)
    // so the count travels with the depth through reprojection without a third texture.
    auto ensure_pair = [&](TRef<RDGTexture> & rad, TRef<RDGTexture> & dep, const char * rad_name, const char * dep_name) {
        auto matches = [&](const TRef<RDGTexture> & t, PixelFormatType fmt) {
            return t && t->GetDesc().dimensions.width == half_w
                      && t->GetDesc().dimensions.height == half_h
                      && t->GetDesc().format == fmt;
        };
        // Radiance history is R32F: under deep accumulation the per-frame update
        // (alpha * |fresh - hist| ~ 5e-5) is far below fp16 ulp (~5e-4) — the fp16
        // store rounded to a random neighbor code every frame (measured rest L1
        // floor 0.0007). Depth stays fp16 (depth/count/variance need no sub-ulp
        // updates; count is integer-exact to 2048).
        if (matches(rad, PixelFormatType::kR32G32B32A32_FLOAT) &&
            matches(dep, PixelFormatType::kR16G16B16A16_FLOAT)) return;
        rad = RDGTexture::Create2D(
            half_w, half_h, PixelFormatType::kR32G32B32A32_FLOAT,
            RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kTransfer);
        rad->SetName(rad_name);
        rad->SetExport();
        dep = RDGTexture::Create2D(
            half_w, half_h, PixelFormatType::kR16G16B16A16_FLOAT,
            RHITextureUsageFlagBits::kShaderResource | RHITextureUsageFlagBits::kUnorderedAccess | RHITextureUsageFlagBits::kTransfer);
        dep->SetName(dep_name);
        dep->SetExport();
    };
    ensure_pair(cloud.history_radiance_,       cloud.history_depth_,       "CloudHistoryRadianceA", "CloudHistoryDepthA");
    ensure_pair(cloud.history_radiance_write_, cloud.history_depth_write_, "CloudHistoryRadianceB", "CloudHistoryDepthB");
    cloud.history_w_ = half_w;
    cloud.history_h_ = half_h;

    // Ping-pong swap: this frame we READ what was written last frame (now in the "read"
    // TRefs after the swap) and WRITE the other pair. After the swap the write targets are
    // distinct physical textures from the read sources, so the temporal shader samples the
    // read pair and storage-writes the write pair — each texture is purely read OR purely
    // write within the pass, avoiding any cross-thread reprojection read/write hazard.
    std::swap(cloud.history_radiance_, cloud.history_radiance_write_);
    std::swap(cloud.history_depth_,    cloud.history_depth_write_);

    auto & lib = RDGShaderLibrary::Get();
    auto shader = lib.GetShader<CloudTemporalShader>();
    auto params = builder.Allocate<CloudTemporalShader::ShaderParameters>();
    params->View = view->view_common_params_;
    auto ub = builder.Allocate<CloudUB>();
    FillCloudUB(*ub, view);
    params->Cloud = ub;
    // Sampled reads (the noisy march output).
    params->CurrentRadiance = view->cloud_lighting_->radiance.Raw();
    params->CurrentDepth    = view->cloud_lighting_->depth.Raw();
    params->HistoryRadiance = cloud.history_radiance_.Raw();
    params->HistoryDepth    = cloud.history_depth_.Raw();
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    // Storage write target (the write pair — distinct from the read pair). On reset the
    // shader writes the current frame verbatim, seeding next frame's history.
    params->OutputRadiance = cloud.history_radiance_write_.Raw();
    params->OutputDepth    = cloud.history_depth_write_.Raw();
    constexpr uint32_t kTileSize = 8;
    auto groups_x = DivideAndRoundUp(half_w, kTileSize);
    auto groups_y = DivideAndRoundUp(half_h, kTileSize);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);

    // The upscale pass reads this frame's denoised result from the write pair.
    view->cloud_lighting_->use_denoised = true;

    // Consume the one-shot reset CVar. temporal_valid_ becomes true now that the write
    // pair holds a real denoised frame (next frame it will be the read pair after the swap).
    if (reset && CVar_CloudTemporalReset.Get()) {
        CVar_CloudTemporalReset.Set(false);
    }
    cloud.temporal_valid_ = true;
}

void Renderer::Render_CloudUpscale(RendererView *view, RenderGraphBuilder &builder) {
    if (!view->cloud_lighting_) return;

    // Always run the upscale pass so composition receives a full-resolution texture. When
    // temporal ran, read the denoised result from the history write pair; otherwise read
    // the raw march output.
    auto & cloud = view->persistent_data_->cloud_;
    RDGTexture * half_radiance = view->cloud_lighting_->use_denoised
        ? cloud.history_radiance_write_.Raw() : view->cloud_lighting_->radiance.Raw();
    RDGTexture * half_depth = view->cloud_lighting_->use_denoised
        ? cloud.history_depth_write_.Raw() : view->cloud_lighting_->depth.Raw();

    auto & lib = RDGShaderLibrary::Get();
    auto shader = lib.GetShader<CloudUpscaleShader>();
    auto params = builder.Allocate<CloudUpscaleShader::ShaderParameters>();
    params->View = view->view_common_params_;
    auto ub = builder.Allocate<CloudUB>();
    FillCloudUB(*ub, view);
    params->Cloud = ub;
    params->HalfRadiance = half_radiance;
    params->HalfDepth = half_depth;
    params->G_Depth = view->g_buffer_->G_depth_.Raw();
    params->LinearEdgeSampler = RHI::Get().GetGlobalSamplers().linear_edge;
    params->FullRadiance = view->cloud_lighting_->radiance_full.Raw();
    params->FullDepth = view->cloud_lighting_->depth_full.Raw();
    constexpr uint32_t kTileSize = 8;
    auto groups_x = DivideAndRoundUp(view->film_width_, kTileSize);
    auto groups_y = DivideAndRoundUp(view->film_height_, kTileSize);
    Helpers::AddComputePass(builder, shader, params, groups_x, groups_y, 1, RDGPassFlagBits::kNeverCull);
}

MI_NAMESPACE_END
