/*
 * Shared surface parameters and wave normals of the liquid layer.
 */
#ifndef MI_LIQUID_SURFACE_HLSL
#define MI_LIQUID_SURFACE_HLSL

#include "Hash.hlsl"

struct LiquidShadingUB {
    // xyz: the absorption coefficient of the liquid, per metre.
    float4 Absorption;
    // xyz: the radiance of the light scattered inside the liquid.
    float4 Scattering;
    // x: the strength of the waves in the normal of the surface.
    // y: the strength of the refraction, as a fraction of its offset.
    // z: the time of the waves, in seconds.
    // w: the strength of the reflection, as a fraction of its Fresnel term.
    float4 Waves;
    // x: the largest offset of the refraction, in pixels.
    // y: the thickness of the liquid where its surface is seen from below and
    // the binary layer has nothing behind it, in metres.
    // z: enable camera-to-surface aerial perspective.
    // w: reserved.
    float4 Limits;
    // xy: the origin of the render space modulo the period of the wave
    // pattern. Added to a render-space position, it gives the position in the
    // world-periodic pattern without a large world coordinate.
    // z: the largest layer distance used to displace refraction samples.
    float4 WaveOrigin;
};
ConstantBuffer<LiquidShadingUB> UB;

// The height field follows Photon's still-water waves. Their effective
// wavelengths use separate frequency and wavelength progressions instead of a
// single geometric wave-vector progression.
static const int   kWaveTrains = 4;
static const float kWaveInitialFrequency = 0.7f;
static const float kWaveFrequencyStep = 1.7f;
static const float kWaveInitialWavelength = 1.0f;
static const float kWaveWavelengthStep = 1.5f;
// Comparable weights keep one wave train from becoming a set of parallel bands.
static const float kWavePersistence = 0.85f;
static const float kWaveFirstDirection = 0.5235988f;
static const float kGoldenAngle = 2.3999632f;
static const float kWavePhaseNoise = 2.0f;
// The compact lattice noise needs a shorter scale than Photon's noise texture
// to break coherent wave fronts within the visible surface footprint.
static const float kWaveNoiseFrequency = 0.04f;
static const float kWaveNoiseFrequencyStep = 2.5f;
// The pattern repeats over this many metres in x and z. Every wave train has
// an integer wave vector over the tile and the noise lattice wraps with it,
// so wrapping the coordinates never changes the surface.
static const float kWaveTileSize = 4096.0f;
// A two-dimensional warp bends the coherent wave fronts. Its amplitude is in
// metres; the noise cells are small enough to break up local parallel bands.
static const float kWaveWarpFrequency = 0.11f;
static const float kWaveWarpAmplitude = 1.2f;
static const float kWaveHeightVariationFrequency = 0.001f;

// A value in [0, 1] for every cell of the integer lattice of the plane. The
// cell index wraps over one period of the noise.
float LatticeValue(int2 cell, int period) {
    cell = ((cell % period) + period) % period;
    return float(pcgHash(uint2(cell)) & 0x00FFFFFFu) / float(0x00FFFFFF);
}

// Value noise over the plane: the values of the lattice, joined smoothly
// inside each cell. The lattice repeats every `period` cells in both axes.
float LatticeNoise(float2 position, int period) {
    int2 cell = int2(floor(position));
    float2 fraction = position - float2(cell);
    float2 weight = fraction * fraction * (3.0f - 2.0f * fraction);
    float lower = lerp(LatticeValue(cell, period), LatticeValue(cell + int2(1, 0), period), weight.x);
    float upper = lerp(LatticeValue(cell + int2(0, 1), period), LatticeValue(cell + int2(1, 1), period), weight.x);
    return lerp(lower, upper, weight.y);
}

float WaveNoise(float2 position, float frequency, float2 offset) {
    int cells = max(1, int(round(kWaveTileSize * frequency)));
    return LatticeNoise(position * (float(cells) / kWaveTileSize) + offset, cells);
}

float WaveHeight(float2 position, float time) {
    position -= floor(position / kWaveTileSize) * kWaveTileSize;
    int warp_cells = max(1, int(round(kWaveTileSize * kWaveWarpFrequency)));
    float2 warp_position = position * (float(warp_cells) / kWaveTileSize);
    float2 warp = float2(
        LatticeNoise(warp_position + float2(17, 43), warp_cells),
        LatticeNoise(warp_position + float2(59, 7), warp_cells));
    position += (warp - 0.5f.xx) * (2.0f * kWaveWarpAmplitude);

    float height = 0.0f;
    float amplitude = 1.0f;
    float amplitude_sum = 0.0f;
    float frequency = kWaveInitialFrequency;
    float wavelength = kWaveInitialWavelength;
    float direction_angle = kWaveFirstDirection;
    float noise_frequency = kWaveNoiseFrequency;
    [unroll]
    for (int train = 0; train < kWaveTrains; ++train) {
        float2 direction = float2(cos(direction_angle), sin(direction_angle));
        // Integer cycles over the tile make the train periodic. Quantizing
        // the wave vector changes its wavelength by a negligible amount.
        float2 wave_cells = round(direction * (kWaveTileSize / wavelength));
        float2 wave_vector = wave_cells * (6.2831853f / kWaveTileSize);
        float wavenumber = length(wave_vector);
        // Deep water: a long wave travels faster than a short one.
        float angular_frequency = sqrt(9.81f * wavenumber);
        float noise = WaveNoise(position, noise_frequency, 0.0f.xx);
        float phase = dot(wave_vector, position * frequency)
                    + wavenumber * kWavePhaseNoise * noise - angular_frequency * time;
        float lifted_sine = sin(phase) * 0.5f + 0.5f;
        height += amplitude * lifted_sine * lifted_sine;

        amplitude_sum += amplitude;
        amplitude *= kWavePersistence;
        frequency *= kWaveFrequencyStep;
        wavelength *= kWaveWavelengthStep;
        direction_angle += kGoldenAngle;
        noise_frequency *= kWaveNoiseFrequencyStep;
    }
    float variation = WaveNoise(position + float2(0.0f, 0.1f * time),
                                kWaveHeightVariationFrequency, 0.0f.xx);
    return (height / amplitude_sum) * max(0.4f, 2.0f * variation - 0.5f);
}

// The negative height gradient, sampled with the same finite differences as
// Photon's water normals. ResolveLiquidWaveNormal keeps the established sign
// convention when it tilts the geometric normal.
float2 WaveSlope(float2 position, float time) {
    const float h = 0.1f;
    float center = WaveHeight(position, time);
    float2 gradient = float2(
        WaveHeight(position + float2(h, 0.0f), time) - center,
        WaveHeight(position + float2(0.0f, h), time) - center) / h;
    return -gradient;
}

// The final normal seen by reflection and refraction. The face normal already
// faces the viewer. The tilt fades where the wave footprint is too small or
// the surface is seen along its plane.
float3 ResolveLiquidWaveNormal(
    float3 flat_normal, float3 view, float3 render_position,
    float liquid_linear_depth, float film_pixel_world_size
) {
    float facing = dot(flat_normal, -view);
    float2 wave_position = render_position.xz + UB.WaveOrigin.xy;
    float strength = UB.Waves.x * smoothstep(0.0f, 0.15f, facing);
    float shortest_wavelength = (kWaveInitialWavelength / kWaveInitialFrequency)
        * pow(kWaveWavelengthStep / kWaveFrequencyStep, kWaveTrains - 1);
    float footprint = liquid_linear_depth * film_pixel_world_size / max(facing, 0.15f);
    strength *= 1.0f - smoothstep(shortest_wavelength / 5.0f, shortest_wavelength / 2.0f, footprint);
    float2 slope = WaveSlope(wave_position, UB.Waves.z);
    float3 height_slope = float3(slope.x, 0.0f, slope.y);
    float3 tilt = height_slope - flat_normal * dot(flat_normal, height_slope);
    return normalize(flat_normal - strength * tilt);
}

#endif // MI_LIQUID_SURFACE_HLSL
