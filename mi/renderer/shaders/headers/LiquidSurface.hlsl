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
    // z: the width of the blue-noise fade of the refraction, in pixels.
    // w: 1 when the liquid TAA accumulates the animated noise, 0 otherwise.
    float4 Limits;
    // xy: the origin of the render space modulo the period of the wave
    // pattern. Added to a render-space position, it gives the position in the
    // world-periodic pattern without a large world coordinate.
    // z: the largest layer distance used to displace refraction samples.
    float4 WaveOrigin;
};
ConstantBuffer<LiquidShadingUB> UB;

// The waves: three trains, the first 1.5 m long, each following one shorter
// and half as high as the one before and running a golden angle away from it.
static const int   kWaveTrains = 3;
static const float kWaveWavelength = 1.5f;
static const float kWaveWavelengthStep = 0.8f;
static const float kWaveAmplitudeStep = 0.5f;
static const float kWaveFirstDirection = 0.5235988f;
static const float kGoldenAngle = 2.3999632f;
// The phase of a train is shifted by noise, in radians per unit of noise and
// of wavenumber. The noise of the first train has cells of about 140 m, each
// following train samples it 2.5 times denser.
static const float kWavePhaseNoise = 2.0f;
static const float kWaveNoiseFrequency = 0.007f;
static const float kWaveNoiseFrequencyStep = 2.5f;
// The pattern repeats over this many metres in x and z. Every wave train has
// an integer wave vector over the tile and the noise lattice wraps with it,
// so wrapping the coordinates never changes the surface.
static const float kWaveTileSize = 4096.0f;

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

// The slope of the surface of still liquid at a point of the horizontal
// plane: the gradient of the height of the waves along the world x and z, in
// heights per metre. The height of a train is a lifted sine squared, so its
// crests are narrow and its troughs are wide, and lies in [0, 1] over all the
// trains. The position wraps into one period of the pattern.
float2 WaveSlope(float2 position, float time) {
    position -= floor(position / kWaveTileSize) * kWaveTileSize;
    float2 slope = 0.0f.xx;
    float amplitude = 1.0f;
    float amplitude_sum = 0.0f;
    float wavelength = kWaveWavelength;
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
        float frequency = sqrt(9.81f * wavenumber);
        int noise_cells = max(1, int(round(kWaveTileSize * noise_frequency)));
        float noise = LatticeNoise(position * (float(noise_cells) / kWaveTileSize), noise_cells);
        float phase = dot(wave_vector, position) + wavenumber * kWavePhaseNoise * noise
                    - frequency * time;
        float lifted_sine = sin(phase) * 0.5f + 0.5f;
        // The derivative of the height of the train by its phase.
        slope -= wave_vector * (amplitude * lifted_sine * cos(phase));

        amplitude_sum += amplitude;
        amplitude *= kWaveAmplitudeStep;
        wavelength *= kWaveWavelengthStep;
        direction_angle += kGoldenAngle;
        noise_frequency *= kWaveNoiseFrequencyStep;
    }
    return slope / amplitude_sum;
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
    float shortest_wavelength = kWaveWavelength * pow(kWaveWavelengthStep, kWaveTrains - 1);
    float footprint = liquid_linear_depth * film_pixel_world_size / max(facing, 0.15f);
    strength *= 1.0f - smoothstep(shortest_wavelength / 5.0f, shortest_wavelength / 2.0f, footprint);
    float2 slope = WaveSlope(wave_position, UB.Waves.z);
    float3 height_slope = float3(slope.x, 0.0f, slope.y);
    float3 tilt = height_slope - flat_normal * dot(flat_normal, height_slope);
    return normalize(flat_normal - strength * tilt);
}

#endif // MI_LIQUID_SURFACE_HLSL
