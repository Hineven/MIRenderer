/*
 * Created: 2026/11/10
 * Author:  hineven
 * See LICENSE for licensing.
 */

// =============================================================================
// terrain_noise.h — Deterministic noise compositions for the terrain pipeline.
//
// Wraps the existing PerlinNoise primitive into fBm, ridged multifractal and
// domain warp. These primitives provide initial conditions and forcing variation,
// not explicit mountain geometry. All instances are seeded from the world seed
// with fixed offsets, so any stage can rebuild identical noise from the seed.
// Sampling is a pure function of position: safe to call from any thread.
// =============================================================================

#ifndef MACROMC_WORLDGEN_TERRAIN_NOISE_H
#define MACROMC_WORLDGEN_TERRAIN_NOISE_H

#include "worldgen/perlin_noise.h"
#include <algorithm>
#include <cmath>

MACROMC_WORLDGEN_NAMESPACE_BEGIN

class TerrainNoise {
public:
    // `channel` separates independent fields sharing one seed.
    TerrainNoise(uint64_t seed, uint64_t channel)
        : perlin_(seed ^ (channel * 0x9E3779B97F4A7C15ULL)) {}

    // Fractal Brownian motion, normalized to ~[-1, 1].
    // (x, z) are already in noise space (caller applies wavelength scaling).
    float Fbm(float x, float z, int octaves,
              float persistence = 0.5f, float lacunarity = 2.0f) const {
        return perlin_.SampleOctaves2D(x, z, octaves, persistence, lacunarity);
    }

    // Ridged multifractal in ~[0, 1]: sharp ridges, V-shaped valleys.
    // Successive octaves are weighted by the previous ridge signal, which
    // keeps detail confined to ridge flanks (Musgrave 1989).
    float Ridged(float x, float z, int octaves,
                 float lacunarity = 2.1f, float gain = 0.5f) const {
        float sum = 0.0f;
        float amp = 0.5f;
        float freq = 1.0f;
        float weight = 1.0f;
        float norm = 0.0f;
        for (int o = 0; o < octaves; ++o) {
            float signal = 1.0f - std::abs(perlin_.Sample2D(x * freq, z * freq));
            signal *= signal;
            signal *= weight;
            weight = std::clamp(signal * 2.0f, 0.0f, 1.0f);
            sum += signal * amp;
            norm += amp;
            freq *= lacunarity;
            amp *= gain;
        }
        return norm > 0.0f ? sum / norm : 0.0f;
    }

    // Domain warp: displaces (x, z) by two low-frequency noise fields.
    // `wavelength` is the warp feature size in the same units as (x, z);
    // `strength` is the displacement amplitude in those units.
    void Warp(float x, float z, float wavelength, float strength,
              float& out_x, float& out_z) const {
        float inv = 1.0f / wavelength;
        out_x = x + strength * perlin_.Sample2D(x * inv + 31.7f, z * inv + 11.3f);
        out_z = z + strength * perlin_.Sample2D(x * inv + 77.1f, z * inv + 53.9f);
    }

    const PerlinNoise& Raw() const { return perlin_; }

private:
    PerlinNoise perlin_;
};

// Smoothstep helpers shared by all stages.
inline float Smoothstep(float edge0, float edge1, float x) {
    float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float Lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

MACROMC_WORLDGEN_NAMESPACE_END

#endif // MACROMC_WORLDGEN_TERRAIN_NOISE_H