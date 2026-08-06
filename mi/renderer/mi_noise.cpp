/*
 * Created: 2025/9/24
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <utility>
#include <vector>
#include <cstdint>
#include <renderer/mi_noise.h>
#include <random>
#include <algorithm>

MI_NAMESPACE_BEGIN

float NoiseHelpers::HaltonValue(int index, int base) {
    float result = 0.0;
    float f = 1.0f / base;
    int i = index;
    while (i > 0) {
        result += f * (i % base);
        i /= base;
        f /= base;
    }
    return result;
}

std::vector<glm::vec2> NoiseHelpers::GenerateHaltonSequence2D (int count, int base1, int base2) {
    std::vector<glm::vec2> seq;
    seq.reserve(count);
    for (int i = 0; i < count; ++i) {
        float x = HaltonValue(i + 1, base1); // Halton 序列通常从 1 开始
        float y = HaltonValue(i + 1, base2);
        seq.emplace_back(x, y);
    }
    return seq;
}

// Perlin Noise
namespace {
    inline float fade(float t) {
        return t * t * t * (t * (t * 6 - 15) + 10);
    }
    inline float lerp(float a, float b, float t) {
        return a + t * (b - a);
    }
    inline float grad1(int hash, float x) {
        return (hash & 1 ? x : -x);
    }
    inline float grad2(int hash, float x, float y) {
        int h = hash & 3;
        float u = h < 2 ? x : y;
        float v = h < 2 ? y : x;
        return ((h & 1) ? -u : u) + ((h & 2) ? -2.0f * v : 2.0f * v);
    }
    // Integer lattice hash. Replaces the classic perm-table lookup: a perm table cannot
    // wrap lattice indices at an arbitrary repeat period, so wrapping only the continuous
    // coordinate (the old behavior) left a gradient discontinuity on the tile boundary.
    inline uint32_t lattice_hash(int x, int y) {
        uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u;
        h = (h ^ (h >> 13)) * 1274126177u;
        return h ^ (h >> 16);
    }
    // Wrap a lattice index into [0, repeat) so the noise tiles with exactly this period.
    inline int wrap_index(int i, int repeat) {
        if (repeat <= 0) return i;
        int r = i % repeat;
        return r < 0 ? r + repeat : r;
    }
}

float NoiseHelpers::PerlinNoise1D(float x, int repeat) {
    // Lattice indices are wrapped mod repeat (wrap_index), so the noise tiles exactly
    // with period `repeat` - no coordinate fmod + perm-table approximation.
    int x0i = (int)floor(x);
    float xf = x - floor(x);
    float u = fade(xf);
    float gradA = grad1((int)lattice_hash(wrap_index(x0i, repeat), 0), xf);
    float gradB = grad1((int)lattice_hash(wrap_index(x0i + 1, repeat), 0), xf - 1.0f);
    return lerp(gradA, gradB, u);
}

float NoiseHelpers::PerlinNoise2D(float x, float y, int repeat) {
    // Lattice indices are wrapped mod repeat (wrap_index), so the noise tiles exactly
    // with period `repeat` - the old version wrapped only the continuous coordinate and
    // read the perm table with un-wrapped indices, leaving a gradient discontinuity on
    // the tile boundary.
    float xfl = floor(x), yfl = floor(y);
    float xf = x - xfl, yf = y - yfl;
    int x0i = (int)xfl, y0i = (int)yfl;
    int x0 = wrap_index(x0i, repeat), y0 = wrap_index(y0i, repeat);
    int x1 = wrap_index(x0i + 1, repeat), y1 = wrap_index(y0i + 1, repeat);
    float u = fade(xf);
    float v = fade(yf);
    int aa = (int)lattice_hash(x0, y0);
    int ba = (int)lattice_hash(x1, y0);
    int ab = (int)lattice_hash(x0, y1);
    int bb = (int)lattice_hash(x1, y1);
    float gradAA = grad2(aa, xf, yf);
    float gradBA = grad2(ba, xf - 1.0f, yf);
    float gradAB = grad2(ab, xf, yf - 1.0f);
    float gradBB = grad2(bb, xf - 1.0f, yf - 1.0f);
    float x1_ = lerp(gradAA, gradBA, u);
    float x2_ = lerp(gradAB, gradBB, u);
    return lerp(x1_, x2_, v);
}

std::vector<float> NoiseHelpers::BlueNoiseTexture2D(int width, int height, int seed) {
    int count = width * height;
    std::vector<float> blueNoise(count);
    std::mt19937 rng(seed);
    for (int i = 0; i < count; ++i) {
        blueNoise[i] = (float)rng() / (float)rng.max();
    }
    std::vector<float> filtered(count, 0.0f);
    // Low pass filter setup
    const int kernelRadius = 2;
    const float sigma = 1.0f;
    float kernel[2 * kernelRadius + 1][2 * kernelRadius + 1];
    float sum = 0.0f;
    for (int y = -kernelRadius; y <= kernelRadius; ++y) {
        for (int x = -kernelRadius; x <= kernelRadius; ++x) {
            float v = expf(-(x * x + y * y) / (2 * sigma * sigma));
            kernel[y + kernelRadius][x + kernelRadius] = v;
            sum += v;
        }
    }
    for (int y = 0; y < 2 * kernelRadius + 1; ++y)
        for (int x = 0; x < 2 * kernelRadius + 1; ++x)
            kernel[y][x] /= sum;
    // Apply filter
    for (int j = 0; j < height; ++j) {
        for (int i = 0; i < width; ++i) {
            float acc = 0.0f;
            for (int ky = -kernelRadius; ky <= kernelRadius; ++ky) {
                for (int kx = -kernelRadius; kx <= kernelRadius; ++kx) {
                    int ni = std::clamp(i + kx, 0, width - 1);
                    int nj = std::clamp(j + ky, 0, height - 1);
                    acc += blueNoise[nj * width + ni] * kernel[ky + kernelRadius][kx + kernelRadius];
                }
            }
            filtered[j * width + i] = acc;
        }
    }
    // Normalize to [0, 1]
    float minVal = *std::min_element(filtered.begin(), filtered.end());
    float maxVal = *std::max_element(filtered.begin(), filtered.end());
    for (float& v : filtered) {
        v = (v - minVal) / (maxVal - minVal + 1e-6f);
    }
    return filtered;
}

MI_NAMESPACE_END