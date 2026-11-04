/*
 * SDR Rec.709 subset of AMD FidelityFX LPM 1.20200225.
 * Source: https://github.com/GPUOpen-Effects/FidelityFX-LPM
 *
 * MIT License
 * Copyright (c) 2017-2019 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#ifndef FIDELITY_FX_LPM_HLSL
#define FIDELITY_FX_LPM_HLSL

// Map linear Rec.709 input to linear Rec.709 output. The constants implement
// LpmSetup(false, LPM_CONFIG_709_709, LPM_COLORS_709_709, 0, 256, 8, 0.25, 1,
// {0, 0, 0}, {1, 1/2, 1/32}). Exposure is applied by the caller.
float3 LPMTonemap709(float3 Color) {
    const float3 LumaWeights = float3(0.21263901, 0.71516868, 0.07219232);
    const float3 Crosstalk = float3(1.0, 0.5, 1.0 / 32.0);
    const float Contrast = 1.25;
    const float2 ToneScaleBias = float2(0.9994783469512828, 0.5341727218854466);

    // LPM accepts nonnegative scene-linear colors. Negative reconstruction
    // outliers are outside its RGB-ratio domain and clamp to the gamut boundary.
    Color = max(Color, 0.0);
    float MaxColor = max(Color.r, max(Color.g, Color.b));
    if (MaxColor == 0.0) {
        return 0.0;
    }

    float3 Ratio = pow(Color / MaxColor, Contrast);
    float Luma = pow(dot(Color, LumaWeights), Contrast);
    Luma = Luma / (Luma * ToneScaleBias.x + ToneScaleBias.y);

    float LumaRatio = dot(Ratio, LumaWeights);
    float RatioScale = saturate(Luma / LumaRatio);
    Color = saturate(Ratio * RatioScale);

    // Redistribute clipped luminance according to the reference crosstalk
    // shaping. Zero capacity means that no channel can accept more luminance.
    float3 Capacity = Crosstalk * (1.0 - Color);
    float LumaAdd = saturate(Luma - dot(Color, LumaWeights));
    float CapacityLuma = dot(Capacity, LumaWeights);
    if (CapacityLuma > 0.0) {
        Color = saturate(Color + (LumaAdd / CapacityLuma) * Capacity);
    }

    LumaAdd = saturate(Luma - dot(Color, LumaWeights));
    return saturate(Color + LumaAdd / LumaWeights);
}

#endif
