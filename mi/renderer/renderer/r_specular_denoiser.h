/*
 * Created: 2026/11/25
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_R_SPECULAR_DENOISER_H
#define MI_R_SPECULAR_DENOISER_H
#include "renderer/mi_renderer.h"
MI_NAMESPACE_BEGIN

struct SpecularDenoiserData : public RefCounted<> {
    // Denoised outgoing specular radiance of the frame (rgb)
    TRef<RDGTexture> denoised_radiance;

    // Internally used for state keeping.
    // RGB = temporally accumulated radiance, A = luminance second moment
    TRef<RDGTexture> temporal_radiance;
    TRef<RDGTexture> history_length;
    TRef<RDGTexture> blur_temporaries[2];

    void Allocate (RenderGraphBuilder & builder, RendererView * view);
};

struct LiquidReflectionDenoiserData : public RefCounted<> {
    // Pass-through radiance of the liquid reflection. This keeps the final
    // consumer independent from the raw trace while the denoiser is validated.
    TRef<RDGTexture> denoised_radiance;
    void Allocate (RenderGraphBuilder & builder, RendererView * view);
};

struct SpecularDenoiserPersistentData : public RefCounted<> {
    // Temporally accumulated reflection (rgb) + luminance second moment (a) of the previous frame
    TRef<RDGTexture> prev_radiance;
    TRef<RDGTexture> prev_history_length;

    // Returns whether the history has to be reset (created or unusable)
    bool MakeSureExists (RendererView * view, RenderGraphBuilder & builder);
    void FinalUpdate (RendererView * view);
};

MI_NAMESPACE_END
#endif //MI_R_SPECULAR_DENOISER_H
