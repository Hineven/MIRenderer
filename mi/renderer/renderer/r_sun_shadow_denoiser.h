/*
 * Created: 2026/12/05
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_R_SUN_SHADOW_DENOISER_H
#define MI_R_SUN_SHADOW_DENOISER_H
#include "renderer/mi_renderer.h"
MI_NAMESPACE_BEGIN

struct SunShadowDenoiserData : public RefCounted<> {
    // Denoised sun lighting of the frame (rgb): irradiance * NdotL * visibility
    TRef<RDGTexture> denoised_radiance;

    // Internally used for state keeping.
    // RGB = temporally accumulated radiance, A = luminance second moment
    TRef<RDGTexture> temporal_radiance;
    TRef<RDGTexture> history_length;
    TRef<RDGTexture> blur_temporaries[2];

    void Allocate (RenderGraphBuilder & builder, RendererView * view);
};

struct SunShadowDenoiserPersistentData : public RefCounted<> {
    // Temporally accumulated sun lighting (rgb) + luminance second moment (a) of the previous frame
    TRef<RDGTexture> prev_radiance;
    TRef<RDGTexture> prev_history_length;

    // Returns whether the history has to be reset (created or unusable)
    bool MakeSureExists (RendererView * view, RenderGraphBuilder & builder);
    void FinalUpdate (RendererView * view);
};

MI_NAMESPACE_END
#endif //MI_R_SUN_SHADOW_DENOISER_H
