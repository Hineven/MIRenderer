/*
 * Created: 2026/11/25
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_R_SPECULAR_INDIRECT_LIGHTING_H
#define MI_R_SPECULAR_INDIRECT_LIGHTING_H
#include "renderer/mi_renderer.h"
#include "r_diffuse_indirect_lighting.h"
MI_NAMESPACE_BEGIN

class SpecularIndirectLightingParams;

bool IsSpecularIndirectLightingEnabled ();
// Whether the specular lighting history (denoiser) has to be rebuilt from scratch
bool IsSpecularIndirectLightingHistoryResetRequested();

// Perfect-mirror reflections of the shared liquid layer. The strength folds
// the enable switch into the Fresnel multiplier used by liquid shading.
bool IsLiquidReflectionEnabled();
float GetLiquidReflectionStrength();

struct SpecularIndirectLightingData : public RefCounted<> {
    // Outgoing specular radiance of the reflection sampled this frame (rgb). Noisy: one sample
    // per pixel and frame until denoised. A = weight of the traced part in the result.
    TRef<RDGTexture> radiance;
    // R = distance traveled by the reflection ray (camera far plane for sky), 0 without a traced ray
    TRef<RDGTexture> ray_info;

    // Internally used for state keeping.
    SpecularIndirectLightingParams * shader_params;
    // The traced reflection rays, sharing the secondary hit resolve with the screen probe update rays
    SecondaryHitRayBatch ray_batch;
    // Reflection ray buffers that are not part of the shared resolve
    TRef<RDGBuffer> weight_buffer;
    TRef<RDGBuffer> lobe_buffer;
    TRef<RDGTexture> ray_index_texture;

    void Allocate (RenderGraphBuilder & builder, RendererView * view);
};

MI_NAMESPACE_END
#endif //MI_R_SPECULAR_INDIRECT_LIGHTING_H
