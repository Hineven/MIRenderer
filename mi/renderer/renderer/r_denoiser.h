/*
 * Created: 2025/10/4
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_R_DENOISER_H
#define MI_R_DENOISER_H
#include <rdg/rdg_fwd.h>
#include <renderer/mi_renderer_fwd.h>
MI_NAMESPACE_BEGIN

struct DenoiserViewData : public RefCounted<> {
    TRef<RDGTexture> history_length;
    TRef<RDGTexture> prefiltered_diffuse_direct_lighting;
    TRef<RDGTexture> denoised_diffuse_indirect_lighting;
    TRef<RDGTexture> denoised_diffuse_direct_lighting;
    // Short history of the diffuse indirect lighting: rgb = radiance, a = luminance variance of its input
    TRef<RDGTexture> fast_diffuse_indirect;

    void Allocate(RenderGraphBuilder & builder, RendererView * view);
};

struct DenoiserPersistentData : public RefCounted<> {
    // Denoiser history for diffuse lighting
    TRef<RDGTexture> prev_history_length;
    // RELAX: this is temporally accumulated (rgb + luminance variance)
    TRef<RDGTexture> prev_prefiltered_diffuse_direct_lighting;
    TRef<RDGTexture> prev_denoised_diffuse_indirect_lighting;
    TRef<RDGTexture> prev_fast_diffuse_indirect;

    bool MakeSureExists(RendererView * view, RenderGraphBuilder & builder) ;

    void FinalUpdate(RendererView * view);
};


MI_NAMESPACE_END
#endif //MI_R_DENOISER_H