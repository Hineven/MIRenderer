/*
 * Created: 2025/11/30
 * Author:  hineven
 * See LICENSE for licensing.
 */
// This file is exposed to other modules for necessary access into G-buffers.
#ifndef MI_R_GEOMETRY_BUFFER_H
#define MI_R_GEOMETRY_BUFFER_H
#include <rdg/rdg_fwd.h>
#include <renderer/mi_renderer_fwd.h>
MI_NAMESPACE_BEGIN

struct GeometryBufferData : public RefCounted<> {
    // Visibility buffer (R32G32B32A32_UINT, opaque raster only). Unified format:
    //   x[19:0]  RenderableIndex, x[31:20] RenderableType (routing key)
    //   y/z/w    payload, interpreted PER-RENDERABLE-TYPE:
    //     StaticMesh: y[7:0]=DescriptorIndex, y[31:8]=PrimitiveIndex, z/w=Bary.yz
    //     GigaVoxel : y=GlobalChunkIndex, z=(chunk-local PrimitiveIndex | f16(Bary.y)<<16),
    //                 w=f16(Bary.z) with high 16 bits 0
    // See gigavoxel_visibility_buffer.md §2/§3 and DrawStaticMeshes.hlsl
    // DecodeVisibility for the authoritative contract.
    TRef<RDGTexture> G_visibility_;
    // Depth buffer for deferred shading. Reversed-Z D32 float
    TRef<RDGTexture> G_depth_;

    // Decoded G-buffers
    TRef<RDGTexture> G_albedo_;
    // Shading normal as well as the default normal
    TRef<RDGTexture> G_normal_;
    // GeometryNormal. Specially, this is an octahedron packed uint with high precision (PackGeometryNormal in hlsl)
    TRef<RDGTexture> G_geometry_normal_;
    TRef<RDGTexture> G_emission_;
    TRef<RDGTexture> G_metallic_roughness_;
    TRef<RDGTexture> G_motion_vector_;
    // Exact decoded surface position from Visibility + barycentrics, relative to the current
    // render base. Lighting works in this space: it keeps the precision of the positions far from
    // the world origin. Consumers of world positions add the render origin (View.SnapPosition).
    TRef<RDGTexture> G_render_position_;

    // Flags (R8Uint)
    TRef<RDGTexture> G_flags_;
    // Transmittance for visible volume primitives in front of solid meshes
    TRef<RDGTexture> G_transmittance_;

    // The liquid layer of the frame (water and the other liquids). These are
    // renderer-owned targets shared by every renderable. Render_PrepareLiquidLayer
    // initializes them after the binary G-buffer; each renderable's liquid
    // raster pass then loads them and writes its own surfaces. The layer is
    // shaded after the lighting of the binary layer and takes no part in it.
    //
    // The depth of the binary layer, then the liquid surface tested against
    // it. Reversed-Z D32.
    TRef<RDGTexture> L_depth_;
    // Motion vectors of the liquid surface; those of the binary layer where
    // no liquid was drawn. NDC delta (current - prev), without the jitter.
    TRef<RDGTexture> L_motion_vector_;
    // The liquid of the pixel as the raster pass writes it: rgb is the color
    // of its texel times its coverage, alpha the coverage. Its alpha tells
    // which pixels hold liquid.
    TRef<RDGTexture> L_layer_;
    // The normal of the face of the liquid surface in the render space, xyz
    // mapped to 0..1. Cleared where no liquid was drawn.
    TRef<RDGTexture> L_normal_;
    // The wave normal resolved once for reflection and refraction, xyz in the
    // render space. Alpha is the liquid coverage. Cleared where there is none.
    TRef<RDGTexture> L_shading_normal_;
    // The liquid of the pixel after its shading (LiquidShading.hlsl): the
    // radiance of the liquid alone, alpha 1 where there is liquid. The layer
    // goes over the radiance behind it as L.rgb + (1 - L.a) * B.
    TRef<RDGTexture> L_shaded_;
    // L_shaded_ after temporal accumulation.
    TRef<RDGTexture> L_taa_layer_;
    // The liquid layer and the translucent front over the radiance behind them.
    TRef<RDGTexture> L_radiance_;

    // Sorted translucent fragments behind and in front of the liquid surface.
    // Both are premultiplied RGBA16F layers; neither writes transparent depth.
    TRef<RDGTexture> T_under_;
    TRef<RDGTexture> T_front_;

    GeometryBufferData();
    ~GeometryBufferData() override;
    void Allocate(
        RenderGraphBuilder & builder, RendererView * view
    );
};

struct GeometryBufferPersistentData : public RefCounted<> {

    GeometryBufferPersistentData();
    ~GeometryBufferPersistentData() override;

    // If the buffers need to be reset to initial state (possibly upon first start or buffer
    // reallocation)
    bool need_reset_ {true};

    TRef<RDGTexture> prev_G_depth_;
    TRef<RDGTexture> prev_G_normal_;
    TRef<RDGTexture> prev_G_geometry_normal_;
    TRef<RDGTexture> prev_G_metallic_roughness_;
    TRef<RDGTexture> prev_G_transmittance_;
    TRef<RDGTexture> prev_G_motion_vector_;

    bool MakeSureExists(
        RendererView * view, RenderGraphBuilder & builder
    );

    // Called at the end of the frame to update persistent data
    void FinalUpdate (
        RendererView * view
    );
};

MI_NAMESPACE_END
#endif //MI_R_GEOMETRY_BUFFER_H