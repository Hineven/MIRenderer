/*
* Created: 2026/7/4
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_R_SKY_H
#define MI_R_SKY_H
#include <renderer/mi_scene.h>
#include <renderer/mi_renderer_view.h>
#include <rdg/rdg_fwd.h>

#include "r_persistent.h"

MI_NAMESPACE_BEGIN

extern CVar<bool> CVar_EnableDynamicSky;
extern CVar<bool> CVar_EnableTransmittanceLUT;

RDGTexture *GetSceneEnvironmentMap(Scene *scene, RendererView *view, RenderGraphBuilder &builder);

uint32_t GetSceneEnvironmentMapMipLevels(Scene *scene, RendererView *view);

MI_NAMESPACE_END

#endif // MI_R_SKY_H
