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
extern CVar<bool> CVar_EnableMultiScatterLUT;
extern CVar<bool> CVar_EnableAerialPerspective;

// TOA (top-of-atmosphere) solar spectral irradiance used by the atmosphere: Bruneton's
// constants, sampled from the solar spectrum at 630/532/465 nm. They pair with the
// RayleighScattering values used by the atmosphere model, so all sun-derived quantities
// (dynamic sky, directional light) are scaled by them; the user color/intensity knobs
// modulate this spectrum.
inline constexpr glm::vec3 kSolarIrradianceTOA{1.474f, 1.8504f, 1.91198f};

// Clear-sky atmospheric transmittance along the sun ray (CPU replica of the
// transmittance-LUT physics in Sky.hlsl). Used to attenuate the directional light's
// irradiance so it dims and reddens as the sun sets, consistent with the sky.
// The altitude overload starts the march at `altitude` meters above ground — e.g. the
// cloud layer's mid height, so cloud lighting matches the sun color at cloud altitude
// (slightly brighter/less red than ground level).
glm::vec3 ComputeAtmosphereSunTransmittance(const glm::vec3 & to_sun, float altitude = 0.0f);

RDGTexture *GetSceneEnvironmentMap(Scene *scene, RendererView *view, RenderGraphBuilder &builder);

uint32_t GetSceneEnvironmentMapMipLevels(Scene *scene, RendererView *view);

MI_NAMESPACE_END

#endif // MI_R_SKY_H
