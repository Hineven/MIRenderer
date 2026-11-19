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

// Top-of-atmosphere solar irradiance in linear renderer RGB. Neutral 10 at unit light
// intensity matches Unreal Engine's default daylight calibration; this is a display-referred
// scene unit, not a photometric lux value. Output exposure is applied separately.
inline constexpr glm::vec3 kSolarIrradianceTOA{10.0f};

// Shared sun calibration for the sky, surface lights and clouds. Consumers apply only the
// atmospheric transmittance appropriate to their altitude. A disabled sun produces no sky
// illumination, matching the directional-light and cloud paths.
glm::vec3 GetSolarIrradianceTOA(const Scene * scene);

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
