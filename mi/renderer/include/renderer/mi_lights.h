/*
 * Created: 2025/9/22
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_MI_LIGHTS_H
#define MI_MI_LIGHTS_H

#include <glm/glm.hpp>

#include <core/common.h>
MI_NAMESPACE_BEGIN

struct DirectionalLight {
    bool enabled {true};
    glm::vec3 direction {};
    glm::vec3 color {1.f, 1.f, 1.f};
    float intensity {1.f};
    // One keeps the current shadow map. Zero removes its occlusion without
    // changing which direct-lighting path owns the directional light.
    float shadow_strength {1.f};
};

// Camera-sky state that must stay independent of the single active directional
// light. Directions point towards the celestial bodies. When enabled, the
// atmosphere keeps using the true Sun after the direct light switches to the
// Moon; disabled preserves the directional-light-driven sky of existing apps.
struct CelestialEnvironment {
    bool enabled {false};
    glm::vec3 sun_direction {0.f, 1.f, 0.f};
    glm::vec3 sun_color {1.f};
    float sun_intensity {1.f};
    glm::vec3 moon_direction {0.f, -1.f, 0.f};
    glm::vec3 moon_color {0.65f, 0.78f, 1.f};
    float moon_intensity {0.f};
    float moon_illumination {1.f};
    float sun_angular_radius {0.004675f};
    float moon_angular_radius {0.004675f};
};

MI_NAMESPACE_END

#endif //MI_MI_LIGHTS_H