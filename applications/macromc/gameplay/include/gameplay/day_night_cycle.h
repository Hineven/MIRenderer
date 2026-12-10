/*
 * Created: 2026/12/08
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_GAMEPLAY_DAY_NIGHT_CYCLE_H
#define MACROMC_GAMEPLAY_DAY_NIGHT_CYCLE_H

#include <cstdint>

#include <glm/glm.hpp>

#include "macromc/macromc.h"

MACROMC_NAMESPACE_BEGIN
namespace gameplay {

// Directions point from the world towards the celestial body. The world frame
// is east (+X), up (+Y), south (+Z). Elevation angles are in radians.
struct CelestialState {
    double absolute_days = 0.0;
    glm::dvec3 sun_direction = glm::dvec3(0.0, 1.0, 0.0);
    glm::dvec3 moon_direction = glm::dvec3(0.0, -1.0, 0.0);
    double sun_elevation_radians = 0.0;
    double moon_elevation_radians = 0.0;
    double moon_illumination = 1.0;

    double sun_radiance_weight = 0.0;
    double moon_radiance_weight = 0.0;
    double sun_shadow_weight = 0.0;
    double moon_shadow_weight = 0.0;
    bool moon_active = false;
};

// Evaluates the deterministic game ephemeris at latitude 30 degrees north.
// Day zero is the vernal equinox, anchored at its noon, with a full moon.
CelestialState EvaluateCelestialState(double absolute_days);

// Authoritative game time. The gameplay thread advances this once per fixed
// tick; rendering consumes snapshots of the resulting absolute day value.
class DayNightCycle {
public:
    static constexpr int64_t kTicksPerDay = 72000;
    static constexpr double kTicksPerHour = static_cast<double>(kTicksPerDay) / 24.0;
    static constexpr double kReferenceDayLengthSeconds = 1200.0;

    DayNightCycle();

    void Tick();
    void AdvanceTicks(double ticks);
    void SetTimeOfDayHours(double hours);
    void AddHours(double hours);

    void SetPaused(bool paused) { paused_ = paused; }
    bool IsPaused() const { return paused_; }

    // Zero stops time. Negative and non-finite scales are rejected.
    bool SetTimeScale(double scale);
    double GetTimeScale() const { return time_scale_; }

    // Real seconds of one complete day at unit time_scale and 60 gameplay TPS.
    bool SetDayLengthSeconds(double seconds);
    double GetDayLengthSeconds() const { return day_length_seconds_; }
    double GetEffectiveTimeScale() const;

    int64_t GetAbsoluteTicks() const { return absolute_ticks_; }
    int64_t GetDayIndex() const;
    double GetTimeOfDayHours() const;
    double GetAbsoluteDays() const;
    CelestialState Evaluate() const;

private:
    int64_t absolute_ticks_ = 0;
    double fractional_ticks_ = 0.0;
    double time_scale_ = 1.0;
    double day_length_seconds_ = 5400.0;
    bool paused_ = false;
};

} // namespace gameplay
MACROMC_NAMESPACE_END

#endif // MACROMC_GAMEPLAY_DAY_NIGHT_CYCLE_H
