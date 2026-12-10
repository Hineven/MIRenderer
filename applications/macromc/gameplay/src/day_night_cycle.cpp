/*
 * Created: 2026/12/08
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "gameplay/day_night_cycle.h"

#include <algorithm>
#include <cmath>
#include <limits>

MACROMC_NAMESPACE_BEGIN
namespace gameplay {
namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kLatitudeRadians = 30.0 * kPi / 180.0;
constexpr double kObliquityRadians = 23.43928 * kPi / 180.0;
constexpr double kYearDays = 365.2422;
constexpr double kSynodicMonthDays = 9.0;
constexpr double kLunarLatitudePeriodDays = kSynodicMonthDays * 27.212221 / 29.530588853;
constexpr double kLunarInclinationRadians = 5.145 * kPi / 180.0;

double WrapUnit(double value) {
    return value - std::floor(value);
}

double Smoothstep(double edge0, double edge1, double value) {
    const double t = std::clamp((value - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

double SmoothstepDegrees(double edge0, double edge1, double radians) {
    return Smoothstep(edge0 * kPi / 180.0, edge1 * kPi / 180.0, radians);
}

// Converts ecliptic longitude/latitude to a local horizontal direction. The
// local sidereal angle is chosen so that the Sun's hour angle is zero at noon.
glm::dvec3 HorizontalFromEcliptic(double longitude, double latitude, double sidereal_angle) {
    const double cos_latitude = std::cos(latitude);
    const glm::dvec3 equatorial(
        cos_latitude * std::cos(longitude),
        cos_latitude * std::sin(longitude) * std::cos(kObliquityRadians)
            - std::sin(latitude) * std::sin(kObliquityRadians),
        cos_latitude * std::sin(longitude) * std::sin(kObliquityRadians)
            + std::sin(latitude) * std::cos(kObliquityRadians)
    );

    const double sin_sidereal = std::sin(sidereal_angle);
    const double cos_sidereal = std::cos(sidereal_angle);
    const double east = -sin_sidereal * equatorial.x + cos_sidereal * equatorial.y;
    const double north = -std::sin(kLatitudeRadians)
            * (cos_sidereal * equatorial.x + sin_sidereal * equatorial.y)
        + std::cos(kLatitudeRadians) * equatorial.z;
    const double up = std::cos(kLatitudeRadians)
            * (cos_sidereal * equatorial.x + sin_sidereal * equatorial.y)
        + std::sin(kLatitudeRadians) * equatorial.z;
    return glm::normalize(glm::dvec3(east, up, -north));
}

double Elevation(const glm::dvec3& direction) {
    return std::asin(std::clamp(direction.y, -1.0, 1.0));
}

int64_t FloorDivide(int64_t value, int64_t divisor) {
    const int64_t quotient = value / divisor;
    const int64_t remainder = value % divisor;
    return quotient - (remainder < 0 ? 1 : 0);
}

} // namespace

CelestialState EvaluateCelestialState(double absolute_days) {
    CelestialState state;
    state.absolute_days = absolute_days;

    const double day_fraction = WrapUnit(absolute_days);
    // Noon on day zero is the vernal equinox. Keeping the annual longitude
    // continuous also keeps declination continuous through every midnight.
    const double solar_longitude = kTwoPi * (absolute_days - 0.5) / kYearDays;
    const double hour_angle = kTwoPi * (day_fraction - 0.5);
    const double sidereal_angle = solar_longitude + hour_angle;
    const double lunar_phase = kTwoPi * absolute_days / kSynodicMonthDays;
    const double lunar_longitude = solar_longitude + kPi + lunar_phase;
    const double lunar_latitude = kLunarInclinationRadians
        * std::sin(kTwoPi * absolute_days / kLunarLatitudePeriodDays);

    state.sun_direction = HorizontalFromEcliptic(solar_longitude, 0.0, sidereal_angle);
    state.moon_direction = HorizontalFromEcliptic(lunar_longitude, lunar_latitude, sidereal_angle);
    state.sun_elevation_radians = Elevation(state.sun_direction);
    state.moon_elevation_radians = Elevation(state.moon_direction);
    state.moon_illumination = 0.5 * (1.0 - std::cos(lunar_longitude - solar_longitude));

    const double sun_h = state.sun_elevation_radians;
    const double moon_h = state.moon_elevation_radians;
    state.sun_radiance_weight = SmoothstepDegrees(0.0, 3.0, sun_h);
    state.moon_radiance_weight = SmoothstepDegrees(0.0, 3.0, -sun_h)
        * SmoothstepDegrees(0.0, 3.0, moon_h) * state.moon_illumination;
    // Direct light fades at the horizon. While either body contributes, its
    // shadow strength stays fixed so an occluded surface cannot brighten and
    // then darken merely because the shadow fade starts later.
    state.sun_shadow_weight = state.sun_radiance_weight > 0.0 ? 1.0 : 0.0;
    state.moon_shadow_weight = state.moon_radiance_weight > 0.0 ? 1.0 : 0.0;
    state.moon_active = sun_h < 0.0;
    return state;
}

DayNightCycle::DayNightCycle() {
    SetTimeOfDayHours(8.0);
}

void DayNightCycle::Tick() {
    if (!paused_) AdvanceTicks(GetEffectiveTimeScale());
}

void DayNightCycle::AdvanceTicks(double ticks) {
    if (!std::isfinite(ticks)) return;
    const long double advanced = static_cast<long double>(fractional_ticks_) + ticks;
    const long double whole = std::floor(advanced);
    const long double next = static_cast<long double>(absolute_ticks_) + whole;
    if (next < 0.0L) {
        absolute_ticks_ = 0;
        fractional_ticks_ = 0.0;
        return;
    }
    if (next >= static_cast<long double>(std::numeric_limits<int64_t>::max())) {
        absolute_ticks_ = std::numeric_limits<int64_t>::max();
        fractional_ticks_ = 0.0;
        return;
    }
    absolute_ticks_ = static_cast<int64_t>(next);
    fractional_ticks_ = static_cast<double>(advanced - whole);
}

void DayNightCycle::SetTimeOfDayHours(double hours) {
    if (!std::isfinite(hours)) return;
    const int64_t day_start = FloorDivide(absolute_ticks_, kTicksPerDay) * kTicksPerDay;
    const double wrapped_hours = 24.0 * WrapUnit(hours / 24.0);
    absolute_ticks_ = day_start + static_cast<int64_t>(wrapped_hours * kTicksPerHour);
    fractional_ticks_ = 0.0;
}

void DayNightCycle::AddHours(double hours) {
    if (std::isfinite(hours)) AdvanceTicks(hours * kTicksPerHour);
}

bool DayNightCycle::SetTimeScale(double scale) {
    if (!std::isfinite(scale) || scale < 0.0) return false;
    time_scale_ = scale;
    return true;
}

bool DayNightCycle::SetDayLengthSeconds(double seconds) {
    if (!std::isfinite(seconds) || seconds <= 0.0) return false;
    day_length_seconds_ = seconds;
    return true;
}

double DayNightCycle::GetEffectiveTimeScale() const {
    return time_scale_ * kReferenceDayLengthSeconds / day_length_seconds_;
}

int64_t DayNightCycle::GetDayIndex() const {
    return FloorDivide(absolute_ticks_, kTicksPerDay);
}

double DayNightCycle::GetTimeOfDayHours() const {
    const int64_t day_ticks = absolute_ticks_ - GetDayIndex() * kTicksPerDay;
    return (static_cast<double>(day_ticks) + fractional_ticks_) / kTicksPerHour;
}

double DayNightCycle::GetAbsoluteDays() const {
    return (static_cast<double>(absolute_ticks_) + fractional_ticks_)
        / static_cast<double>(kTicksPerDay);
}

CelestialState DayNightCycle::Evaluate() const {
    return EvaluateCelestialState(GetAbsoluteDays());
}

} // namespace gameplay
MACROMC_NAMESPACE_END
