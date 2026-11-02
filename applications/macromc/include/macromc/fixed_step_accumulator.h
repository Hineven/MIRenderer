/*
 * Created: 2026/11/02
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_FIXED_STEP_ACCUMULATOR_H
#define MACROMC_FIXED_STEP_ACCUMULATOR_H

#include <algorithm>
#include <cmath>

#include "macromc/macromc.h"

MACROMC_NAMESPACE_BEGIN

// =============================================================================
// FixedStepAccumulator: turns a variable frame delta into whole simulation
// steps. The fractional remainder is kept as the interpolation alpha between
// the last two steps.
//
// Frame-driven loops use this; deadline-paced loops use FramePacer.
// =============================================================================
class FixedStepAccumulator {
public:
    explicit FixedStepAccumulator(double step_seconds)
        : step_seconds_(step_seconds > 0.0 ? step_seconds : 1.0) {}

    // Adds `elapsed_seconds` and returns how many whole steps to run, capped at
    // `max_steps`. Steps beyond the cap are dropped (a huge hitch slows the
    // simulation instead of replaying a burst).
    int Advance(double elapsed_seconds, int max_steps) {
        if (elapsed_seconds > 0.0) remainder_ += elapsed_seconds;
        const int steps = static_cast<int>(remainder_ / step_seconds_);
        remainder_ -= static_cast<double>(steps) * step_seconds_;
        return std::min(steps, std::max(max_steps, 0));
    }

    // Fraction of the next step already elapsed, in [0, 1).
    double GetAlpha() const { return remainder_ / step_seconds_; }

    void Reset() { remainder_ = 0.0; }

private:
    double step_seconds_;
    double remainder_ = 0.0;
};

MACROMC_NAMESPACE_END

#endif // MACROMC_FIXED_STEP_ACCUMULATOR_H
