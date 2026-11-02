/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_FRAME_PACER_H
#define MACROMC_FRAME_PACER_H

#include <algorithm>
#include <chrono>
#include <thread>

#include "macromc/macromc.h"

MACROMC_NAMESPACE_BEGIN

// =============================================================================
// FramePacer: rate limiter for a loop that does one frame of work per
// iteration. Target 0 = uncapped. Single-threaded; one pacer per loop.
//
// Usage:
//     FramePacer pacer(hz);
//     while (running) {
//         const float dt = pacer.BeginFrame();
//         ... frame work ...
//         pacer.EndFrame();
//     }
// =============================================================================
class FramePacer {
public:
    using Clock = std::chrono::steady_clock;

    explicit FramePacer(double target_hz = 0.0) {
        SetTargetHz(target_hz);
    }

    // target_hz <= 0 disables pacing.
    void SetTargetHz(double target_hz) {
        target_hz_ = target_hz > 0.0 ? target_hz : 0.0;
        frame_interval_ = target_hz_ > 0.0
            ? std::chrono::duration_cast<Clock::duration>(
                  std::chrono::duration<double>(1.0 / target_hz_))
            : Clock::duration::zero();
        // Re-anchor the schedule; the next EndFrame starts a fresh deadline.
        has_deadline_ = false;
        next_deadline_ = Clock::now();
    }

    double GetTargetHz() const { return target_hz_; }

    // Returns the true seconds since the previous BeginFrame() (0 on the first
    // call). Consumers clamp it where they need to.
    float BeginFrame() {
        const auto now = Clock::now();
        if (has_begin_) {
            last_delta_seconds_ =
                std::chrono::duration<float>(now - last_begin_).count();
        } else {
            last_delta_seconds_ = 0.0f;
            has_begin_ = true;
        }
        last_begin_ = now;
        return last_delta_seconds_;
    }

    // Sleeps until the next deadline (no-op when uncapped).
    void EndFrame() {
        const auto now = Clock::now();
        last_work_seconds_ = std::chrono::duration<float>(now - last_begin_).count();
        if (target_hz_ <= 0.0) return;

        if (!has_deadline_) {
            // Period is begin-to-begin, not work time plus a full interval.
            next_deadline_ = last_begin_ + frame_interval_;
            has_deadline_ = true;
        } else {
            next_deadline_ += frame_interval_;
        }

        // Repay at most one interval of lateness.
        next_deadline_ = std::max(next_deadline_, now);
        std::this_thread::sleep_until(next_deadline_);
    }

    float GetLastDeltaSeconds() const { return last_delta_seconds_; }
    float GetLastWorkSeconds() const { return last_work_seconds_; }

private:
    double target_hz_ = 0.0;
    Clock::duration frame_interval_ = Clock::duration::zero();
    Clock::time_point last_begin_ {};
    Clock::time_point next_deadline_ {};
    bool has_begin_ = false;
    bool has_deadline_ = false;
    float last_delta_seconds_ = 0.0f;
    float last_work_seconds_ = 0.0f;
};

MACROMC_NAMESPACE_END

#endif // MACROMC_FRAME_PACER_H
