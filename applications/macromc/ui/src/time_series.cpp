/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "ui/time_series.h"

#include <algorithm>
#include <cmath>

namespace macromc::ui {

TimeSeries::TimeSeries(size_t bucket_count, float bucket_seconds) {
    Configure(bucket_count, bucket_seconds);
}

void TimeSeries::Configure(size_t bucket_count, float bucket_seconds) {
    buckets_.assign(std::max<size_t>(bucket_count, 1), Bucket{});
    bucket_seconds_ = bucket_seconds > 0.0f ? bucket_seconds : 0.1f;
    Clear();
}

void TimeSeries::Clear() {
    head_ = 0;
    count_ = 0;
    last_bucket_ = -1;
}

size_t TimeSeries::Slot(int64_t bucket_index) const {
    return static_cast<size_t>(bucket_index % static_cast<int64_t>(buckets_.size()));
}

void TimeSeries::Advance() {
    if (count_ < buckets_.size()) {
        ++count_;
    } else {
        // The new bucket reuses the slot of the oldest one.
        head_ = (head_ + 1) % buckets_.size();
    }
}

void TimeSeries::HoldUntil(int64_t bucket_index) {
    // A stall longer than the window restarts the history instead of filling
    // it with held values.
    if (last_bucket_ < 0 || bucket_index - last_bucket_ >= static_cast<int64_t>(buckets_.size())) {
        Clear();
        return;
    }
    for (int64_t index = last_bucket_ + 1; index < bucket_index; ++index) {
        const float held = buckets_[Slot(last_bucket_)].last;
        buckets_[Slot(index)] = Bucket{held, held, held, true};
        Advance();
    }
}

void TimeSeries::Push(double now_seconds, float value) {
    const int64_t bucket_index = now_seconds > 0.0
        ? static_cast<int64_t>(now_seconds / bucket_seconds_) : 0;
    // A clock that did not move forward lands in the bucket of the last sample.
    const int64_t index = std::max(bucket_index, last_bucket_);
    if (index != last_bucket_) {
        HoldUntil(index);
        buckets_[Slot(index)] = Bucket{value, value, value, false};
        Advance();
        last_bucket_ = index;
        return;
    }
    Bucket& bucket = buckets_[Slot(index)];
    bucket.last = value;
    bucket.min = std::min(bucket.min, value);
    bucket.max = std::max(bucket.max, value);
    bucket.held = false;
}

const TimeSeries::Bucket& TimeSeries::At(size_t index) const {
    return buckets_[(head_ + index) % buckets_.size()];
}

bool TimeSeries::Range(float& out_min, float& out_max) const {
    if (count_ == 0) return false;
    float low = buckets_[head_].min;
    float high = buckets_[head_].max;
    for (size_t i = 1; i < count_; ++i) {
        const Bucket& bucket = At(i);
        low = std::min(low, bucket.min);
        high = std::max(high, bucket.max);
    }
    out_min = low;
    out_max = high;
    return true;
}

float TimeSeries::Mean() const {
    if (count_ == 0) return 0.0f;
    double sum = 0.0;
    for (size_t i = 0; i < count_; ++i) sum += At(i).last;
    return static_cast<float>(sum / static_cast<double>(count_));
}

} // namespace macromc::ui
