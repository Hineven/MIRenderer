/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_TIME_SERIES_H
#define MACROMC_UI_TIME_SERIES_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace macromc::ui {

// History of one scalar over a fixed span of time. Time is cut into
// `bucket_count` buckets of `bucket_seconds` each. A bucket keeps the last,
// the smallest and the largest value pushed into it, so a plot can show a
// trend together with its spikes without storing one sample per frame. A
// bucket that received no sample repeats the previous value and is flagged.
class TimeSeries {
public:
    struct Bucket {
        float last = 0.0f;
        float min = 0.0f;
        float max = 0.0f;
        // No sample arrived in this bucket; the three values repeat the
        // previous bucket.
        bool held = false;
    };

    TimeSeries(size_t bucket_count = 600, float bucket_seconds = 0.1f);

    // Drops the history and re-creates the ring.
    void Configure(size_t bucket_count, float bucket_seconds);
    // `now_seconds` must come from one monotonic clock for the whole series.
    void Push(double now_seconds, float value);
    void Clear();

    bool Empty() const { return count_ == 0; }
    // Number of filled buckets, at most BucketCount().
    size_t Count() const { return count_; }
    size_t BucketCount() const { return buckets_.size(); }
    float BucketSeconds() const { return bucket_seconds_; }
    // Filled buckets, oldest first. `index` must be below Count().
    const Bucket& At(size_t index) const;

    // Smallest `min` and largest `max` over the filled buckets. Returns false
    // when the history is empty.
    bool Range(float& out_min, float& out_max) const;
    // Mean of `last` over the filled buckets, 0 when empty.
    float Mean() const;

private:
    size_t Slot(int64_t bucket_index) const;
    // Makes room for one more filled bucket, dropping the oldest when full.
    void Advance();
    // Fills the buckets strictly between the last pushed one and
    // `bucket_index` with the held value.
    void HoldUntil(int64_t bucket_index);

    std::vector<Bucket> buckets_;
    // Ring slot of the oldest filled bucket.
    size_t head_ = 0;
    size_t count_ = 0;
    // Absolute bucket index of the last pushed sample, -1 before the first.
    int64_t last_bucket_ = -1;
    float bucket_seconds_ = 0.1f;
};

} // namespace macromc::ui

#endif // MACROMC_UI_TIME_SERIES_H
