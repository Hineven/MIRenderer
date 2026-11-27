/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_LOG_BUFFER_H
#define MACROMC_UI_LOG_BUFFER_H

#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace macromc::ui {

enum class UiLogLevel : uint8_t {
    kInfo,
    kWarning,
    kError,
    kCommand,
};

struct UiLogEntry {
    uint64_t seq = 0;
    UiLogLevel level = UiLogLevel::kInfo;
    std::string text;
    std::string location;
    std::chrono::system_clock::time_point timestamp;
    uint32_t count = 1;
};

// Thread-safe log sink; the UI thread drains it once per frame. Consecutive
// identical entries are collapsed into one entry with a count.
class LogBuffer {
public:
    explicit LogBuffer(size_t capacity = 4096);

    void Push(UiLogLevel level, std::string text, std::string location = {});
    // Copies entries newer than the previous drain into `out`. UI-thread only.
    void DrainNew(std::vector<UiLogEntry>& out);
    // Copies up to max_count newest entries (0 = all). Safe from any thread.
    std::vector<UiLogEntry> Snapshot(size_t max_count = 0) const;
    void Clear();
    // Changes the capacity, dropping the oldest entries when it shrinks.
    void SetCapacity(size_t capacity);

    size_t GetCapacity() const { return capacity_; }
    size_t GetSize() const;

private:
    mutable std::mutex mutex_;
    std::deque<UiLogEntry> entries_;
    size_t capacity_;
    uint64_t next_seq_ = 0;
    uint64_t last_drained_seq_ = 0;
};

} // namespace macromc::ui

#endif // MACROMC_UI_LOG_BUFFER_H
