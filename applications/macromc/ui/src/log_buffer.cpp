/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "ui/log_buffer.h"

#include <utility>

namespace macromc::ui {

LogBuffer::LogBuffer(size_t capacity)
    : capacity_(capacity ? capacity : 1) {}

void LogBuffer::Push(UiLogLevel level, std::string text, std::string location) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto now = std::chrono::system_clock::now();

    if (!entries_.empty()) {
        UiLogEntry& back = entries_.back();
        if (back.level == level && back.text == text && back.location == location) {
            ++back.count;
            back.timestamp = now;
            // Give the updated entry a fresh sequence so DrainNew re-emits it
            // and the console can update the displayed count.
            back.seq = next_seq_++;
            return;
        }
    }

    UiLogEntry entry;
    entry.seq = next_seq_++;
    entry.level = level;
    entry.text = std::move(text);
    entry.location = std::move(location);
    entry.timestamp = now;
    entries_.push_back(std::move(entry));

    while (entries_.size() > capacity_) {
        entries_.pop_front();
    }
}

void LogBuffer::DrainNew(std::vector<UiLogEntry>& out) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& entry : entries_) {
        if (entry.seq > last_drained_seq_) {
            out.push_back(entry);
        }
    }
    if (!entries_.empty()) {
        last_drained_seq_ = entries_.back().seq;
    }
}

std::vector<UiLogEntry> LogBuffer::Snapshot(size_t max_count) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<UiLogEntry> out;
    const size_t count = max_count == 0 ? entries_.size()
                                        : (max_count < entries_.size() ? max_count : entries_.size());
    out.reserve(count);
    const size_t begin = entries_.size() - count;
    for (size_t i = begin; i < entries_.size(); ++i) {
        out.push_back(entries_[i]);
    }
    return out;
}

void LogBuffer::Clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
    last_drained_seq_ = next_seq_ ? next_seq_ - 1 : 0;
}

void LogBuffer::SetCapacity(size_t capacity) {
    std::lock_guard<std::mutex> lock(mutex_);
    capacity_ = capacity ? capacity : 1;
    while (entries_.size() > capacity_) {
        entries_.pop_front();
    }
}

size_t LogBuffer::GetSize() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.size();
}

} // namespace macromc::ui
