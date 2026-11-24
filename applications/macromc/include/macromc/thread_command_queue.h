/*
 * Created: 2026/11/01
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_THREAD_COMMAND_QUEUE_H
#define MACROMC_THREAD_COMMAND_QUEUE_H

#include <cassert>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "macromc/macromc.h"

MACROMC_NAMESPACE_BEGIN

// =============================================================================
// Bounded multi-producer / single-consumer command queue. Producers push
// move-only callables; the consumer drains them on its own thread, preserving
// the acceptance order under the queue mutex.
//
// For discrete commands; per-frame state uses a latest-wins snapshot.
// Captures must outlive Drain(): by value, TRef or shared_ptr.
// =============================================================================
class ThreadCommandQueue {
public:
    using Command = std::move_only_function<void()>;

    explicit ThreadCommandQueue(size_t max_pending = 4096)
        : max_pending_(max_pending == 0 ? 1 : max_pending) {}

    ThreadCommandQueue(const ThreadCommandQueue&) = delete;
    ThreadCommandQueue& operator=(const ThreadCommandQueue&) = delete;

    // Producer threads. Returns false if the queue is full.
    bool Push(Command command) {
        if (!command) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        if (pending_.size() >= max_pending_) return false;
        pending_.push_back(std::move(command));
        return true;
    }

    // Consumer thread. Executes every command pending at call time and returns
    // how many ran. The drain buffer is reused, so steady-state drains do not
    // allocate.
    size_t Drain() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            assert((consumer_thread_ == std::thread::id{} ||
                    consumer_thread_ == std::this_thread::get_id()) &&
                   "ThreadCommandQueue: Drain must come from a single consumer thread");
            consumer_thread_ = std::this_thread::get_id();
            draining_.swap(pending_);
        }
        const size_t count = draining_.size();
        for (Command& command : draining_) {
            if (command) command();
        }
        draining_.clear();
        return count;
    }

    bool Empty() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return pending_.empty();
    }

    size_t Size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return pending_.size();
    }

    size_t Capacity() const { return max_pending_; }

private:
    mutable std::mutex mutex_;
    std::vector<Command> pending_;   // guarded by mutex_
    std::vector<Command> draining_;  // consumer thread only
    size_t max_pending_ = 4096;
    std::thread::id consumer_thread_ {};
};

MACROMC_NAMESPACE_END

#endif // MACROMC_THREAD_COMMAND_QUEUE_H
