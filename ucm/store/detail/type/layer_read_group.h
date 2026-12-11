#ifndef UCM_LAYER_READ_GROUP_H
#define UCM_LAYER_READ_GROUP_H

#include <atomic>
#include <cstddef>
#include <functional>
#include <mutex>
#include <vector>

namespace UC::Detail {

// A request-wide gate prevents later layers from consuming I/O slots while a
// different reservation still owns an unfinished first-layer destination.
class LayerReadGroup {
public:
    enum class State { WAITING, OPEN, CANCELLED };
    using Wake = std::function<void(bool)>;

    explicit LayerReadGroup(size_t members = 0)
        : enabled_(members != 0), remaining_(members), state_(members ? State::WAITING : State::OPEN) {}

    bool Enabled() const { return enabled_; }
    State GetState() const { return state_.load(std::memory_order_acquire); }

    bool Subscribe(Wake wake)
    {
        std::lock_guard lock(mutex_);
        if (state_.load(std::memory_order_relaxed) != State::WAITING) { return false; }
        wakes_.push_back(std::move(wake));
        return true;
    }

    void FirstLayerReady()
    {
        std::vector<Wake> wakes;
        {
            std::lock_guard lock(mutex_);
            if (state_.load(std::memory_order_relaxed) != State::WAITING) { return; }
            if (--remaining_) { return; }
            state_.store(State::OPEN, std::memory_order_release);
            wakes.swap(wakes_);
        }
        // Queue callbacks may collect cancelled parent tasks. Never invoke them
        // while holding the gate lock needed by those tasks' teardown.
        for (auto& wake : wakes) { wake(false); }
    }

    void Cancel()
    {
        std::vector<Wake> wakes;
        {
            std::lock_guard lock(mutex_);
            if (state_.load(std::memory_order_relaxed) == State::CANCELLED) { return; }
            state_.store(State::CANCELLED, std::memory_order_release);
            wakes.swap(wakes_);
        }
        for (auto& wake : wakes) { wake(true); }
    }

private:
    const bool enabled_;
    std::mutex mutex_;
    size_t remaining_;
    std::atomic<State> state_;
    std::vector<Wake> wakes_;
};

}  // namespace UC::Detail
#endif
