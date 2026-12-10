#ifndef UCM_LAYER_READ_PROGRESS_H
#define UCM_LAYER_READ_PROGRESS_H
#include <atomic>
#include <memory>
#include <vector>
#include "types.h"

namespace UC::Detail {
// Successful physical completion is separate from the parent task's Check/Wait.
// The cache owner publishes layer READY while retaining the original task lease.
class LayerReadProgress {
    const size_t blocks_, layers_;
    std::vector<std::atomic<bool>> ready_;
    std::atomic<size_t> completed_{0};
public:
    std::vector<bool> claimed;
    LayerReadProgress(size_t blocks, size_t layers)
        : blocks_(blocks), layers_(layers), ready_(blocks * layers), claimed(blocks, false)
    { for (auto& value : ready_) { value.store(false, std::memory_order_relaxed); } }
    size_t Blocks() const { return blocks_; }
    size_t Layers() const { return layers_; }
    size_t Completed() const { return completed_.load(std::memory_order_acquire); }
    bool Ready(size_t block, size_t layer) const
    { return ready_[block * layers_ + layer].load(std::memory_order_acquire); }
    void Complete(size_t block, size_t layer)
    {
        if (!ready_[block * layers_ + layer].exchange(true, std::memory_order_release)) {
            completed_.fetch_add(1, std::memory_order_release);
        }
    }
};
struct QueuedLayerRead {
    TaskHandle handle{0};
    std::shared_ptr<LayerReadProgress> progress;
};
}  // namespace UC::Detail
#endif
