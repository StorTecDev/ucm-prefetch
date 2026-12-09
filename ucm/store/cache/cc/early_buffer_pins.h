#ifndef UCM_CACHE_EARLY_BUFFER_PINS_H
#define UCM_CACHE_EARLY_BUFFER_PINS_H
#include <atomic>
#include <vector>
#include "trans_buffer.h"
#include "early_domain.h"

namespace UC::CacheStore {
// Access the existing buffer only. No buffer, index, lock or shared identity is owned here.
class EarlyBufferPins {
public:
    struct Batch {
        std::vector<TransBuffer::Handle> pins;
        size_t bucketLocks{0};
        bool capacityConflict{false};
    };
    static TransBuffer::Handle Acquire(TransBuffer& buffer, const Detail::BlockId& block,
                                       size_t shard, bool load);

    class LoadHints {
        friend class EarlyBufferPins;
        const TransBuffer* buffer_;
        std::vector<std::atomic<size_t>> positions_;
        LoadHints(const TransBuffer& buffer, size_t buckets);
    };
    static std::unique_ptr<LoadHints> MakeLoadHints(const TransBuffer& buffer);
    static TransBuffer::Handle AcquireLoad(TransBuffer& buffer, const Detail::BlockId& block,
                                          size_t shard, LoadHints* hints);
    // Called only with a live mixed-consumer ticket. This acquires a reference,
    // not capacity or permission to create a new producer.
    static TransBuffer::Handle AcquireProtectedLayer(TransBuffer& buffer,
        const Detail::BlockId& block, size_t shard);
    static Batch PinBlocks(TransBuffer& buffer, const Detail::BlockId* blocks,
                           size_t count, size_t shardsPerBlock);
    static void Touch(TransBuffer& buffer, const std::vector<TransBuffer::Handle>& pins);
    static std::vector<size_t> Locations(const std::vector<TransBuffer::Handle>& pins);
    static std::vector<TransBuffer::Handle> Recall(TransBuffer& buffer,
        const Detail::BlockId& block, const std::vector<size_t>& locations, size_t& checks);
    static size_t HintBlockCapacity(TransBuffer& buffer, size_t shardsPerBlock);
    static size_t ReservableSlots(TransBuffer& buffer);
    static uint32_t ReleaseEpoch(TransBuffer& buffer);
    static uint32_t WaitRelease(TransBuffer& buffer, uint32_t epoch, unsigned milliseconds);
    static Early::Domain DescribeDomain(TransBuffer& buffer);
private:
    static TransBuffer::Handle PinNode(TransBuffer& buffer, size_t node,
                                      bool& capacityConflict);
};
}  // namespace UC::CacheStore
#endif
