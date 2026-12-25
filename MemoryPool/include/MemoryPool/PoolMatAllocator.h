#pragma once

#include <opencv2/core.hpp>
#include <memory>
#include <cstdint>

namespace memorypool {

class MemoryBackend;
class Arena;
struct Block;

class PoolMatAllocator : public cv::MatAllocator {
public:
    explicit PoolMatAllocator(MemoryBackend* backend) noexcept;
    ~PoolMatAllocator() override;

    cv::UMatData* allocate(int dims, const int* sizes, int type,
                           void* data, size_t* step,
                           cv::AccessFlag flags,
                           cv::UMatUsageFlags usageFlags) const override;

    bool allocate(cv::UMatData* data, cv::AccessFlag accessflags,
                  cv::UMatUsageFlags usageFlags) const override;

    void deallocate(cv::UMatData* data) const override;

private:
    mutable MemoryBackend* backend_;
};

struct BlockMetadata {
    std::shared_ptr<Block> block;
    uint64_t scope_id;
    std::shared_ptr<Arena> arena;
};

}  // namespace memorypool
