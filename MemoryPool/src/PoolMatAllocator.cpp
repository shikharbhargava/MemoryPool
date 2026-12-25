#include "MemoryPool/PoolMatAllocator.h"
#include "MemoryPool/Arena.h"
#include "MemoryPool/MemoryBackend.h"

#include <iostream>
#include <cstring>
#include <cstdlib>

namespace memorypool {

PoolMatAllocator::PoolMatAllocator(MemoryBackend* backend) noexcept
    : backend_(backend) {
}

PoolMatAllocator::~PoolMatAllocator() = default;

cv::UMatData* PoolMatAllocator::allocate(int dims, const int* sizes, int type,
                                          void* data, size_t* step,
                                          cv::AccessFlag flags,
                                          cv::UMatUsageFlags usageFlags) const {
    // Calculate required size
    if (dims == 0 || !sizes) {
        return nullptr;
    }

    size_t total = 1;
    int depth = CV_MAT_DEPTH(type);
    int channels = CV_MAT_CN(type);

    for (int i = 0; i < dims; ++i) {
        total *= sizes[i];
    }

    size_t elem_size = CV_ELEM_SIZE(type);
    size_t total_size = total * elem_size;

    if (data) {
        // Data provided externally, don't allocate
        cv::UMatData* u = new cv::UMatData(nullptr);
        u->data = static_cast<uchar*>(data);
        u->size = total_size;
        u->flags |= cv::UMatData::USER_ALLOCATED;
        return u;
    }

    // For now, return nullptr to let OpenCV use default allocator
    return nullptr;
}

bool PoolMatAllocator::allocate(cv::UMatData* data, cv::AccessFlag accessflags,
                                 cv::UMatUsageFlags usageFlags) const {
    if (!data) {
        return false;
    }
    // For now, return false to use default allocation
    return false;
}

void PoolMatAllocator::deallocate(cv::UMatData* data) const {
    if (!data) {
        return;
    }
    // Look up metadata in userdata
    // For now, do nothing
}

}  // namespace memorypool

