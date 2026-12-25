#include "MemoryPool/ScratchScope.h"
#include "MemoryPool/MemoryPool.h"
#include "MemoryPool/Arena.h"

#include <iostream>
#include <thread>
#include <memory>

namespace memorypool {

class ScratchScope::Impl {
public:
    Impl(MemoryPool<float>* pool) : pool_float_(pool), pool_byte_(nullptr), scope_id_(0) {
        static uint64_t scope_id_counter = 1;
        scope_id_ = scope_id_counter++;
    }

    Impl(MemoryPool<std::byte>* pool) : pool_float_(nullptr), pool_byte_(pool), scope_id_(0) {
        static uint64_t scope_id_counter = 1;
        scope_id_ = scope_id_counter++;
    }

    ~Impl() {
        // Report any violations
    }

    uint64_t scope_id() const { return scope_id_; }

private:
    MemoryPool<float>* pool_float_;
    MemoryPool<std::byte>* pool_byte_;
    uint64_t scope_id_;
};

ScratchScope::ScratchScope(MemoryPool<float>* pool)
    : impl_(std::make_unique<Impl>(pool)) {
}

ScratchScope::ScratchScope(MemoryPool<std::byte>* pool)
    : impl_(std::make_unique<Impl>(pool)) {
}

ScratchScope::~ScratchScope() = default;

template <typename View, typename... Args>
View ScratchScope::get(Args&&... args) {
    static_assert(false, "Unsupported view type");
}

cv::Mat ScratchScope::get_mat(int rows, int cols, int type) {
    return cv::Mat(rows, cols, type);
}

cv::Mat ScratchScope::get_mat_8uc3(int rows, int cols) {
    return cv::Mat(rows, cols, CV_8UC3);
}

cv::Mat ScratchScope::get_mat_32fc1(int rows, int cols) {
    return cv::Mat(rows, cols, CV_32FC1);
}

cv::Mat ScratchScope::get_mat_32fc3(int rows, int cols) {
    return cv::Mat(rows, cols, CV_32FC3);
}

}  // namespace memorypool
