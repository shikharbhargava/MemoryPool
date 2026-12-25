#pragma once

#include <cstdint>
#include <memory>
#include <opencv2/core.hpp>

namespace memorypool {

template <typename T>
class MemoryPool;

class ScratchScope {
public:
    explicit ScratchScope(MemoryPool<float>* pool);
    explicit ScratchScope(MemoryPool<std::byte>* pool);
    ~ScratchScope();

    ScratchScope(const ScratchScope&) = delete;
    ScratchScope& operator=(const ScratchScope&) = delete;
    ScratchScope(ScratchScope&&) = delete;
    ScratchScope& operator=(ScratchScope&&) = delete;

    template <typename View, typename... Args>
    View get(Args&&... args);

    cv::Mat get_mat(int rows, int cols, int type);
    cv::Mat get_mat_8uc3(int rows, int cols);
    cv::Mat get_mat_32fc1(int rows, int cols);
    cv::Mat get_mat_32fc3(int rows, int cols);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace memorypool
