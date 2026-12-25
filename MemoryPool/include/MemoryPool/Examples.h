#pragma once

#include <opencv2/core.hpp>
#include <memory>

namespace memorypool {

template <typename T>
class MemoryPool;
class ScratchScope;

class FrameEnhancer {
public:
    explicit FrameEnhancer(MemoryPool<std::byte>* pool = nullptr);

    cv::Mat process(const cv::Mat& input);

    static constexpr int WIDTH = 1920;
    static constexpr int HEIGHT = 1080;
    static constexpr int CHANNELS = 3;
    static constexpr size_t BUFFER_SIZE = WIDTH * HEIGHT * CHANNELS;  // per variant

private:
    MemoryPool<std::byte>* pool_;
    cv::Mat bright_buffer_;
    cv::Mat contrast_buffer_;
};

class Normalizer {
public:
    explicit Normalizer(MemoryPool<std::byte>* pool = nullptr);

    cv::Mat process(const cv::Mat& input);

    static constexpr int WIDTH = 1280;
    static constexpr int HEIGHT = 720;
    static constexpr int CHANNELS = 3;
    static constexpr size_t BUFFER_SIZE = WIDTH * HEIGHT * CHANNELS * sizeof(float);

private:
    MemoryPool<std::byte>* pool_;
    cv::Mat normalized_buffer_;
};

class MotionScorer {
public:
    explicit MotionScorer(MemoryPool<std::byte>* pool = nullptr);

    cv::Mat process(const cv::Mat& frame);

    static constexpr int WIDTH = 1920;
    static constexpr int HEIGHT = 1080;
    static constexpr size_t BUFFER_SIZE = WIDTH * HEIGHT * sizeof(float);

private:
    MemoryPool<std::byte>* pool_;
    cv::Mat previous_frame_;
    cv::Mat accumulator_;
};

}  // namespace memorypool
