#pragma once

#include <cstddef>

#include <opencv2/core.hpp>

#include "MemoryPool.h"

namespace examples {

// Each class works either with mutable members (pool == nullptr) or with the
// pool. Both paths run the same processing code. The classes are movable and
// hold no once_flag: every call declares its sizes on the calling thread.

class FrameEnhancer {
public:
    explicit FrameEnhancer(memorypool::MemoryPool<std::byte>* pool = nullptr) : pool_(pool) {}
    cv::Mat process(const cv::Mat& input) const;  ///< CV_8UC3 in and out
    std::size_t member_bytes() const;

private:
    void run(const cv::Mat& input, cv::Mat& bright, cv::Mat& contrast, cv::Mat& out) const;
    memorypool::MemoryPool<std::byte>* pool_;
    mutable cv::Mat bright_, contrast_;
};

class Normalizer {
public:
    explicit Normalizer(memorypool::MemoryPool<std::byte>* pool = nullptr) : pool_(pool) {}
    cv::Mat process(const cv::Mat& input) const;  ///< CV_8UC3 in, CV_32FC3 out
    std::size_t member_bytes() const;

private:
    void run(const cv::Mat& input, cv::Mat& scaled, cv::Mat& out) const;
    memorypool::MemoryPool<std::byte>* pool_;
    mutable cv::Mat scaled_;
};

class MotionScorer {
public:
    explicit MotionScorer(memorypool::MemoryPool<std::byte>* pool = nullptr) : pool_(pool) {}
    cv::Mat process(const cv::Mat& frame);  ///< CV_8UC3 in, CV_32FC1 out
    std::size_t member_bytes() const;

private:
    void run(const cv::Mat& frame, cv::Mat& gray, cv::Mat& previous_gray, cv::Mat& diff,
             cv::Mat& score) const;
    memorypool::MemoryPool<std::byte>* pool_;
    cv::Mat previous_;  // persistent state: stays a member
    mutable cv::Mat gray_, previous_gray_, diff_, score_;
};

}  // namespace examples
