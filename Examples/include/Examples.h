#pragma once

#include <cstddef>
#include <string>

#include <opencv2/core.hpp>

#include "MemoryPool.h"

namespace examples
{

// Each class works either with mutable members (pool == nullptr) or with the
// pool. Both paths run the same processing code. The classes are movable and
// hold no once_flag: every call declares its sizes on the calling thread.

class FrameEnhancer
{
public:
  explicit FrameEnhancer(memorypool::MemoryPoolPtr<std::byte> pool = nullptr,
                         bool debug = false, const std::string& debug_dir = "", int run_id = 0)
    : pool_(pool), debug_(debug), debug_dir_(debug_dir), run_id_(run_id) {}
  cv::Mat process(const cv::Mat& input) const;  ///< CV_8UC3 in and out
  std::size_t member_bytes() const;

private:
  void run(const cv::Mat& input, cv::Mat& bright, cv::Mat& contrast, cv::Mat& out) const;
  memorypool::MemoryPoolPtr<std::byte> pool_;
  mutable cv::Mat bright_, contrast_;
  bool debug_ = false;
  std::string debug_dir_;
  int run_id_ = 0;
  mutable int instance_id_ = 0;
};

class Normalizer
{
public:
  explicit Normalizer(memorypool::MemoryPoolPtr<std::byte> pool = nullptr,
                      bool debug = false, const std::string& debug_dir = "", int run_id = 0)
    : pool_(pool), debug_(debug), debug_dir_(debug_dir), run_id_(run_id) {}
  cv::Mat process(const cv::Mat& input) const;  ///< CV_8UC3 in, CV_32FC3 out
  std::size_t member_bytes() const;

private:
  void run(const cv::Mat& input, cv::Mat& scaled, cv::Mat& out) const;
  memorypool::MemoryPoolPtr<std::byte> pool_;
  mutable cv::Mat scaled_;
  bool debug_ = false;
  std::string debug_dir_;
  int run_id_ = 0;
  mutable int instance_id_ = 0;
};

class MotionScorer
{
public:
  explicit MotionScorer(memorypool::MemoryPoolPtr<std::byte> pool = nullptr,
                        bool debug = false, const std::string& debug_dir = "", int run_id = 0)
    : pool_(pool), debug_(debug), debug_dir_(debug_dir), run_id_(run_id) {}
  cv::Mat process(const cv::Mat& frame);  ///< CV_8UC3 in, CV_32FC1 out
  std::size_t member_bytes() const;

private:
  void run(const cv::Mat& frame, cv::Mat& gray, cv::Mat& previous_gray, cv::Mat& diff, cv::Mat& score) const;
  memorypool::MemoryPoolPtr<std::byte> pool_;
  cv::Mat previous_;  // persistent state: stays a member
  mutable cv::Mat gray_, previous_gray_, diff_, score_;
  bool debug_ = false;
  std::string debug_dir_; 
  int run_id_ = 0;
  mutable int instance_id_ = 0;
};

}  // namespace examples
