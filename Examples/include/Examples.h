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
//
// process(input, out) writes into a buffer the caller supplies. If `out` already
// has the right size and type it is reused, so it can come from a ScratchScope.
// process(input) returns a new heap Mat.

class FrameEnhancer
{
public:
  explicit FrameEnhancer(memorypool::MemoryPoolPtr<std::byte> pool = nullptr,
    bool debug = false, const std::string& debug_dir = "")
    : pool_(pool), debug_(debug), debug_dir_(debug_dir) {}
  void process(const cv::Mat& input, cv::Mat& out) const;  ///< CV_8UC3 in and out
  cv::Mat process(const cv::Mat& input) const;
  std::size_t member_bytes() const;

private:
  void run(const cv::Mat& input, cv::Mat& bright, cv::Mat& contrast, cv::Mat& out) const;
  memorypool::MemoryPoolPtr<std::byte> pool_;
  mutable cv::Mat bright_, contrast_;
  bool debug_ = false;
  std::string debug_dir_;
  mutable int instance_id_ = 0;
};

class Normalizer
{
public:
  // Needs no scratch memory. The pool argument keeps the three constructors alike.
  explicit Normalizer(memorypool::MemoryPoolPtr<std::byte> /*pool*/ = nullptr,
    bool debug = false, const std::string& debug_dir = "")
    : debug_(debug), debug_dir_(debug_dir) {}
  void process(const cv::Mat& input, cv::Mat& out) const;  ///< CV_8UC3 in, CV_32FC3 out
  cv::Mat process(const cv::Mat& input) const;
  std::size_t member_bytes() const;

private:
  bool debug_ = false;
  std::string debug_dir_;
  mutable int instance_id_ = 0;
};

class MotionScorer
{
public:
  explicit MotionScorer(memorypool::MemoryPoolPtr<std::byte> pool = nullptr,
    bool debug = false, const std::string& debug_dir = "")
    : pool_(pool), debug_(debug), debug_dir_(debug_dir) {}
  void process(const cv::Mat& frame, cv::Mat& score);  ///< CV_8UC3 in, CV_32FC1 out
  cv::Mat process(const cv::Mat& frame);
  std::size_t member_bytes() const;

private:
  void run(const cv::Mat& frame, cv::Mat& gray, cv::Mat& previous_gray, cv::Mat& diff, cv::Mat& score) const;
  memorypool::MemoryPoolPtr<std::byte> pool_;
  cv::Mat previous_;  // persistent state: stays a member
  mutable cv::Mat gray_, previous_gray_, diff_, score_;
  bool debug_ = false;
  std::string debug_dir_;
  mutable int instance_id_ = 0;
};

}  // namespace examples
