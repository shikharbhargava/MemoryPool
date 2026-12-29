/**
 * @file Examples.h
 * @brief Example processing classes that use MemoryPool, used by the demo and tests.
 *
 * Each class works either with mutable members (pool == nullptr) or with the
 * pool. Both paths run the same processing code. The classes hold no once_flag:
 * every call declares its sizes on the calling thread.
 *
 * process(input, out) writes into a buffer the caller supplies. If `out` already
 * has the right size and type it is reused, so it can come from a ScratchScope.
 * process(input) returns a new heap Mat.
 */
#pragma once

#include <cstddef>
#include <string>

#include <opencv2/core.hpp>

#include "MemoryPool.h"

namespace examples
{

class Example
{
protected:
  const bool use_local_ = false;
public:
  Example(bool use_per_process_allocation = false)
    : use_local_(use_per_process_allocation) {}
};

/** @brief Blends a brightened and a contrast-stretched copy of a frame. */
class FrameEnhancer : public Example
{
public:
  /**
   * @brief Create the object.
   * @param pool      Pool for scratch memory; nullptr uses members instead.
   * @param debug     Write intermediate images to debug_dir.
   * @param debug_dir Folder for those images.
   */
  explicit FrameEnhancer(memorypool::MemoryPoolPtr<std::byte> pool = nullptr,
    bool use_per_process_allocation = false,
    bool debug = false, const std::string& debug_dir = "")
    : Example(use_per_process_allocation), pool_(pool), debug_(debug), debug_dir_(debug_dir) {}
  /**
   * @brief Enhance a frame into out.
   * @param input CV_8UC3 frame.
   * @param out   CV_8UC3 result; reused if it already fits.
   */
  void process(const cv::Mat& input, cv::Mat& out) const;

  /** @brief Same, returning a new Mat. */
  cv::Mat process(const cv::Mat& input) const;

  /** @brief Bytes held in mutable scratch members. */
  std::size_t member_bytes() const;

private:
  /** @brief Processing shared by the member and pooled paths. */
  void run(const cv::Mat& input, cv::Mat& bright, cv::Mat& contrast, cv::Mat& out) const;
  memorypool::MemoryPoolPtr<std::byte> pool_;  ///< nullptr in member mode
  mutable cv::Mat bright_;    ///< brightened copy (member mode)
  mutable cv::Mat contrast_;  ///< contrast-stretched copy (member mode)
  bool debug_ = false;  ///< write intermediate images
  std::string debug_dir_;  ///< folder for those images
  mutable int instance_id_ = 0;  ///< number used in the next debug file name
};

/**
 * @brief Converts a frame to float and shifts it to the range [-0.5, 0.5].
 *
 * Needs no scratch memory.
 */
class Normalizer : public Example
{
public:
  /**
   * @brief Create the object.
   *
   * The first argument (a pool) is unused; it keeps the three constructors alike.
   *
   * @param debug     Write intermediate images to debug_dir.
   * @param debug_dir Folder for those images.
   */
  explicit Normalizer(memorypool::MemoryPoolPtr<std::byte> /*pool*/ = nullptr,
    bool use_per_process_allocation = false,
    bool debug = false, const std::string& debug_dir = "")
    : Example(use_per_process_allocation), debug_(debug), debug_dir_(debug_dir) {}
  /**
   * @brief Normalise a frame into out.
   * @param input CV_8UC3 frame.
   * @param out   CV_32FC3 result; reused if it already fits.
   */
  void process(const cv::Mat& input, cv::Mat& out) const;

  /** @brief Same, returning a new Mat. */
  cv::Mat process(const cv::Mat& input) const;

  /** @brief Bytes held in mutable scratch members. */
  std::size_t member_bytes() const;

private:
  bool debug_ = false;  ///< write intermediate images
  std::string debug_dir_;  ///< folder for those images
  mutable int instance_id_ = 0;  ///< number used in the next debug file name
};

/** @brief Scores motion as the grey-level difference from the previous frame. */
class MotionScorer : public Example
{
public:
  /**
   * @brief Create the object.
   * @param pool      Pool for scratch memory; nullptr uses members instead.
   * @param debug     Write intermediate images to debug_dir.
   * @param debug_dir Folder for those images.
   */
  explicit MotionScorer(memorypool::MemoryPoolPtr<std::byte> pool = nullptr,
    bool use_per_process_allocation = false,
    bool debug = false, const std::string& debug_dir = "")
    : Example(use_per_process_allocation), pool_(pool), debug_(debug), debug_dir_(debug_dir) {}
  /**
   * @brief Score a frame and remember it for the next call.
   * @param frame CV_8UC3 frame.
   * @param score CV_32FC1 result; reused if it already fits.
   */
  void process(const cv::Mat& frame, cv::Mat& score);

  /** @brief Same, returning a new Mat. */
  cv::Mat process(const cv::Mat& frame);

  /** @brief Bytes held in mutable scratch members. */
  std::size_t member_bytes() const;

private:
  /** @brief Processing shared by the member and pooled paths. */
  void run(const cv::Mat& frame, cv::Mat& gray, cv::Mat& previous_gray, cv::Mat& diff, cv::Mat& score) const;
  memorypool::MemoryPoolPtr<std::byte> pool_;  ///< nullptr in member mode
  cv::Mat previous_;  ///< last frame: state, so it stays a member
  mutable cv::Mat gray_;           ///< grey frame (member mode)
  mutable cv::Mat previous_gray_;  ///< grey previous frame (member mode)
  mutable cv::Mat diff_;           ///< absolute difference (member mode)
  mutable cv::Mat score_;          ///< float score (member mode)
  bool debug_ = false;  ///< write intermediate images
  std::string debug_dir_;  ///< folder for those images
  mutable int instance_id_ = 0;  ///< number used in the next debug file name
};

}  // namespace examples
