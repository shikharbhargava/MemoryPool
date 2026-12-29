#include "Examples.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#include <filesystem>
namespace examples
{

using memorypool::ScratchScope;

namespace
{
std::size_t bytes_of(const cv::Mat& m) { return m.total() * m.elemSize(); }
void debug_write(const std::string& dir, const std::string& name, const cv::Mat& mat)
{
  if (!dir.empty())
  {
    // Make sure the directory exists
    std::filesystem::create_directories(dir);
    cv::imwrite(dir + "/" + name, mat);
  }
}

std::string debug_name(const std::string& prefix, int instance_id)
{
  return prefix + "_inst" + std::to_string(instance_id) + ".png";
}
}  // namespace

// ---- FrameEnhancer ---------------------------------------------------------

void FrameEnhancer::run(const cv::Mat& input, cv::Mat& bright, cv::Mat& contrast,
  cv::Mat& out) const
{
  input.convertTo(bright, CV_8U, 1.0, 20.0);
  input.convertTo(contrast, CV_8U, 1.2);
  cv::addWeighted(bright, 0.5, contrast, 0.5, 0.0, out);
  if (debug_)
  {
    debug_write(debug_dir_, debug_name("bright", instance_id_), bright);
    debug_write(debug_dir_, debug_name("contrast", instance_id_), contrast);
    debug_write(debug_dir_, debug_name("out", instance_id_), out);
    instance_id_++;
  }
}

cv::Mat FrameEnhancer::process(const cv::Mat& input) const
{
  cv::Mat out;
  process(input, out);
  return out;
}

void FrameEnhancer::process(const cv::Mat& input, cv::Mat& out) const
{
  if (!pool_)
  {
    if (use_local_)
    {
      cv::Mat bright_local;
      cv::Mat contrast_local;
      run(input, bright_local, contrast_local, out);
    }
    else
    {
      run(input, bright_, contrast_, out);
    }
    return;
  }
  const std::size_t n = bytes_of(input);
  ScratchScope scope(*pool_, { n, n });
  cv::Mat bright_local = scope.mat(input.rows, input.cols, input.type());
  cv::Mat contrast_local = scope.mat(input.rows, input.cols, input.type());
  run(input, bright_local, contrast_local, out);
}

std::size_t FrameEnhancer::member_bytes() const { return bytes_of(bright_) + bytes_of(contrast_); }

// ---- Normalizer ------------------------------------------------------------

void Normalizer::process(const cv::Mat& input, cv::Mat& out) const
{
  input.convertTo(out, CV_32FC3, 1.0 / 255.0, -0.5);  // scale and shift in one step
  if (debug_)
  {
    debug_write(debug_dir_, debug_name("out", instance_id_), out);
    instance_id_++;
  }
}

cv::Mat Normalizer::process(const cv::Mat& input) const
{
  cv::Mat out;
  process(input, out);
  return out;
}

std::size_t Normalizer::member_bytes() const { return 0; }

// ---- MotionScorer ----------------------------------------------------------

void MotionScorer::run(const cv::Mat& frame, cv::Mat& gray, cv::Mat& previous_gray, cv::Mat& diff,
  cv::Mat& score) const
{
  cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
  cv::cvtColor(previous_.empty() ? frame : previous_, previous_gray, cv::COLOR_BGR2GRAY);
  cv::absdiff(gray, previous_gray, diff);
  diff.convertTo(score, CV_32FC1);
  if (debug_)
  {
    debug_write(debug_dir_, debug_name("gray", instance_id_), gray);
    debug_write(debug_dir_, debug_name("previous_gray", instance_id_), previous_gray);
    debug_write(debug_dir_, debug_name("diff", instance_id_), diff);
    debug_write(debug_dir_, debug_name("score", instance_id_), score);
    instance_id_++;
  }
}

cv::Mat MotionScorer::process(const cv::Mat& frame)
{
  cv::Mat out;
  process(frame, out);
  return out;
}

void MotionScorer::process(const cv::Mat& frame, cv::Mat& score)
{
  if (!pool_)
  {
    if (use_local_)
    {
      cv::Mat gray_local;
      cv::Mat previous_gray_local;
      cv::Mat diff_local;
      cv::Mat score_local;
      run(frame, gray_local, previous_gray_local, diff_local, score_local);
      score_local.copyTo(score);
    }
    else
    {
      run(frame, gray_, previous_gray_, diff_, score_);
      score_.copyTo(score);
    }
  }
  else
  {
    const std::size_t n = frame.total();
    ScratchScope scope(*pool_, { n, n, n });
    cv::Mat gray_local = scope.mat(frame.rows, frame.cols, CV_8UC1);
    cv::Mat previous_gray_local = scope.mat(frame.rows, frame.cols, CV_8UC1);
    cv::Mat diff_local = scope.mat(frame.rows, frame.cols, CV_8UC1);
    run(frame, gray_local, previous_gray_local, diff_local, score);
  }
  frame.copyTo(previous_);
}

std::size_t MotionScorer::member_bytes() const
{
  return bytes_of(gray_) + bytes_of(previous_gray_) + bytes_of(diff_) + bytes_of(score_);
}

}  // namespace examples
