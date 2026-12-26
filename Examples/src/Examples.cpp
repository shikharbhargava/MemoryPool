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

std::string debug_name(const std::string& prefix, int run_id, int instance_id)
{
  return prefix + "_run" + std::to_string(run_id) + "_inst" + std::to_string(instance_id) + ".png";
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
    debug_write(debug_dir_, debug_name("bright", run_id_, instance_id_), bright);
    debug_write(debug_dir_, debug_name("contrast", run_id_, instance_id_), contrast);
    debug_write(debug_dir_, debug_name("out", run_id_, instance_id_), out);
    instance_id_++;
  }
}

cv::Mat FrameEnhancer::process(const cv::Mat& input) const
{
  cv::Mat out;
  if (!pool_)
  {
    run(input, bright_, contrast_, out);
    return out;
  }
  const std::size_t n = bytes_of(input);
  ScratchScope scope(*pool_, { n, n });
  cv::Mat bright = scope.mat(input.rows, input.cols, input.type());
  cv::Mat contrast = scope.mat(input.rows, input.cols, input.type());
  run(input, bright, contrast, out);
  return out;
}

std::size_t FrameEnhancer::member_bytes() const { return bytes_of(bright_) + bytes_of(contrast_); }

// ---- Normalizer ------------------------------------------------------------

void Normalizer::run(const cv::Mat& input, cv::Mat& scaled, cv::Mat& out) const
{
  input.convertTo(scaled, CV_32FC3, 1.0 / 255.0);
  cv::subtract(scaled, cv::Scalar(0.5, 0.5, 0.5), out);
  if (debug_)
  {
    debug_write(debug_dir_, debug_name("scaled", run_id_, instance_id_), scaled);
    debug_write(debug_dir_, debug_name("out", run_id_, instance_id_), out);
    instance_id_++;
  }
}

cv::Mat Normalizer::process(const cv::Mat& input) const
{
  cv::Mat out;
  if (!pool_)
  {
    run(input, scaled_, out);
    return out;
  }
  ScratchScope scope(*pool_, { input.total() * CV_ELEM_SIZE(CV_32FC3) });
  cv::Mat scaled = scope.mat(input.rows, input.cols, CV_32FC3);
  run(input, scaled, out);
  return out;
}

std::size_t Normalizer::member_bytes() const { return bytes_of(scaled_); }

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
    debug_write(debug_dir_, debug_name("gray", run_id_, instance_id_), gray);
    debug_write(debug_dir_, debug_name("previous_gray", run_id_, instance_id_), previous_gray);
    debug_write(debug_dir_, debug_name("diff", run_id_, instance_id_), diff);
    debug_write(debug_dir_, debug_name("score", run_id_, instance_id_), score);
    instance_id_++;
  }
}

cv::Mat MotionScorer::process(const cv::Mat& frame)
{
  cv::Mat out;
  if (!pool_)
  {
    run(frame, gray_, previous_gray_, diff_, score_);
    out = score_.clone();
  }
  else
  {
    const std::size_t n = frame.total();
    ScratchScope scope(*pool_, { n, n, n, n * sizeof(float) });
    cv::Mat gray = scope.mat(frame.rows, frame.cols, CV_8UC1);
    cv::Mat previous_gray = scope.mat(frame.rows, frame.cols, CV_8UC1);
    cv::Mat diff = scope.mat(frame.rows, frame.cols, CV_8UC1);
    cv::Mat score = scope.mat(frame.rows, frame.cols, CV_32FC1);
    run(frame, gray, previous_gray, diff, score);
    out = score.clone();  // results that leave process() are copies
  }
  frame.copyTo(previous_);
  return out;
}

std::size_t MotionScorer::member_bytes() const
{
  return bytes_of(gray_) + bytes_of(previous_gray_) + bytes_of(diff_) + bytes_of(score_);
}

}  // namespace examples
