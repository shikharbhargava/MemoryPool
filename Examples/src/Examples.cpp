#include "Examples.h"

#include <opencv2/imgproc.hpp>

namespace examples {

using memorypool::ScratchScope;

namespace {
std::size_t bytes_of(const cv::Mat& m) { return m.total() * m.elemSize(); }
}  // namespace

// ---- FrameEnhancer ---------------------------------------------------------

void FrameEnhancer::run(const cv::Mat& input, cv::Mat& bright, cv::Mat& contrast,
                        cv::Mat& out) const {
    input.convertTo(bright, CV_8U, 1.0, 20.0);
    input.convertTo(contrast, CV_8U, 1.2);
    cv::addWeighted(bright, 0.5, contrast, 0.5, 0.0, out);
}

cv::Mat FrameEnhancer::process(const cv::Mat& input) const {
    cv::Mat out;
    if (!pool_) {
        run(input, bright_, contrast_, out);
        return out;
    }
    const std::size_t n = bytes_of(input);
    ScratchScope scope(*pool_, {n, n});
    cv::Mat bright = scope.mat(input.rows, input.cols, input.type());
    cv::Mat contrast = scope.mat(input.rows, input.cols, input.type());
    run(input, bright, contrast, out);
    return out;
}

std::size_t FrameEnhancer::member_bytes() const { return bytes_of(bright_) + bytes_of(contrast_); }

// ---- Normalizer ------------------------------------------------------------

void Normalizer::run(const cv::Mat& input, cv::Mat& scaled, cv::Mat& out) const {
    input.convertTo(scaled, CV_32FC3, 1.0 / 255.0);
    cv::subtract(scaled, cv::Scalar(0.5, 0.5, 0.5), out);
}

cv::Mat Normalizer::process(const cv::Mat& input) const {
    cv::Mat out;
    if (!pool_) {
        run(input, scaled_, out);
        return out;
    }
    ScratchScope scope(*pool_, {input.total() * CV_ELEM_SIZE(CV_32FC3)});
    cv::Mat scaled = scope.mat(input.rows, input.cols, CV_32FC3);
    run(input, scaled, out);
    return out;
}

std::size_t Normalizer::member_bytes() const { return bytes_of(scaled_); }

// ---- MotionScorer ----------------------------------------------------------

void MotionScorer::run(const cv::Mat& frame, cv::Mat& gray, cv::Mat& previous_gray, cv::Mat& diff,
                       cv::Mat& score) const {
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(previous_.empty() ? frame : previous_, previous_gray, cv::COLOR_BGR2GRAY);
    cv::absdiff(gray, previous_gray, diff);
    diff.convertTo(score, CV_32FC1);
}

cv::Mat MotionScorer::process(const cv::Mat& frame) {
    cv::Mat out;
    if (!pool_) {
        run(frame, gray_, previous_gray_, diff_, score_);
        out = score_.clone();
    } else {
        const std::size_t n = frame.total();
        ScratchScope scope(*pool_, {n, n, n, n * sizeof(float)});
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

std::size_t MotionScorer::member_bytes() const {
    return bytes_of(gray_) + bytes_of(previous_gray_) + bytes_of(diff_) + bytes_of(score_);
}

}  // namespace examples
