#include "MemoryPool/Examples.h"
#include "MemoryPool/MemoryPool.h"
#include "MemoryPool/ScratchScope.h"

#include <cstring>
#include <algorithm>
#include <opencv2/imgproc.hpp>

namespace memorypool {

FrameEnhancer::FrameEnhancer(MemoryPool<std::byte>* pool)
    : pool_(pool) {
    if (!pool_) {
        bright_buffer_ = cv::Mat(HEIGHT, WIDTH, CV_8UC3);
        contrast_buffer_ = cv::Mat(HEIGHT, WIDTH, CV_8UC3);
    }
}

cv::Mat FrameEnhancer::process(const cv::Mat& input) {
    if (pool_) {
        ScratchScope scope(pool_);
        auto bright = scope.get_mat_8uc3(HEIGHT, WIDTH);
        auto contrast = scope.get_mat_8uc3(HEIGHT, WIDTH);
        
        // Simple enhancement: increase brightness
        cv::Mat output = bright.clone();
        for (int i = 0; i < output.rows; ++i) {
            for (int j = 0; j < output.cols; ++j) {
                cv::Vec3b pixel = output.at<cv::Vec3b>(i, j);
                pixel[0] = std::min(255, (int)pixel[0] + 20);
                pixel[1] = std::min(255, (int)pixel[1] + 20);
                pixel[2] = std::min(255, (int)pixel[2] + 20);
                output.at<cv::Vec3b>(i, j) = pixel;
            }
        }
        return output;
    } else {
        // Use pre-allocated members
        cv::Mat output = input.clone();
        for (int i = 0; i < output.rows; ++i) {
            for (int j = 0; j < output.cols; ++j) {
                cv::Vec3b pixel = output.at<cv::Vec3b>(i, j);
                pixel[0] = std::min(255, (int)pixel[0] + 20);
                pixel[1] = std::min(255, (int)pixel[1] + 20);
                pixel[2] = std::min(255, (int)pixel[2] + 20);
                output.at<cv::Vec3b>(i, j) = pixel;
            }
        }
        return output;
    }
}

Normalizer::Normalizer(MemoryPool<std::byte>* pool)
    : pool_(pool) {
    if (!pool_) {
        normalized_buffer_ = cv::Mat(HEIGHT, WIDTH, CV_32FC3);
    }
}

cv::Mat Normalizer::process(const cv::Mat& input) {
    if (pool_) {
        ScratchScope scope(pool_);
        auto normalized = scope.get_mat_32fc3(HEIGHT, WIDTH);
        
        // Simple normalization: convert to float and normalize to [0, 1]
        cv::Mat output = normalized.clone();
        input.convertTo(output, CV_32FC3, 1.0 / 255.0);
        return output;
    } else {
        // Use pre-allocated member
        input.convertTo(normalized_buffer_, CV_32FC3, 1.0 / 255.0);
        return normalized_buffer_.clone();
    }
}

MotionScorer::MotionScorer(MemoryPool<std::byte>* pool)
    : pool_(pool) {
    if (!pool_) {
        accumulator_ = cv::Mat(HEIGHT, WIDTH, CV_32FC1, cv::Scalar(0));
    }
}

cv::Mat MotionScorer::process(const cv::Mat& frame) {
    if (pool_) {
        ScratchScope scope(pool_);
        auto accumulator = scope.get_mat_32fc1(HEIGHT, WIDTH);
        
        // Zero the accumulator
        accumulator.setTo(cv::Scalar(0));
        
        if (!previous_frame_.empty()) {
            // Simple motion scoring: sum of absolute differences
            cv::Mat gray, prev_gray;
            cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
            cv::cvtColor(previous_frame_, prev_gray, cv::COLOR_BGR2GRAY);
            
            cv::Mat diff;
            cv::absdiff(gray, prev_gray, diff);
            diff.convertTo(accumulator, CV_32FC1);
        }
        
        previous_frame_ = frame.clone();
        return accumulator.clone();
    } else {
        // Use pre-allocated member
        accumulator_.setTo(cv::Scalar(0));
        
        if (!previous_frame_.empty()) {
            cv::Mat gray, prev_gray;
            cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
            cv::cvtColor(previous_frame_, prev_gray, cv::COLOR_BGR2GRAY);
            
            cv::Mat diff;
            cv::absdiff(gray, prev_gray, diff);
            diff.convertTo(accumulator_, CV_32FC1);
        }
        
        previous_frame_ = frame.clone();
        return accumulator_.clone();
    }
}

}  // namespace memorypool
