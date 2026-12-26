#include "Examples.h"
#include "test_common.h"

using memorypool::MemoryPool;
using memorypool::MemoryPoolPtr;
using memorypool::PoolConfig;

namespace
{
bool same(const cv::Mat& a, const cv::Mat& b)
{
  return a.size() == b.size() && a.type() == b.type() &&
    cv::norm(a, b, cv::NORM_INF) == 0.0;
}
}  // namespace

TEST(Examples, PooledOutputEqualsMemberOutputWithPoisonOn)
{
  PoolConfig config;
  config.poison = true;
  MemoryPoolPtr<std::byte> pool = std::make_shared<MemoryPool<std::byte>>(std::make_shared<memorypool::FakeBackend>(), config);
  examples::FrameEnhancer e0, e1(pool);
  examples::Normalizer n0, n1(pool);
  examples::MotionScorer m0, m1(pool);
  cv::Mat frame(120, 160, CV_8UC3);
  cv::RNG rng(1);
  for (int i = 0; i < 5; ++i)
  {
    rng.fill(frame, cv::RNG::UNIFORM, 0, 256);
    EXPECT_TRUE(same(e0.process(frame), e1.process(frame)));
    EXPECT_TRUE(same(n0.process(frame), n1.process(frame)));
    EXPECT_TRUE(same(m0.process(frame), m1.process(frame)));
  }
  EXPECT_EQ(pool->stats().violations, 0u);
  EXPECT_GT(pool->stats().hits, 0u);
  EXPECT_EQ(e1.member_bytes() + n1.member_bytes() + m1.member_bytes(), 0u);
}

TEST(Examples, WritesIntoBuffersTheCallerBorrows)
{
  MemoryPoolPtr<std::byte> pool = std::make_shared<MemoryPool<std::byte>>();
  examples::FrameEnhancer e0, e1(pool);
  examples::Normalizer n;
  examples::MotionScorer m0, m1(pool);
  cv::Mat frame(120, 160, CV_8UC3);
  cv::RNG rng(2);
  const std::size_t fallbacks = memorypool::ScratchScope::fallback_count();
  for (int i = 0; i < 3; ++i)
  {
    rng.fill(frame, cv::RNG::UNIFORM, 0, 256);
    memorypool::ScratchScope scope(*pool);
    cv::Mat enhanced = scope.mat(frame.rows, frame.cols, CV_8UC3);
    cv::Mat normalized = scope.mat(frame.rows, frame.cols, CV_32FC3);
    cv::Mat score = scope.mat(frame.rows, frame.cols, CV_32FC1);
    const uchar* before[] = { enhanced.data, normalized.data, score.data };
    e1.process(frame, enhanced);
    n.process(enhanced, normalized);
    m1.process(frame, score);
    EXPECT_EQ(enhanced.data, before[0]);
    EXPECT_EQ(normalized.data, before[1]);
    EXPECT_EQ(score.data, before[2]);
    EXPECT_TRUE(same(enhanced, e0.process(frame)));
    EXPECT_TRUE(same(score, m0.process(frame)));
  }
  EXPECT_EQ(memorypool::ScratchScope::fallback_count(), fallbacks);
  EXPECT_EQ(pool->stats().violations, 0u);
}

TEST(Examples, OneStepNormalisationMatchesScaleThenSubtract)
{
  cv::Mat ramp(1, 256, CV_8UC3);
  for (int i = 0; i < 256; ++i) ramp.at<cv::Vec3b>(0, i) = cv::Vec3b::all(static_cast<uchar>(i));
  cv::Mat scaled, expected;
  ramp.convertTo(scaled, CV_32FC3, 1.0 / 255.0);
  cv::subtract(scaled, cv::Scalar(0.5, 0.5, 0.5), expected);
  EXPECT_LE(cv::norm(examples::Normalizer().process(ramp), expected, cv::NORM_INF), 1e-6);
}
