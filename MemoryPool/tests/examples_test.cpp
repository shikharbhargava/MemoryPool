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
