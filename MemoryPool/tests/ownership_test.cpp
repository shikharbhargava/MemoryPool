#include <memory>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include "test_common.h"

using memorypool::FakeBackend;
using memorypool::MemoryPool;
using memorypool::PoolConfig;
using memorypool::ScratchScope;
using memorypool::Span;
using memorypool::Violation;
using Pool = MemoryPool<std::byte>;

TEST(Allocation, MatUsesAlignedBackendMemoryAndReusesIt) {
    auto backend = std::make_shared<FakeBackend>();
    Pool pool(backend);
    const uchar* first = nullptr;
    for (int i = 0; i < 1000; ++i) {
        ScratchScope s(pool);
        cv::Mat m = s.mat(480, 640, CV_8UC3);
        ASSERT_EQ(reinterpret_cast<std::uintptr_t>(m.data) % 64, 0u);
        ASSERT_TRUE(m.isContinuous());
        if (i == 0) first = m.data;
        ASSERT_EQ(m.data, first);
    }
    EXPECT_EQ(backend->allocations(), 1u);
    EXPECT_EQ(pool.stats().hits, 999u);
    EXPECT_EQ(pool.stats().in_use, 0u);
}

TEST(Allocation, ReserveTakesTheMaximumAndNeverAddsUp) {
    Pool pool;
    pool.reserve({1024});
    pool.reserve({2048});
    EXPECT_EQ(pool.thread_stats().reserved, 2048u);
    pool.reserve({512, 512});
    EXPECT_EQ(pool.thread_stats().reserved, 2048u + 512u);
    pool.trim();
    EXPECT_EQ(pool.thread_stats().reserved, 0u);
}

TEST(Allocation, StrictLimitThrowsAndPoolStaysUsable) {
    PoolConfig config;
    config.byte_limit = 4096;
    config.strict = true;
    Pool pool(std::make_shared<FakeBackend>(), config);
    EXPECT_THROW(pool.reserve({MiB}), std::length_error);
    EXPECT_EQ(pool.thread_stats().reserved, 0u);
    ScratchScope s(pool);
    EXPECT_THROW(s.mat(1, static_cast<int>(MiB), CV_8UC1), std::length_error);
    EXPECT_FALSE(s.mat(16, 16, CV_8UC1).empty());
    EXPECT_EQ(pool.stats().violations, 0u);
}

TEST(Allocation, NonStrictLimitGrowsAndCounts) {
    PoolConfig config;
    config.byte_limit = 64;
    Pool pool(std::make_shared<FakeBackend>(), config);
    pool.reserve({1024});
    EXPECT_EQ(pool.stats().limit_exceeded, 1u);
    EXPECT_EQ(pool.stats().reserved, 1024u);
}

TEST(Allocation, RejectsEmptyRequests) {
    Pool pool;
    ScratchScope s(pool);
    EXPECT_THROW(s.mat(0, 10, CV_8UC1), std::invalid_argument);
    EXPECT_THROW(pool.reserve({0}), std::invalid_argument);
}

TEST(Allocation, FailedReserveLeavesConsistentAccounting) {
    struct FailingBackend : FakeBackend {
        int left = 1;
        void* allocate(std::size_t bytes, std::size_t alignment) override {
            if (left-- <= 0) throw std::bad_alloc();
            return FakeBackend::allocate(bytes, alignment);
        }
    };
    auto backend = std::make_shared<FailingBackend>();
    Pool pool(backend);
    EXPECT_THROW(pool.reserve({2048, 1024}), std::bad_alloc);
    EXPECT_EQ(pool.thread_stats().reserved, backend->bytes_live());
    EXPECT_EQ(pool.thread_block_sizes(), std::vector<std::size_t>{2048});
}

TEST(Guard, CopiesInsideTheScopeAreFine) {
    Pool pool;
    {
        ScratchScope s(pool);
        cv::Mat m = s.mat(64, 64, CV_8UC1);
        cv::Mat copy = m;
        cv::Mat roi = m(cv::Rect(0, 0, 8, 8));
        m = s.mat(32, 32, CV_8UC1);  // reassignment
    }
    EXPECT_EQ(pool.stats().violations, 0u);
    EXPECT_EQ(pool.stats().in_use, 0u);
}

TEST(Guard, EscapedCopyOrRoiIsReportedAndItsBlockIsNotReused) {
    Pool pool;
    std::vector<Violation> seen;
    pool.set_violation_handler([&](const Violation& v) { seen.push_back(v); });

    cv::Mat kept;
    {
        ScratchScope s(pool);
        cv::Mat m = s.mat(64, 64, CV_8UC1);
        m.setTo(7);
        kept = m(cv::Rect(0, 0, 8, 8));
    }
    ASSERT_EQ(seen.size(), 1u);
    EXPECT_EQ(seen[0].blocks, 1u);
    EXPECT_EQ(seen[0].bytes, 4096u);
    {
        ScratchScope s(pool);
        s.mat(64, 64, CV_8UC1).setTo(9);
    }
    EXPECT_EQ(kept.at<uchar>(0, 0), 7);
    kept.release();
    EXPECT_EQ(pool.stats().in_use, 0u);
}

TEST(Guard, ExceptionReturnsEveryBlock) {
    Pool pool;
    try {
        ScratchScope s(pool);
        cv::Mat m = s.mat(64, 64, CV_8UC1);
        auto span = s.get<Span<float>>(100u);
        throw std::runtime_error("boom");
    } catch (const std::runtime_error&) {
    }
    EXPECT_EQ(pool.stats().in_use, 0u);
    EXPECT_EQ(pool.stats().violations, 0u);
}

TEST(Guard, NestedScopesDoNotShareLiveBlocks) {
    Pool pool;
    ScratchScope outer(pool, {4096});
    cv::Mat a = outer.mat(64, 64, CV_8UC1);
    a.setTo(1);
    {
        ScratchScope inner(pool, {4096});
        cv::Mat b = inner.mat(64, 64, CV_8UC1);
        b.setTo(2);
        EXPECT_NE(a.data, b.data);
    }
    EXPECT_EQ(a.at<uchar>(0, 0), 1);
}

TEST(Guard, ReallocationOutsideAScopeIsCounted) {
    Pool pool;
    cv::Mat m;
    {
        ScratchScope s(pool);
        m = s.mat(8, 8, CV_8UC1);
    }
    const std::size_t before = ScratchScope::fallback_count();
    m.create(16, 16, CV_8UC1);  // inherited allocator, no scope
    EXPECT_EQ(ScratchScope::fallback_count(), before + 1);
    EXPECT_EQ(pool.stats().in_use, 0u);
}

TEST(Guard, PoisonFillsReturnedBlocks) {
    PoolConfig config;
    config.poison = true;
    Pool pool(std::make_shared<FakeBackend>(), config);
    for (int i = 0; i < 2; ++i) {
        ScratchScope s(pool);
        cv::Mat m = s.mat(1, 64, CV_8UC1);
        if (i == 1) EXPECT_EQ(m.at<uchar>(0), 0xCD);
        m.setTo(1);
    }
}

TEST(Lifetime, EscapedMatOutlivesThreadPoolAndBackendHandle) {
    auto backend = std::make_shared<FakeBackend>();
    cv::Mat late;
    {
        Pool pool(backend);
        std::thread([&] {
            ScratchScope s(pool);
            cv::Mat m = s.mat(32, 32, CV_32FC1);
            m.setTo(3.f);
            late = m;
        }).join();
        EXPECT_EQ(pool.stats().violations, 1u);
    }
    EXPECT_EQ(late.at<float>(31, 31), 3.f);
    EXPECT_EQ(backend->deallocations(), 0u);
    late.release();
    EXPECT_EQ(backend->bytes_live(), 0u);
}

TEST(Types, MatViewsAndSpan) {
    Pool pool;
    ScratchScope s(pool);
    auto typed = s.get<cv::Mat_<float>>(4, 4);
    typed(0, 0) = 1.f;
    auto plain = s.get<cv::Mat>(4, 4, CV_8UC3);
    auto span = s.get<Span<int>>(10u);
    span[9] = 5;
    EXPECT_EQ(plain.type(), CV_8UC3);
    EXPECT_EQ(typed.type(), CV_32FC1);
    EXPECT_EQ(span.size(), 10u);
}

TEST(Types, FloatPoolServesOnlyFloat) {
    MemoryPool<> pool;
    ScratchScope s(pool);
    EXPECT_FALSE(s.mat(8, 8, CV_32FC3).empty());
    EXPECT_EQ(s.get<Span<float>>(8u).size(), 8u);
    EXPECT_THROW(s.mat(8, 8, CV_8UC1), std::invalid_argument);
    EXPECT_THROW(s.get<Span<int>>(8u), std::invalid_argument);
}

TEST(Threads, StressWithEscapesReleasedOnOtherThreads) {
    Pool pool;
    std::vector<std::vector<cv::Mat>> escaped(4);
    auto work = [&](int t) {
        for (int i = 0; i < 300; ++i) {
            ScratchScope s(pool, {4096, 1024});
            cv::Mat a = s.mat(64, 64, CV_8UC1);
            cv::Mat b = s.mat(32, 32, CV_8UC1);
            a.setTo(t);
            b.setTo(t + 1);
            ASSERT_EQ(cv::countNonZero(a != t), 0);
            if (i % 100 == 0) escaped[t].push_back(a);
            (void)pool.stats();
        }
    };
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) threads.emplace_back(work, t);
    for (auto& t : threads) t.join();
    EXPECT_EQ(pool.stats().violations, 12u);
    std::thread([&] { escaped.clear(); }).join();
}

TEST(Guard, UMatOfAPooledMatKeepsTheBlock) {
    Pool pool;
    pool.set_violation_handler([](const Violation&) {});
    cv::UMat kept;
    {
        ScratchScope s(pool);
        cv::Mat m = s.mat(64, 64, CV_8UC1);
        m.setTo(5);
        kept = m.getUMat(cv::ACCESS_READ);
    }
    EXPECT_EQ(pool.stats().violations, 1u);
    {
        ScratchScope s(pool);
        s.mat(64, 64, CV_8UC1).setTo(9);
    }
    EXPECT_EQ(cv::sum(kept)[0], 5 * 64 * 64);
    kept.release();
    EXPECT_EQ(pool.stats().in_use, 0u);
}
