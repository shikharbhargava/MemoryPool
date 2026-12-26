// Three classes, three threads, as described in the project requirements.
#include <algorithm>
#include <array>
#include <future>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "test_common.h"

using memorypool::MemoryPool;
using memorypool::ScratchScope;
using Pool = MemoryPool<std::byte>;
using Sizes = std::vector<std::size_t>;

namespace {

cv::Mat buffer(ScratchScope& s, std::size_t bytes) {
    return s.mat(1, static_cast<int>(bytes), CV_8UC1);
}

struct A {
    Pool* pool;
    void process() {
        ScratchScope s(*pool, {6 * MiB, 10 * MiB, 8 * MiB});
        cv::Mat a = buffer(s, 6 * MiB), b = buffer(s, 10 * MiB), c = buffer(s, 8 * MiB);
        a.setTo(1);
        b.setTo(2);
        c.setTo(3);
        EXPECT_EQ(a.at<uchar>(0), 1);  // no overlap
        EXPECT_EQ(b.at<uchar>(0), 2);
    }
};
struct B {
    Pool* pool;
    void process() {
        ScratchScope s(*pool, {6 * MiB});
        buffer(s, 6 * MiB).setTo(4);
    }
};
struct C {
    Pool* pool;
    void process() {
        ScratchScope s(*pool, {10 * MiB, 5 * MiB});
        cv::Mat a = buffer(s, 10 * MiB), b = buffer(s, 5 * MiB);
        a.setTo(5);
        b.setTo(6);
    }
};

struct Result {
    Sizes blocks;
    std::size_t reserved = 0, misses_after_warmup = 0;
};

/// Runs `loop` on a new thread and reports that thread's arena.
template <typename Loop>
Result on_thread(Pool& pool, Loop loop) {
    Result r;
    std::thread([&] {
        for (int i = 0; i < 2; ++i) loop();
        const std::size_t misses = pool.thread_stats().misses;
        for (int i = 0; i < 20; ++i) loop();
        r.misses_after_warmup = pool.thread_stats().misses - misses;
        r.blocks = pool.thread_block_sizes();
        r.reserved = pool.thread_stats().reserved;
    }).join();
    return r;
}

}  // namespace

TEST(Scenario, ThreeThreadsNeed24And24And15MiB) {
    Pool pool;
    // Objects are created on the main thread and used on another.
    A a1{&pool}, a2{&pool};
    B b1{&pool}, b2{&pool};
    C c1{&pool}, c3{&pool};

    std::promise<void> release;
    auto released = release.get_future().share();
    std::array<std::promise<Result>, 3> done;

    auto worker = [&](int index, auto loop) {
        return std::thread([&pool, &done, released, index, loop]() mutable {
            for (int i = 0; i < 20; ++i) loop();
            done[index].set_value(
                {pool.thread_block_sizes(), pool.thread_stats().reserved, 0});
            released.wait();
        });
    };
    std::thread t1 = worker(0, [=]() mutable { a1.process(); b1.process(); c1.process(); });
    std::thread t2 = worker(1, [=]() mutable { a2.process(); b2.process(); });
    std::thread t3 = worker(2, [=]() mutable { c3.process(); });

    const Result r1 = done[0].get_future().get();
    const Result r2 = done[1].get_future().get();
    const Result r3 = done[2].get_future().get();
    const auto total = pool.stats();
    release.set_value();
    t1.join();
    t2.join();
    t3.join();

    EXPECT_EQ(r1.blocks, (Sizes{10 * MiB, 8 * MiB, 6 * MiB}));
    EXPECT_EQ(r1.reserved, 24 * MiB);
    EXPECT_EQ(r2.blocks, (Sizes{10 * MiB, 8 * MiB, 6 * MiB}));
    EXPECT_EQ(r2.reserved, 24 * MiB);
    EXPECT_EQ(r3.blocks, (Sizes{10 * MiB, 5 * MiB}));
    EXPECT_EQ(r3.reserved, 15 * MiB);
    EXPECT_EQ(total.reserved, 63 * MiB);
    EXPECT_EQ(total.violations, 0u);
    EXPECT_EQ(pool.stats().reserved, 0u);  // arenas are freed when threads exit
}

TEST(Scenario, EveryCallOrderGivesTheSameBlocks) {
    std::array<int, 3> order{0, 1, 2};
    do {
        Pool pool;
        A a{&pool};
        B b{&pool};
        C c{&pool};
        const Result r = on_thread(pool, [&] {
            for (int k : order) {
                if (k == 0) a.process();
                if (k == 1) b.process();
                if (k == 2) c.process();
            }
        });
        EXPECT_EQ(r.blocks, (Sizes{10 * MiB, 8 * MiB, 6 * MiB}))
            << order[0] << order[1] << order[2];
        EXPECT_EQ(r.misses_after_warmup, 0u);
    } while (std::next_permutation(order.begin(), order.end()));
}

TEST(Scenario, MovedObjectReservesOnTheThreadThatRunsIt) {
    Pool pool;
    auto a = std::make_unique<A>(A{&pool});
    const Result first = on_thread(pool, [&] { a->process(); });
    const Result second = on_thread(pool, [&] { a->process(); });
    EXPECT_EQ(first.reserved, 24 * MiB);
    EXPECT_EQ(second.reserved, 24 * MiB);
}

// Whatever the mix and order of declarations, the arena must end up with the
// per-position maximum (largest first), never more.
TEST(Scenario, RandomDeclarationsGivePerPositionMaximum) {
    cv::RNG rng(7);
    for (int round = 0; round < 500; ++round) {
        Pool pool;
        Sizes expected;
        for (int call = 0; call < 8; ++call) {
            Sizes needs(rng.uniform(1, 5));
            for (auto& n : needs) n = 64 * rng.uniform(1, 9);
            {
                ScratchScope s(pool);
                pool.reserve(needs);
                std::vector<cv::Mat> mats;
                for (std::size_t n : needs) mats.push_back(buffer(s, n));
            }
            std::sort(needs.rbegin(), needs.rend());
            expected.resize(std::max(expected.size(), needs.size()), 0);
            for (std::size_t i = 0; i < needs.size(); ++i)
                expected[i] = std::max(expected[i], needs[i]);
            ASSERT_EQ(pool.thread_block_sizes(), expected) << "round " << round;
        }
        ASSERT_EQ(pool.stats().violations, 0u);
    }
}
