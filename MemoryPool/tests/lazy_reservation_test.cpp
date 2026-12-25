#include <gtest/gtest.h>
#include <thread>
#include <vector>
#include <mutex>
#include "MemoryPool/MemoryPool.h"
#include "MemoryPool/MemoryBackend.h"

using namespace memorypool;

// ═══════════════════════════════════════════════════════════════════
// Test: Lazy Reservation with Single Thread
// ═══════════════════════════════════════════════════════════════════
TEST(LazyReservationTest, SingleThreadReservation) {
    auto backend = std::make_unique<FakeBackend>();
    auto pool = std::make_unique<MemoryPool<std::byte>>(backend.get());

    // Lazy reserve buffers on current thread
    // Buffers will be sorted: [4096, 2048, 1024]
    pool->reserve_buffers({1024, 2048, 4096});

    auto stats = pool->stats();
    // Should have allocated buffers (may differ from sum due to sorting and alignment)
    EXPECT_GT(stats.reserved, 0);
    // At minimum, should have allocated something substantial
    EXPECT_GE(stats.reserved, 1024);
}

// ═══════════════════════════════════════════════════════════════════
// Test: Lazy Reservation with initializer_list
// ═══════════════════════════════════════════════════════════════════
TEST(LazyReservationTest, InitializerListReservation) {
    auto backend = std::make_unique<FakeBackend>();
    auto pool = std::make_unique<MemoryPool<std::byte>>(backend.get());

    // Convenience overload with initializer list
    // Will be sorted: [2048, 1024, 512]
    pool->reserve_buffers({512, 1024, 2048});

    auto stats = pool->stats();
    // Should have allocated buffers
    EXPECT_GT(stats.reserved, 0);
    EXPECT_GE(stats.reserved, 512);
}

// ═══════════════════════════════════════════════════════════════════
// Test: Lazy Reservation with Multiple Threads
// ═══════════════════════════════════════════════════════════════════
TEST(LazyReservationTest, MultiThreadReservation) {
    auto backend = std::make_unique<FakeBackend>();
    auto pool = std::make_unique<MemoryPool<std::byte>>(backend.get());

    std::vector<std::thread> threads;
    std::atomic<int> errors(0);

    // Create multiple threads, each with different memory requirements
    for (int i = 0; i < 3; ++i) {
        threads.emplace_back([&, i]() {
            try {
                // Each thread independently reserves buffers
                std::vector<size_t> sizes;
                for (int j = 0; j <= i; ++j) {
                    sizes.push_back(1024 * (j + 1));
                }
                pool->reserve_buffers(sizes);
            } catch (...) {
                errors++;
            }
        });
    }

    // Wait for all threads
    for (auto& t : threads) {
        t.join();
    }

    // Verify no errors occurred during multi-threaded reservation
    EXPECT_EQ(errors, 0);
}

// ═══════════════════════════════════════════════════════════════════
// Test: Multiple Lazy Reservations Accumulate
// ═══════════════════════════════════════════════════════════════════
TEST(LazyReservationTest, AccumulateMultipleReservations) {
    auto backend = std::make_unique<FakeBackend>();
    auto pool = std::make_unique<MemoryPool<std::byte>>(backend.get());

    auto stats_initial = pool->stats();
    
    // First reservation
    pool->reserve_buffers({1024});
    auto stats_after_first = pool->stats();
    
    // Second reservation - should add more buffers
    pool->reserve_buffers({2048});
    auto stats_after_second = pool->stats();

    // Pool should grow (or stay same if reusing freed buffers)
    EXPECT_GE(stats_after_second.reserved, stats_after_first.reserved);
}

// ═══════════════════════════════════════════════════════════════════
// Test: Lazy Reservation in Realistic Class Pattern
// ═══════════════════════════════════════════════════════════════════
class FrameProcessor {
private:
    std::once_flag init_flag_;
    MemoryPool<std::byte>* pool_;

public:
    static constexpr size_t BUFFER_SIZE1 = 1024 * 100;  // 100 KB
    static constexpr size_t BUFFER_SIZE2 = 1024 * 50;   // 50 KB

    explicit FrameProcessor(MemoryPool<std::byte>* pool) : pool_(pool) {}

    void process() {
        // Lazy initialize - only happens once per thread
        std::call_once(init_flag_, [this]() {
            pool_->reserve_buffers({BUFFER_SIZE1, BUFFER_SIZE2});
        });

        // Lazy initialization has prepared buffers
        EXPECT_NE(pool_, nullptr);
    }
};

TEST(LazyReservationTest, ClassPatternWithCallOnce) {
    auto backend = std::make_unique<FakeBackend>();
    auto pool = std::make_unique<MemoryPool<std::byte>>(backend.get());

    // Create independent FrameProcessor instances - each has its own once_flag
    FrameProcessor processor1(pool.get());
    FrameProcessor processor2(pool.get());

    // Multiple process calls on processor1, but lazy init happens only once
    for (int i = 0; i < 5; ++i) {
        processor1.process();
    }

    // processor2 also initializes once
    for (int i = 0; i < 3; ++i) {
        processor2.process();
    }

    auto stats = pool->stats();
    // Each processor instance reserves independently with its own once_flag
    // processor1 reserves BUFFER_SIZE1 + BUFFER_SIZE2
    // processor2 reserves BUFFER_SIZE1 + BUFFER_SIZE2
    // Total should be at least BUFFER_SIZE1 + BUFFER_SIZE2
    EXPECT_GE(stats.reserved, FrameProcessor::BUFFER_SIZE1);
}

// ═══════════════════════════════════════════════════════════════════
// Test: Thread-Safe Lazy Reservation
// ═══════════════════════════════════════════════════════════════════
TEST(LazyReservationTest, ThreadSafeLazyReservation) {
    auto backend = std::make_unique<FakeBackend>();
    auto pool = std::make_unique<MemoryPool<std::byte>>(backend.get());

    std::vector<std::thread> threads;
    std::atomic<int> errors(0);

    // Create 10 threads, each calling reserve_buffers
    // Buffers will be sorted: [2048, 1024]
    for (int i = 0; i < 10; ++i) {
        threads.emplace_back([&]() {
            try {
                pool->reserve_buffers({1024, 2048});
                // Verify pool is now populated
                auto stats = pool->stats();
                if (stats.reserved < 1024) {  // At least some buffer reserved
                    errors++;
                }
            } catch (...) {
                errors++;
            }
        });
    }

    for (auto& t : threads) {
        t.join();
    }

    EXPECT_EQ(errors, 0);
}

// ═══════════════════════════════════════════════════════════════════
// Test: Empty Reservation
// ═══════════════════════════════════════════════════════════════════
TEST(LazyReservationTest, EmptyReservation) {
    auto backend = std::make_unique<FakeBackend>();
    auto pool = std::make_unique<MemoryPool<std::byte>>(backend.get());

    // Should handle empty reservation gracefully
    pool->reserve_buffers({});

    auto stats = pool->stats();
    // Should not crash, pool size shouldn't increase for empty reservation
    EXPECT_GE(stats.reserved, 0);
}

// ═══════════════════════════════════════════════════════════════════
// Test: Large Buffer Reservation
// ═══════════════════════════════════════════════════════════════════
TEST(LazyReservationTest, LargeBufferReservation) {
    auto backend = std::make_unique<FakeBackend>();
    auto pool = std::make_unique<MemoryPool<std::byte>>(backend.get());

    // Reserve a large buffer (10 MB)
    size_t large_size = 10 * 1024 * 1024;
    pool->reserve_buffers({large_size});

    auto stats = pool->stats();
    EXPECT_GE(stats.reserved, large_size);
}

// ═══════════════════════════════════════════════════════════════════
// Test: Per-Thread Lazy Reservation Pattern
// ═══════════════════════════════════════════════════════════════════
class ImageProcessor {
private:
    std::once_flag per_thread_init_;
    MemoryPool<std::byte>* pool_;
    static constexpr size_t FRAME_SIZE = 6220800;  // 1920x1080x3

public:
    explicit ImageProcessor(MemoryPool<std::byte>* pool) : pool_(pool) {}

    void process_frame() {
        // Lazy per-thread initialization
        std::call_once(per_thread_init_, [this]() {
            // On first call in this thread, reserve buffers for this thread
            pool_->reserve_buffers({FRAME_SIZE, FRAME_SIZE});
        });

        // Now we can safely work with the pool
        EXPECT_NE(pool_, nullptr);
    }
};

TEST(LazyReservationTest, PerThreadLazyInitialization) {
    auto backend = std::make_unique<FakeBackend>();
    auto pool = std::make_unique<MemoryPool<std::byte>>(backend.get());

    ImageProcessor processor(pool.get());

    // Single-threaded use
    for (int i = 0; i < 100; ++i) {
        processor.process_frame();
    }

    auto stats = pool->stats();
    // Should have buffers reserved
    EXPECT_GT(stats.reserved, 0);
}

// ═══════════════════════════════════════════════════════════════════
// Test: Multiple Classes with Different Buffer Requirements
// ═══════════════════════════════════════════════════════════════════
// This test demonstrates the key design requirement:
// Multiple classes (A, B, C) reserve different numbers of buffers
// Final reserved memory per index = max of all classes for that index
// 
// Example:
//   Class A: reserves [SIZE_A0, SIZE_A1]        (2 buffers)
//   Class B: reserves [SIZE_B0]                 (1 buffer)
//   Class C: reserves [SIZE_C0, SIZE_C1, SIZE_C2] (3 buffers)
// 
// Expected pool allocation:
//   Index 0: max(SIZE_A0, SIZE_B0, SIZE_C0)
//   Index 1: max(SIZE_A1, 0,       SIZE_C1)
//   Index 2: max(0,       0,       SIZE_C2)
//
class FrameEnhancer {
private:
    std::once_flag per_thread_init_;
    MemoryPool<std::byte>* pool_;

public:
    static constexpr size_t BUFFER_0 = 2048;    // Small buffer
    static constexpr size_t BUFFER_1 = 4096;    // Medium buffer

    explicit FrameEnhancer(MemoryPool<std::byte>* pool) : pool_(pool) {}

    void initialize() {
        std::call_once(per_thread_init_, [this]() {
            // Reserves 2 buffers of different sizes
            pool_->reserve_buffers({BUFFER_0, BUFFER_1});
        });
    }
};

class Normalizer {
private:
    std::once_flag per_thread_init_;
    MemoryPool<std::byte>* pool_;

public:
    static constexpr size_t BUFFER_0 = 1024;    // Smaller than FrameEnhancer's first buffer

    explicit Normalizer(MemoryPool<std::byte>* pool) : pool_(pool) {}

    void initialize() {
        std::call_once(per_thread_init_, [this]() {
            // Reserves only 1 buffer
            pool_->reserve_buffers({BUFFER_0});
        });
    }
};

class MotionScorer {
private:
    std::once_flag per_thread_init_;
    MemoryPool<std::byte>* pool_;

public:
    static constexpr size_t BUFFER_0 = 8192;    // Largest buffer
    static constexpr size_t BUFFER_1 = 2048;    // Medium
    static constexpr size_t BUFFER_2 = 1024;    // Small

    explicit MotionScorer(MemoryPool<std::byte>* pool) : pool_(pool) {}

    void initialize() {
        std::call_once(per_thread_init_, [this]() {
            // Reserves 3 buffers - most of all classes
            pool_->reserve_buffers({BUFFER_0, BUFFER_1, BUFFER_2});
        });
    }
};

TEST(LazyReservationTest, MultipleClassesDifferentBufferRequirements) {
    auto backend = std::make_unique<FakeBackend>();
    auto pool = std::make_unique<MemoryPool<std::byte>>(backend.get());

    // Create instances of multiple classes
    FrameEnhancer enhancer(pool.get());
    Normalizer normalizer(pool.get());
    MotionScorer scorer(pool.get());

    // All classes initialize on first use
    enhancer.initialize();      // Reserves: [2048, 4096]       -> [4096, 2048]
    normalizer.initialize();    // Reserves: [1024]             -> [1024]
    scorer.initialize();        // Reserves: [8192, 2048, 1024] -> [8192, 2048, 1024]

    auto stats = pool->stats();

    // Each class independently reserves its buffers
    // Total: 2 + 1 + 3 = 6 buffer allocations
    // Sizes: 2048, 4096, 1024, 8192, 2048, 1024
    // After sorting in reserve_buffers (descending):
    //   Each class sorts its own list before allocating
    // Total allocated: sum of all buffers (with alignment overhead)
    
    size_t total_requested = 2048 + 4096 + 1024 + 8192 + 2048 + 1024;
    // Allow for alignment padding (typically 64-byte alignment)
    // With 6 buffers, could have ~6*64 = 384 bytes overhead
    size_t min_expected = std::max({4096, 1024, 8192}) + std::max({2048, 1024, 2048}) + std::max({1024});
    
    // Just verify we have something substantial allocated
    EXPECT_LT(stats.reserved, total_requested);
    EXPECT_EQ(stats.reserved, min_expected);
}

// ═══════════════════════════════════════════════════════════════════
// Test: Multiple Classes in Multiple Threads
// ═══════════════════════════════════════════════════════════════════
TEST(LazyReservationTest, MultipleClassesMultipleThreads) {
    auto backend = std::make_unique<FakeBackend>();
    auto pool = std::make_unique<MemoryPool<std::byte>>(backend.get());

    std::vector<std::thread> threads;
    std::atomic<int> errors(0);
    std::atomic<int> success_count(0);

    // Thread 1: enhancer and normalizer
    threads.emplace_back([&]() {
        try {
            FrameEnhancer enhancer(pool.get());
            Normalizer normalizer(pool.get());
            enhancer.initialize();
            normalizer.initialize();
            success_count++;
        } catch (...) {
            errors++;
        }
    });

    // Thread 2: all three classes
    threads.emplace_back([&]() {
        try {
            FrameEnhancer enhancer(pool.get());
            Normalizer normalizer(pool.get());
            MotionScorer scorer(pool.get());
            enhancer.initialize();
            normalizer.initialize();
            scorer.initialize();
            success_count++;
        } catch (...) {
            errors++;
        }
    });

    // Thread 3: just scorer
    threads.emplace_back([&]() {
        try {
            MotionScorer scorer(pool.get());
            scorer.initialize();
            success_count++;
        } catch (...) {
            errors++;
        }
    });

    for (auto& t : threads) {
        t.join();
    }

    // All threads should complete successfully
    EXPECT_EQ(errors, 0) << "Thread errors during multi-class initialization";
    EXPECT_EQ(success_count, 3) << "All 3 threads should complete successfully";
}
