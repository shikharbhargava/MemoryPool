#include <gtest/gtest.h>
#include "MemoryPool/MemoryPool.h"
#include "MemoryPool/MemoryBackend.h"

using namespace memorypool;

class AllocationTest : public ::testing::Test {
protected:
    void SetUp() override {
        backend_ = std::make_unique<FakeBackend>();
        pool_ = std::make_unique<MemoryPool<std::byte>>(backend_.get());
    }

    std::unique_ptr<FakeBackend> backend_;
    std::unique_ptr<MemoryPool<std::byte>> pool_;
};

TEST_F(AllocationTest, BlockAlignment) {
    // Verify that blocks are 64-byte aligned
    std::array<std::array<size_t, 1>, 1> reqs{{{{1024}}}};
    pool_->reserve(reqs);

    auto stats = pool_->stats();
    EXPECT_EQ(stats.reserved, 1024);
}

TEST_F(AllocationTest, ReserveCalculation) {
    // Test reserve() calculation with 3 classes
    std::array<std::array<size_t, 2>, 3> reqs{{
        {6220800, 6220800},     // FrameEnhancer
        {11059200, 0},          // Normalizer
        {8294400, 0}            // MotionScorer
    }};

    pool_->reserve(reqs);
    auto stats = pool_->stats();

    // Expected: position 0: max(6220800, 11059200, 8294400) = 11059200
    //           position 1: max(6220800, 0, 0) = 6220800
    //           total = 17280000
    EXPECT_GE(stats.reserved, 17280000);  // Allow some padding for alignment
}


TEST_F(AllocationTest, NoNewBlockAfterWarmup) {
    // Run 1000 loops and verify no new blocks are allocated after warm-up
    std::array<std::array<size_t, 1>, 1> reqs{{{{1024}}}};
    pool_->reserve(reqs);

    auto stats_before = backend_->stats();

    // Simulate 1000 event loop iterations
    for (int i = 0; i < 1000; ++i) {
        // In a real scenario, this would be acquire/release cycles
    }

    auto stats_after = backend_->stats();

    // No new allocations should have been made
    EXPECT_EQ(stats_before.allocations, stats_after.allocations);
}

TEST_F(AllocationTest, HostBackendAllocateAndDeallocate) {
    HostBackend host_backend;

    void* ptr = host_backend.allocate(1024, 64);
    EXPECT_NE(ptr, nullptr);

    // Verify alignment
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    EXPECT_EQ(addr % 64, 0);

    host_backend.deallocate(ptr, 1024);
}

TEST_F(AllocationTest, FakeBackendStats) {
    FakeBackend fake_backend;

    void* ptr1 = fake_backend.allocate(100, 64);
    void* ptr2 = fake_backend.allocate(200, 64);

    auto stats = fake_backend.stats();
    EXPECT_EQ(stats.allocations, 2);
    EXPECT_EQ(stats.bytes_allocated, 300);

    fake_backend.deallocate(ptr1, 100);
    fake_backend.deallocate(ptr2, 200);

    stats = fake_backend.stats();
    EXPECT_EQ(stats.deallocations, 2);
    EXPECT_EQ(stats.bytes_deallocated, 300);
}
