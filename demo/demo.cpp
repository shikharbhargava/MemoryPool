#include "MemoryPool/MemoryPool.h"
#include "MemoryPool/MemoryBackend.h"
#include "MemoryPool/Examples.h"

#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

using namespace memorypool;

void demo_without_pool() {
    std::cout << "\n=== Demo WITHOUT Memory Pool (Mutable Members) ===\n";

    FrameEnhancer enhancer;
    Normalizer normalizer;
    MotionScorer scorer;

    // Create a test frame
    cv::Mat frame(FrameEnhancer::HEIGHT, FrameEnhancer::WIDTH, CV_8UC3, cv::Scalar(100, 100, 100));

    // Warm up: run 1000 iterations
    for (int i = 0; i < 1000; ++i) {
        auto enhanced = enhancer.process(frame);
        auto normalized = normalizer.process(enhanced);
        auto scored = scorer.process(frame);
    }

    // Calculate memory held by mutable members
    size_t enhancer_mem = 2 * FrameEnhancer::BUFFER_SIZE;  // 2 variants
    size_t normalizer_mem = Normalizer::BUFFER_SIZE;
    size_t scorer_mem = MotionScorer::BUFFER_SIZE;
    size_t total_before = enhancer_mem + normalizer_mem + scorer_mem;

    std::cout << "FrameEnhancer (2 buffers): " << enhancer_mem << " bytes\n";
    std::cout << "Normalizer: " << normalizer_mem << " bytes\n";
    std::cout << "MotionScorer: " << scorer_mem << " bytes\n";
    std::cout << "Total held (mutable members): " << total_before << " bytes\n";
}

void demo_with_pool() {
    std::cout << "\n=== Demo WITH Memory Pool (Pooled Allocation) ===\n";

    HostBackend backend;
    MemoryPool<std::byte> pool(&backend);

    // Configure the pool with class requirements
    std::array<std::array<size_t, 2>, 3> requirements{{
        {FrameEnhancer::BUFFER_SIZE, FrameEnhancer::BUFFER_SIZE},  // FrameEnhancer (2 buffers)
        {Normalizer::BUFFER_SIZE, 0},                              // Normalizer (1 buffer)
        {MotionScorer::BUFFER_SIZE, 0}                             // MotionScorer (1 buffer)
    }};

    pool.reserve(requirements);

    FrameEnhancer enhancer(&pool);
    Normalizer normalizer(&pool);
    MotionScorer scorer(&pool);

    // Create a test frame
    cv::Mat frame(FrameEnhancer::HEIGHT, FrameEnhancer::WIDTH, CV_8UC3, cv::Scalar(100, 100, 100));

    // Warm up: run 1000 iterations
    for (int i = 0; i < 1000; ++i) {
        auto enhanced = enhancer.process(frame);
        auto normalized = normalizer.process(enhanced);
        auto scored = scorer.process(frame);
    }

    // Report pool statistics
    auto stats = pool.stats();
    std::cout << "Pool reserved: " << stats.reserved << " bytes\n";
    std::cout << "Pool in use (peak): " << stats.peak << " bytes\n";
    std::cout << "Pool hits: " << stats.hits << "\n";
    std::cout << "Pool misses: " << stats.misses << "\n";
    std::cout << "Pool fallbacks: " << stats.fallbacks << "\n";

    // Calculate expected pool size
    size_t expected_total = 2 * FrameEnhancer::BUFFER_SIZE +  // position 0: max(6220800, 11059200, 8294400)
                            FrameEnhancer::BUFFER_SIZE;        // position 1: max(6220800, 0, 0)
    std::cout << "\nExpected pool size: " << expected_total << " bytes\n";
    std::cout << "Actual pool reserved: " << stats.reserved << " bytes\n";
}

int main() {
    std::cout << "MemoryPool Demo Program\n";
    std::cout << "======================\n";

    demo_without_pool();
    demo_with_pool();

    std::cout << "\nDemo Complete!\n";
    return 0;
}
