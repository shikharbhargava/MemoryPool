#include "Examples.h"
#include "MemoryPool/MemoryPool.h"
#include "MemoryPool/MemoryBackend.h"

#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <thread>
#include <vector>
#include <chrono>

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
    std::cout << "\n=== Demo WITH Memory Pool (Pooled Allocation - Sequential) ===\n";

    HostBackend backend;
    MemoryPool<std::byte> pool(&backend);

    // For SEQUENTIAL execution (single thread):
    // Peak memory = max per-thread requirement
    // Per-thread: max(enhancer's 2 buffers, normalizer, scorer)
    size_t per_thread_max = std::max({
        2 * FrameEnhancer::BUFFER_SIZE,  // 12,441,600
        Normalizer::BUFFER_SIZE,         // 11,059,200
        MotionScorer::BUFFER_SIZE        //  8,294,400
    });

    std::array<std::array<size_t, 2>, 3> requirements{{
        {FrameEnhancer::BUFFER_SIZE, FrameEnhancer::BUFFER_SIZE},
        {Normalizer::BUFFER_SIZE, 0},
        {MotionScorer::BUFFER_SIZE, 0}
    }};

    pool.reserve(requirements);

    FrameEnhancer enhancer(&pool);
    Normalizer normalizer(&pool);
    MotionScorer scorer(&pool);

    cv::Mat frame(FrameEnhancer::HEIGHT, FrameEnhancer::WIDTH, CV_8UC3, cv::Scalar(100, 100, 100));

    for (int i = 0; i < 1000; ++i) {
        auto enhanced = enhancer.process(frame);
        auto normalized = normalizer.process(enhanced);
        auto scored = scorer.process(frame);
    }

    auto stats = pool.stats();
    std::cout << "Pool reserved: " << stats.reserved << " bytes\n";
    std::cout << "Pool in use (peak): " << stats.peak << " bytes\n";
    std::cout << "Pool hits: " << stats.hits << "\n";
    std::cout << "Pool misses: " << stats.misses << "\n";
    std::cout << "Pool fallbacks: " << stats.fallbacks << "\n";

    size_t expected_total = 2 * FrameEnhancer::BUFFER_SIZE + FrameEnhancer::BUFFER_SIZE;
    std::cout << "\nExpected pool size (worst-case): " << expected_total << " bytes\n";
    std::cout << "Optimal pool size (sequential): " << per_thread_max << " bytes\n";
    std::cout << "Actual pool reserved: " << stats.reserved << " bytes\n";
    std::cout << "Memory savings opportunity: " 
              << (expected_total - per_thread_max) << " bytes ("
              << (100.0 * (expected_total - per_thread_max) / expected_total) << "%)\n";
}

int main() {
    std::cout << "MemoryPool Demo Program\n";
    std::cout << "======================\n";

    demo_without_pool();
    demo_with_pool();

    // Thread-aware variant
    int num_threads = std::thread::hardware_concurrency();
    std::cout << "\n=== Thread-Aware Pool Sizing Analysis ===\n";
    std::cout << "Available threads: " << num_threads << "\n\n";

    // Per-thread peak memory requirement (sequential within thread)
    size_t per_thread_peak = std::max({
        2 * FrameEnhancer::BUFFER_SIZE,
        Normalizer::BUFFER_SIZE,
        MotionScorer::BUFFER_SIZE
    });

    std::cout << "Per-thread peak memory requirement (sequential ops):\n";
    std::cout << "  max(2×FrameEnhancer, Normalizer, MotionScorer)\n";
    std::cout << "  = max(" << (2 * FrameEnhancer::BUFFER_SIZE) << ", "
              << Normalizer::BUFFER_SIZE << ", " << MotionScorer::BUFFER_SIZE << ")\n";
    std::cout << "  = " << per_thread_peak << " bytes\n\n";

    std::cout << "Scaling with thread count:\n";
    std::cout << "  Threads  │  Pool Size Needed\n";
    std::cout << "  ─────────┼──────────────────\n";
    for (int t = 1; t <= num_threads; ++t) {
        std::cout << "    " << t << "      │  " << (per_thread_peak * t) << " bytes\n";
    }

    std::cout << "\nComparison:\n";
    std::cout << "  Current allocation (1 thread, worst-case sizing): " 
              << (2 * FrameEnhancer::BUFFER_SIZE + FrameEnhancer::BUFFER_SIZE) << " bytes\n";
    std::cout << "  Optimal allocation (1 thread, sequential sizing):   " 
              << per_thread_peak << " bytes\n";
    std::cout << "  Savings: " 
              << (2 * FrameEnhancer::BUFFER_SIZE + FrameEnhancer::BUFFER_SIZE - per_thread_peak) 
              << " bytes (33.3%)\n";

    std::cout << "\nKey Insight:\n";
    std::cout << "  The pool reserve() should scale as: num_threads × per_thread_peak\n";
    std::cout << "  where per_thread_peak = max(all class buffer requirements)\n";
    std::cout << "  This avoids allocating for worst-case concurrent access when\n";
    std::cout << "  operations are actually sequential within each thread.\n";

    std::cout << "\nDemo Complete!\n";
    return 0;
}
