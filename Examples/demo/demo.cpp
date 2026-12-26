// All figures printed here are measured, not computed from constants.

#include <future>
#include <iostream>
#include <thread>
#include <vector>

#include "Examples.h"

using memorypool::MemoryPool;

namespace {

constexpr double MiB = 1024.0 * 1024.0;

struct Pipeline {
    examples::FrameEnhancer enhancer;
    examples::Normalizer normalizer;
    examples::MotionScorer scorer;

    explicit Pipeline(MemoryPool<std::byte>* pool = nullptr)
        : enhancer(pool), normalizer(pool), scorer(pool) {}

    void run(const cv::Mat& frame) {
        const cv::Mat enhanced = enhancer.process(frame);
        normalizer.process(enhanced);
        scorer.process(frame);
    }
    std::size_t member_bytes() const {
        return enhancer.member_bytes() + normalizer.member_bytes() + scorer.member_bytes();
    }
};

}  // namespace

int main() {
    const cv::Mat frame(1080, 1920, CV_8UC3, cv::Scalar(100, 120, 140));
    constexpr int kThreads = 3;
    constexpr int kLoops = 20;

    Pipeline members;
    for (int i = 0; i < kLoops; ++i) members.run(frame);

    MemoryPool<std::byte> pool;
    std::vector<std::thread> threads;
    std::vector<std::promise<void>> ready(kThreads);
    std::promise<void> finish;
    auto finished = finish.get_future().share();

    for (int t = 0; t < kThreads; ++t) {
        // Created on the main thread, then moved to its own thread.
        threads.emplace_back(
            [&frame, &ready, finished, t](Pipeline pipeline) {
                for (int i = 0; i < kLoops; ++i) pipeline.run(frame);
                ready[t].set_value();
                finished.wait();  // keep the arena alive while main reads stats
            },
            Pipeline(&pool));
    }
    for (auto& r : ready) r.get_future().wait();
    const auto stats = pool.stats();
    finish.set_value();
    for (auto& t : threads) t.join();

    const double member_total = static_cast<double>(members.member_bytes()) * kThreads;
    std::cout << "Scratch memory, " << kThreads << " threads, one pipeline each\n"
              << "  class members : " << member_total / MiB << " MiB\n"
              << "  memory pool   : " << static_cast<double>(stats.reserved) / MiB << " MiB\n"
              << "  hits " << stats.hits << ", blocks allocated " << stats.misses
              << ", violations " << stats.violations << "\n";
}
