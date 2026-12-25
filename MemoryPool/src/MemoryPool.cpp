#include "MemoryPool/MemoryPool.h"
#include "MemoryPool/MemoryBackend.h"
#include "MemoryPool/Arena.h"
#include "MemoryPool/ScratchScope.h"

#include <algorithm>
#include <iostream>
#include <vector>

namespace memorypool {

template <typename T>
MemoryPool<T>::MemoryPool(MemoryBackend* backend, Config config)
    : backend_(backend), config_(config) {
}

template <typename T>
MemoryPool<T>::~MemoryPool() = default;

template <typename T>
void MemoryPool<T>::set_violation_handler(ViolationHandler handler) noexcept {
    violation_handler_ = handler;
}

template <typename T>
template <size_t NumClasses, size_t MaxBlocksPerClass>
void MemoryPool<T>::reserve(
    const std::array<std::array<size_t, MaxBlocksPerClass>, NumClasses>&
        class_requirements) {
    // Calculate which block sizes to allocate
    std::array<size_t, MaxBlocksPerClass> block_sizes = {};

    for (size_t pos = 0; pos < MaxBlocksPerClass; ++pos) {
        for (size_t cls = 0; cls < NumClasses; ++cls) {
            block_sizes[pos] = std::max(block_sizes[pos], class_requirements[cls][pos]);
        }
    }

    // Create or get the arena for this thread
    auto arena = get_or_create_arena();
    if (!arena) {
        throw std::runtime_error("Failed to get or create arena");
    }

    // Allocate all blocks first, then deallocate them to go into free pool
    // This ensures we have dedicated blocks for each required size
    std::vector<std::shared_ptr<Block>> temp_blocks;
    
    for (size_t pos = 0; pos < MaxBlocksPerClass; ++pos) {
        if (block_sizes[pos] > 0) {
            try {
                // Use scope_id=0 for pre-allocated blocks (not tied to any scope)
                auto block = arena->allocate(block_sizes[pos], 0);
                temp_blocks.push_back(block);
            } catch (const std::exception& e) {
                std::cerr << "Failed to allocate block during reserve(): " << e.what() << std::endl;
                throw;
            }
        }
    }

    // Now deallocate all blocks to move them to the free pool
    for (auto& block : temp_blocks) {
        block->mark_deallocate_called();
        arena->deallocate(block);
    }

    arena->reconfigure_blocks(config_.byte_limit, config_.strict);
}

template <typename T>
void MemoryPool<T>::reconfigure(Config config) {
    config_ = config;
}

template <typename T>
typename MemoryPool<T>::Stats MemoryPool<T>::stats() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    // For now, aggregate stats from the first arena (single-threaded demo)
    // In a full implementation, this would aggregate across all arenas
    auto arena = const_cast<MemoryPool<T>*>(this)->get_or_create_arena();
    if (arena) {
        auto arena_stats = arena->stats();
        Stats combined;
        combined.reserved = arena_stats.reserved;
        combined.in_use = arena_stats.in_use;
        combined.peak = arena_stats.peak;
        combined.hits = arena_stats.hits;
        combined.misses = arena_stats.misses;
        combined.fallbacks = arena_stats.fallbacks;
        combined.violations = arena_stats.violations;
        return combined;
    }
    return stats_;
}

template <typename T>
ScratchScope MemoryPool<T>::acquire_scope() {
    return ScratchScope(this);
}

// ═══════════════════════════════════════════════════════════════════
// Lazy per-thread reservation (dynamic at runtime)
// ═══════════════════════════════════════════════════════════════════

template <typename T>
void MemoryPool<T>::reserve_buffers(const std::vector<size_t>& buffer_sizes) {
    // Get or create arena for current thread
    auto arena = get_or_create_arena();
    
    // Thread-safe: each thread has its own arena
    arena->reserve_buffers(buffer_sizes);
}

template <typename T>
void MemoryPool<T>::reserve_buffers(std::initializer_list<size_t> buffer_sizes) {
    // Convert initializer list to vector and delegate
    reserve_buffers(std::vector<size_t>(buffer_sizes));
}

// ═══════════════════════════════════════════════════════════════════

template <typename T>
std::shared_ptr<Arena> MemoryPool<T>::get_or_create_arena() {
    std::thread::id tid = std::this_thread::get_id();
    std::lock_guard<std::mutex> lock(pools_mutex_);

    auto it = arenas_.find(tid);
    if (it != arenas_.end()) {
        return it->second;
    }

    static uint64_t arena_id_counter = 1;
    auto arena = std::make_shared<Arena>(backend_, arena_id_counter++);
    arenas_[tid] = arena;
    return arena;
}

// Explicit instantiations
template class MemoryPool<float>;
template class MemoryPool<std::byte>;

// Explicit instantiation of reserve() for the demo
template void MemoryPool<std::byte>::reserve<3, 2>(
    const std::array<std::array<size_t, 2>, 3>&);

// Explicit instantiation for tests
template void MemoryPool<std::byte>::reserve<1, 1>(
    const std::array<std::array<size_t, 1>, 1>&);

}  // namespace memorypool
