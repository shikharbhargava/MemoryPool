#include "MemoryPool/MemoryPool.h"
#include "MemoryPool/MemoryBackend.h"
#include "MemoryPool/Arena.h"
#include "MemoryPool/ScratchScope.h"

#include <algorithm>
#include <iostream>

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

    // Create or get the arena for this thread and allocate blocks
    auto arena = get_or_create_arena();
    if (!arena) {
        throw std::runtime_error("Failed to get or create arena");
    }

    // For now, just reconfigure
    arena->reconfigure_blocks(config_.byte_limit, config_.strict);
}

template <typename T>
void MemoryPool<T>::reconfigure(Config config) {
    config_ = config;
}

template <typename T>
typename MemoryPool<T>::Stats MemoryPool<T>::stats() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return stats_;
}

template <typename T>
ScratchScope MemoryPool<T>::acquire_scope() {
    return ScratchScope(this);
}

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

}  // namespace memorypool
