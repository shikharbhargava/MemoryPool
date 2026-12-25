#include "MemoryPool/Arena.h"
#include "MemoryPool/BackendAllocator.h"
#include "MemoryPool/MemoryBackend.h"

#include <algorithm>
#include <iostream>
#include <cstring>

namespace memorypool {

Block::Block(uint64_t block_id, size_t size, MemoryBackend* backend)
    : id(block_id),
      capacity(size),
      data(size),
      owner_thread(std::this_thread::get_id()) {
}

Block::~Block() = default;

void Block::reset() noexcept {
    std::lock_guard<std::mutex> lock(state_mutex);
    scope_id = 0;
    deallocate_called = false;
    std::memset(data.data(), 0, capacity);
}

void Block::acquire_for_scope(uint64_t sid) noexcept {
    std::lock_guard<std::mutex> lock(state_mutex);
    scope_id = sid;
    deallocate_called = false;
}

void Block::mark_deallocate_called() noexcept {
    std::lock_guard<std::mutex> lock(state_mutex);
    deallocate_called = true;
}

Arena::Arena(MemoryBackend* backend, uint64_t arena_id)
    : backend_(backend), arena_id_(arena_id), byte_limit_(0), strict_(false) {
}

Arena::~Arena() = default;

std::shared_ptr<Block> Arena::allocate(size_t size, uint64_t scope_id) {
    if (size == 0) {
        throw std::invalid_argument("Cannot allocate zero bytes");
    }

    std::lock_guard<std::mutex> lock(blocks_mutex_);

    std::shared_ptr<Block> block;
    bool found_free = false;

    // Try to find a suitable free block
    for (auto it = free_blocks_.begin(); it != free_blocks_.end(); ++it) {
        if ((*it)->capacity >= size) {
            block = *it;
            free_blocks_.erase(it);
            found_free = true;
            stats_.hits++;
            break;
        }
    }

    if (!found_free) {
        // Need to allocate a new block
        if (strict_ && byte_limit_ > 0 && stats_.in_use + size > byte_limit_) {
            throw std::runtime_error("MemoryPool: byte limit exceeded in strict mode");
        }

        uint64_t block_id = next_block_id_++;
        try {
            block = std::make_shared<Block>(block_id, size, backend_);
            stats_.reserved += size;
            stats_.misses++;
        } catch (...) {
            stats_.fallbacks++;
            throw;
        }
    }

    // Acquire the block for this scope
    block->acquire_for_scope(scope_id);
    in_use_blocks_.push_back(block);
    stats_.in_use += block->capacity;
    if (stats_.in_use > stats_.peak) {
        stats_.peak = stats_.in_use;
    }

    return block;
}

void Arena::deallocate(std::shared_ptr<Block> block) noexcept {
    if (!block) {
        return;
    }

    std::lock_guard<std::mutex> lock(blocks_mutex_);

    block->mark_deallocate_called();

    // Move from in_use to free
    auto it = std::find(in_use_blocks_.begin(), in_use_blocks_.end(), block);
    if (it != in_use_blocks_.end()) {
        in_use_blocks_.erase(it);
        stats_.in_use -= block->capacity;
    }

    free_blocks_.push_back(block);
}

void Arena::reconfigure_blocks(size_t byte_limit, bool strict) {
    std::lock_guard<std::mutex> lock(blocks_mutex_);
    byte_limit_ = byte_limit;
    strict_ = strict;
}

Arena::ArenaStat Arena::stats() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return stats_;
}

void Arena::report_violation(const std::shared_ptr<Block>& block,
                             uint32_t ref_count,
                             std::function<void(uint64_t, uint64_t, size_t, uint32_t)> handler) noexcept {
    if (handler) {
        try {
            handler(block->id, block->scope_id, block->capacity, ref_count);
        } catch (...) {
            // Handler is noexcept, but we catch anyway just in case
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// Lazy per-thread buffer reservation
// ═══════════════════════════════════════════════════════════════════

void Arena::reserve_buffers(const std::vector<size_t>& buffer_sizes) {
    // Sort buffer sizes in descending order for efficient memory packing
    // Larger buffers first help with alignment and memory layout optimization
    std::vector<size_t> sorted_sizes = buffer_sizes;
    std::sort(sorted_sizes.begin(), sorted_sizes.end(), std::greater<size_t>());
    
    // Allocate each buffer and add to free pool
    for (size_t buffer_size : sorted_sizes) {
        if (buffer_size > 0) {
            // Allocate buffer as pre-allocated (scope_id=0)
            // This ensures it's not tied to any specific scope
            auto block = allocate(buffer_size, 0);
            
            // Move to free pool immediately
            // block is now available for future acquire_scope() calls
            block->mark_deallocate_called();
            deallocate(block);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════

}  // namespace memorypool
