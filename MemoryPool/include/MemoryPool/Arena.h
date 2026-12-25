#pragma once

#include <cstdint>
#include <cstddef>
#include <memory>
#include <vector>
#include <map>
#include <mutex>
#include <thread>
#include <functional>

namespace memorypool {

class MemoryBackend;
template <typename T>
class BackendAllocator;

struct Block {
    uint64_t id;
    size_t capacity;
    std::vector<std::byte> data;
    uint64_t scope_id = 0;
    bool deallocate_called = false;
    std::thread::id owner_thread;
    mutable std::mutex state_mutex;

    Block(uint64_t block_id, size_t size, MemoryBackend* backend);
    ~Block();

    void reset() noexcept;
    void acquire_for_scope(uint64_t sid) noexcept;
    void mark_deallocate_called() noexcept;
};

class Arena {
public:
    Arena(MemoryBackend* backend, uint64_t arena_id);
    ~Arena();

    std::shared_ptr<Block> allocate(size_t size, uint64_t scope_id);
    void deallocate(std::shared_ptr<Block> block) noexcept;

    void reconfigure_blocks(size_t byte_limit, bool strict);

    struct ArenaStat {
        size_t reserved = 0;
        size_t in_use = 0;
        size_t peak = 0;
        size_t hits = 0;
        size_t misses = 0;
        size_t fallbacks = 0;
        size_t violations = 0;
    };

    ArenaStat stats() const;
    void report_violation(const std::shared_ptr<Block>& block,
                          uint32_t ref_count,
                          std::function<void(uint64_t, uint64_t, size_t, uint32_t)> handler) noexcept;

private:
    MemoryBackend* backend_;
    uint64_t arena_id_;
    size_t byte_limit_;
    bool strict_;

    std::mutex blocks_mutex_;
    std::vector<std::shared_ptr<Block>> free_blocks_;
    std::vector<std::shared_ptr<Block>> in_use_blocks_;

    mutable std::mutex stats_mutex_;
    ArenaStat stats_;

    static constexpr uint64_t block_id_start = 1000000;
    uint64_t next_block_id_ = block_id_start;
};

}  // namespace memorypool
