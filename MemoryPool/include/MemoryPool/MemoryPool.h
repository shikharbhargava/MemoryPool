#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

namespace memorypool {

class MemoryBackend;
class ScratchScope;

template <typename T>
class MemoryPool {
public:
    struct Config {
        size_t byte_limit = 0;
        bool strict = false;
    };

    struct Stats {
        size_t reserved = 0;
        size_t in_use = 0;
        size_t peak = 0;
        size_t hits = 0;
        size_t misses = 0;
        size_t fallbacks = 0;
        size_t violations = 0;
    };

    using ViolationHandler = std::function<void(
        uint64_t block_id,
        uint64_t scope_id,
        size_t bytes,
        uint32_t ref_count)>;

    explicit MemoryPool(MemoryBackend* backend,
                        Config config = {.byte_limit = 0, .strict = false});
    ~MemoryPool();

    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;
    MemoryPool(MemoryPool&&) = delete;
    MemoryPool& operator=(MemoryPool&&) = delete;

    void set_violation_handler(ViolationHandler handler) noexcept;

    template <size_t NumClasses, size_t MaxBlocksPerClass>
    void reserve(
        const std::array<std::array<size_t, MaxBlocksPerClass>, NumClasses>&
            class_requirements);

    void reconfigure(Config config);

    Stats stats() const;

    ScratchScope acquire_scope();

private:
    friend class ScratchScope;

    class Arena;
    struct Block;

    MemoryBackend* backend_;
    Config config_;
    ViolationHandler violation_handler_;

    std::mutex pools_mutex_;
    std::map<std::thread::id, std::shared_ptr<Arena>> arenas_;

    std::shared_ptr<Arena> get_or_create_arena();

    // Statistics
    mutable std::mutex stats_mutex_;
    Stats stats_;
};

}  // namespace memorypool
