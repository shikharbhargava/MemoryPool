#pragma once

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "MemoryPool/BackendAllocator.h"
#include "MemoryPool/PoolCore.h"

namespace memorypool {

/// Per-thread scratch memory. T = std::byte serves any element type; any other
/// T serves only views of that element type.
template <typename T = float>
class MemoryPool {
    static_assert(!std::is_same<T, bool>::value, "MemoryPool<bool> is not supported");
    static_assert(std::is_same<T, std::byte>::value || std::is_arithmetic<T>::value,
                  "T must be std::byte or an arithmetic type");

public:
    using Config = PoolConfig;
    using Stats = PoolStats;

    explicit MemoryPool(std::shared_ptr<MemoryBackend> backend = std::make_shared<HostBackend>(),
                        Config config = Config())
        : core_(std::make_shared<detail::PoolCore>(std::move(backend), config, &make_block,
                                                   depth())) {}

    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;

    /// Make sure the calling thread's arena can hold these buffers at the same
    /// time. Sizes are in bytes. Repeated calls keep the largest size at each
    /// position (largest first); they never add up.
    void reserve(const std::vector<std::size_t>& sizes) {
        core_->local_arena()->reserve(*core_, sizes);
    }
    void reserve(std::initializer_list<std::size_t> sizes) {
        reserve(std::vector<std::size_t>(sizes));
    }

    /// Free the calling thread's unused blocks (for example after a resolution drop).
    void trim() {
        if (auto arena = core_->find_local_arena()) arena->trim();
    }

    Stats stats() const { return core_->stats(); }  ///< all threads
    Stats thread_stats() const {
        auto arena = core_->find_local_arena();
        return arena ? arena->stats() : Stats();
    }
    /// Block sizes of the calling thread, largest first.
    std::vector<std::size_t> thread_block_sizes() const {
        auto arena = core_->find_local_arena();
        return arena ? arena->block_sizes() : std::vector<std::size_t>();
    }

    void set_config(Config config) { core_->set_config(config); }
    void set_violation_handler(ViolationHandler handler) {
        core_->set_violation_handler(std::move(handler));
    }

private:
    friend class ScratchScope;

    struct VectorBlock : detail::BlockStorage {
        std::vector<T, BackendAllocator<T>> values;
        VectorBlock(std::size_t bytes, const std::shared_ptr<MemoryBackend>& backend)
            : values(bytes / sizeof(T), T(), BackendAllocator<T>(backend)) {
            data = values.data();
            capacity = bytes;
        }
    };
    static std::unique_ptr<detail::BlockStorage> make_block(
        std::size_t bytes, const std::shared_ptr<MemoryBackend>& backend) {
        return std::make_unique<VectorBlock>(bytes, backend);
    }
    static constexpr int depth() {
        if constexpr (std::is_same<T, std::byte>::value)
            return -1;
        else
            return cv::DataDepth<T>::value;
    }

    std::shared_ptr<detail::PoolCore> core_;
};

}  // namespace memorypool
