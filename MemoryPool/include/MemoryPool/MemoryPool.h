/**
 * @file MemoryPool.h
 * @brief The typed front end of the pool.
 */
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

namespace memorypool
{

/**
 * @brief Per-thread scratch memory shared by the classes that run on a thread.
 *
 * Borrow from it with a ScratchScope.
 *
 * @tparam T std::byte serves any element type; any other T serves only views of
 *           that element type.
 */
template <typename T = float>
class MemoryPool
{
  static_assert(!std::is_same<T, bool>::value, "MemoryPool<bool> is not supported");
  static_assert(std::is_same<T, std::byte>::value || std::is_arithmetic<T>::value,
    "T must be std::byte or an arithmetic type");

public:
  using Config = PoolConfig;  ///< settings type
  using Stats = PoolStats;    ///< counters type

  /**
   * @brief Create a pool. No memory is allocated until a thread uses it.
   * @param backend Source of block memory.
   * @param config  Limits and debugging options.
   * @throws std::invalid_argument if backend is null.
   */
  explicit MemoryPool(std::shared_ptr<MemoryBackend> backend = std::make_shared<HostBackend>(),
    Config config = Config())
    : core_(std::make_shared<detail::PoolCore>(std::move(backend), config, &make_block,
      depth())) {}

  MemoryPool(const MemoryPool&) = delete;
  MemoryPool& operator=(const MemoryPool&) = delete;

  /**
   * @brief Prepare the calling thread's arena for buffers held at the same time.
   *
   * Repeated calls keep the largest size at each position (largest first); they
   * never add up.
   *
   * @param sizes Sizes in bytes.
   */
  void reserve(const std::vector<std::size_t>& sizes)
  {
    core_->local_arena()->reserve(*core_, sizes.data(), sizes.size());
  }

  /** @brief Same as reserve(const std::vector<std::size_t>&), without a vector. */
  void reserve(std::initializer_list<std::size_t> sizes)
  {
    core_->local_arena()->reserve(*core_, sizes.begin(), sizes.size());
  }

  /** @brief Free the calling thread's unused blocks, e.g. after a resolution drop. */
  void trim()
  {
    if (auto arena = core_->find_local_arena()) arena->trim();
  }

  /** @brief Counters summed over all threads. */
  Stats stats() const { return core_->stats(); }

  /** @brief Counters of the calling thread. */
  Stats thread_stats() const
  {
    auto arena = core_->find_local_arena();
    return arena ? arena->stats() : Stats();
  }

  /** @brief Block sizes of the calling thread, largest first. */
  std::vector<std::size_t> thread_block_sizes() const
  {
    auto arena = core_->find_local_arena();
    return arena ? arena->block_sizes() : std::vector<std::size_t>();
  }

  /** @brief Replace the settings. */
  void set_config(Config config) { core_->set_config(config); }

  /** @brief Set the function called when a scope ends with a buffer in use. */
  void set_violation_handler(ViolationHandler handler)
  {
    core_->set_violation_handler(std::move(handler));
  }

private:
  friend class ScratchScope;

  /** @brief A block stored as a std::vector<T> on the pool's backend. */
  struct VectorBlock : detail::BlockStorage
  {
    std::vector<T, BackendAllocator<T>> values;  ///< the block's memory

    /** @brief Allocate a block of the given number of bytes. */
    VectorBlock(std::size_t bytes, const std::shared_ptr<MemoryBackend>& backend)
      : values(bytes / sizeof(T), T(), BackendAllocator<T>(backend))
    {
      data = values.data();
      capacity = bytes;
    }
  };

  /** @brief The detail::BlockFactory of this element type. */
  static std::unique_ptr<detail::BlockStorage> make_block(
    std::size_t bytes, const std::shared_ptr<MemoryBackend>& backend)
  {
    return std::make_unique<VectorBlock>(bytes, backend);
  }

  /** @brief OpenCV depth of T, or -1 for std::byte. */
  static constexpr int depth()
  {
    if constexpr (std::is_same<T, std::byte>::value)
      return -1;
    else
      return cv::DataDepth<T>::value;
  }

  std::shared_ptr<detail::PoolCore> core_;  ///< shared with scopes that are open
};

/** @brief Shared handle, for classes that share one pool. */
template<typename T>
using MemoryPoolPtr = std::shared_ptr<MemoryPool<T>>;

}  // namespace memorypool
