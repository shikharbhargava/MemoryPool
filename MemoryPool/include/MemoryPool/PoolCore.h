/**
 * @file PoolCore.h
 * @brief Type-independent part of MemoryPool.
 *
 * Compiled once into the shared library, so there is one set of per-thread
 * arenas per process.
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "MemoryPool/MemoryBackend.h"

namespace memorypool
{

/** @brief Settings of a pool. */
struct PoolConfig
{
  std::size_t byte_limit = 0;  ///< per thread; 0 = unlimited
  bool strict = false;         ///< true: throw at the limit; false: count and grow
  bool poison = false;         ///< fill returned blocks with 0xCD
};

/** @brief Counters of one thread, or the sum over all threads. */
struct PoolStats
{
  std::size_t reserved = 0;        ///< bytes held in blocks
  std::size_t in_use = 0;          ///< bytes handed out now
  std::size_t peak = 0;            ///< highest in_use (summed over threads)
  std::size_t hits = 0;            ///< requests served by an existing block
  std::size_t misses = 0;          ///< blocks allocated
  std::size_t violations = 0;      ///< scopes that ended with a Mat still alive
  std::size_t limit_exceeded = 0;  ///< non-strict growth past byte_limit
};

/** @brief What a scope left behind when it ended. */
struct Violation
{
  std::uint64_t scope_id;  ///< ScratchScope::id() of the scope
  std::size_t blocks;      ///< buffers still in use
  std::size_t bytes;       ///< their total size
};

/** @brief Called once for each scope that ends with a buffer still in use. */
using ViolationHandler = std::function<void(const Violation&)>;

namespace detail
{

/** @brief Owns one block's memory (a std::vector<T> chosen by MemoryPool<T>). */
struct BlockStorage
{
  virtual ~BlockStorage() = default;
  void* data = nullptr;      ///< start of the block, 64-byte aligned
  std::size_t capacity = 0;  ///< size of the block in bytes
};

/** @brief Creates a BlockStorage of the given size on a backend. */
using BlockFactory =
std::unique_ptr<BlockStorage>(*)(std::size_t, const std::shared_ptr<MemoryBackend>&);

/** @brief A block; it is in an arena's free list or held by one Lease. */
using Block = std::shared_ptr<BlockStorage>;

class PoolCore;
class Arena;

/** @brief Counts what one scope still has outstanding. Shared with its Leases. */
struct ScopeState
{
  std::uint64_t id = 0;                  ///< unique scope number
  std::atomic<std::size_t> blocks { 0 };  ///< buffers not yet returned
  std::atomic<std::size_t> bytes { 0 };   ///< total size of those buffers
};

/**
 * @brief The record that one block is out on loan.
 *
 * For a cv::Mat it lives in UMatData::userdata until the last reference dies;
 * for a Span the scope holds it. Lease objects are reused: the arena keeps the
 * returned ones on a spare list, so a warm pool creates no new ones.
 */
struct Lease
{
  Block block;                        ///< the memory on loan; empty when spare
  std::weak_ptr<Arena> arena;         ///< where to return it; may be gone
  std::shared_ptr<ScopeState> scope;  ///< scope whose counters include it
  bool poison = false;                ///< fill with 0xCD on return
};

/**
 * @brief Blocks and spare leases of one thread.
 *
 * Only its own thread borrows from it. The mutex is needed because an escaped
 * Mat may be destroyed, and so returned, on another thread.
 */
class Arena
{
public:
  /**
   * @brief Take a free block, or allocate one.
   * @param core  Pool that owns this arena.
   * @param bytes Size needed.
   * @return The smallest free block that fits, else a new one.
   * @throws std::length_error if a strict byte limit would be passed.
   * @throws std::bad_alloc if the backend has no memory.
   */
  Block acquire(PoolCore& core, std::size_t bytes);

  /**
   * @brief Make sure the free blocks can serve these sizes at the same time.
   * @param core  Pool that owns this arena.
   * @param sizes Sizes in bytes, in any order.
   * @param count Number of sizes.
   */
  void reserve(PoolCore& core, const std::size_t* sizes, std::size_t count);

  /**
   * @brief Put a block back on the free list.
   * @param block  A block from acquire().
   * @param poison Fill it with 0xCD first.
   */
  void release(Block block, bool poison) noexcept;

  /**
   * @brief An empty Lease: a spare one if there is one, else a new one.
   * @throws std::bad_alloc if a new one cannot be allocated.
   */
  std::unique_ptr<Lease> take_lease();

  /**
   * @brief Empty a Lease and keep it for the next take_lease(). Never allocates.
   * @param lease A lease from take_lease() of this arena; its block must have
   *              been released or never taken.
   */
  void recycle(std::unique_ptr<Lease> lease) noexcept;

  /** @brief Free every block that is not in use. */
  void trim() noexcept;

  /** @brief Counters of this arena. */
  PoolStats stats() const;

  /** @brief Sizes of all blocks, free or in use, largest first. */
  std::vector<std::size_t> block_sizes() const;

private:
  /** @brief Allocate and account a new block. The mutex must be held. */
  Block allocate_locked(PoolCore& core, std::size_t bytes);

  /** @brief Free one free block of this capacity. The mutex must be held. */
  void drop_locked(std::size_t capacity) noexcept;

  /** @brief Apply the byte limit to a planned change. The mutex must be held. */
  void check_limit_locked(const PoolConfig& config, std::size_t added, std::size_t removed);

  mutable std::mutex mutex_;                   ///< guards every member below
  std::vector<Block> free_;                    ///< blocks not in use
  std::vector<std::size_t> all_;               ///< capacity of every block, free or in use
  std::vector<std::unique_ptr<Lease>> spare_;  ///< returned leases, ready for reuse
  std::size_t leases_ = 0;                     ///< leases created; spare_ has room for all
  std::vector<std::size_t> needs_;             ///< reserve() scratch: requested sizes
  std::vector<std::size_t> have_;              ///< reserve() scratch: free sizes
  std::vector<std::size_t> missing_;           ///< reserve() scratch: sizes to allocate
  std::vector<std::size_t> victims_;           ///< reserve() scratch: sizes to free
  PoolStats stats_;                            ///< counters of this arena
};

/** @brief Shared state of one pool: its settings and its per-thread arenas. */
class PoolCore : public std::enable_shared_from_this<PoolCore>
{
public:
  /**
   * @brief Create the core of a pool.
   * @param backend Source of block memory; must not be null.
   * @param config  Limits and debugging options.
   * @param factory Creates typed blocks.
   * @param depth   OpenCV depth the pool serves, or -1 for any.
   * @throws std::invalid_argument if backend is null.
   */
  PoolCore(std::shared_ptr<MemoryBackend> backend, PoolConfig config, BlockFactory factory,
    int depth);

  /** @brief The calling thread's arena, created on first use. */
  std::shared_ptr<Arena> local_arena();

  /** @brief The calling thread's arena, or nullptr if it has none. */
  std::shared_ptr<Arena> find_local_arena() const;

  /** @brief Drop an arena when its thread exits, keeping its totals. */
  void retire(const std::shared_ptr<Arena>& arena) noexcept;

  /** @brief Counters summed over all threads. */
  PoolStats stats() const;

  /** @brief Replace the settings. */
  void set_config(PoolConfig config);

  /** @brief A copy of the settings. */
  PoolConfig config() const;

  /** @brief Set the function that is told about violations. */
  void set_violation_handler(ViolationHandler handler);

  /** @brief Count a violation and report it. Safe to call from a destructor. */
  void report(const Violation& violation) noexcept;

  const std::shared_ptr<MemoryBackend> backend;  ///< source of block memory
  const BlockFactory factory;                    ///< creates typed blocks
  const int depth;                               ///< required cv depth, or -1 for any

private:
  const std::uint64_t id_;                      ///< key of this pool in each thread's map
  mutable std::mutex mutex_;                    ///< guards the members below
  PoolConfig config_;                           ///< current settings
  ViolationHandler handler_;                    ///< may be empty
  std::vector<std::shared_ptr<Arena>> arenas_;  ///< one per thread using the pool
  PoolStats retired_;                           ///< totals of exited threads
  std::size_t violations_ = 0;                  ///< violations so far
};

}  // namespace detail
}  // namespace memorypool
