#pragma once

// Type-independent part of MemoryPool. Compiled once into the shared library,
// so there is one set of per-thread arenas per process.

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

struct PoolConfig
{
  std::size_t byte_limit = 0;  ///< per thread; 0 = unlimited
  bool strict = false;         ///< true: throw at the limit; false: count and grow
  bool poison = false;         ///< fill returned blocks with 0xCD
};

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

struct Violation
{
  std::uint64_t scope_id;
  std::size_t blocks;
  std::size_t bytes;
};
using ViolationHandler = std::function<void(const Violation&)>;

namespace detail
{

/// Owns one block's memory (a std::vector<T> chosen by MemoryPool<T>).
struct BlockStorage
{
  virtual ~BlockStorage() = default;
  void* data = nullptr;
  std::size_t capacity = 0;
};
using BlockFactory =
std::unique_ptr<BlockStorage>(*)(std::size_t, const std::shared_ptr<MemoryBackend>&);
using Block = std::shared_ptr<BlockStorage>;

class PoolCore;

/// Blocks of one thread. The mutex is needed because an escaped Mat may be
/// destroyed on another thread.
class Arena
{
public:
  Block acquire(PoolCore& core, std::size_t bytes);
  void reserve(PoolCore& core, const std::size_t* sizes, std::size_t count);
  void release(Block block, bool poison) noexcept;
  void trim() noexcept;
  PoolStats stats() const;
  std::vector<std::size_t> block_sizes() const;  ///< largest first

private:
  Block allocate_locked(PoolCore& core, std::size_t bytes);
  void drop_locked(std::size_t capacity) noexcept;  ///< one free block
  void check_limit_locked(const PoolConfig& config, std::size_t added, std::size_t removed);

  mutable std::mutex mutex_;
  std::vector<Block> free_;
  std::vector<std::size_t> all_;  // capacity of every block, free or in use
  // Working lists of reserve(), kept to reuse their capacity.
  std::vector<std::size_t> needs_, have_, missing_, victims_;
  PoolStats stats_;
};

class PoolCore : public std::enable_shared_from_this<PoolCore>
{
public:
  PoolCore(std::shared_ptr<MemoryBackend> backend, PoolConfig config, BlockFactory factory,
    int depth);

  std::shared_ptr<Arena> local_arena();            ///< creates on first use
  std::shared_ptr<Arena> find_local_arena() const;  ///< nullptr if none
  void retire(const std::shared_ptr<Arena>& arena) noexcept;  ///< thread exit
  PoolStats stats() const;

  void set_config(PoolConfig config);
  PoolConfig config() const;
  void set_violation_handler(ViolationHandler handler);
  void report(const Violation& violation) noexcept;

  const std::shared_ptr<MemoryBackend> backend;
  const BlockFactory factory;
  const int depth;  ///< required cv depth, or -1 for any (std::byte)

private:
  const std::uint64_t id_;
  mutable std::mutex mutex_;
  PoolConfig config_;
  ViolationHandler handler_;
  std::vector<std::shared_ptr<Arena>> arenas_;
  PoolStats retired_;
  std::size_t violations_ = 0;
};

}  // namespace detail
}  // namespace memorypool
