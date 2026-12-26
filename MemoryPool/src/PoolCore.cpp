#include "MemoryPool/PoolCore.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>

namespace memorypool
{
namespace detail
{
namespace
{

std::size_t round_up(std::size_t bytes)
{
  if (bytes == 0) throw std::invalid_argument("MemoryPool: zero-byte request");
  if (bytes > std::numeric_limits<std::size_t>::max() - 63) throw std::bad_alloc();
  return (bytes + 63) / 64 * 64;
}

/// Arenas of the current thread; gives them back when the thread exits.
struct ThreadArenas
{
  struct Entry
  {
    std::weak_ptr<PoolCore> core;
    std::weak_ptr<Arena> arena;
  };
  std::map<std::uint64_t, Entry> by_pool;

  ~ThreadArenas()
  {
    for (auto& item : by_pool)
    {
      auto core = item.second.core.lock();
      auto arena = item.second.arena.lock();
      if (core && arena) core->retire(arena);
    }
  }
};
thread_local ThreadArenas thread_arenas;

std::atomic<std::uint64_t> next_pool_id { 1 };

void accumulate(PoolStats& total, const PoolStats& s)
{
  total.hits += s.hits;
  total.misses += s.misses;
  total.peak += s.peak;
  total.limit_exceeded += s.limit_exceeded;
}

}  // namespace

// ---- Arena -----------------------------------------------------------------

// Lock order is PoolCore before Arena (see PoolCore::stats), so the config is
// read before the arena mutex is taken and passed in here.
void Arena::check_limit_locked(const PoolConfig& config, std::size_t added, std::size_t removed)
{
  if (config.byte_limit == 0 || added == 0) return;
  if (stats_.reserved - removed + added <= config.byte_limit) return;
  if (config.strict) throw std::length_error("MemoryPool: byte limit exceeded");
  ++stats_.limit_exceeded;
}

void Arena::drop_locked(std::size_t capacity) noexcept
{
  for (auto it = free_.begin(); it != free_.end(); ++it)
  {
    if ((*it)->capacity != capacity) continue;
    stats_.reserved -= capacity;
    all_.erase(std::find(all_.begin(), all_.end(), capacity));
    free_.erase(it);
    return;
  }
}

Block Arena::allocate_locked(PoolCore& core, std::size_t bytes)
{
  free_.reserve(all_.size() + 1);  // so that release() never allocates
  all_.reserve(all_.size() + 1);
  have_.reserve(all_.size() + 1);  // and reserve() does not after the first call
  Block block = core.factory(bytes, core.backend);
  all_.push_back(bytes);
  stats_.reserved += bytes;
  ++stats_.misses;
  return block;
}

Block Arena::acquire(PoolCore& core, std::size_t bytes)
{
  bytes = round_up(bytes);
  const PoolConfig config = core.config();
  std::lock_guard<std::mutex> lock(mutex_);

  auto best = free_.end();  // smallest free block that fits
  for (auto it = free_.begin(); it != free_.end(); ++it)
    if ((*it)->capacity >= bytes &&
      (best == free_.end() || (*it)->capacity < (*best)->capacity))
      best = it;

  Block block;
  if (best != free_.end())
  {
    block = std::move(*best);
    free_.erase(best);
    ++stats_.hits;
  }
  else
  {
    std::size_t removed = 0;
    for (const auto& b : free_)  // largest free block that is too small
      if (b->capacity < bytes) removed = std::max(removed, b->capacity);
    check_limit_locked(config, bytes, removed);
    // The new block replaces it, so the arena does not grow by both.
    if (removed != 0) drop_locked(removed);
    block = allocate_locked(core, bytes);
  }
  stats_.in_use += block->capacity;
  stats_.peak = std::max(stats_.peak, stats_.in_use);
  return block;
}

void Arena::reserve(PoolCore& core, const std::size_t* sizes, std::size_t count)
{
  const PoolConfig config = core.config();
  std::lock_guard<std::mutex> lock(mutex_);
  // The working lists are members: clear() keeps their capacity, so after the
  // first call on a thread this function does not touch the heap.
  needs_.clear();
  for (std::size_t i = 0; i < count; ++i) needs_.push_back(round_up(sizes[i]));
  std::sort(needs_.begin(), needs_.end(), std::greater<std::size_t>());

  // Compare position by position, largest first. Where the free block is too
  // small (or there is none) it is replaced by one of the needed size, so the
  // result is the per-position maximum. Blocks held by an outer scope are not
  // in free_, so nested scopes get their own.
  have_.clear();
  for (const auto& b : free_) have_.push_back(b->capacity);
  std::sort(have_.begin(), have_.end(), std::greater<std::size_t>());

  std::size_t added = 0, removed = 0;
  missing_.clear();
  victims_.clear();
  for (std::size_t i = 0; i < needs_.size(); ++i)
  {
    if (i < have_.size() && have_[i] >= needs_[i]) continue;
    missing_.push_back(needs_[i]);
    added += needs_[i];
    if (i < have_.size())
    {
      victims_.push_back(have_[i]);
      removed += have_[i];
    }
  }
  if (missing_.empty()) return;
  // Check the limit for the whole plan before changing anything.
  check_limit_locked(config, added, removed);

  for (std::size_t capacity : victims_) drop_locked(capacity);  // free first, lower peak
  for (std::size_t need : missing_)
  {
    Block block = allocate_locked(core, need);
    free_.push_back(std::move(block));  // already owned if a later one throws
  }
}

void Arena::release(Block block, bool poison) noexcept
{
  if (poison) std::memset(block->data, 0xCD, block->capacity);
  std::lock_guard<std::mutex> lock(mutex_);
  stats_.in_use -= block->capacity;
  free_.push_back(std::move(block));
}

std::unique_ptr<Lease> Arena::take_lease()
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (!spare_.empty())
  {
    std::unique_ptr<Lease> lease = std::move(spare_.back());
    spare_.pop_back();
    return lease;
  }
  // Only while warming up: more buffers are out than ever before. Make room in
  // spare_ first, so that recycle() can never need to allocate.
  spare_.reserve(leases_ + 1);
  auto lease = std::make_unique<Lease>();
  ++leases_;
  return lease;
}

void Arena::recycle(std::unique_ptr<Lease> lease) noexcept
{
  // A spare lease must not keep anything alive: not the block, not the finished
  // scope, and not this arena.
  lease->block.reset();
  lease->arena.reset();
  lease->scope.reset();
  lease->poison = false;

  std::lock_guard<std::mutex> lock(mutex_);
  spare_.push_back(std::move(lease));  // capacity was reserved in take_lease()
}

void Arena::trim() noexcept
{
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& b : free_)
  {
    stats_.reserved -= b->capacity;
    all_.erase(std::find(all_.begin(), all_.end(), b->capacity));
  }
  free_.clear();
}

PoolStats Arena::stats() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return stats_;
}

std::vector<std::size_t> Arena::block_sizes() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<std::size_t> sizes = all_;
  std::sort(sizes.begin(), sizes.end(), std::greater<std::size_t>());
  return sizes;
}

// ---- PoolCore --------------------------------------------------------------

PoolCore::PoolCore(std::shared_ptr<MemoryBackend> backend_in, PoolConfig config,
  BlockFactory factory_in, int depth_in)
  : backend(std::move(backend_in)),
  factory(factory_in),
  depth(depth_in),
  id_(next_pool_id++),
  config_(config)
{
  if (!backend) throw std::invalid_argument("MemoryPool: backend is null");
}

std::shared_ptr<Arena> PoolCore::find_local_arena() const
{
  auto it = thread_arenas.by_pool.find(id_);
  return it == thread_arenas.by_pool.end() ? nullptr : it->second.arena.lock();
}

std::shared_ptr<Arena> PoolCore::local_arena()
{
  if (auto arena = find_local_arena()) return arena;

  // Forget pools that no longer exist.
  for (auto it = thread_arenas.by_pool.begin(); it != thread_arenas.by_pool.end();)
    it = it->second.core.expired() ? thread_arenas.by_pool.erase(it) : std::next(it);

  auto arena = std::make_shared<Arena>();

  {
    std::lock_guard<std::mutex> lock(mutex_);
    arenas_.push_back(arena);
  }
  thread_arenas.by_pool[id_] = { weak_from_this(), arena };
  return arena;
}

void PoolCore::retire(const std::shared_ptr<Arena>& arena) noexcept
{
  std::lock_guard<std::mutex> lock(mutex_);
  accumulate(retired_, arena->stats());
  arenas_.erase(std::remove(arenas_.begin(), arenas_.end(), arena), arenas_.end());
}

PoolStats PoolCore::stats() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  PoolStats total = retired_;
  for (const auto& arena : arenas_)
  {
    const PoolStats s = arena->stats();
    total.reserved += s.reserved;
    total.in_use += s.in_use;
    accumulate(total, s);
  }
  total.violations = violations_;
  return total;
}

void PoolCore::set_config(PoolConfig config)
{
  std::lock_guard<std::mutex> lock(mutex_);
  config_ = config;
}

PoolConfig PoolCore::config() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return config_;
}

void PoolCore::set_violation_handler(ViolationHandler handler)
{
  std::lock_guard<std::mutex> lock(mutex_);
  handler_ = std::move(handler);
}

void PoolCore::report(const Violation& violation) noexcept
{
  ViolationHandler handler;
  try
  {

    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++violations_;
      handler = handler_;
    }
    if (handler)
      handler(violation);
    else  // never silent by default
      std::fprintf(stderr,
        "MemoryPool: scope %llu ended with %zu buffer(s), %zu bytes, still in use\n",
        static_cast<unsigned long long>(violation.scope_id), violation.blocks,
        violation.bytes);
  }
  catch (...)
  {
    // Called from a destructor: nothing may escape.
  }
}

}  // namespace detail
}  // namespace memorypool
