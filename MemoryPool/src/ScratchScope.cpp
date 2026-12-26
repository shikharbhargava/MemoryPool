#include "MemoryPool/ScratchScope.h"

#include <atomic>
#include <limits>
#include <new>
#include <stdexcept>

namespace memorypool
{
namespace
{

using detail::Lease;

// Set by mat() just before Mat::create and taken by allocate() inside it. This is
// how the lease reaches OpenCV's callback, which has no argument for it.
thread_local Lease* pending = nullptr;
std::atomic<std::size_t> fallbacks { 0 };
std::atomic<std::uint64_t> next_scope_id { 1 };

// Ends a loan: uncount it, free the block for the next user, keep the lease.
void give_back(std::unique_ptr<Lease> lease) noexcept
{
  --lease->scope->blocks;
  lease->scope->bytes -= lease->block->capacity;
  if (auto arena = lease->arena.lock())
  {
    arena->release(std::move(lease->block), lease->poison);
    arena->recycle(std::move(lease));
  }
  // Otherwise the arena is gone (thread exit or pool destroyed). The block and
  // the lease are freed here, when `lease` goes out of scope.
}

// The callbacks through which OpenCV creates and destroys pooled Mats.
class PoolMatAllocator final : public cv::MatAllocator
{
public:
  // Never destroyed: a Mat may call it during program shutdown.
  static PoolMatAllocator* instance()

  {
    static PoolMatAllocator* allocator = new PoolMatAllocator;
    return allocator;
  }

  cv::UMatData* allocate(
    int dims,
    const int* sizes,
    int type,
    void* data,
    std::size_t* step,
    cv::AccessFlag flags,
    cv::UMatUsageFlags usage) const override
  {
    // getUMat() asks the Mat's allocator to wrap existing data. That is a
    // second header over memory we already track, so OpenCV's own allocator
    // handles it.
    if (data)
      return cv::Mat::getStdAllocator()->allocate(dims, sizes, type, data, step, flags,
        usage);
    std::size_t total = CV_ELEM_SIZE(type);
    for (int i = dims - 1; i >= 0; --i)
    {
      if (step) step[i] = total;
      total *= static_cast<std::size_t>(sizes[i]);
    }
    if (!pending || pending->block->capacity < total)
    {
      // OpenCV catches this and uses its default allocator.
      ++fallbacks;
      throw std::runtime_error("MemoryPool: Mat allocation outside a ScratchScope");
    }
    auto* u = new cv::UMatData(this);
    u->data = u->origdata = static_cast<uchar*>(pending->block->data);
    u->size = total;
    u->userdata = pending;
    pending = nullptr;
    return u;
  }

  bool allocate(cv::UMatData* u, cv::AccessFlag, cv::UMatUsageFlags) const override

  {
    return u != nullptr;
  }

  void deallocate(cv::UMatData* u) const override
  {  // after the LAST reference
    if (!u) return;
    give_back(std::unique_ptr<Lease>(static_cast<Lease*>(u->userdata)));
    delete u;
  }
};

}  // namespace

std::unique_ptr<Lease> ScratchScope::borrow(std::size_t bytes)
{
  // The lease comes first: if taking a block failed after that, nothing is lost,
  // whereas a block without a lease could not be returned.
  std::unique_ptr<Lease> lease = arena_->take_lease();
  try
  {
    lease->block = arena_->acquire(*core_, bytes);  // limit errors reach the caller here
  }
  catch (...)
  {
    arena_->recycle(std::move(lease));
    throw;
  }
  lease->arena = arena_;
  lease->scope = state_;
  lease->poison = core_->config().poison;
  ++state_->blocks;
  state_->bytes += lease->block->capacity;
  return lease;
}

ScratchScope::ScratchScope(std::shared_ptr<detail::PoolCore> core)
  : core_(std::move(core)),
  arena_(core_->local_arena()),
  state_(std::make_shared<detail::ScopeState>())  // may outlive the scope
{
  state_->id = next_scope_id++;
}

ScratchScope::~ScratchScope()
{
  for (auto& lease : raw_) give_back(std::move(lease));
  // Anything still counted is a Mat that outlives this scope.
  const std::size_t left = state_->blocks;
  if (left != 0) core_->report({ state_->id, left, state_->bytes });
}

std::uint64_t ScratchScope::id() const noexcept { return state_->id; }

std::size_t ScratchScope::fallback_count() noexcept { return fallbacks; }

void ScratchScope::reserve(const std::size_t* sizes, std::size_t count)
{
  arena_->reserve(*core_, sizes, count);
}

cv::Mat ScratchScope::mat(int rows, int cols, int type)
{
  if (rows <= 0 || cols <= 0) throw std::invalid_argument("MemoryPool: empty Mat requested");
  if (core_->depth >= 0 && CV_MAT_DEPTH(type) != core_->depth)
    throw std::invalid_argument("MemoryPool: Mat depth differs from the pool element type");
  const std::size_t elem = CV_ELEM_SIZE(type);
  const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  if (count > std::numeric_limits<std::size_t>::max() / elem) throw std::bad_alloc();

  // Take the block before Mat::create: OpenCV swallows exceptions thrown by an
  // allocator, so a limit error raised inside it would be lost.
  auto lease = borrow(count * elem);
  cv::Mat m;
  m.allocator = PoolMatAllocator::instance();
  pending = lease.get();
  try
  {
    m.create(rows, cols, type);
  }
  catch (...)
  {
    pending = nullptr;
    give_back(std::move(lease));
    throw;
  }
  // If OpenCV fell back to its own allocator, the block was never used.
  if (!m.u || m.u->currAllocator != PoolMatAllocator::instance())
  {
    pending = nullptr;
    give_back(std::move(lease));
    throw std::runtime_error("MemoryPool: OpenCV did not use the pool allocator");
  }
  lease.release();  // now owned by the Mat's UMatData
  return m;
}

void* ScratchScope::raw(std::size_t bytes, int depth)
{
  if (core_->depth >= 0 && depth != core_->depth)
    throw std::invalid_argument("MemoryPool: Span type differs from the pool element type");
  raw_.reserve(raw_.size() + 1);  // so that push_back cannot throw and lose the lease
  raw_.push_back(borrow(bytes));
  return raw_.back()->block->data;
}

}  // namespace memorypool
