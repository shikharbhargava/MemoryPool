// Counts heap allocations, so it is a separate executable: it replaces the
// global operator new.
#include <cstddef>
#include <cstdlib>
#include <new>
#include <thread>

#include <gtest/gtest.h>

#include "MemoryPool.h"

namespace
{
thread_local std::size_t heap_calls = 0;
}

// Replace every unaligned form together, so that new and delete always match.
void* operator new(std::size_t size, const std::nothrow_t&) noexcept
{
  ++heap_calls;
  return std::malloc(size ? size : 1);
}
void* operator new(std::size_t size)
{
  if (void* p = ::operator new(size, std::nothrow)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void* operator new[](std::size_t size, const std::nothrow_t& tag) noexcept
{
  return ::operator new(size, tag);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

using memorypool::MemoryPool;
using memorypool::ScratchScope;

TEST(Heap, RepeatedReserveDoesNotAllocate)
{
  MemoryPool<std::byte> pool;
  pool.reserve({ 4096, 1024, 2048 });

  const std::size_t before = heap_calls;
  for (int i = 0; i < 100; ++i) pool.reserve({ 4096, 1024, 2048 });
  EXPECT_EQ(heap_calls - before, 0u);
}

TEST(Heap, DeclaringSizesAddsNoAllocationToAScope)
{
  MemoryPool<std::byte> pool;
  { ScratchScope warm_up(pool, { 4096, 1024, 2048 }); }

  std::size_t before = heap_calls;
  { ScratchScope scope(pool); }
  const std::size_t plain = heap_calls - before;

  before = heap_calls;
  { ScratchScope scope(pool, { 4096, 1024, 2048 }); }
  EXPECT_EQ(heap_calls - before, plain);
}

// After warm-up the only heap objects left are the scope's counters and one
// UMatData per Mat: leases are reused and the scope has no separate Impl.
TEST(Heap, WarmScopeAllocatesOnlyCountersAndUMatData)
{
  MemoryPool<std::byte> pool;
  auto use = [&pool](int mats)
  {
    ScratchScope scope(pool, { 4096, 4096, 4096 });
    cv::Mat held[3];
    for (int i = 0; i < mats; ++i) held[i] = scope.mat(64, 64, CV_8UC1);
  };
  use(3);

  for (int mats = 0; mats <= 3; ++mats)
  {
    const std::size_t before = heap_calls;
    use(mats);
    EXPECT_EQ(heap_calls - before, 1u + static_cast<std::size_t>(mats)) << mats << " Mats";
  }
}

// A lease returned by another thread goes back to the arena it came from.
TEST(Heap, LeaseReturnedOnAnotherThreadIsReused)
{
  MemoryPool<std::byte> pool;
  pool.set_violation_handler([](const memorypool::Violation&) {});
  cv::Mat escaped;
  {
    ScratchScope scope(pool, { 4096 });
    escaped = scope.mat(64, 64, CV_8UC1);
  }
  std::thread([&escaped] { escaped.release(); }).join();

  const std::size_t before = heap_calls;
  {
    ScratchScope scope(pool, { 4096 });
    cv::Mat m = scope.mat(64, 64, CV_8UC1);
  }
  EXPECT_EQ(heap_calls - before, 2u);  // counters and UMatData, no new lease
}
