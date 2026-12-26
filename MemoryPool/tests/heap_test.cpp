// Counts heap allocations, so it is a separate executable: it replaces the
// global operator new.
#include <cstddef>
#include <cstdlib>
#include <new>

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
