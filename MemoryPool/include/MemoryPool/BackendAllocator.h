/**
 * @file BackendAllocator.h
 * @brief Lets standard containers take their memory from a MemoryBackend.
 */
#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <utility>

#include "MemoryPool/MemoryBackend.h"

namespace memorypool
{

/**
 * @brief std::allocator that takes 64-byte aligned memory from a MemoryBackend.
 *
 * It shares ownership of the backend, so a block can outlive its pool.
 *
 * @tparam T Element type of the container.
 */
template <typename T>
class BackendAllocator
{
public:
  using value_type = T;  ///< element type, as std::allocator requires
  static constexpr std::size_t alignment = 64;  ///< alignment of every allocation

  /**
   * @brief Create an allocator on a backend.
   * @param backend Source of the memory; shared with the caller.
   */
  explicit BackendAllocator(std::shared_ptr<MemoryBackend> backend) noexcept
    : backend_(std::move(backend)) {}

  /** @brief Rebinding constructor required of an allocator. */
  template <typename U>
  BackendAllocator(const BackendAllocator<U>& other) noexcept : backend_(other.backend()) {}

  /**
   * @brief Allocate room for n elements.
   * @throws std::bad_alloc on size overflow or if the backend has no memory.
   */
  T* allocate(std::size_t n)
  {
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_alloc();
    return static_cast<T*>(backend_->allocate(n * sizeof(T), alignment));
  }

  /** @brief Free memory obtained from allocate(n). */
  void deallocate(T* p, std::size_t n) noexcept { backend_->deallocate(p, n * sizeof(T)); }

  /** @brief The backend this allocator uses. */
  const std::shared_ptr<MemoryBackend>& backend() const noexcept { return backend_; }

private:
  std::shared_ptr<MemoryBackend> backend_;  ///< source of the memory
};

/** @brief Allocators are equal when they use the same backend. */
template <typename T, typename U>
bool operator==(const BackendAllocator<T>& a, const BackendAllocator<U>& b) noexcept
{
  return a.backend() == b.backend();
}

/** @brief Opposite of operator==. */
template <typename T, typename U>
bool operator!=(const BackendAllocator<T>& a, const BackendAllocator<U>& b) noexcept
{
  return !(a == b);
}

}  // namespace memorypool
