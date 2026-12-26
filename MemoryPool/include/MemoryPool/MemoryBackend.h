/**
 * @file MemoryBackend.h
 * @brief Where the pool's block memory comes from.
 */
#pragma once

#include <atomic>
#include <cstddef>

namespace memorypool
{

/**
 * @brief Source of all block memory.
 *
 * Derive from this to take memory from somewhere else. Both functions may be
 * called from any thread.
 */
class MemoryBackend
{
public:
  virtual ~MemoryBackend() = default;

  /**
   * @brief Allocate a block.
   * @param bytes     Size of the block; must not be zero.
   * @param alignment Required alignment; a power of two.
   * @return Pointer to the block; never nullptr.
   * @throws std::bad_alloc if the memory is not available.
   */
  virtual void* allocate(std::size_t bytes, std::size_t alignment) = 0;

  /**
   * @brief Free a block returned by allocate().
   * @param ptr   The block.
   * @param bytes The size that was passed to allocate().
   */
  virtual void deallocate(void* ptr, std::size_t bytes) noexcept = 0;
};

/** @brief Ordinary host memory, from std::aligned_alloc and std::free. */
class HostBackend : public MemoryBackend
{
public:
  /**
   * @copydoc MemoryBackend::allocate
   * @throws std::invalid_argument if the size or alignment is not valid.
   */
  void* allocate(std::size_t bytes, std::size_t alignment) override;

  /** @copydoc MemoryBackend::deallocate */
  void deallocate(void* ptr, std::size_t bytes) noexcept override;
};

/** @brief Host memory with counters, for tests. */
class FakeBackend : public HostBackend
{
public:
  /** @copydoc HostBackend::allocate */
  void* allocate(std::size_t bytes, std::size_t alignment) override;

  /** @copydoc MemoryBackend::deallocate */
  void deallocate(void* ptr, std::size_t bytes) noexcept override;

  /** @brief Number of successful allocate() calls. */
  std::size_t allocations() const noexcept { return allocations_; }

  /** @brief Number of deallocate() calls. */
  std::size_t deallocations() const noexcept { return deallocations_; }

  /** @brief Bytes allocated and not yet freed. */
  std::size_t bytes_live() const noexcept { return bytes_live_; }

private:
  std::atomic<std::size_t> allocations_ { 0 };    ///< allocate() calls so far
  std::atomic<std::size_t> deallocations_ { 0 };  ///< deallocate() calls so far
  std::atomic<std::size_t> bytes_live_ { 0 };     ///< bytes not yet freed
};

}  // namespace memorypool
