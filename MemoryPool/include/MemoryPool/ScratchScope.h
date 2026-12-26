/**
 * @file ScratchScope.h
 * @brief Borrowing buffers from a MemoryPool.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "MemoryPool/MemoryPool.h"
#include "MemoryPool/Span.h"

namespace memorypool
{

namespace detail
{
/** @brief Builds a View from a scope. Only the specialisations below exist. */
template <typename View>
struct WrapTraits;
}

/**
 * @brief Stack-only lease on the calling thread's arena.
 *
 * Every buffer taken from it must be dead when it ends. Use it on the thread
 * that created it.
 */
class ScratchScope
{
public:
  /** @brief Open a scope without declaring sizes; blocks are allocated on demand. */
  template <typename T>
  explicit ScratchScope(MemoryPool<T>& pool) : ScratchScope(pool.core_) {}

  /**
   * @brief Open a scope and declare the buffers it will hold at once.
   *
   * Cheap after the first call on a thread.
   *
   * @param pool  Pool to borrow from.
   * @param sizes Sizes in bytes.
   */
  template <typename T>
  ScratchScope(MemoryPool<T>& pool, std::initializer_list<std::size_t> sizes)
    : ScratchScope(pool.core_)
  {
    reserve(sizes.begin(), sizes.size());
  }

  /** @brief Return Span buffers and report any Mat that is still alive. */
  ~ScratchScope();

  ScratchScope(const ScratchScope&) = delete;
  ScratchScope& operator=(const ScratchScope&) = delete;
  static void* operator new(std::size_t) = delete;
  static void* operator new[](std::size_t) = delete;

  /**
   * @brief A continuous, reference-counted Mat in pool memory.
   *
   * Its contents are undefined. The memory returns to the pool when the last
   * copy or ROI is gone.
   *
   * @throws std::invalid_argument for an empty size or a wrong depth.
   * @throws std::length_error if a strict byte limit would be passed.
   * @throws std::bad_alloc if memory runs out.
   */
  cv::Mat mat(int rows, int cols, int type);

  /**
   * @brief Typed views.
   *
   * get<cv::Mat>(rows, cols, type), get<cv::Mat_<U>>(rows, cols) or
   * get<Span<U>>(count).
   */
  template <typename View, typename... Args>
  auto get(Args&&... args)
  {
    return detail::WrapTraits<View>::make(*this, std::forward<Args>(args)...);
  }

  /** @brief Unique number of this scope, as reported in a Violation. */
  std::uint64_t id() const noexcept;

  /**
   * @brief Times a Mat carrying the pool allocator was re-created with a new
   *        size or type, for example by an OpenCV output argument.
   *
   * OpenCV then silently uses its default allocator, so the pool is bypassed.
   * Counted for the whole process.
   */
  static std::size_t fallback_count() noexcept;

private:
  template <typename View>
  friend struct detail::WrapTraits;

  /** @brief Common part of the public constructors. */
  explicit ScratchScope(std::shared_ptr<detail::PoolCore> core);

  /** @brief Forward a declaration to the arena. */
  void reserve(const std::size_t* sizes, std::size_t count);

  /** @brief Take a block and a lease for it, and count them on this scope. */
  std::unique_ptr<detail::Lease> borrow(std::size_t bytes);

  /** @brief Untracked memory for a Span; returned when the scope ends. */
  void* raw(std::size_t bytes, int depth);

  std::shared_ptr<detail::PoolCore> core_;           ///< pool being borrowed from
  std::shared_ptr<detail::Arena> arena_;             ///< this thread's arena
  std::shared_ptr<detail::ScopeState> state_;        ///< counters shared with leases
  std::vector<std::unique_ptr<detail::Lease>> raw_;  ///< Span leases
};

namespace detail
{

/** @brief get<cv::Mat>(rows, cols, type). */
template <>
struct WrapTraits<cv::Mat>
{
  /** @brief Same as ScratchScope::mat(). */
  static cv::Mat make(ScratchScope& s, int rows, int cols, int type)
  {
    return s.mat(rows, cols, type);
  }
};

/** @brief get<cv::Mat_<U>>(rows, cols). */
template <typename U>
struct WrapTraits<cv::Mat_<U>>
{
  /** @brief A typed Mat header over pool memory. */
  static cv::Mat_<U> make(ScratchScope& s, int rows, int cols)
  {
    cv::Mat m = s.mat(rows, cols, cv::traits::Type<U>::value);
    return cv::Mat_<U>(m);  // same data, same reference count
  }
};

/** @brief get<Span<U>>(count). */
template <typename U>
struct WrapTraits<Span<U>>
{
  static_assert(std::is_trivially_copyable<U>::value&& std::is_trivially_destructible<U>::value,
    "Span<U> needs a trivial element type");
  static_assert(alignof(U) <= 64, "over-aligned element type");

  /** @brief count uninitialised elements. */
  static Span<U> make(ScratchScope& s, std::size_t count)
  {
    if (count > static_cast<std::size_t>(-1) / sizeof(U)) throw std::bad_alloc();
    int depth = -1;
    if constexpr (std::is_arithmetic<U>::value) depth = cv::DataDepth<U>::value;
    U* p = static_cast<U*>(s.raw(count * sizeof(U), depth));
    // Starts the lifetime of U objects in byte storage without initialising them.
    for (std::size_t i = 0; i < count; ++i) ::new (static_cast<void*>(p + i)) U;
    return Span<U>(p, count);
  }
};

}  // namespace detail
}  // namespace memorypool
