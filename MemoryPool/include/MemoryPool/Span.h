/**
 * @file Span.h
 * @brief A plain pointer-and-length view of pool memory.
 */
#pragma once

#include <cstddef>

namespace memorypool
{

/**
 * @brief Minimal C++17 stand-in for std::span.
 *
 * It is not reference counted: it must not be used after its ScratchScope ends,
 * and the pool cannot detect it if you do.
 *
 * @tparam U Element type.
 */
template <typename U>
class Span
{
public:
  /** @brief View size elements starting at data. */
  Span(U* data, std::size_t size) noexcept : data_(data), size_(size) {}

  /** @brief First element. */
  U* data() const noexcept { return data_; }

  /** @brief Number of elements. */
  std::size_t size() const noexcept { return size_; }

  /** @brief Iterator to the first element. */
  U* begin() const noexcept { return data_; }

  /** @brief Iterator one past the last element. */
  U* end() const noexcept { return data_ + size_; }

  /** @brief Element i; no bounds check. */
  U& operator[](std::size_t i) const noexcept { return data_[i]; }

private:
  U* data_;           ///< first element (owned by the pool)
  std::size_t size_;  ///< number of elements
};

}  // namespace memorypool
