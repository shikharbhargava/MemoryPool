#pragma once

#include <cstddef>

namespace memorypool {

/// Minimal C++17 stand-in for std::span. It is not reference counted:
/// it must not be used after its ScratchScope ends.
template <typename U>
class Span {
public:
    Span(U* data, std::size_t size) noexcept : data_(data), size_(size) {}
    U* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    U* begin() const noexcept { return data_; }
    U* end() const noexcept { return data_ + size_; }
    U& operator[](std::size_t i) const noexcept { return data_[i]; }

private:
    U* data_;
    std::size_t size_;
};

}  // namespace memorypool
