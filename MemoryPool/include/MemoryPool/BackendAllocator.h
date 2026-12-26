#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <utility>

#include "MemoryPool/MemoryBackend.h"

namespace memorypool {

/// std::allocator that takes 64-byte aligned memory from a MemoryBackend.
/// It shares ownership of the backend, so a block can outlive its pool.
template <typename T>
class BackendAllocator {
public:
    using value_type = T;
    static constexpr std::size_t alignment = 64;

    explicit BackendAllocator(std::shared_ptr<MemoryBackend> backend) noexcept
        : backend_(std::move(backend)) {}
    template <typename U>
    BackendAllocator(const BackendAllocator<U>& other) noexcept : backend_(other.backend()) {}

    T* allocate(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_alloc();
        return static_cast<T*>(backend_->allocate(n * sizeof(T), alignment));
    }
    void deallocate(T* p, std::size_t n) noexcept { backend_->deallocate(p, n * sizeof(T)); }

    const std::shared_ptr<MemoryBackend>& backend() const noexcept { return backend_; }

private:
    std::shared_ptr<MemoryBackend> backend_;
};

template <typename T, typename U>
bool operator==(const BackendAllocator<T>& a, const BackendAllocator<U>& b) noexcept {
    return a.backend() == b.backend();
}
template <typename T, typename U>
bool operator!=(const BackendAllocator<T>& a, const BackendAllocator<U>& b) noexcept {
    return !(a == b);
}

}  // namespace memorypool
