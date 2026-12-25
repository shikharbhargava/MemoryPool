#pragma once

#include <memory>
#include <cstddef>

namespace memorypool {

class MemoryBackend;

template <typename T>
class BackendAllocator {
public:
    using value_type = T;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using propagate_on_container_move_assignment = std::true_type;
    using is_always_equal = std::false_type;

    static constexpr size_t alignment = 64;

    explicit BackendAllocator(MemoryBackend* backend) noexcept : backend_(backend) {}

    template <typename U>
    BackendAllocator(const BackendAllocator<U>& other) noexcept
        : backend_(other.backend_) {}

    T* allocate(size_t n);
    void deallocate(T* p, size_t n) noexcept;

    template <typename U>
    bool operator==(const BackendAllocator<U>& other) const noexcept {
        return backend_ == other.backend_;
    }

    template <typename U>
    bool operator!=(const BackendAllocator<U>& other) const noexcept {
        return backend_ != other.backend_;
    }

private:
    template <typename U>
    friend class BackendAllocator;

    MemoryBackend* backend_;
};

}  // namespace memorypool
