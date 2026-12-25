#include "MemoryPool/BackendAllocator.h"
#include "MemoryPool/MemoryBackend.h"

#include <stdexcept>

namespace memorypool {

template <typename T>
T* BackendAllocator<T>::allocate(size_t n) {
    if (!backend_) {
        throw std::runtime_error("BackendAllocator: backend is null");
    }
    if (n == 0) {
        throw std::invalid_argument("BackendAllocator::allocate: n == 0");
    }

    size_t bytes = n * sizeof(T);
    void* ptr = backend_->allocate(bytes, alignment);
    return static_cast<T*>(ptr);
}

template <typename T>
void BackendAllocator<T>::deallocate(T* p, size_t n) noexcept {
    if (backend_ && p) {
        backend_->deallocate(p, n * sizeof(T));
    }
}

template class BackendAllocator<float>;
template class BackendAllocator<std::byte>;

}  // namespace memorypool
