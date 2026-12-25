#include "MemoryPool/MemoryBackend.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace memorypool {

void* HostBackend::allocate(size_t bytes, size_t alignment) {
    if (bytes == 0) {
        throw std::invalid_argument("Cannot allocate zero bytes");
    }
    if (alignment & (alignment - 1)) {
        throw std::invalid_argument("Alignment must be a power of 2");
    }

    // aligned_alloc requires size to be a multiple of alignment
    size_t aligned_bytes = ((bytes + alignment - 1) / alignment) * alignment;

    void* ptr = aligned_alloc(alignment, aligned_bytes);
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void HostBackend::deallocate(void* ptr, size_t bytes) noexcept {
    (void)bytes;  // unused
    if (ptr) {
        free(ptr);
    }
}

void* FakeBackend::allocate(size_t bytes, size_t alignment) {
    if (bytes == 0) {
        throw std::invalid_argument("Cannot allocate zero bytes");
    }
    if (alignment & (alignment - 1)) {
        throw std::invalid_argument("Alignment must be a power of 2");
    }

    // aligned_alloc requires size to be a multiple of alignment
    size_t aligned_bytes = ((bytes + alignment - 1) / alignment) * alignment;

    void* ptr = aligned_alloc(alignment, aligned_bytes);
    if (!ptr) {
        throw std::bad_alloc();
    }

    stats_.allocations++;
    stats_.bytes_allocated += bytes;
    return ptr;
}

void FakeBackend::deallocate(void* ptr, size_t bytes) noexcept {
    if (ptr) {
        free(ptr);
        stats_.deallocations++;
        stats_.bytes_deallocated += bytes;
    }
}

FakeBackend::Stats FakeBackend::stats() const noexcept {
    return stats_;
}

void FakeBackend::reset_stats() noexcept {
    stats_ = Stats();
}

}  // namespace memorypool
