#include "MemoryPool/MemoryBackend.h"

#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>

namespace memorypool {

void* HostBackend::allocate(std::size_t bytes, std::size_t alignment) {
    if (bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0)
        throw std::invalid_argument("bad allocation size or alignment");
    if (bytes > std::numeric_limits<std::size_t>::max() - alignment) throw std::bad_alloc();
    void* ptr = std::aligned_alloc(alignment, (bytes + alignment - 1) / alignment * alignment);
    if (!ptr) throw std::bad_alloc();
    return ptr;
}

void HostBackend::deallocate(void* ptr, std::size_t) noexcept { std::free(ptr); }

void* FakeBackend::allocate(std::size_t bytes, std::size_t alignment) {
    void* ptr = HostBackend::allocate(bytes, alignment);
    ++allocations_;
    bytes_live_ += bytes;
    return ptr;
}

void FakeBackend::deallocate(void* ptr, std::size_t bytes) noexcept {
    ++deallocations_;
    bytes_live_ -= bytes;
    HostBackend::deallocate(ptr, bytes);
}

}  // namespace memorypool
