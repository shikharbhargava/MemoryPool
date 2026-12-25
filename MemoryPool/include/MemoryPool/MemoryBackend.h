#pragma once

#include <cstddef>
#include <cstdint>

namespace memorypool {

class MemoryBackend {
public:
    virtual ~MemoryBackend() = default;

    virtual void* allocate(size_t bytes, size_t alignment) = 0;
    virtual void deallocate(void* ptr, size_t bytes) noexcept = 0;

    virtual uintptr_t fence(uintptr_t queue) { return 0; }
};

class HostBackend : public MemoryBackend {
public:
    void* allocate(size_t bytes, size_t alignment) override;
    void deallocate(void* ptr, size_t bytes) noexcept override;
};

class FakeBackend : public MemoryBackend {
public:
    struct Stats {
        size_t allocations = 0;
        size_t deallocations = 0;
        size_t bytes_allocated = 0;
        size_t bytes_deallocated = 0;
    };

    void* allocate(size_t bytes, size_t alignment) override;
    void deallocate(void* ptr, size_t bytes) noexcept override;

    Stats stats() const noexcept;
    void reset_stats() noexcept;

private:
    mutable Stats stats_;
};

}  // namespace memorypool
