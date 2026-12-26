#pragma once

#include <atomic>
#include <cstddef>

namespace memorypool {

/// Source of all block memory. allocate()/deallocate() may be called from any thread.
class MemoryBackend {
public:
    virtual ~MemoryBackend() = default;
    virtual void* allocate(std::size_t bytes, std::size_t alignment) = 0;
    virtual void deallocate(void* ptr, std::size_t bytes) noexcept = 0;
};

class HostBackend : public MemoryBackend {
public:
    void* allocate(std::size_t bytes, std::size_t alignment) override;
    void deallocate(void* ptr, std::size_t bytes) noexcept override;
};

/// Host memory with counters, for tests.
class FakeBackend : public HostBackend {
public:
    void* allocate(std::size_t bytes, std::size_t alignment) override;
    void deallocate(void* ptr, std::size_t bytes) noexcept override;

    std::size_t allocations() const noexcept { return allocations_; }
    std::size_t deallocations() const noexcept { return deallocations_; }
    std::size_t bytes_live() const noexcept { return bytes_live_; }

private:
    std::atomic<std::size_t> allocations_{0};
    std::atomic<std::size_t> deallocations_{0};
    std::atomic<std::size_t> bytes_live_{0};
};

}  // namespace memorypool
