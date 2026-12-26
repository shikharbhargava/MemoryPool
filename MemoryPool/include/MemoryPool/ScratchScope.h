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

namespace memorypool {

namespace detail {
template <typename View>
struct WrapTraits;  // specialised below; an unsupported view does not compile
}

/// Stack-only lease on the calling thread's arena. Every buffer taken from it
/// must be dead when it ends.
class ScratchScope {
public:
    template <typename T>
    explicit ScratchScope(MemoryPool<T>& pool) : ScratchScope(pool.core_) {}

    /// Declare the buffers this scope will hold at once (bytes). Cheap after the
    /// first call on a thread.
    template <typename T>
    ScratchScope(MemoryPool<T>& pool, std::initializer_list<std::size_t> sizes)
        : ScratchScope(pool.core_) {
        reserve(std::vector<std::size_t>(sizes));
    }

    ~ScratchScope();

    ScratchScope(const ScratchScope&) = delete;
    ScratchScope& operator=(const ScratchScope&) = delete;
    static void* operator new(std::size_t) = delete;
    static void* operator new[](std::size_t) = delete;

    /// A continuous, reference-counted Mat in pool memory. Contents are undefined.
    cv::Mat mat(int rows, int cols, int type);

    /// get<cv::Mat>(rows, cols, type), get<cv::Mat_<U>>(rows, cols), get<Span<U>>(count)
    template <typename View, typename... Args>
    auto get(Args&&... args) {
        return detail::WrapTraits<View>::make(*this, std::forward<Args>(args)...);
    }

    std::uint64_t id() const noexcept;

    /// Times a Mat carrying the pool allocator was re-created (new size or type),
    /// for example by an OpenCV output argument. OpenCV then silently uses its
    /// default allocator, so the pool is bypassed. Process-wide.
    static std::size_t fallback_count() noexcept;

private:
    template <typename View>
    friend struct detail::WrapTraits;

    explicit ScratchScope(std::shared_ptr<detail::PoolCore> core);
    void reserve(const std::vector<std::size_t>& sizes);
    void* raw(std::size_t bytes, int depth);  // for Span; released at scope exit

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

namespace detail {

template <>
struct WrapTraits<cv::Mat> {
    static cv::Mat make(ScratchScope& s, int rows, int cols, int type) {
        return s.mat(rows, cols, type);
    }
};

template <typename U>
struct WrapTraits<cv::Mat_<U>> {
    static cv::Mat_<U> make(ScratchScope& s, int rows, int cols) {
        cv::Mat m = s.mat(rows, cols, cv::traits::Type<U>::value);
        return cv::Mat_<U>(m);  // same data, same reference count
    }
};

template <typename U>
struct WrapTraits<Span<U>> {
    static_assert(std::is_trivially_copyable<U>::value && std::is_trivially_destructible<U>::value,
                  "Span<U> needs a trivial element type");
    static_assert(alignof(U) <= 64, "over-aligned element type");
    static Span<U> make(ScratchScope& s, std::size_t count) {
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
