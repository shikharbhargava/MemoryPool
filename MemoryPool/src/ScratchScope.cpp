#include "MemoryPool/ScratchScope.h"

#include <atomic>
#include <limits>
#include <new>
#include <stdexcept>

namespace memorypool {
namespace {

/// Counts what one scope still has outstanding. Shared with its Mats.
struct ScopeState {
    std::uint64_t id = 0;
    std::atomic<std::size_t> blocks{0};
    std::atomic<std::size_t> bytes{0};
};

/// Kept in UMatData::userdata until the last reference to the Mat dies.
struct Lease {
    detail::Block block;
    std::weak_ptr<detail::Arena> arena;  // may be gone: thread exit, pool destroyed
    std::shared_ptr<ScopeState> scope;
    bool poison = false;
};

thread_local Lease* pending = nullptr;  // hand-over from mat() to allocate()
std::atomic<std::size_t> fallbacks{0};
std::atomic<std::uint64_t> next_scope_id{1};

void give_back(Lease& lease) noexcept {
    --lease.scope->blocks;
    lease.scope->bytes -= lease.block->capacity;
    if (auto arena = lease.arena.lock()) arena->release(std::move(lease.block), lease.poison);
}

class PoolMatAllocator final : public cv::MatAllocator {
public:
    // Never destroyed: a Mat may call it during program shutdown.
    static PoolMatAllocator* instance() {
        static PoolMatAllocator* allocator = new PoolMatAllocator;
        return allocator;
    }

    cv::UMatData* allocate(int dims, const int* sizes, int type, void* data, std::size_t* step,
                           cv::AccessFlag flags, cv::UMatUsageFlags usage) const override {
        // getUMat() asks the Mat's allocator to wrap existing data. That is a
        // second header over memory we already track, so OpenCV's own allocator
        // handles it.
        if (data)
            return cv::Mat::getStdAllocator()->allocate(dims, sizes, type, data, step, flags,
                                                        usage);
        std::size_t total = CV_ELEM_SIZE(type);
        for (int i = dims - 1; i >= 0; --i) {
            if (step) step[i] = total;
            total *= static_cast<std::size_t>(sizes[i]);
        }
        if (!pending || pending->block->capacity < total) {
            // OpenCV catches this and uses its default allocator.
            ++fallbacks;
            throw std::runtime_error("MemoryPool: Mat allocation outside a ScratchScope");
        }
        auto* u = new cv::UMatData(this);
        u->data = u->origdata = static_cast<uchar*>(pending->block->data);
        u->size = total;
        u->userdata = pending;
        pending = nullptr;
        return u;
    }

    bool allocate(cv::UMatData* u, cv::AccessFlag, cv::UMatUsageFlags) const override {
        return u != nullptr;
    }

    void deallocate(cv::UMatData* u) const override {  // after the LAST reference
        if (!u) return;
        std::unique_ptr<Lease> lease(static_cast<Lease*>(u->userdata));
        give_back(*lease);
        delete u;
    }
};

}  // namespace

struct ScratchScope::Impl {
    std::shared_ptr<detail::PoolCore> core;
    std::shared_ptr<detail::Arena> arena;
    std::shared_ptr<ScopeState> state;
    std::vector<std::unique_ptr<Lease>> raw;  // Span leases

    std::unique_ptr<Lease> lease(std::size_t bytes) {
        auto l = std::make_unique<Lease>();
        l->arena = arena;
        l->scope = state;
        l->poison = core->config().poison;
        l->block = arena->acquire(*core, bytes);  // limit errors reach the caller here
        ++state->blocks;
        state->bytes += l->block->capacity;
        return l;
    }
};

ScratchScope::ScratchScope(std::shared_ptr<detail::PoolCore> core)
    : impl_(std::make_unique<Impl>()) {
    impl_->core = std::move(core);
    impl_->arena = impl_->core->local_arena();
    impl_->state = std::make_shared<ScopeState>();
    impl_->state->id = next_scope_id++;
}

ScratchScope::~ScratchScope() {
    for (auto& lease : impl_->raw) give_back(*lease);
    const std::size_t left = impl_->state->blocks;
    if (left != 0) impl_->core->report({impl_->state->id, left, impl_->state->bytes});
}

std::uint64_t ScratchScope::id() const noexcept { return impl_->state->id; }

std::size_t ScratchScope::fallback_count() noexcept { return fallbacks; }

void ScratchScope::reserve(const std::vector<std::size_t>& sizes) {
    impl_->arena->reserve(*impl_->core, sizes);
}

cv::Mat ScratchScope::mat(int rows, int cols, int type) {
    if (rows <= 0 || cols <= 0) throw std::invalid_argument("MemoryPool: empty Mat requested");
    if (impl_->core->depth >= 0 && CV_MAT_DEPTH(type) != impl_->core->depth)
        throw std::invalid_argument("MemoryPool: Mat depth differs from the pool element type");
    const std::size_t elem = CV_ELEM_SIZE(type);
    const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (count > std::numeric_limits<std::size_t>::max() / elem) throw std::bad_alloc();

    auto lease = impl_->lease(count * elem);
    cv::Mat m;
    m.allocator = PoolMatAllocator::instance();
    pending = lease.get();
    try {
        m.create(rows, cols, type);
    } catch (...) {
        pending = nullptr;
        give_back(*lease);
        throw;
    }
    if (!m.u || m.u->currAllocator != PoolMatAllocator::instance()) {
        pending = nullptr;
        give_back(*lease);
        throw std::runtime_error("MemoryPool: OpenCV did not use the pool allocator");
    }
    lease.release();  // now owned by the Mat's UMatData
    return m;
}

void* ScratchScope::raw(std::size_t bytes, int depth) {
    if (impl_->core->depth >= 0 && depth != impl_->core->depth)
        throw std::invalid_argument("MemoryPool: Span type differs from the pool element type");
    impl_->raw.reserve(impl_->raw.size() + 1);
    impl_->raw.push_back(impl_->lease(bytes));
    return impl_->raw.back()->block->data;
}

}  // namespace memorypool
