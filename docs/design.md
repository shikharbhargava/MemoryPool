    # MemoryPool: Host-Memory Management Design

    ## Overview

    MemoryPool is a thread-safe, block-based memory pool for video processing pipelines. It manages fixed-size, pre-allocated buffers to eliminate per-frame allocations and provide efficient scratch memory for image processing operations.

    Blocks remain alive as long as any escaped reference (e.g., cv::Mat copy, ROI) exists, even after the acquiring thread exits or the pool is destroyed.

    ## Context & Assumptions

    ### Processing Model
    - A video pipeline calls `process(frame)` on several objects, once per event loop, on fixed threads
    - Each class needs **6–12 MB of scratch memory per call**, sometimes several variants
    - Contents are never needed after `process()` returns
    - Today: classes allocate buffers at construction, keep them as mutable members, use const processing functions

    ### Target Platform
    - Ubuntu 22.04 and 24.04, x86_64
    - C++17
    - CMake
    - OpenCV (distro packages, built with default allocator)
    - GoogleTest
    - No GPU or DeepStream code in this iteration

    ### OpenCV Integration Challenge
    - OpenCV's `cv::Mat` constructor catches exceptions from `MatAllocator::allocate()` and silently falls back to the default allocator
    - The custom allocator must be explicitly acquired (reference counted) *before* allocate() completes
    - Fallback detection: check `Mat.u->currAllocator` after construction
    - Violations (e.g., limit exceeded) must be reported to scope.get() caller, not silently ignored

    ## Architecture

    ### Core Design Principles

    1. **Fixed-size blocks**: MemoryPool owns fixed-size, 64-byte aligned blocks backed by `std::vector<T, BackendAllocator<T>>`
    - Blocks are never resized or exposed to users
    - T defaults to `float`; `T = bool` is rejected at compile time
    - Backend allocator is the sole source of memory (malloc-free chain)

    2. **Type safety**:
    - `MemoryPool<float>`: only serves float views (CV_32F, Span<float>)
    - `MemoryPool<std::byte>`: serves mixed types (8U, 32F, etc.) with correct alignment and object lifetime
    - For other T, element depth must equal T
    - Unsupported views fail at compile time

    3. **Thread isolation**:
    - One arena per thread, owned by the pool
    - Bound on first use (lazy initialization)
    - Arena lives in one shared library; pool is passed to classes (not a hidden global)
    - Pool is passed by value or reference, not stored globally

    4. **Backend abstraction**:
    - `MemoryBackend` interface: `allocate(bytes, align)`, `deallocate(ptr, bytes)`, `fence(queue) -> token`
    - Two concrete implementations: `HostBackend` (malloc/free) and `FakeBackend` (for testing)
    - Design allows CUDA backend addition later

    5. **Block lifetime**:
    - Blocks are shared-ownership (via `std::shared_ptr` or refcounting)
    - Acquired at scope entry, tagged with scope ID
    - At scope exit, any tagged block still live is a violation
    - Block stays alive even after thread exit or pool destruction if escaped references exist
    - When last reference dies, block is returned to arena or destroyed

    ### Core Components

    #### MemoryPool<T>

    ```cpp
    template <typename T = float>
    class MemoryPool {
    public:
        struct Config {
            size_t byte_limit;      // 0 = unlimited
            bool strict;            // true: throw on limit; false: warn and grow
            // Policy: strict=true + limit throws; strict=false + limit logs warning
        };
        
        struct Stats {
            size_t reserved;        // Total pre-allocated bytes
            size_t in_use;          // Currently allocated bytes
            size_t peak;            // Peak in_use
            size_t hits;            // Successful allocations from pool
            size_t misses;          // Requests exceeding free blocks (served from bigger block or fallback)
            size_t fallbacks;       // Requests that fell back to backend directly
            size_t violations;      // Blocks still live at scope exit
        };
        
        using ViolationHandler = std::function<void(
            uint64_t block_id,
            uint64_t scope_id,
            size_t bytes,
            uint32_t ref_count) noexcept>;
        
        // Initialization
        // Note: BackendAllocator<T> created from backend for std::vector
        MemoryPool(MemoryBackend* backend, Config config = {.byte_limit = 0, .strict = false});
        ~MemoryPool();
        
        // Per-pool violation handler (per-pool, noexcept)
        void set_violation_handler(ViolationHandler handler) noexcept;
        
        // Configuration: which thread calls, which classes' requirements
        // Thread: calling thread's arena is configured
        // Classes: array of class requirement arrays; e.g.
        //   std::array<std::array<size_t, 2>, 3>{{
        //     {6220800, 6220800},     // FrameEnhancer
        //     {11059200},             // Normalizer
        //     {8294400}               // MotionScorer
        //   }}
        // If the calling thread's arena already has blocks, verifies they match
        // reserve() on a second thread configures that thread's arena independently
        template <size_t NumClasses, size_t MaxBlocksPerClass>
        void reserve(const std::array<std::array<size_t, MaxBlocksPerClass>, NumClasses>& class_requirements);
        
        // Reconfigure this thread's arena: adjust byte limit or trim blocks
        // Useful after detecting a need for different sizes (e.g., resolution change)
        void reconfigure(Config config);
        
        // Statistics
        Stats stats() const;
        
        // Scope management
        ScratchScope acquire_scope();
    };

    // Explicit instantiations in shared library
    template class MemoryPool<float>;
    template class MemoryPool<std::byte>;
    ```

    **Compile-time guards**:
    - `MemoryPool<bool>` rejected at compile time
    - For non-float T, verify element depth matches

    #### ScratchScope

    Non-copyable, non-movable stack-only scope guard:

    ```cpp
    class ScratchScope {
    public:
        // Binds to calling thread's arena in the pool
        explicit ScratchScope(MemoryPool* pool);
        ~ScratchScope();
        
        // Deleted copy/move
        ScratchScope(const ScratchScope&) = delete;
        ScratchScope& operator=(const ScratchScope&) = delete;
        ScratchScope(ScratchScope&&) = delete;
        ScratchScope& operator=(ScratchScope&&) = delete;
        
        // View acquisition through specialization
        // Exceptions from allocate (e.g., limit exceeded) propagate to caller
        // OpenCV exceptions are caught; fallback to default allocator is detected
        template <typename View, typename... Args>
        View get(Args&&... args);
    };
    ```

    **Supported view specializations**:
    - `get<cv::Mat>(rows, cols, type)` → cv::Mat
    - `get<cv::Mat_<U>>(rows, cols)` → cv::Mat_<U>
    - `get<Span<U>>(size)` → Span<U>
    - Other combinations fail to compile

    **Acquisition protocol**:
    1. scope.get<View>(...) is called
    2. Arena tries to find/allocate a free block of required size
    3. **Block is acquired and tagged with this scope_id BEFORE calling cv::Mat::create()**
    4. If limit exceeded in step 3, exception is thrown to scope.get() caller, block is never acquired
    5. cv::Mat::create() calls our allocator.allocate(), which returns the already-acquired block
    6. If cv::Mat constructor throws (unlikely, but exception-safe), block remains tagged; treated as violation at scope exit
    7. cv::Mat copy or ROI increments OpenCV's ref count on the Mat, but doesn't create new pool block
    8. At scope exit, all blocks tagged with this scope_id are checked; if deallocate() hasn't been called, violation reported

    #### BackendAllocator<T> (Custom std::allocator)

    Wraps a `MemoryBackend*` to serve as `std::allocator<T>` for `std::vector<T, BackendAllocator<T>>`:

    ```cpp
    template <typename T>
    class BackendAllocator {
    public:
        using value_type = T;
        
        explicit BackendAllocator(MemoryBackend* backend) noexcept;
        
        // Required allocator interface
        T* allocate(size_t n);  // throws if backend fails; propagates allocation errors
        void deallocate(T* p, size_t n) noexcept;
        
        // Alignment is 64 bytes for all T
        static constexpr size_t alignment = 64;
    };
    ```

    Blocks are created as `std::vector<T, BackendAllocator<T>>`, ensuring the backend is the only source.

    #### PoolMatAllocator

    One long-lived `PoolMatAllocator` instance, **never owned by a scope or arena**. It is registered with OpenCV and reused for all allocations from all scopes. Per-block metadata stored in `UMatData::userdata`:

    ```cpp
    class PoolMatAllocator : public cv::MatAllocator {
    public:
        explicit PoolMatAllocator(MemoryBackend* backend) noexcept;
        
        // Extracted from installed /usr/include/opencv4/opencv2/core/mat.hpp
        // Only override the essential ones for our use case:
        
        virtual cv::UMatData* allocate(int dims, const int* sizes, int type,
                                     void* data, size_t* step, 
                                     cv::AccessFlag flags, 
                                     cv::UMatUsageFlags usageFlags) const override;
    
        virtual bool allocate(cv::UMatData* data, cv::AccessFlag accessflags, 
                            cv::UMatUsageFlags usageFlags) const override;
    
        virtual void deallocate(cv::UMatData* data) const override;
    
        // map, unmap, download, upload: inherit default (no-op) or implement as needed
    };
    ```

    **Block metadata in UMatData::userdata**:
    - Each allocated UMatData gets a custom deleter/metadata stored in userdata
    - Metadata includes: scope_id, block reference (shared_ptr<Block>), arena reference, backend pointer
    - When deallocate() is called, check if userdata has this scope's tag
    - At scope exit, scan arena in-use blocks for any with matching scope_id where deallocate() hasn't run

    **Key property**:
    - Block is acquired (refcounted via shared_ptr) **before** returning from allocate()
    - If allocate() throws before acquiring, shared_ptr isn't created, block isn't referenced
    - Fallback detection: after scope.get<cv::Mat>(), check `Mat.u->currAllocator` to confirm allocation used our allocator

    #### MemoryBackend Interface

    ```cpp
    class MemoryBackend {
    public:
        virtual ~MemoryBackend() = default;
        
        virtual void* allocate(size_t bytes, size_t alignment) = 0;
        virtual void deallocate(void* ptr, size_t bytes) noexcept = 0;
        
        // Optional completion fence (default no-op)
        // queue: opaque backend queue identifier
        // returns: token that can be queried or waited (backend-dependent)
        virtual uintptr_t fence(uintptr_t queue) { return 0; }
    };

    class HostBackend : public MemoryBackend {
        void* allocate(size_t bytes, size_t alignment) override;
        void deallocate(void* ptr, size_t bytes) noexcept override;
    };

    class FakeBackend : public MemoryBackend {
        // For testing; tracks allocs/deallocs
        void* allocate(size_t bytes, size_t alignment) override;
        void deallocate(void* ptr, size_t bytes) noexcept override;
    };
    ```

    ### Memory Sizing & Arena Management

    #### reserve() Strategy (Per-Thread)

    Each thread calls `reserve()` once to configure its arena. The calling thread receives class requirements as `std::array`:

    ```cpp
    // Example usage on thread 1:
    std::array<std::array<size_t, 2>, 3> reqs{{
        {6220800, 6220800},     // FrameEnhancer (2 blocks)
        {11059200, 0},          // Normalizer (1 block)
        {8294400, 0}            // MotionScorer (1 block)
    }};
    pool.reserve(reqs);  // Configures calling thread's arena
    ```

    Algorithm:
    1. For each class, sort block sizes in **descending order** (largest first)
    2. For each position (0, 1, 2, ...), take the **maximum** across all classes
    3. Create blocks in arena for each non-zero max

    Result for three examples:
    ```
    Class requirements (original):
      FrameEnhancer: {6220800, 6220800}
      Normalizer:    {11059200, 0}
      MotionScorer:  {8294400, 0}

    After sorting descending per class:
      FrameEnhancer: {6220800, 6220800}  (already sorted)
      Normalizer:    {11059200, 0}       (already sorted)
      MotionScorer:  {8294400, 0}        (already sorted)

    Position 0: max(6220800, 11059200, 8294400) = 11059200
    Position 1: max(6220800, 0, 0)               = 6220800
    Total:                                       17280000 bytes
    ```

    **Thread semantics**:
    - Each thread calls `reserve()` independently (lazy arena initialization)
    - If a thread calls `reserve()` twice, the second call verifies compatibility or reconfigures
    - Different threads may call `reserve()` with different requirements

    **Block reuse**:
    - A free block larger than requested serves smaller requests
    - Blocks are tagged with arena/thread to prevent cross-thread reuse

    #### Config and Limits

    ```cpp
    struct Config {
        size_t byte_limit;      // Max total bytes in-use per arena; 0 = unlimited
        bool strict;            // true: throw on limit; false: warn and grow
    };
    ```

    Behavior:
    - **byte_limit = 0, strict = any**: unlimited growth
    - **byte_limit > 0, strict = true**: allocate() throws if would exceed
    - **byte_limit > 0, strict = false**: log warning, allocate anyway

    Violation handler:
    - Called when block still live at scope exit (block_id, scope_id, bytes, ref_count)
    - Per-pool, registered via `set_violation_handler()`
    - Handler is noexcept (must not throw)

    #### Statistics

    Counters (per arena):
    - **reserved**: bytes pre-allocated in blocks
    - **in_use**: currently occupied bytes
    - **peak**: max in_use since last reset
    - **hits**: allocations served from free pool blocks
    - **misses**: allocations where no free block of exact size; served from larger block or backend
    - **fallbacks**: allocations that bypassed the pool entirely (backend direct, or OpenCV fallback)
    - **violations**: blocks still live at scope exit

    #### Thread Safety

    - Each thread gets its own arena (lazy-initialized)
    - Arena holds a list of free blocks and in-use blocks (per-block ref_count via shared_ptr)
    - Thread-local storage for arena lookup
    - Wrong-thread release: attempted release on wrong arena detected, violation handler called, neither arena corrupted

    #### Block Lifetime and Shared Ownership

    Blocks are `std::shared_ptr<Block>`:
    - Block is acquired (refcount incremented) when allocated to scope
    - Block is released (refcount decremented) when scope exits
    - Block is tagged with scope_id when acquired
    - If still live at scope exit, violation handler is called
    - Block is destroyed only when last reference dies (including escaped cv::Mat copies)
    - Thread exit or pool destruction does not destroy live blocks; they persist until released

    ### Example Classes

    Three example classes, each with two implementations:

    #### FrameEnhancer
    - Input: 1920×1080 CV_8UC3 frame
    - Two variants: "bright" and "contrast" (6,220,800 bytes each)
    - Both held at once during processing
    - **Mutable members version**: two cv::Mat members
    - **Pooled version**: two cv::Mat acquired in ScratchScope

    #### Normalizer
    - Input: 1280×720 CV_32FC3 image
    - Size: 11,059,200 bytes (1280 × 720 × 3 × sizeof(float))
    - **Mutable members version**: one cv::Mat member
    - **Pooled version**: one cv::Mat acquired in ScratchScope

    #### MotionScorer
    - Input: 1920×1080 frame stream
    - Accumulator: CV_32FC1 (8,294,400 bytes, 1920 × 1080 × sizeof(float))
    - Must zero the buffer itself
    - Previous frame is persistent state (stays a member)
    - **Mutable members version**: accumulator as member
    - **Pooled version**: accumulator acquired in ScratchScope, zeroed per call

    ### Demo Program

    Runs all three classes in a loop on one thread, prints:
    - Bytes held **before** pool setup (mutable members version): ~31,795,200
    - Bytes held **after** pool + pooled version: ~17,280,000
    - Demonstrate that pool is working and saving memory

    ## Unit Tests (GoogleTest)

    ### Allocation Tests

    1. **Block alignment**: Blocks are 64-byte aligned; a released block is reused
    2. **Warm-up**: No new block allocation after 1,000 loops with same scope/block pattern
    3. **reserve() calculation**: Three examples yield 17,280,000 bytes
    4. **Dynamic growth**: New, larger resolution grows arena; `reconfigure()` trims it
    5. **Strict limits**: Exceeding byte limit throws and leaves pool usable
    6. **Invalid requests**: Zero-size and overflowing requests rejected
    7. **Multiple threads**: Each thread has independent reserve() and arena

    ### Ownership & Guard Tests

    1. **Non-overlapping**: Two live requests never overlap (blocks are distinct)
    2. **Stored references**: 
    - A cv::Mat copy (or ROI, header) increments block ref_count
    - Block stays reserved until all copies destroyed
    - Block not handed to another scope while still live
    3. **Reassignment**: Reassigning a scoped cv::Mat (old Mat destroyed, new acquired) doesn't cause false violation
    4. **Exception safety**: Exception inside scope returns all blocks (destructor runs)
    5. **Nested scopes**: 
    - Inner scope releases before outer
    - No shared blocks between scopes
    - Violation at inner scope exit reported for inner blocks only
    6. **Scope isolation**: 
    - Allocation outside scope not tracked; not under pool management
    - Allocator fallback detected: check `Mat.u->currAllocator`

    ### Type Tests

    1. **MemoryPool<float>**: 
    - Gives CV_32F views (Span<float>)
    - CV_8U rejected at runtime (allocate() throws BadAlloc)
    2. **MemoryPool<std::byte>**: 
    - Serves CV_8U and CV_32F from one pool
    - Correct alignment and type interpretation
    3. **Compile-time guards**: 
    - Unsupported views fail to compile
    - `MemoryPool<bool>` fails to compile

    ### Violation Detection Tests

    1. **Block still live at scope exit**: Tag block with scope_id; don't call deallocate(); report violation
    2. **deallocate() removes tag**: After deallocate() runs, Mat still exists but block is no longer tagged; no violation
    3. **Escaped Mat no violation**: Mat copy escapes; block is not tagged at scope exit (deallocate ran); no violation
    4. **Wrong-thread violation**: One arena tagged a block; another arena tried to deallocate; not found; violation reported

    ### Thread Tests

    1. **Thread isolation**: Two threads get separate arenas; can call `reserve()` independently
    2. **Stress**: Parallel stress (many threads, many iterations) passes under TSan
    3. **Wrong-thread access**: Attempted release on wrong thread detected, violation reported, neither arena corrupted
    4. **Thread exit**: Arena not destroyed if blocks are still live (shared ownership)
    5. **Escaped Mat outliving thread**: 
    - Thread 1 acquires and escapes a Mat (e.g., returns it)
    - Thread 1 exits
    - Thread 2 or main can still use the Mat (data valid)
    - Block not destroyed until Mat destroyed
    6. **Escaped Mat outliving pool**: 
    - Create pool, acquire and escape a Mat
    - Destroy pool
    - Mat is still valid (block kept alive by shared_ptr)
    - Destroying Mat frees the block

    ### Integration Tests

    1. **Shared modules**: Two shared libraries in one process use same pool instance
    2. **Identical output**: Pooled and member-buffer versions give identical results
    3. **Poisoning on**: With debug poisoning enabled, pooled version still correct (poison doesn't affect logic)
    4. **OpenCV fallback detection**: 
    - Acquire block with strict byte limit
    - If limit exceeded, OpenCV falls back to default allocator
    - Check `Mat.u->currAllocator` to detect fallback
    - Failure handler should be called
    5. **Strict mode with cv::Mat**: 
    - Set strict limit, reserve blocks
    - Request Mat exceeding limit
    - allocate() throws
    - Exception propagates to scope.get() caller
    - Pool remains usable
    - Next request within limit succeeds

    ## Implementation Phases

    ### Phase 1: Core Library
    - MemoryBackend interface: HostBackend, FakeBackend
    - BackendAllocator<T> custom allocator
    - MemoryPool<T> template with per-thread arenas
    - ScratchScope guard with `.get<View>()` specializations
    - PoolMatAllocator for cv::Mat backing
    - Explicit template instantiations: MemoryPool<float>, MemoryPool<std::byte>
    - Configuration, statistics, violation handlers

    ### Phase 2: Example Classes & Demo
    - FrameEnhancer (mutable + pooled versions)
    - Normalizer (mutable + pooled versions)
    - MotionScorer (mutable + pooled versions)
    - Demo program: memory before/after

    ### Phase 3: Tests & Validation
    - GoogleTest suite (all categories)
    - CMake presets for ASan+UBSan, TSan
    - Integration tests
    - README and documentation

    ## Known Limitations

    - **Raw pointers escaping pool blocks**: Not detected (Span<U> escape not tracked)
    - **GPU memory**: Not supported in this iteration
    - **Custom backends**: Limited to HostBackend and FakeBackend initially

    ## OpenCV Integration Details

    ### Verification Tasks
    - MatAllocator virtual method signatures from installed `opencv2/core/mat.hpp` (line 478+):
      ```cpp
      class CV_EXPORTS MatAllocator {
      public:
          virtual UMatData* allocate(int dims, const int* sizes, int type,
                                     void* data, size_t* step, 
                                     AccessFlag flags, UMatUsageFlags usageFlags) const = 0;
          virtual bool allocate(UMatData* data, AccessFlag accessflags, 
                                UMatUsageFlags usageFlags) const = 0;
          virtual void deallocate(UMatData* data) const = 0;
          virtual void map(UMatData* data, AccessFlag accessflags) const;
          virtual void unmap(UMatData* data) const;
          virtual void download(UMatData* data, void* dst, int dims, 
                                const size_t sz[], ...) const;
          virtual void upload(UMatData* data, const void* src, int dims, 
                              const size_t sz[], ...) const;
      };
      ```
    - Block metadata stored in cv::UMatData::userdata (custom deleter, scope_id, shared_ptr<Block>)
    - Exception handling: scope.get() acquires block before allocate() to avoid OpenCV fallback
    - Detecting fallback: check `Mat.u->currAllocator == custom_allocator_ptr`

    ### Expected Behavior: Acquisition Before cv::Mat::create()

    The critical difference: **block is acquired and tagged BEFORE entering cv::Mat constructor**:

    ```
    ScratchScope.get<cv::Mat>(rows, cols, type):
      1. Try arena.allocate(bytes)
      2. If limit exceeded in step 1, throw to caller (not caught by OpenCV)
      3. If step 1 succeeds, block acquired and tagged with scope_id
      4. Call cv::Mat::create() with our allocator
      5. cv::Mat constructor calls allocator.allocate(), gets pre-acquired block
      6. Mat is returned; block is live with scope tag
      7. If Mat is copied or ROI'd, OpenCV increments ref; block stays tagged with scope_id
      8. At scope exit, check: is block still tagged? Yes -> violation
    ```

    This ensures limit errors reach the caller without OpenCV silently falling back.

    ### deallocate() Removes Scope Tag

    ```
    PoolMatAllocator.deallocate(UMatData* u):
      1. Look up userdata: scope_id, block reference
      2. Remove scope_id tag from block (or mark deallocate() as called)
      3. Release block reference (refcount--; may return to pool)
      4. At scope exit, block no longer tagged -> no violation
      5. If Mat was copied, copy still lives; block stays in memory
      6. When last Mat copy destroyed, deallocate() called again (safe)
    ```

    ### Why Scope Tag, Not ref_count > 1

    - ref_count > 1 means OpenCV has copies (Mat, ROI, header)
    - Those copies are **legitimate escapes**: they should live past scope
    - Violation is: **scope acquiring a block and not releasing it** (deallocate() not called)
    - Two different Mat copies from two scopes can point to same block; only original scope's tag matters

    ---

    **Status**: Design complete, ready for spike implementation.
