# MemoryPool

Shared scratch memory for video-processing classes (C++17, OpenCV, host memory).

Classes that each keep `mutable` buffers hold that memory all the time, although
they only use it inside `process()`. With the pool, the classes that run on one
thread share one set of buffers.

## Usage

```cpp
#include "MemoryPool.h"

using memorypool::MemoryPool;
using memorypool::ScratchScope;

class A {
public:
    explicit A(MemoryPool<std::byte>* pool) : pool_(pool) {}

    void process() const {
        // Sizes in bytes, all buffers held at the same time.
        ScratchScope scope(*pool_, {SIZE1, SIZE2, SIZE3});
        cv::Mat a = scope.mat(rows1, cols1, type1);
        cv::Mat b = scope.mat(rows2, cols2, type2);
        cv::Mat c = scope.mat(rows3, cols3, type3);
        // ... anything that leaves process() is a copy, or goes into a Mat
        // that the caller supplies.
    }  // every buffer goes back to the pool here

private:
    MemoryPool<std::byte>* pool_;
};
```

No `std::once_flag` and no separate `reserve()` call are needed. The first call
on a thread allocates on that thread; later calls find the buffers already there.
Objects may be created on one thread and moved to or used on another.

`pool.reserve({...})` is also available, to allocate ahead of the first scope.

## Outputs

A result that another stage reads can be borrowed by the caller instead of being
allocated on every call:

```cpp
ScratchScope scope(*pool, {pixels * CV_ELEM_SIZE(CV_32FC3)});
cv::Mat normalized = scope.mat(rows, cols, CV_32FC3);
normalizer.process(input, normalized);  // reused: size and type already match
// use `normalized` here
```

`Pipeline` in `Examples/demo/demo.cpp` gives each output a scope that lasts only
as long as something reads it.

## Sizing

Each thread keeps the **per-position maximum** of the declarations made on it,
largest first. Declarations never add up.

| Thread | Classes | Declarations (MiB) | Arena |
|---|---|---|---|
| 1 | A, B, C | {10,8,6}, {6}, {10,5} | 10+8+6 = 24 MiB |
| 2 | A, B | {10,8,6}, {6} | 24 MiB |
| 3 | C | {10,5} | 15 MiB |

Total 63 MiB, against 90 MiB as class members.
`MemoryPool/tests/scenario_test.cpp` checks this case in every call order.

This assumes the classes on a thread run one after another. A scope opened while
another is open on the same thread gets its own buffers.

If you skip the declaration (`ScratchScope scope(pool)`), buffers are allocated
on demand. It is safe, but the arena can end up larger than the maximum above.

## Rules

1. No buffer may be kept after `process()`. A `cv::Mat` copy or ROI that survives
   its scope is reported (stderr, or your `set_violation_handler`) and counted in
   `stats().violations`. Its memory is not reused while it is alive.
2. `Span<U>` and raw pointers are **not** tracked. Do not keep them.
3. Do not let OpenCV re-create a pooled Mat with another size or type. It would
   silently use normal heap memory. `ScratchScope::fallback_count()` counts this.
4. A `cv::Mat` that you build yourself over `m.data` is a raw pointer (rule 2).

## API

| Call | Purpose |
|---|---|
| `MemoryPool<T>(backend, config)` | `T = std::byte` serves any type; `float` (default) and other arithmetic types serve only that depth |
| `ScratchScope(pool, {bytes...})` | lease with declared sizes |
| `scope.mat(rows, cols, type)` | pooled `cv::Mat` |
| `scope.get<cv::Mat_<U>>(rows, cols)`, `scope.get<memorypool::Span<U>>(n)` | typed views |
| `pool.stats()`, `pool.thread_stats()` | all threads, or the calling thread |
| `pool.thread_block_sizes()` | what the calling thread holds |
| `pool.trim()` | free the calling thread's unused buffers |
| `PoolConfig{byte_limit, strict, poison}` | per-thread limit; fill returned buffers with 0xCD |

## Build and test

Needs CMake, a C++17 compiler and OpenCV (`libopencv-dev`). GoogleTest is in `deps/`.

```bash
cmake --preset default && cmake --build build -j && ctest --preset default
./build/bin/Release/demo -m p -l 1000   # pool mode
./build/bin/Release/demo -m m -l 1000   # member mode
```

The `debug`, `asan` and `tsan` presets build into their own directories.

See [docs/design.md](docs/design.md) for how it works and what it does not do.
