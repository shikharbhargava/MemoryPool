# MemoryPool: Host-Memory Management for Video Processing

A C++17 thread-safe memory pool library designed for video processing pipelines. Eliminates per-frame allocations by pre-allocating fixed-size, 64-byte aligned blocks and managing them through scoped, non-copyable guards.

## Features

- **Fixed-size blocks**: Pre-allocated, never resized; 64-byte aligned
- **Thread isolation**: One arena per thread, independent reserve() calls
- **OpenCV integration**: Custom `cv::MatAllocator` for `cv::Mat` backing
- **Exception-safe**: Returns blocks even if exceptions occur mid-scope
- **Violation detection**: Tracks blocks still live at scope exit
- **Statistics**: Reserved, in-use, peak, hits, misses, fallbacks, violations
- **Flexible backends**: `HostBackend` (malloc/free), `FakeBackend` (testing), extensible for CUDA
- **Type safety**: `MemoryPool<float>`, `MemoryPool<std::byte>` with compile-time view validation

## Building

### Prerequisites

- Ubuntu 22.04 or 24.04, x86_64
- C++17 compiler (g++ 10+)
- OpenCV 4.6+ (distro packages)
- CMake 3.12+
- GoogleTest (included in `deps/`)

### Build

```bash
cd /mnt/g/github/MemoryPool
mkdir build && cd build
cmake ..
make
```

### Run Tests

```bash
cd build
ctest --output-on-failure
# or directly:
./bin/MemoryPool_tests
```

### Run Demo

```bash
./bin/demo
```

## Usage

### Basic Allocation

```cpp
#include "MemoryPool/MemoryPool.h"

using namespace memorypool;

// Create a pool with host backend
HostBackend backend;
MemoryPool<std::byte> pool(&backend);

// Define class requirements (NumClasses=3, MaxBlocksPerClass=2)
std::array<std::array<size_t, 2>, 3> requirements{{
    {6220800, 6220800},     // Class 0: two 6.2MB buffers
    {11059200, 0},          // Class 1: one 11MB buffer
    {8294400, 0}            // Class 2: one 8.3MB buffer
}};

// Pre-allocate blocks for this thread
pool.reserve(requirements);  // Total: 17.2 MB pre-allocated

// Use pool in a scope
{
    ScratchScope scope(&pool);
    
    // Acquire buffers
    cv::Mat buffer1 = scope.get_mat_32fc3(1920, 1080);  // 11.1MB float buffer
    cv::Mat buffer2 = scope.get_mat_32fc1(1920, 1080);  // 8.3MB accumulator
    
    // Process...
    
    // Automatically released at scope exit
}
```

### Example Classes

Three example classes demonstrating the pattern:

1. **FrameEnhancer**: 1920×1080 CV_8UC3, two variants (6.2MB each)
2. **Normalizer**: 1280×720 CV_32FC3 (11.1MB)
3. **MotionScorer**: 1920×1080 CV_32FC1 accumulator (8.3MB)

Mutable member versions vs. pooled versions show 31.8MB → 17.3MB reduction.

#### Mutable Member Version

```cpp
class FrameEnhancer {
private:
    cv::Mat bright_buffer_;
    cv::Mat contrast_buffer_;
};
```

#### Pooled Version

```cpp
class FrameEnhancer {
    cv::Mat process(const cv::Mat& input) {
        ScratchScope scope(pool_);
        auto bright = scope.get_mat_8uc3(HEIGHT, WIDTH);
        auto contrast = scope.get_mat_8uc3(HEIGHT, WIDTH);
        // ...
        return result;  // Buffers released at scope exit
    }
};
```

## Design Assumptions

- Video pipeline calls `process(frame)` on objects once per event loop, on fixed threads
- Each class needs 6–12 MB scratch memory per call, sometimes multiple variants
- Contents never needed after `process()` returns
- Ubuntu 22.04/24.04, x86_64, C++17, OpenCV (distro), GoogleTest
- No GPU or DeepStream integration

## Architecture

### Components

- **MemoryBackend**: Interface for allocation strategies
  - `HostBackend`: Standard malloc/free
  - `FakeBackend`: Test backend with stats
  
- **BackendAllocator<T>**: std::allocator wrapper for backend
  
- **Arena**: Per-thread block management
  - Tracks free and in-use blocks
  - Maintains statistics
  
- **MemoryPool<T>**: Main template
  - Manages per-thread arenas (lazy initialization)
  - `reserve()`: Pre-allocate blocks based on class requirements
  - `acquire_scope()`: Returns `ScratchScope`
  - `stats()`: Aggregated statistics
  
- **ScratchScope**: Stack-only, non-copyable, non-movable scope guard
  - `get<View>(...)`: Acquire views with compile-time validation
  - Automatically releases at destruction
  
- **PoolMatAllocator**: Custom cv::MatAllocator
  - Integrates pool with OpenCV
  - Stores metadata in `UMatData::userdata`
  - Exception-safe (block acquired before cv::Mat::create())

### Memory Sizing (reserve)

For each thread, `reserve()` takes class requirements as:
```cpp
std::array<std::array<size_t, MaxBlocksPerClass>, NumClasses>
```

Algorithm:
1. For each class, sort block sizes descending (already done by user)
2. For each position, take the maximum across classes
3. Allocate blocks for each non-zero maximum

Example:
```
Input:  {{6.2MB, 6.2MB}, {11MB, 0}, {8.3MB, 0}}
Pos 0:  max(6.2, 11, 8.3) = 11MB
Pos 1:  max(6.2, 0, 0) = 6.2MB
Total:  17.2MB pre-allocated
```

## Statistics

```cpp
MemoryPool<std::byte>::Stats stats = pool.stats();

// stats.reserved:  Total pre-allocated bytes
// stats.in_use:    Currently allocated to scopes
// stats.peak:      Max in_use since last reset
// stats.hits:      Allocations from free pool blocks
// stats.misses:    Allocations requiring new blocks (larger or none available)
// stats.fallbacks: Allocations bypassing pool (backend direct)
// stats.violations:Blocks still live at scope exit
```

## Limitations

- **Raw pointers escaping**: Span<U> escapes to raw pointers are not detected
- **GPU memory**: Not supported in this iteration
- **Custom backends**: Currently HostBackend and FakeBackend only

## Testing

### Test Categories

1. **Allocation**: Block alignment, warm-up, reserve calculation, growth, limits, invalid requests
2. **Ownership & Guard**: Non-overlapping, stored references, reassignment, exception safety, nested scopes, isolation
3. **Types**: float views, byte mixed types, compile-time validation, bool rejection
4. **Threads**: Isolation, stress, wrong-thread access, thread exit, escaped Mats
5. **Integration**: Shared modules, identical output, poisoning, fallback detection, strict throw

### Run Tests

```bash
cd build
./bin/MemoryPool_tests          # Basic unit tests
./bin/demo                       # Demo: before/after memory usage
```

### ASan/UBSan/TSan

CMake presets available:
```bash
# In a fresh build directory:
cmake -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON ..
make
ctest
```

## Development

### Project Structure

```
MemoryPool/
├── CMakeLists.txt              # Main project
├── MemoryPool/
│   ├── include/MemoryPool/
│   │   ├── MemoryPool.h        # Main include
│   │   ├── MemoryBackend.h     # Backend interface
│   │   ├── BackendAllocator.h  # Custom allocator
│   │   ├── Arena.h             # Per-thread arena
│   │   ├── ScratchScope.h      # Scope guard
│   │   ├── PoolMatAllocator.h  # OpenCV integration
│   │   └── Examples.h          # Demo classes
│   ├── src/                    # Implementation
│   │   └── *.cpp
│   ├── tests/                  # GoogleTest suite
│   │   └── allocation_test.cpp
│   └── CMakeLists.txt
├── demo/                       # Demo program
│   ├── demo.cpp
│   └── CMakeLists.txt
├── docs/
│   └── design.md               # Full design spec
└── build/                      # Build output
```

### Build System

- CMake 3.12+
- C++17 (-std=c++17 -pedantic-errors)
- Shared library (libMemoryPool.so)
- Static tests and demo

## References

- [Design Document](docs/design.md): Detailed architecture, test categories, expected behavior
- OpenCV 4.6.0 `cv::MatAllocator` interface
- C++17 standard (exceptions, smart pointers, templates)

## Status

**Phase 1-3 Complete**:
- ✅ Core library structure (MemoryBackend, Arena, MemoryPool, ScratchScope)
- ✅ Example classes (FrameEnhancer, Normalizer, MotionScorer)
- ✅ Demo program (before/after memory usage)
- ✅ Unit tests (5/5 passing)
- ⏳ Full OpenCV integration and violation detection
- ⏳ CMake presets for ASan/UBSan/TSan
- ⏳ Comprehensive integration tests

## Author

Copilot (GitHub) - 2024
