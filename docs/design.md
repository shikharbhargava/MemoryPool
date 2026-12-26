# MemoryPool design

## Goal

Reduce resident memory. Scratch buffers live for one `process()` call, so the
classes on a thread can share them. Contents are never kept between calls.

## Parts

| Part | Role |
|---|---|
| `MemoryBackend` | where memory comes from (`HostBackend`, `FakeBackend`) |
| `BackendAllocator<T>` | lets `std::vector<T>` use a backend, 64-byte aligned |
| `MemoryPool<T>` | typed front end; blocks are `std::vector<T>` |
| `PoolCore`, `Arena` | type-independent; one arena per pool and thread |
| `ScratchScope` | stack-only; creates the views |
| `Lease` | record of one borrowed block: block, arena, scope counters |
| `ScopeState` | counts the buffers a scope still has out |
| pool `cv::MatAllocator` | returns a block when the last `cv::Mat` reference dies |

## Sizing

A declaration is a list of sizes held at the same time. The arena's free blocks
and the declaration are both sorted largest first and compared position by
position. A block that is too small is replaced; extra blocks stay. Requests take
the smallest free block that fits, which always succeeds after a declaration,
in any order.

## Life of a buffer

1. **Open a scope.** Find or create this thread's arena and create the scope's
   counters. With declared sizes, `Arena::reserve` grows the arena if needed.
2. **Borrow.** Take a spare `Lease` (a new one only while warming up), then the
   smallest free block that fits.
3. **Wrap.** `mat()` hands the lease to the pool allocator through a
   thread-local pointer during `Mat::create`; it is kept in `UMatData::userdata`.
4. **Return.** When the last reference dies, the counters drop, the block goes to
   the free list and the emptied lease to the arena's spare list. A `Span` has
   no reference count, so it is returned when the scope ends.
5. **Check.** A scope that ends with a buffer still counted reports a violation.

## Outputs

`process(input, out)` writes into a `Mat` the caller supplies. The caller may
borrow it from its own scope. Open a separate scope for each output, lasting
only as long as something reads it, so later stages can reuse the block.

## Heap allocations

After warm-up there are no new pixel blocks, leases or sizing lists. What
remains is one small allocation per scope (its counters) and one per `mat()`
call (OpenCV's `UMatData`).

## Measured on the demo

3 threads, 1000 loops, 1920x1080 frames, Release build, Ubuntu 24.04, heaptrack.

| | member mode (`-m m`) | pool mode (`-m p`) |
|---|---|---|
| Peak heap | 203.75 MB | 153.99 MB |
| Heap allocations | 131,206 | 152,330 |
| Scratch held | 77.124 MiB | 118.652 MiB, including outputs |

The scratch figures are not comparable, because the pool also holds the images
passed between stages.

## Threads

- Arenas are `thread_local` and created on first use by the thread that runs the
  code. Objects hold only a pool pointer, so they can move between threads.
- An arena is freed when its thread exits.
- Each arena has a mutex, because an escaped Mat may be released elsewhere.
- Lock order: pool mutex, then arena mutex.

## Ownership and safety

- A block is held until `cv::MatAllocator::deallocate`, that is, after the last
  copy or ROI is gone. A block is therefore never given to two users.
- A scope that ends with a Mat alive reports a violation.
- An escaped Mat stays valid after its thread or pool is gone: the block shares
  ownership of the backend.
- OpenCV swallows exceptions thrown by a custom allocator and falls back to its
  default one. So the block is acquired *before* `Mat::create`, limit errors
  reach the caller, and the result is checked to use the pool allocator.

## Limitations

- `Span<U>` and raw pointers are not tracked.
- A pooled Mat re-created with another size or type leaves the pool (counted).
- Sharing works only between classes on the same thread. N threads need N arenas.
- Arenas do not shrink by themselves; call `trim()` on the owning thread.
- `byte_limit` applies per thread.
- Each scope and each `mat()` call still make one small heap allocation.
- Only host memory is implemented.

## GPU memory (not implemented)

`MemoryBackend` can serve pinned or CUDA device memory, but `cv::cuda::GpuMat`,
`NvBufSurface`, CV-CUDA tensors and stream synchronisation (buffers must not be
reused while the GPU still reads them) each need their own view and release
rules. Agree these with the developer of the GPU code before adding them.
