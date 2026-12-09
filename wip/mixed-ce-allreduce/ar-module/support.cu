// libggml-hip-ar -- the collective module's own support unit (S1 spike).
//
// The collective's pipeline (ggml/src/ggml-cuda/allreduce-hip.cu) normally calls five HOST helpers that the
// backend library (ggml-cuda.cu) defines.  A module that is not a backend must not borrow them -- it would
// then resolve them from whichever per-arch library happens to be loaded, which is the coupling this module
// exists to remove.  This unit supplies them, so the module resolves every symbol it uses.
//
// WHAT IT REPLACES, and why each is module-owned:
//   ggml_cuda_set_device / ggml_cuda_get_physical_device
//       the backend maps a TABLE POSITION to a runtime ordinal (a per-arch library renumbers its table,
//       issue #415).  A module has no table: the ABI hands it runtime ordinals, so the map is the identity
//       until a caller installs its own.
//   ggml_cuda_error
//       the CUDA_CHECK reporter.  Module-local: log, then abort.  No backend state.
//   ggml_backend_cuda_context::new_pool_for_device
//       the backend's allocator factory.  The module owns its staging, so it allocates it with hipMalloc.
//   ggml_get_to_bf16_cuda
//       the F32 -> BF16 conversion the copy-engine wire uses.  The collective only ever asks for F32, and a
//       conversion is elementwise, so one kernel here produces the same bytes as the backend's vectorized one.
//
// Not for integration.  WIP spike; the ABI and the CMake target are step S2.

#include "common.cuh"
#include "convert.cuh"

#include <memory>

#define GGML_CUDA_AR_MODULE_MAX_ORDINALS GGML_CUDA_MAX_DEVICES

static int ar_module_ordinal[GGML_CUDA_AR_MODULE_MAX_ORDINALS] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
};

// Install the table: `ordinals[i]` is the runtime ordinal for table position `i`.  The ABI will call this
// with the rank list instead.  Exported for the S1 probe only.
extern "C" void ggml_hip_ar_module_set_ordinals(const int * ordinals, int n) {
    GGML_ASSERT(n >= 0 && n <= GGML_CUDA_AR_MODULE_MAX_ORDINALS);
    for (int i = 0; i < n; i++) {
        ar_module_ordinal[i] = ordinals[i];
    }
}

void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1;
    (void) hipGetDevice(&id);

    GGML_LOG_ERROR("libggml-hip-ar error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    GGML_ABORT("libggml-hip-ar error");
}

int ggml_cuda_get_physical_device(int device) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_AR_MODULE_MAX_ORDINALS);
    return ar_module_ordinal[device];
}

void ggml_cuda_set_device(int device) {
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(hipGetDevice(&current_device));
    if (physical_device == current_device) {
        return;
    }
    CUDA_CHECK(hipSetDevice(physical_device));
}

// ---------------------------------------------------------------------------
// The module's staging allocator.  One hipMalloc per allocation, one hipFree on release: the pipeline holds
// its scratch for the length of one collective and the module's own pinned/device buffers are allocated
// once at init, so a cache would buy nothing.
// ---------------------------------------------------------------------------
namespace {

struct ar_module_pool final : ggml_cuda_pool {
    // The rank this pool belongs to.  It must be stored rather than read from the current device: the
    // pipeline allocates its BF16 scratch BEFORE it selects that rank's device (`allreduce-hip.cu`, the
    // `use_copy_engine && use_bf16` block: pool assign and alloc, then `ggml_cuda_set_device`), so a plain
    // device-local allocator puts the second rank's buffer on the first rank's card and the wire kernel
    // faults.  The backend's own pool hides this because a VMM pool names its device per allocation.
    explicit ar_module_pool(int device) : device_(device) {}

    void * alloc(size_t size, size_t * actual_size) override {
        const size_t nbytes = size == 0 ? 1 : size;
        int prev = -1;
        CUDA_CHECK(hipGetDevice(&prev));
        if (prev != device_) {
            CUDA_CHECK(hipSetDevice(device_));
        }
        void * ptr = nullptr;
        if (hipMalloc(&ptr, nbytes) != hipSuccess) {
            (void) hipGetLastError();
            if (prev >= 0 && prev != device_) { (void) hipSetDevice(prev); }
            GGML_ABORT("libggml-hip-ar: hipMalloc(%zu) on device %d failed", nbytes, device_);
        }
        *actual_size = nbytes;
        if (prev >= 0 && prev != device_) {
            CUDA_CHECK(hipSetDevice(prev));
        }
        return ptr;
    }

    void free(void * ptr, size_t) override {
        if (ptr == nullptr) {
            return;
        }
        int prev = -1;
        CUDA_CHECK(hipGetDevice(&prev));
        if (prev != device_) {
            CUDA_CHECK(hipSetDevice(device_));
        }
        (void) hipFree(ptr);
        if (prev >= 0 && prev != device_) {
            CUDA_CHECK(hipSetDevice(prev));
        }
    }

private:
    int device_;
};

} // namespace

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(
        ggml_backend_cuda_context & /*ctx*/, int device, int /*stream_no*/) {
    return std::unique_ptr<ggml_cuda_pool>(new ar_module_pool(ggml_cuda_get_physical_device(device)));
}

// ---------------------------------------------------------------------------
// F32 -> BF16, the copy-engine wire's conversion.  Elementwise, so the bytes are the same as the backend's
// vectorized kernel for every element; only the launch shape differs.
// ---------------------------------------------------------------------------
static __global__ void ar_module_to_bf16_f32_kernel(const float * __restrict__ x, nv_bfloat16 * __restrict__ y,
                                                    const int64_t k) {
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i < k) {
        y[i] = ggml_cuda_cast<nv_bfloat16>(x[i]);
    }
}

static void ar_module_to_bf16_f32(const void * vx, nv_bfloat16 * y, const int64_t k, cudaStream_t stream) {
    constexpr int block = 256;
    const int64_t n_blocks = (k + block - 1) / block;
    if (n_blocks == 0) {
        return;
    }
    ar_module_to_bf16_f32_kernel<<<(unsigned) n_blocks, block, 0, stream>>>(
        static_cast<const float *>(vx), y, k);
}

to_bf16_cuda_t ggml_get_to_bf16_cuda(ggml_type type) {
    GGML_ASSERT(type == GGML_TYPE_F32 && "libggml-hip-ar: only the F32 wire is served");
    return ar_module_to_bf16_f32;
}
