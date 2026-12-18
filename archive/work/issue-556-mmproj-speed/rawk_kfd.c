#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <sys/ioctl.h>
#include <linux/kfd_ioctl.h>

static int kfd=-1, drm0=-1, drm1=-1;
static unsigned int GPU_D=23334, GPU_I=17422;

static int do_acquire(unsigned gpu, int drm) {
    struct kfd_ioctl_acquire_vm_args a = { .drm_fd = drm, .gpu_id = gpu };
    int r = ioctl(kfd, AMDKFD_IOC_ACQUIRE_VM, &a);
    printf("ACQUIRE_VM gpu=%u drm=%d -> %d (%s)\n", gpu, drm, r, r?strerror(errno):"ok");
    return r;
}
static int do_policy(unsigned gpu) {
    struct kfd_ioctl_set_memory_policy_args a = {0};
    a.gpu_id = gpu; a.default_policy = KFD_IOC_CACHE_POLICY_COHERENT; a.alternate_policy = KFD_IOC_CACHE_POLICY_COHERENT;
    int r = ioctl(kfd, AMDKFD_IOC_SET_MEMORY_POLICY, &a);
    printf("SET_MEMORY_POLICY gpu=%u -> %d (%s)\n", gpu, r, r?strerror(errno):"ok");
    return r;
}
static int do_alloc_map(unsigned gpu) {
    struct kfd_ioctl_alloc_memory_of_gpu_args a = {0};
    a.gpu_id = gpu; a.size = 4096;
    a.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    int r = ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a);
    printf("ALLOC_MEMORY_OF_GPU gpu=%u -> %d (%s) handle=%llu va=%llx\n", gpu, r, r?strerror(errno):"ok", (unsigned long long)a.handle, (unsigned long long)a.va_addr);
    if (r) return r;
    unsigned ids[1] = { gpu };
    struct kfd_ioctl_map_memory_to_gpu_args m = {0};
    m.handle = a.handle; m.device_ids_array_ptr = (unsigned long long)ids; m.n_devices = 1;
    r = ioctl(kfd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &m);
    printf("MAP_MEMORY_TO_GPU gpu=%u -> %d (%s) n_succ=%u\n", gpu, r, r?strerror(errno):"ok", m.n_success);
    return r;
}
static int do_event(unsigned gpu) {
    struct kfd_ioctl_create_event_args a = {0};
    a.event_type = KFD_IOC_EVENT_SIGNAL; a.auto_reset = 1; a.node_id = 0;
    int r = ioctl(kfd, AMDKFD_IOC_CREATE_EVENT, &a);
    printf("CREATE_EVENT -> %d (%s) id=%u page_off=%llx\n", r, r?strerror(errno):"ok", a.event_id, (unsigned long long)a.event_page_offset);
    if (r) return r;
    struct kfd_ioctl_set_event_args s = { .event_id = a.event_id };
    r = ioctl(kfd, AMDKFD_IOC_SET_EVENT, &s);
    printf("SET_EVENT -> %d (%s)\n", r, r?strerror(errno):"ok");
    return r;
}
static int do_mmio(unsigned gpu) {
    struct kfd_ioctl_alloc_memory_of_gpu_args a = {0};
    a.gpu_id = gpu; a.size = 4096;
    a.flags = KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
              KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
    int r = ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a);
    printf("ALLOC_MMIO flags=%#x -> %d (%s) handle=%llu va=%llx\n", a.flags, r, r?strerror(errno):"ok",
           (unsigned long long)a.handle, (unsigned long long)a.va_addr);
    return r;
}
static int do_runtime(unsigned mask) {
    struct kfd_ioctl_runtime_enable_args a = {0};
    a.mode_mask = mask;
    int r = ioctl(kfd, AMDKFD_IOC_RUNTIME_ENABLE, &a);
    printf("RUNTIME_ENABLE(mask=%u) -> %d (%s)\n", mask, r, r?strerror(errno):"ok");
    return r;
}
int main(int argc, char **argv) {
    const char *step = argc>1?argv[1]:"open";
    int gpu_i = argc>2?atoi(argv[2]):0;
    kfd = open("/dev/kfd", O_RDWR|O_CLOEXEC);
    drm0 = open("/dev/dri/renderD128", O_RDWR|O_CLOEXEC);
    if (gpu_i) drm1 = open("/dev/dri/renderD129", O_RDWR|O_CLOEXEC);
    printf("pid=%d kfd=%d drm0=%d drm1=%d\n", getpid(), kfd, drm0, drm1);
    if (kfd < 0) return 1;
    struct kfd_ioctl_get_version_args v = {0};
    if (ioctl(kfd, AMDKFD_IOC_GET_VERSION, &v)==0) printf("version=%u.%u\n", v.major_version, v.minor_version);
    if (!strcmp(step,"open")) { printf("READY\n"); fflush(stdout); sleep(1); return 0; }
    if (!strcmp(step,"acquire") || !strcmp(step,"all")) {
        do_acquire(GPU_D, drm0);
        if (gpu_i) do_acquire(GPU_I, drm1);
    }
    if (!strcmp(step,"policy") || !strcmp(step,"all")) do_policy(GPU_D);
    if (!strcmp(step,"alloc") || !strcmp(step,"all")) do_alloc_map(GPU_D);
    if (!strcmp(step,"event") || !strcmp(step,"all")) do_event(GPU_D);
    if (!strcmp(step,"mmio")) do_mmio(GPU_D);
    if (!strcmp(step,"gtt")) do_alloc_map(GPU_D);
    if (!strcmp(step,"runtime")) do_runtime(0);
    if (!strcmp(step,"runtime1")) do_runtime(1);
    if (!strcmp(step,"acq_runtime0")) { do_acquire(GPU_D, drm0); do_runtime(0); }
    if (!strcmp(step,"acq_runtime1")) { do_acquire(GPU_D, drm0); do_runtime(1); }
    printf("READY\n"); fflush(stdout);
    { int sl = getenv("RAW_SLEEP") ? atoi(getenv("RAW_SLEEP")) : 1; sleep(sl); }
    return 0;
}
