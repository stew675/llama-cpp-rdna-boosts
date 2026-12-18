#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <linux/kfd_ioctl.h>
#include <fcntl.h>
#include <unistd.h>
static int (*real_ioctl)(int, unsigned long, ...) = 0;
static void logline(const char *s) { int fd=open("/tmp/kfd_ioctl_args.log", O_WRONLY|O_CREAT|O_APPEND, 0644); if(fd>=0){ dprintf(fd, "%s\n", s); close(fd);} }
int ioctl(int fd, unsigned long req, ...) {
    va_list ap; va_start(ap, req); void *arg = va_arg(ap, void*); va_end(ap);
    if (!real_ioctl) real_ioctl = dlsym(RTLD_NEXT, "ioctl");
    if (req == AMDKFD_IOC_RUNTIME_ENABLE && arg) {
        struct kfd_ioctl_runtime_enable_args *a = arg;
        char b[256]; snprintf(b,sizeof b,"RUNTIME_ENABLE r_debug=%llu mode_mask=%u cap=%u", (unsigned long long)a->r_debug, a->mode_mask, a->capabilities_mask); logline(b);
    } else if (req == AMDKFD_IOC_ACQUIRE_VM && arg) {
        struct kfd_ioctl_acquire_vm_args *a = arg;
        char b[256]; snprintf(b,sizeof b,"ACQUIRE_VM drm_fd=%u gpu_id=%u", a->drm_fd, a->gpu_id); logline(b);
    } else if (req == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU && arg) {
        struct kfd_ioctl_alloc_memory_of_gpu_args *a = arg;
        char b[256]; snprintf(b,sizeof b,"ALLOC_MEM gpu=%u flags=%#x size=%llu", a->gpu_id, a->flags, (unsigned long long)a->size); logline(b);
    }
    return real_ioctl(fd, req, arg);
}
