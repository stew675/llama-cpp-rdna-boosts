// LD_PRELOAD: suppress AMDKFD_IOC_RUNTIME_ENABLE in a helper process (issue #556).
// Used to test whether a HIP process arms the server WITHOUT the
// kfd_dbg_set_mes_debug_mode / amdgpu_mes_set_shader_debugger path.
//   gcc -O2 -shared -fPIC -o /tmp/no_rt.so no_rt.c -ldl
//   NO_RT_MASK=1  -> suppress only mode_mask&1 (runtime enable)
//   NO_RT_MASK=0  -> suppress only mode_mask==0 (runtime disable)
//   default       -> suppress all RUNTIME_ENABLE ioctls (returns 0)
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <linux/kfd_ioctl.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdlib.h>

static int (*real_ioctl)(int, unsigned long, ...) = 0;
static void logline(const char *s) {
    int fd = open("/tmp/no_rt.log", O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) { dprintf(fd, "%s\n", s); close(fd); }
}
int ioctl(int fd, unsigned long req, ...) {
    va_list ap; va_start(ap, req); void *arg = va_arg(ap, void *); va_end(ap);
    if (!real_ioctl) real_ioctl = dlsym(RTLD_NEXT, "ioctl");
    if (req == AMDKFD_IOC_RUNTIME_ENABLE && arg) {
        struct kfd_ioctl_runtime_enable_args *a = arg;
        const char *ms = getenv("NO_RT_MASK");
        int suppress = 1;
        if (ms && atoi(ms) == 1) suppress = (a->mode_mask & 1) != 0;
        else if (ms && atoi(ms) == 0) suppress = (a->mode_mask & 1) == 0;
        if (suppress) {
            char b[128];
            snprintf(b, sizeof b, "SUPPRESS RUNTIME_ENABLE mask=%u", a->mode_mask);
            logline(b);
            return 0;
        }
    }
    return real_ioctl(fd, req, arg);
}
