// LD_PRELOAD helper for issue #556: on SIGUSR1 (delivered to a sigwait thread),
// perform an in-process action in the server process, then log.
//
// Build:
//   g++ -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -o /tmp/preload_act.so preload_act.cpp \
//     -I/opt/rocm-10.2.0-gfx120X/include -L/opt/rocm-10.2.0-gfx120X/lib \
//     -Wl,-rpath,/opt/rocm-10.2.0-gfx120X/lib -lamdhip64 -lhsa-runtime64 -lpthread -ldl
// Use: SERVER_LD_PRELOAD=/tmp/preload_act.so I556_ACT=stream ... ; kill -USR1 <server pid>
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#include <fcntl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <cstdarg>
#include <ctime>
#include <sys/syscall.h>
#include <sys/types.h>
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#include <dlfcn.h>

static void logf(const char * fmt, ...) {
    char buf[640];
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    int pre = snprintf(buf, sizeof buf, "[%.3f] ", ts.tv_sec + ts.tv_nsec / 1e9);
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + pre, sizeof(buf) - pre, fmt, ap) + pre;
    va_end(ap);
    if (n < 0) return;
    const char * p = getenv("I556_LOG");
    if (!p) p = "/tmp/i556_act.log";
    int fd = open(p, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) { (void) !write(fd, buf, (size_t) n); close(fd); }
}

extern "C" int ioctl(int fd, unsigned long req, ...) {
    static int (*real_ioctl)(int, unsigned long, ...) = nullptr;
    if (!real_ioctl) real_ioctl = (int (*)(int, unsigned long, ...)) dlsym(RTLD_NEXT, "ioctl");
    va_list ap; va_start(ap, req); void *arg = va_arg(ap, void *); va_end(ap);
    if (getenv("I556_IOLOG") && ((req >> 8) & 0xff) == 'K')
        logf("kioctl tid=%lu req=0x%lx arg=%p\n", (unsigned long) syscall(SYS_gettid), req, arg);
    return real_ioctl(fd, req, arg);
}

static long self_rss_mib() {
    FILE * f = fopen("/proc/self/statm", "r");
    long sz = 0, res = 0;
    if (f) { if (fscanf(f, "%ld %ld", &sz, &res) != 2) res = 0; fclose(f); }
    long ps = sysconf(_SC_PAGESIZE);
    return ps > 0 ? (res * ps) >> 20 : 0;
}
static void do_action(const char * act) {
    logf("pid=%d action=%s rss_mib=%ld\n", (int) getpid(), act, self_rss_mib());
    static hipStream_t keep_s = nullptr;
    static void * keep_p = nullptr;
    static int keep_fd = -1;
    if (!strcmp(act, "stream")) {
        hipError_t e = hipStreamCreate(&keep_s);
        logf("stream e=%d s=%p\n", (int) e, (void *) keep_s);
    } else if (!strcmp(act, "ctx")) {
        hipCtx_t ctx = nullptr;
        hipError_t e = hipCtxCreate(&ctx, 0, 0);
        hipError_t e2 = hipCtxSetCurrent(ctx);
        hipError_t e3 = hipStreamCreate(&keep_s);
        logf("ctxCreate e=%d ctx=%p setcur=%d stream=%d\n", (int) e, (void *) ctx, (int) e2, (int) e3);
    } else if (!strcmp(act, "drmopen")) {
        int a = open("/dev/dri/renderD128", O_RDWR);
        int b = open("/dev/dri/renderD129", O_RDWR);
        keep_fd = a;
        logf("drmopen render128=%d render129=%d\n", a, b);
    } else if (!strcmp(act, "kfdopen")) {
        int a = open("/dev/kfd", O_RDWR);
        int b = open("/dev/dri/renderD128", O_RDWR);
        logf("kfdopen kfd=%d render128=%d\n", a, b);
    } else if (!strcmp(act, "malloc")) {
        size_t mb = getenv("I556_MIB") ? (size_t) atoi(getenv("I556_MIB")) : 1;
        hipError_t e = hipMalloc(&keep_p, mb << 20);
        if (e == hipSuccess) (void) hipMemset(keep_p, 1, mb << 20);
        logf("malloc %zu MiB e=%d p=%p\n", mb, (int) e, keep_p);
    } else if (!strcmp(act, "hsa")) {
        hsa_status_t st = hsa_init();
        logf("hsa_init status=%d\n", (int) st);
    } else if (!strcmp(act, "kfdrt")) {
        int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
        int drm = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
        struct kfd_ioctl_runtime_enable_args a = {};
        a.mode_mask = getenv("I556_MODE_MASK") ? atoi(getenv("I556_MODE_MASK")) : 0;
        int r = ioctl(fd, AMDKFD_IOC_RUNTIME_ENABLE, &a);
        logf("kfdrt fd=%d drm=%d mode_mask=%u r=%d errno=%d\n", fd, drm, a.mode_mask, r, errno);
    } else if (!strcmp(act, "watchdog")) {
        pthread_t t;
        pthread_create(&t, nullptr, [](void *) -> void * {
            int delay  = getenv("I556_DELAY_MS")  ? atoi(getenv("I556_DELAY_MS"))  : 2000;
            int period = getenv("I556_PERIOD_MS") ? atoi(getenv("I556_PERIOD_MS")) : 500;
            usleep((useconds_t) delay * 1000);
            int n = 0;
            while (true) {
                int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
                int r = ioctl(fd, AMDKFD_IOC_CREATE_PROCESS, nullptr);
                struct kfd_ioctl_runtime_enable_args a = {};
                a.mode_mask = 0;
                int r2 = ioctl(fd, AMDKFD_IOC_RUNTIME_ENABLE, &a);
                close(fd);
                n++;
                if (n <= 3 || n % 20 == 0) logf("wd n=%d create=%d runtime=%d\n", n, r, r2);
                usleep((useconds_t) period * 1000);
            }
            return nullptr;
        }, nullptr);
        logf("watchdog thread started\n");
    } else if (!strcmp(act, "kfdsec") || !strcmp(act, "kfdsec_create") ||
               !strcmp(act, "kfdsec_close") ||
               !strcmp(act, "kfdsec_acq") || !strcmp(act, "kfdsec_again") ||
               !strcmp(act, "kfdrt2")) {
        static int sec_fd = -1;
        if (!strcmp(act, "kfdsec_again")) {
            struct kfd_ioctl_runtime_enable_args a = {};
            a.mode_mask = getenv("I556_MODE_MASK") ? atoi(getenv("I556_MODE_MASK")) : 0;
            int r2 = ioctl(sec_fd, AMDKFD_IOC_RUNTIME_ENABLE, &a);
            logf("kfdsec_again fd=%d runtime(mask=%u)=%d(errno=%d)\n", sec_fd, a.mode_mask, r2, errno);
    } else if (!strcmp(act, "kfdrt2")) {
            int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
            struct kfd_ioctl_runtime_enable_args a = {};
            a.mode_mask = 0;
            int r1 = ioctl(fd, AMDKFD_IOC_RUNTIME_ENABLE, &a);
            a.mode_mask = 1;
            int r2 = ioctl(fd, AMDKFD_IOC_RUNTIME_ENABLE, &a);
            logf("kfdrt2 fd=%d mask0=%d(errno=%d) mask1=%d(errno=%d)\n", fd, r1, errno, r2, errno);
            keep_fd = fd;
        } else {
            int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
            int r = ioctl(fd, AMDKFD_IOC_CREATE_PROCESS, nullptr);
            int e1 = errno;
            int ra = 0;
            if (!strcmp(act, "kfdsec_acq")) {
                int drm = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
                struct kfd_ioctl_acquire_vm_args q = { .drm_fd = (unsigned) drm, .gpu_id = 23334 };
                ra = ioctl(fd, AMDKFD_IOC_ACQUIRE_VM, &q);
                logf("kfdsec_acq drm=%d acquire=%d(errno=%d)\n", drm, ra, errno);
            }
            int r2 = 0, e2 = 0; unsigned mask = 0;
            if (!strcmp(act, "kfdsec_create")) {
                logf("kfdsec_create fd=%d create=%d(errno=%d)\n", fd, r, e1);
                keep_fd = fd; return;
            }
            struct kfd_ioctl_runtime_enable_args a = {};
            a.mode_mask = mask = getenv("I556_MODE_MASK") ? atoi(getenv("I556_MODE_MASK")) : 0;
            r2 = ioctl(fd, AMDKFD_IOC_RUNTIME_ENABLE, &a);
            e2 = errno;
            logf("kfdsec fd=%d create=%d(errno=%d) runtime(mask=%u)=%d(errno=%d)\n",
                 fd, r, e1, a.mode_mask, r2, e2);
            if (!strcmp(act, "kfdsec_close")) {
                close(fd);
                logf("kfdsec_close closed fd=%d\n", fd);
                keep_fd = -1;
            } else {
                sec_fd = fd;
                keep_fd = fd;
            }
        }
    } else if (!strcmp(act, "gttalloc")) {
        int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
        int drm = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
        struct kfd_ioctl_alloc_memory_of_gpu_args a = {};
        a.gpu_id = 23334;
        a.size = 4096;
        const char * flags_s = getenv("I556_ALLOC_FLAGS");
        a.flags = flags_s ? (unsigned) strtoul(flags_s, nullptr, 0)
                          : (KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE);
        int r = ioctl(fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a);
        logf("gttalloc fd=%d drm=%d flags=%#x r=%d errno=%d handle=%llu va=%llx\n",
             fd, drm, a.flags, r, errno, (unsigned long long) a.handle, (unsigned long long) a.va_addr);
    } else if (!strcmp(act, "thread")) {
        pthread_t t;
        pthread_create(&t, nullptr, [](void *) -> void * {
            hipError_t e = hipInit(0);
            hipError_t e2 = hipSetDevice(0);
            hipStream_t s = nullptr;
            hipError_t e3 = hipStreamCreate(&s);
            logf("thread hipInit=%d setdev=%d stream=%d s=%p\n", (int) e, (int) e2, (int) e3, (void *) s);
            sleep(120);
            return nullptr;
        }, nullptr);
        logf("thread spawned\n");
    } else if (!strcmp(act, "fork")) {
        pid_t pid = fork();
        if (pid == 0) {
            hipError_t e = hipInit(0);
            hipError_t e2 = hipSetDevice(0);
            logf("fork child pid=%d hipInit=%d setdev=%d\n", (int) getpid(), (int) e, (int) e2);
            sleep(120);
            _exit(0);
        }
        logf("fork parent child=%d\n", (int) pid);
    } else if (!strcmp(act, "forkinit")) {
        pid_t pid = fork();
        if (pid == 0) {
            hipError_t e = hipInit(0);
            logf("forkinit child pid=%d hipInit=%d\n", (int) getpid(), (int) e);
            sleep(120);
            _exit(0);
        }
        logf("forkinit parent child=%d\n", (int) pid);
    } else if (!strcmp(act, "forkhsa")) {
        pid_t pid = fork();
        if (pid == 0) {
            hsa_init();
            logf("forkhsa child pid=%d\n", (int) getpid());
            sleep(120);
            _exit(0);
        }
        logf("forkhsa parent child=%d\n", (int) pid);
    } else {
        logf("unknown action %s\n", act);
    }
}

__attribute__((constructor))
static void i556_init() {
    if (getenv("I556_PRELOAD") == nullptr) return;
    const char * early = getenv("I556_EARLY");
    if (early && *early) {
        do_action(early);
        logf("early action %s done\n", early);
    }
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGUSR1);
    sigaddset(&set, SIGUSR2);
    pthread_sigmask(SIG_BLOCK, &set, nullptr);
    const char * act = getenv("I556_ACT");
    std::string act_s = act ? act : "stream";
    pthread_t t;
    pthread_create(&t, nullptr, [](void * arg) -> void * {
        std::string a = *(std::string *) arg;
        sigset_t set;
        sigemptyset(&set);
        sigaddset(&set, SIGUSR1);
        sigaddset(&set, SIGUSR2);
        int sig = 0;
        while (true) {
            if (sigwait(&set, &sig) == 0) {
                const char * cur = (sig == SIGUSR2) ? getenv("I556_ACT2") : getenv("I556_ACT");
                do_action(cur ? cur : a.c_str());
            }
        }
        return nullptr;
    }, new std::string(act_s));
    logf("pid=%d preload armed act=%s\n", (int) getpid(), act_s.c_str());
}
