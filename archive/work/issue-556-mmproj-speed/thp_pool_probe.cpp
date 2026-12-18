#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

static void read_rollup(const char *tag) {
    FILE *f=fopen("/proc/self/smaps_rollup","r");
    char line[256]; long rss=0, ahp=0;
    while (f && fgets(line,sizeof line,f)) {
        if (!strncmp(line,"Rss:",4)) sscanf(line+4,"%ld",&rss);
        if (!strncmp(line,"AnonHugePages:",14)) sscanf(line+14,"%ld",&ahp);
    }
    if (f) fclose(f);
    printf("%s: rss=%.2fG anonhuge=%.2fG nonhuge=%.2fG\n", tag, rss/1048576.0, ahp/1048576.0, (rss-ahp)/1048576.0);
}
int main(int argc,char**argv){
    int do_pin = argc>1?atoi(argv[1]):0;
    int n=120; size_t per=(size_t)272*1024*1024 + 8192;
    std::vector<void*> p(n);
    for (int i=0;i<n;i++){
        p[i]=mmap(NULL, per, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        if (p[i]==MAP_FAILED){perror("mmap");return 1;}
        madvise(p[i], per, MADV_HUGEPAGE);
        memset(p[i], 0x5a, per);
        if (i<3) printf("  mmap[%d] addr=%p mod2M=%zu size=%zu\n", i, p[i], ((size_t)p[i]) & ((2u<<20)-1), per);
    }
    read_rollup("after mmap+touch");
    if (do_pin) {
        for (int i=0;i<n;i++){
            hipError_t e=hipHostRegister(p[i], per, hipHostRegisterPortable|hipHostRegisterMapped);
            if (e!=hipSuccess){ printf("hipHostRegister[%d] err=%d %s\n", i, (int)e, hipGetErrorString(e)); break; }
        }
        read_rollup("after hipHostRegister");
    }
    for (int i=0;i<n;i++) munmap(p[i],per);
    return 0;
}
