// Minimal GPU MMIO register reader for issue #556 (BAR5 mmap, root only).
//   gcc -O2 -o /tmp/gpu_reg gpu_reg.c
//   sudo /tmp/gpu_reg 0x8010 [0xc748 ...]
// Address is the byte offset from BAR5 base.  Also has a mode that computes
// GC register offsets: `sudo /tmp/gpu_reg -gc 0x1f72` = (0x1260 + reg)*4.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <string.h>

#define BAR_SIZE (512 * 1024)
#define GC_BASE  0x1260

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s [-gc] off [off...]\n", argv[0]); return 2; }
    const char * path = "/sys/bus/pci/devices/0000:03:00.0/resource5";
    int fd = open(path, O_RDWR | O_SYNC);
    if (fd < 0) { perror(path); return 1; }
    volatile uint8_t * mm = mmap(NULL, BAR_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mm == MAP_FAILED) { perror("mmap"); return 1; }
    int start = 1;
    int gc = 0;
    if (!strcmp(argv[1], "-gc")) { gc = 1; start = 2; }
    for (int i = start; i < argc; i++) {
        uint32_t r = (uint32_t) strtoul(argv[i], NULL, 0);
        uint32_t off = gc ? (GC_BASE + r) * 4 : r;
        uint32_t v = *(volatile uint32_t *) (mm + off);
        printf("%s 0x%x (byte off 0x%x) = 0x%08x\n", gc ? "GCreg" : "byte", r, off, v);
    }
    munmap((void *) mm, BAR_SIZE);
    close(fd);
    return 0;
}
