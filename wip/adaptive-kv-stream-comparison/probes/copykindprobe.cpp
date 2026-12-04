#include <hip/hip_runtime.h>
#include <cstdio>
#include <sys/mman.h>
#include <cstring>
#include <chrono>
#include <algorithm>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr,"FAIL %s: %s\n", #x, hipGetErrorString(hipGetLastError())); exit(1);} } while(0)
static double wms(){ using namespace std::chrono; return duration<double,std::milli>(steady_clock::now().time_since_epoch()).count(); }
__global__ void burn(float*d,int it){float a=(float)(threadIdx.x+1)*1e-7f,b=1.0000001f;for(int i=0;i<it;++i)a=fmaf(a,b,1e-7f);if(a==-1.f)d[threadIdx.x]=a;}
struct A { const char* name; void* src; hipMemcpyKind kind; };
int main(){
  CK(hipSetDevice(0)); hipStream_t s0,s1; CK(hipStreamCreate(&s0)); CK(hipStreamCreate(&s1));
  float* scr=nullptr; CK(hipMalloc((void**)&scr,65536));
  size_t bytes=(size_t)256<<20; char* d=nullptr; CK(hipMalloc((void**)&d,bytes)); CK(hipMemset(d,0x11,bytes));
  // D: vmm host
  void* va=nullptr; hipMemAllocationProp p={}; p.type=hipMemAllocationTypePinned; p.location.type=hipMemLocationTypeHost;
  CK(hipMemAddressReserve(&va,bytes,0,nullptr,0));
  hipMemGenericAllocationHandle_t h=0; CK(hipMemCreate(&h,bytes,&p,0)); CK(hipMemMap(va,bytes,0,h,0));
  hipMemAccessDesc ad={}; ad.location.type=hipMemLocationTypeDevice; ad.location.id=0; ad.flags=hipMemAccessFlagsProtReadWrite;
  CK(hipMemSetAccess(va,bytes,&ad,1)); CK(hipMemset(va,0x5a,bytes));
  // A: portable|mapped
  char* hh=nullptr; CK(hipHostMalloc((void**)&hh,bytes,hipHostMallocMapped|hipHostMallocPortable)); memset(hh,0x5a,bytes);
  void* hd=nullptr; CK(hipHostGetDevicePointer(&hd,hh,0));
  // C: mmap thp + register
  void* mp=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); madvise(mp,bytes,MADV_HUGEPAGE);
  memset(mp,0x5a,bytes); CK(hipHostRegister(mp,bytes,hipHostRegisterPortable|hipHostRegisterMapped));
  void* md=nullptr; if(hipHostGetDevicePointer(&md,mp,0)!=hipSuccess) md=mp;
  struct T { const char* n; void* s; hipMemcpyKind k; };
  T ts[] = {
    {"vmm-host  D2D",   va, hipMemcpyDeviceToDevice},
    {"vmm-host  H2D",   va, hipMemcpyHostToDevice},
    {"vmm-host  Dflt",  va, hipMemcpyDefault},
    {"portable  H2D",   hd, hipMemcpyHostToDevice},
    {"portable  Dflt",  hd, hipMemcpyDefault},
    {"thp-reg   H2D",   md, hipMemcpyHostToDevice},
  };
  for (auto & t : ts) {
    // alone
    CK(hipMemcpyAsync(d,t.s,bytes,t.k,s0)); CK(hipStreamSynchronize(s0));
    double a0=wms(); CK(hipMemcpyAsync(d,t.s,bytes,t.k,s0)); CK(hipStreamSynchronize(s0)); double alone=wms()-a0;
    // matched burn
    int it=40000; double mb=0;
    for(int k=0;k<8;k++){ double b0=wms(); burn<<<1024,256,0,s1>>>(scr,it); CK(hipStreamSynchronize(s1)); mb=wms()-b0;
      if(mb>alone*0.85&&mb<alone*1.2)break; it=(int)(it*(alone/std::max(mb,0.1))); }
    hipEvent_t e0,e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    double w0=wms(); CK(hipEventRecord(e0,s0)); burn<<<1024,256,0,s1>>>(scr,it);
    CK(hipMemcpyAsync(d,t.s,bytes,t.k,s0)); CK(hipEventRecord(e1,s0));
    CK(hipStreamSynchronize(s0)); CK(hipStreamSynchronize(s1)); double wall=wms()-w0;
    float mc=0; CK(hipEventElapsedTime(&mc,e0,e1));
    printf("%-16s alone %6.2f ms (%5.1f GB/s) | burn %6.2f | concurrent wall %6.2f, copy %6.2f (%5.1f GB/s) -> %s\n",
      t.n, alone, bytes/1e9/(alone*1e-3), mb, wall, (double)mc, bytes/1e9/((double)mc*1e-3),
      wall < (mc+mb)*0.7 ? "OVERLAPPED" : wall > (mc+mb)*0.9 ? "SERIALISED" : "PARTLY");
    CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1));
  }
  return 0;
}
