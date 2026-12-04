// Does the CONTENTION belong to the memory object or to the access kind?
// For each host backing: (a) copy-engine H2D alone / while compute runs
//                        (b) in-place DEVICE READ alone / while compute runs
// and for the VMM host mapping, both access-descriptor shapes (device-only vs host+device) and 2 page sizes.
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <algorithm>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr,"FAIL %s: %s\n", #x, hipGetErrorString(hipGetLastError())); exit(1);} } while(0)
static double wms(){ using namespace std::chrono; return duration<double,std::milli>(steady_clock::now().time_since_epoch()).count(); }
__global__ void burn(float*d,int it){float a=(float)(threadIdx.x+1)*1e-7f,b=1.0000001f;for(int i=0;i<it;++i)a=fmaf(a,b,1e-7f);if(a==-1.f)d[threadIdx.x]=a;}
__global__ void rd(const uint4* __restrict__ p,size_t n,unsigned*s){size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x,st=(size_t)gridDim.x*blockDim.x;unsigned acc=0;for(;i<n;i+=st){const uint4 v=p[i];acc^=v.x^v.y^v.z^v.w;}if(acc==0x9e3779b9u)*s=acc;}

struct H { const char* name; void* dev; void* host; };
int main(){
  CK(hipSetDevice(0)); hipStream_t s0,s1; CK(hipStreamCreate(&s0)); CK(hipStreamCreate(&s1));
  float* scr=nullptr; CK(hipMalloc((void**)&scr,65536)); unsigned* sink=nullptr; CK(hipMalloc((void**)&sink,1024));
  const size_t bytes=(size_t)256<<20; char* d=nullptr; CK(hipMalloc((void**)&d,bytes)); CK(hipMemset(d,0x11,bytes));

  auto mk_vmm=[&](bool hostaccess, const char* nm)->H{
    void* va=nullptr; hipMemAllocationProp p={}; p.type=hipMemAllocationTypePinned; p.location.type=hipMemLocationTypeHost;
    CK(hipMemAddressReserve(&va,bytes,0,nullptr,0)); hipMemGenericAllocationHandle_t h=0;
    CK(hipMemCreate(&h,bytes,&p,0)); CK(hipMemMap(va,bytes,0,h,0));
    hipMemAccessDesc ad[2]={}; ad[0].location.type=hipMemLocationTypeDevice; ad[0].location.id=0; ad[0].flags=hipMemAccessFlagsProtReadWrite;
    ad[1].location.type=hipMemLocationTypeHost; ad[1].location.id=0; ad[1].flags=hostaccess?hipMemAccessFlagsProtReadWrite:hipMemAccessFlagsProtNone;
    CK(hipMemSetAccess(va,bytes,ad,2)); CK(hipMemset(va,0x5a,bytes));
    return H{nm,va,va};
  };
  char* hh=nullptr; CK(hipHostMalloc((void**)&hh,bytes,hipHostMallocMapped|hipHostMallocPortable)); memset(hh,0x5a,bytes);
  void* hd=nullptr; CK(hipHostGetDevicePointer(&hd,hh,0));
  void* mp=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); madvise(mp,bytes,MADV_HUGEPAGE);
  memset(mp,0x5a,bytes); CK(hipHostRegister(mp,bytes,hipHostRegisterPortable|hipHostRegisterMapped));
  void* md=nullptr; if(hipHostGetDevicePointer(&md,mp,0)!=hipSuccess) md=mp;

  H hs[]={ mk_vmm(false,"vmm-host (dev-access only, as the region makes it)"),
           mk_vmm(true ,"vmm-host (host+device access granted)"),
           H{"hipHostMalloc(Portable|Mapped)",hd,hh},
           H{"mmap+THP+hipHostRegister",md,mp} };

  // find a burn iteration count whose duration matches ~5 ms
  int it=40000; double mb=0;
  for(int k=0;k<10;k++){ double b0=wms(); burn<<<1024,256,0,s1>>>(scr,it); CK(hipStreamSynchronize(s1)); mb=wms()-b0;
    if(mb>4.5&&mb<6.5)break; it=(int)(it*(5.0/std::max(mb,0.1))); }
  printf("burn kernel: %d iters = %.2f ms\n\n", it, mb);

  for(H& h: hs){
    // (a) copy engine H2D
    double a0=wms(); CK(hipMemcpyAsync(d,h.dev,bytes,hipMemcpyDeviceToDevice,s0)); CK(hipStreamSynchronize(s0)); double alone=wms()-a0;
    hipEvent_t e0,e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    double w0=wms(); CK(hipEventRecord(e0,s0)); burn<<<1024,256,0,s1>>>(scr,it);
    CK(hipMemcpyAsync(d,h.dev,bytes,hipMemcpyDeviceToDevice,s0)); CK(hipEventRecord(e1,s0));
    CK(hipStreamSynchronize(s0)); CK(hipStreamSynchronize(s1)); double wall=wms()-w0; float mc=0; CK(hipEventElapsedTime(&mc,e0,e1));
    printf("%-52s copy  alone %5.1f GB/s | +compute %5.1f GB/s | wall %5.2f vs copy %5.2f + burn %5.2f -> %s\n",
      h.name, bytes/1e9/(alone*1e-3), bytes/1e9/((double)mc*1e-3), wall, (double)mc, mb,
      wall < (mc+mb)*0.7 ? "OVERLAPPED" : wall > (mc+mb)*0.9 ? "SERIALISED" : "PARTLY");
    // (b) in-place device read
    double r0=wms(); rd<<<2048,256,0,s0>>>((const uint4*)h.dev,bytes/16,sink); CK(hipStreamSynchronize(s0)); double rl=wms()-r0;
    w0=wms(); CK(hipEventRecord(e0,s0)); burn<<<1024,256,0,s1>>>(scr,it);
    rd<<<2048,256,0,s0>>>((const uint4*)h.dev,bytes/16,sink); CK(hipEventRecord(e1,s0));
    CK(hipStreamSynchronize(s0)); CK(hipStreamSynchronize(s1)); wall=wms()-w0; float mr=0; CK(hipEventElapsedTime(&mr,e0,e1));
    printf("%-52s read  alone %5.1f GB/s | +compute %5.1f GB/s | wall %5.2f vs read %5.2f + burn %5.2f -> %s\n",
      "", bytes/1e9/(rl*1e-3), bytes/1e9/((double)mr*1e-3), wall, (double)mr, mb,
      wall < (mr+mb)*0.7 ? "OVERLAPPED" : wall > (mr+mb)*0.9 ? "SERIALISED" : "PARTLY");
    CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1));
  }
  return 0;
}
