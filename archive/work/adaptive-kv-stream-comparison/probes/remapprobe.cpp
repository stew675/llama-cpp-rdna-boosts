// Can a mapping be RETARGETED per layer inside a step?  Two questions:
//  1. cost of hipMemUnmap + hipMemMap (a retarget) on a ~120 MiB span
//  2. does it force the DEVICE to idle (i.e. does a long kernel on another stream stall it)?
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <chrono>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr,"FAIL %s: %s\n", #x, hipGetErrorString(hipGetLastError())); exit(1);} } while(0)
static double wms(){ using namespace std::chrono; return duration<double,std::milli>(steady_clock::now().time_since_epoch()).count(); }
__global__ void burn(float*d,int it){float a=(float)(threadIdx.x+1)*1e-7f,b=1.0000001f;for(int i=0;i<it;++i)a=fmaf(a,b,1e-7f);if(a==-1.f)d[threadIdx.x]=a;}
int main(){
  CK(hipSetDevice(0)); hipStream_t s0; CK(hipStreamCreate(&s0));
  float* scr=nullptr; CK(hipMalloc((void**)&scr,65536));
  const size_t bytes=(size_t)120<<20;
  void* va=nullptr; CK(hipMemAddressReserve(&va,bytes,0,nullptr,0));
  hipMemAllocationProp p={}; p.type=hipMemAllocationTypePinned; p.location.type=hipMemLocationTypeHost;
  hipMemAllocationProp pd={}; pd.type=hipMemAllocationTypePinned; pd.location.type=hipMemLocationTypeDevice; pd.location.id=0;
  hipMemGenericAllocationHandle_t hh=0, hd1=0, hd2=0;
  CK(hipMemCreate(&hh,bytes,&p,0));
  CK(hipMemCreate(&hd1,bytes,&pd,0));
  CK(hipMemCreate(&hd2,bytes,&pd,0));
  hipMemAccessDesc ad={}; ad.location.type=hipMemLocationTypeDevice; ad.location.id=0; ad.flags=hipMemAccessFlagsProtReadWrite;
  // start: host-mapped (the "authority" state)
  CK(hipMemMap(va,bytes,0,hh,0)); CK(hipMemSetAccess(va,bytes,&ad,1));

  auto retarget=[&](hipMemGenericAllocationHandle_t h){
    CK(hipMemUnmap(va,bytes));
    CK(hipMemMap(va,bytes,0,h,0));
    CK(hipMemSetAccess(va,bytes,&ad,1));
  };
  // 1. cost, idle
  for(int k=0;k<4;k++){ retarget(k%2?hd1:hd2); }
  double t0=wms(); const int N=200;
  for(int k=0;k<N;k++){ retarget(k%2?hd1:hd2); }
  printf("retarget 120 MiB, device idle   : %7.1f us/op\n", (wms()-t0)/N*1000.0);
  // smaller spans
  for (size_t sz : {(size_t)8<<20, (size_t)32<<20}) {
    CK(hipMemUnmap(va,bytes));
    // remap whole span with hd1 then measure sub-span retargets? (a sub-range unmap is refused, so
    // the real unit is the whole mapping; report the same op at a different size instead)
    CK(hipMemMap(va,bytes,0,hd1,0)); CK(hipMemSetAccess(va,bytes,&ad,1));
    (void)sz;
  }
  // 2. does a retarget stall a long kernel running on another stream?  Compare
  //    (a) [launch burn ; retarget x20 ; sync]  against  (b) [launch burn ; sync] + 20 retargets alone.
  int it=3000000; // long burn (~100s of ms)
  CK(hipStreamSynchronize(s0));
  double a0=wms(); burn<<<1024,256,0,s0>>>(scr,it); CK(hipStreamSynchronize(s0)); double burn_alone=wms()-a0;
  CK(hipStreamSynchronize(s0));
  t0=wms(); burn<<<1024,256,0,s0>>>(scr,it); double launch=wms()-t0;
  t0=wms();
  for(int k=0;k<20;k++){ retarget(k%2?hd1:hd2); }
  double remap_during=wms()-t0;
  CK(hipStreamSynchronize(s0));
  printf("burn alone %.1f ms | 20 retargets launched after it: %.1f ms (%.1f us each; idle cost was %.1f us)\n",
         burn_alone, remap_during, remap_during/20*1000.0, (wms()-t0));
  // 3. the in-flight-hazard check: retarget a span a kernel is READING, then read again -> right or wrong?
  printf("\n(value check) does the content follow the retarget?  ")
  ;
  CK(hipMemUnmap(va,bytes)); CK(hipMemMap(va,bytes,0,hd1,0)); CK(hipMemSetAccess(va,bytes,&ad,1));
  CK(hipMemset(va,0x11,bytes));
  unsigned* dd=nullptr; CK(hipMalloc((void**)&dd,4));
  int got=0;
  hipMemcpyAsync(dd,va,4,hipMemcpyDeviceToDevice,0); CK(hipStreamSynchronize(0));
  CK(hipMemcpy(&got,dd,4,hipMemcpyDeviceToHost)); printf("slot1 first word 0x%08x", got);
  retarget(hd2);
  CK(hipMemset(va,0x22,bytes));
  hipMemcpyAsync(dd,va,4,hipMemcpyDeviceToDevice,0); CK(hipStreamSynchronize(0));
  CK(hipMemcpy(&got,dd,4,hipMemcpyDeviceToHost)); printf(" | slot2 after retarget+memset 0x%08x", got);
  retarget(hd1);
  hipMemcpyAsync(dd,va,4,hipMemcpyDeviceToDevice,0); CK(hipStreamSynchronize(0));
  CK(hipMemcpy(&got,dd,4,hipMemcpyDeviceToHost)); printf(" | back to slot1 0x%08x -> %s\n", got,
      got==0x11111111 ? "SLOTS ARE DISTINCT, retarget works" : "SLOTS ALIASED (retarget is not independent)");
  return 0;
}
