#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
int main(int argc,char**argv){
  const char*m=argc>1?argv[1]:"init";
  if(!strcmp(m,"init")){ hipError_t e=hipInit(0); printf("init %d\n",(int)e); }
  else if(!strcmp(m,"getdev")){ int n=0; hipError_t e=hipGetDeviceCount(&n); printf("getdev %d n=%d\n",(int)e,n); }
  else if(!strcmp(m,"setdev")){ int n=0; hipGetDeviceCount(&n); hipError_t e=hipSetDevice(0); printf("setdev %d n=%d\n",(int)e,n); }
  else if(!strcmp(m,"stream")){ int n=0; hipGetDeviceCount(&n); hipSetDevice(0); hipStream_t s; hipError_t e=hipStreamCreate(&s); printf("stream %d\n",(int)e); hipStreamDestroy(s); }
  else if(!strcmp(m,"malloc")){ int n=0; hipGetDeviceCount(&n); hipSetDevice(0); void*p; hipError_t e=hipMalloc(&p,1<<20); printf("malloc %d %p\n",(int)e,p); hipFree(p); }
  return 0;
}
