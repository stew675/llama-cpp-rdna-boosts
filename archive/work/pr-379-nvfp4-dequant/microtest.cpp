// PR #379 exactness harness: does the register-LUT / exact-pack / branchless-UE4M3 path reproduce the
// stock NVFP4 dequant BIT FOR BIT?  The PR claims bit-identity; this checks it exhaustively where it can.
//
// Reference side = the code in the delivered tree today (pointer form, kvalues_fp4 table loads,
// mmb_pack2 with its rounding adds, ggml_cuda_ue4m3_to_fp32's non-FP8 (HIP/RDNA) branch).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <vector>

// ---- the delivered tree's code (copied verbatim) -----------------------------------------------
__constant__ int8_t kvalues_fp4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

__device__ __forceinline__ uint32_t mmb_pack2(float a, float b) {
    uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    return __builtin_amdgcn_perm(ua, ub, 0x03020706u);
}

static __device__ __forceinline__ float ggml_cuda_ue4m3_to_fp32_ref(uint8_t x) {
    if (x == 0 || (x == 0x7F && x != 0xFF)) { return 0.0f; }
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    float raw;
    if (exp == 0) { raw = ldexpf((float) man, -9); } else { raw = ldexpf(1.0f + (float) man / 8.0f, exp - 7); }
    return raw / 2;
}

// stock NVFP4 dequant (r381 tree): pointer form, table loads, rounding pack
__device__ __forceinline__ void mmb_dq_row_nvfp4_stock(const uint8_t * base, uint32_t * arow) {
    const uint8_t * sc = base;
    const uint32_t * q = (const uint32_t *)(base + 4);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float d = ggml_cuda_ue4m3_to_fp32_ref(sc[s]);
        uint32_t * out = arow + s * 8;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t v = q[s * 2 + w];
            const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
            out[2*w]     = mmb_pack2(d * (float)kvalues_fp4[ lo        & 0xFu], d * (float)kvalues_fp4[(lo >>  8) & 0xFu]);
            out[2*w + 1] = mmb_pack2(d * (float)kvalues_fp4[(lo >> 16) & 0xFu], d * (float)kvalues_fp4[(lo >> 24)      & 0xFu]);
            out[4 + 2*w]     = mmb_pack2(d * (float)kvalues_fp4[ hi        & 0xFu], d * (float)kvalues_fp4[(hi >>  8) & 0xFu]);
            out[4 + 2*w + 1] = mmb_pack2(d * (float)kvalues_fp4[(hi >> 16) & 0xFu], d * (float)kvalues_fp4[(hi >> 24)      & 0xFu]);
        }
    }
}

// ---- the PR's code (patches 0001 + 0002, copied verbatim) ---------------------------------------
__device__ __forceinline__ uint32_t mmb_fp4_lut4(const uint32_t idx) {
    const uint32_t lo  = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, idx & 0x07070707u);
    const uint32_t hi  = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, idx & 0x07070707u);
    return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((idx & 0x08080808u) >> 1));
}
__device__ __forceinline__ float mmb_s8(const uint32_t x, const int j) { return (float) (int8_t) (x >> (8*j)); }
__device__ __forceinline__ uint32_t mmb_pack2_exact(float a, float b) {
    return __builtin_amdgcn_perm(__float_as_uint(a), __float_as_uint(b), 0x03020706u);
}
__device__ __forceinline__ float mmb_ue4m3_f32(const uint32_t x) {
    const uint32_t e = (x >> 3) & 0xFu, m = x & 0x7u;
    const float r = e != 0 ? __uint_as_float(((e + 119u) << 23) | (m << 20)) : (float) m * 0x1p-10f;
    return x == 0x7Fu ? 0.0f : r;
}
__device__ __forceinline__ void mmb_dq_regs_nvfp4(const uint4 w0, const uint4 w1, const uint32_t w2, uint32_t * arow) {
    const uint32_t q[8] = { w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2 };
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float d = mmb_ue4m3_f32((w0.x >> (8*s)) & 0xFFu);
        uint32_t * out = arow + s * 8;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t v = q[s * 2 + w];
            const uint32_t vl = mmb_fp4_lut4(v & 0x0F0F0F0Fu), vh = mmb_fp4_lut4((v >> 4) & 0x0F0F0F0Fu);
            out[2*w]         = mmb_pack2_exact(d * mmb_s8(vl, 0), d * mmb_s8(vl, 1));
            out[2*w + 1]     = mmb_pack2_exact(d * mmb_s8(vl, 2), d * mmb_s8(vl, 3));
            out[4 + 2*w]     = mmb_pack2_exact(d * mmb_s8(vh, 0), d * mmb_s8(vh, 1));
            out[4 + 2*w + 1] = mmb_pack2_exact(d * mmb_s8(vh, 2), d * mmb_s8(vh, 3));
        }
    }
}

// ---- kernels -----------------------------------------------------------------------------------
__global__ void t_dump_table(int8_t * out) { for (int i = 0; i < 16; ++i) out[i] = kvalues_fp4[i]; }
__global__ void t_lut(const uint32_t * idx, uint32_t * out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = mmb_fp4_lut4(idx[i]);
}
__global__ void t_pack(const uint8_t * sc, int nsc, const uint8_t * pairs, int npairs, uint32_t * bad, int * nbad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nsc * npairs) return;
    const int s = i / npairs, p = i % npairs;
    const float d = ggml_cuda_ue4m3_to_fp32_ref(sc[s]);
    const float v0 = (float) kvalues_fp4[pairs[2*p]], v1 = (float) kvalues_fp4[pairs[2*p + 1]];
    const float a = d * v0, b = d * v1;
    if (mmb_pack2(a, b) != mmb_pack2_exact(a, b)) { int k = atomicAdd(nbad, 1); if (k < 32) bad[k] = ((uint32_t)s << 16) | (uint32_t)p; }
}
__global__ void t_ue4m3(const uint32_t * codes, uint32_t * bad, int * nbad, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t x = (uint8_t) codes[i];
    const float a = ggml_cuda_ue4m3_to_fp32_ref(x), b = mmb_ue4m3_f32(x);
    if (__float_as_uint(a) != __float_as_uint(b)) { int k = atomicAdd(nbad, 1); if (k < 32) bad[k] = ((uint32_t)x << 16) | __float_as_uint(b); }
}
__global__ void t_align(const uint8_t * in, int n, int off, uint32_t * out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t * p = in + off + (size_t) i * 36;
    uint4 a = *(const uint4 *) p, b = *(const uint4 *) (p + 16);
    uint32_t c = *(const uint32_t *) (p + 32);
    out[4*i+0] = a.x; out[4*i+1] = a.y; out[4*i+2] = b.z; out[4*i+3] = c;
}
__global__ void t_block(const uint8_t * blocks, int nblocks, uint32_t * bad, int * nbad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nblocks) return;
    const uint8_t * base = blocks + (size_t) i * 36;
    uint32_t a[16], b[16];
    mmb_dq_row_nvfp4_stock(base, a);
    const uint4 w0 = *(const uint4 *) (base), w1 = *(const uint4 *) (base + 16);
    const uint32_t w2 = *(const uint32_t *) (base + 32);
    mmb_dq_regs_nvfp4(w0, w1, w2, b);
    for (int k = 0; k < 16; ++k) if (a[k] != b[k]) { int q = atomicAdd(nbad, 1); if (q < 32) bad[q] = ((uint32_t) i << 16) | (uint32_t) k; break; }
}

int main() {
    int fails = 0;
    auto report = [&](const char * what, int nbad) {
        printf("%-46s %s (%d bad)\n", what, nbad ? "FAIL" : "ok  ", nbad);
        if (nbad) fails++;
    };

    // 1. LUT vs kvalues_fp4, every 4-byte combination (16^4)
    {
        const int n = 65536;
        std::vector<uint32_t> idx(n), out(n);
        for (int i = 0; i < n; ++i) {
            uint32_t v = (uint32_t)((i >> 12) & 15) | (uint32_t)(((i >> 8) & 15) << 8) |
                         (uint32_t)(((i >> 4) & 15) << 16) | (uint32_t)((i & 15) << 24);
            idx[i] = v;
        }
        int8_t * d_tab; hipMalloc(&d_tab, 16); t_dump_table<<<1, 1>>>(d_tab);
        int8_t tab[16]; hipMemcpy(tab, d_tab, 16, hipMemcpyDeviceToHost); hipFree(d_tab);
        uint32_t *d_idx, *d_out;
        hipMalloc(&d_idx, n * 4); hipMalloc(&d_out, n * 4);
        hipMemcpy(d_idx, idx.data(), n * 4, hipMemcpyHostToDevice);
        t_lut<<<(n + 255) / 256, 256>>>(d_idx, d_out, n);
        hipMemcpy(out.data(), d_out, n * 4, hipMemcpyDeviceToHost);
        int nbad = 0;
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < 4; ++k) {
                const int e = (int) tab[(idx[i] >> (8 * k)) & 0xFF];
                const int g = (int) (int8_t) ((out[i] >> (8 * k)) & 0xFF);
                if (e != g && nbad++ < 8) printf("   lut bad: index %d -> %d, expected %d\n", (int)((idx[i] >> (8*k)) & 0xFF), g, e);
            }
        }
        report("E2M1 lookup (all 16^4 nibble combos) vs table", nbad);
        hipFree(d_idx); hipFree(d_out);
    }

    // 2. mmb_pack2_exact vs mmb_pack2 for every scale code x every value pair
    {
        const int nsc = 256, npairs = 256;
        std::vector<uint8_t> sc(nsc), pairs(npairs * 2);
        for (int i = 0; i < nsc; ++i) sc[i] = (uint8_t) i;
        for (int i = 0; i < npairs; ++i) { pairs[2*i] = (uint8_t)(i & 15); pairs[2*i + 1] = (uint8_t)(i >> 4); }
        uint8_t *d_sc, *d_pairs; uint32_t *d_bad; int *d_n;
        const int n = nsc * npairs;
        hipMalloc(&d_sc, nsc); hipMalloc(&d_pairs, npairs * 2); hipMalloc(&d_bad, 64 * 4); hipMalloc(&d_n, 4);
        hipMemcpy(d_sc, sc.data(), nsc, hipMemcpyHostToDevice);
        hipMemcpy(d_pairs, pairs.data(), npairs * 2, hipMemcpyHostToDevice);
        hipMemset(d_n, 0, 4);
        t_pack<<<(n + 255) / 256, 256>>>(d_sc, nsc, d_pairs, npairs, d_bad, d_n);
        int nbad = 0; hipMemcpy(&nbad, d_n, 4, hipMemcpyDeviceToHost);
        report("pack2_exact == pack2 (256 scales x 256 pairs)", nbad);
        hipFree(d_sc); hipFree(d_pairs); hipFree(d_bad); hipFree(d_n);
    }

    // 3. UE4M3 branchless vs ggml's software conversion, all 256 codes (bit compare)
    {
        std::vector<uint32_t> codes(256); uint32_t *d_c, *d_bad; int *d_n;
        for (int i = 0; i < 256; ++i) codes[i] = (uint32_t) i;
        hipMalloc(&d_c, 1024); hipMalloc(&d_bad, 64 * 4); hipMalloc(&d_n, 4);
        hipMemcpy(d_c, codes.data(), 1024, hipMemcpyHostToDevice); hipMemset(d_n, 0, 4);
        t_ue4m3<<<1, 256>>>(d_c, d_bad, d_n, 256);
        int nbad = 0; hipMemcpy(&nbad, d_n, 4, hipMemcpyDeviceToHost);
        if (nbad) { std::vector<uint32_t> bad(nbad); hipMemcpy(bad.data(), d_bad, nbad * 4, hipMemcpyDeviceToHost);
            for (int i = 0; i < nbad && i < 8; ++i) printf("   ue4m3 bad: code 0x%02X -> got bits 0x%08X\n", bad[i] >> 16, bad[i] & 0xFFFF); }
        report("branchless UE4M3 == ggml software path (256)", nbad);
        hipFree(d_c); hipFree(d_bad); hipFree(d_n);
    }

    // 4. whole 36-byte block: register form vs stock pointer form (random + crafted extremes)
    {
        const int n = 1 << 20;
        std::vector<uint8_t> blocks((size_t) n * 36);
        srand(20261129);
        auto put = [&](size_t i, size_t off, uint8_t v) { blocks[i * 36 + off] = v; };
        const uint8_t edge[8] = { 0x00, 0x01, 0x07, 0x08, 0x7F, 0x80, 0xFF, 0x38 };
        for (int i = 0; i < n; ++i) {
            for (int b = 0; b < 36; ++b) put(i, b, (uint8_t) (rand() & 0xFF));
            const int m = i & 7;
            for (int s = 0; s < 4; ++s) put(i, s, edge[(m + s) & 7]);   // walk every edge scale code
            // and a nibble word that walks every index
            for (int w = 0; w < 8; ++w) put(i, 4 + w, (uint8_t) ((i >> (w & 3)) & 0xFF));
        }
        uint8_t *d_b; uint32_t *d_bad; int *d_n;
        hipMalloc(&d_b, (size_t) n * 36); hipMalloc(&d_bad, 64 * 4); hipMalloc(&d_n, 4);
        hipMemcpy(d_b, blocks.data(), (size_t) n * 36, hipMemcpyHostToDevice); hipMemset(d_n, 0, 4);
        t_block<<<(n + 255) / 256, 256>>>(d_b, n, d_bad, d_n);
        int nbad = 0; hipMemcpy(&nbad, d_n, 4, hipMemcpyDeviceToHost);
        if (nbad) { std::vector<uint32_t> bad(nbad < 32 ? nbad : 32); hipMemcpy(bad.data(), d_bad, bad.size() * 4, hipMemcpyDeviceToHost);
            for (size_t i = 0; i < bad.size() && i < 8; ++i) printf("   block bad: block %u word %u\n", bad[i] >> 16, bad[i] & 0xFFFF); }
        report("full NVFP4 block: regs+perm vs stock (1M)", nbad);
        hipFree(d_b); hipFree(d_bad); hipFree(d_n);
    }

    // 5. the register form is fed a 4-byte (NOT 16-byte) aligned base, exactly like patch 0002's
    //    prefetch on a 36-byte block stride: do the uint4 loads still read the right bytes?
    {
        const int n = 1 << 16;
        std::vector<uint8_t> raw((size_t) n * 36 + 16);
        srand(7);
        for (auto & b : raw) b = (uint8_t) (rand() & 0xFF);
        uint8_t *d_in; uint32_t *d_out;
        hipMalloc(&d_in, raw.size()); hipMalloc(&d_out, (size_t) n * 4 * sizeof(uint32_t));
        hipMemcpy(d_in, raw.data(), raw.size(), hipMemcpyHostToDevice);
        int bad0 = 0, bad4 = 0;
        for (int off : { 0, 4 }) {
            if (off + n * 36 > (int) raw.size()) continue;
            hipMemset(d_out, 0, (size_t) n * 4 * sizeof(uint32_t));
            t_align<<<(n + 255) / 256, 256>>>(d_in, n, off, d_out);
            std::vector<uint32_t> out((size_t) n * 4);
            hipMemcpy(out.data(), d_out, out.size() * 4, hipMemcpyDeviceToHost);
            int bad = 0;
            for (int i = 0; i < n; ++i) {
                const uint8_t * p = raw.data() + off + (size_t) i * 36;
                uint32_t e[4];
                memcpy(&e[0], p, 4); memcpy(&e[1], p + 4, 4); memcpy(&e[2], p + 24, 4); memcpy(&e[3], p + 32, 4);
                for (int k = 0; k < 4; ++k) if (out[4*i + k] != e[k] && bad++ == 0)
                    printf("   align bad: off %d block %d lane %d got %08X want %08X\n", off, i, k, out[4*i+k], e[k]);
            }
            if (off == 0) bad0 = bad; else bad4 = bad;
        }
        report("uint4 load at a 16-byte-aligned base", bad0);
        report("uint4 load at a 4-byte-aligned base (+4)", bad4);
        hipFree(d_in); hipFree(d_out);
    }

    printf("\n%s\n", fails ? "MICROTEST: FAIL" : "MICROTEST: all claims hold");
    return fails ? 1 : 0;
}
