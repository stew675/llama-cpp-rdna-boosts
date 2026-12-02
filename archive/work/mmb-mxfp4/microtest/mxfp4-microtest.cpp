// PR #395 exactness harness: does the register-LUT / exact-pack MXFP4 dequant (WTYPE 14 after the patch)
// reproduce the delivered tree's MXFP4 dequant (kvalues_mxfp4 table loads + mmb_pack2's rounding adds, the
// code the patch keeps as WTYPE 20) BIT FOR BIT?  The PR claims bit-identity; this checks it exhaustively
// where it can, on the device, for every scale code and every value pair.
//
// Reference side = the delivered r408 code (copied verbatim from ggml/src/ggml-cuda/mmb.cu:
// mmb_dq_row_mxfp4, mmb_pack2, kvalues_fp4, and ggml_cuda_e8m0_to_fp32's non-CUDA (HIP) branch).
// Candidate side = the PR's code (mmb_dq_row_mxfp4_perm, mmb_fp4_lut4, mmb_s8, mmb_pack2_exact).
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

// HIP build: CUDART_VERSION is undefined, so ggml_cuda_e8m0_to_fp32 takes its software branch.
static __device__ __forceinline__ float e8m0_to_fp32_ref(uint8_t x) {
    uint32_t bits = (x == 0) ? 0x00400000u : ((uint32_t) x << 23);
    float r; memcpy(&r, &bits, sizeof(float)); return r;
}

// stock MXFP4 dequant (r408 tree): pointer form, one kvalues_mxfp4 load per value, rounding pack
__device__ __forceinline__ void mmb_dq_row_mxfp4(const uint8_t * base, uint32_t * arow) {
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint8_t * b = base + blk * 17;
        const float d = e8m0_to_fp32_ref(b[0]) * 0.5f;
        const uint32_t * q = (const uint32_t *)(b + 1);
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
            out[2*w]         = mmb_pack2(d * (float)kvalues_fp4[ lo        & 0xFu], d * (float)kvalues_fp4[(lo >>  8) & 0xFu]);
            out[2*w + 1]     = mmb_pack2(d * (float)kvalues_fp4[(lo >> 16) & 0xFu], d * (float)kvalues_fp4[(lo >> 24)      & 0xFu]);
            out[8 + 2*w]     = mmb_pack2(d * (float)kvalues_fp4[ hi        & 0xFu], d * (float)kvalues_fp4[(hi >>  8) & 0xFu]);
            out[8 + 2*w + 1] = mmb_pack2(d * (float)kvalues_fp4[(hi >> 16) & 0xFu], d * (float)kvalues_fp4[(hi >> 24)      & 0xFu]);
        }
    }
}

// ---- the PR's code (0001, copied verbatim) ------------------------------------------------------
__device__ __forceinline__ uint32_t mmb_fp4_lut4(const uint32_t idx) {
    const uint32_t lo  = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, idx & 0x07070707u);
    const uint32_t hi  = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, idx & 0x07070707u);
    return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((idx & 0x08080808u) >> 1));
}
__device__ __forceinline__ float mmb_s8(const uint32_t x, const int j) { return (float) (int8_t) (x >> (8*j)); }
__device__ __forceinline__ uint32_t mmb_pack2_exact(float a, float b) {
    return __builtin_amdgcn_perm(__float_as_uint(a), __float_as_uint(b), 0x03020706u);
}
__device__ __forceinline__ void mmb_dq_row_mxfp4_perm(const uint8_t * base, uint32_t * arow) {
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint8_t * b = base + blk * 17;
        const float d = e8m0_to_fp32_ref(b[0]) * 0.5f;
        const uint32_t * q = (const uint32_t *)(b + 1);
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t vl = mmb_fp4_lut4(v & 0x0F0F0F0Fu), vh = mmb_fp4_lut4((v >> 4) & 0x0F0F0F0Fu);
            out[2*w]         = mmb_pack2_exact(d * mmb_s8(vl, 0), d * mmb_s8(vl, 1));
            out[2*w + 1]     = mmb_pack2_exact(d * mmb_s8(vl, 2), d * mmb_s8(vl, 3));
            out[8 + 2*w]     = mmb_pack2_exact(d * mmb_s8(vh, 0), d * mmb_s8(vh, 1));
            out[8 + 2*w + 1] = mmb_pack2_exact(d * mmb_s8(vh, 2), d * mmb_s8(vh, 3));
        }
    }
}

// ---- kernels -----------------------------------------------------------------------------------
__global__ void t_dump_table(int8_t * out) { for (int i = 0; i < 16; ++i) out[i] = kvalues_fp4[i]; }
__global__ void t_lut(const uint32_t * idx, uint32_t * out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = mmb_fp4_lut4(idx[i]);
}
// every E8M0 scale code x every value pair, through the exact MXFP4 product
__global__ void t_pack(const uint32_t * sc, int nsc, const uint8_t * pairs, int npairs, uint32_t * bad, int * nbad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nsc * npairs) return;
    const int s = i / npairs, p = i % npairs;
    const float d = e8m0_to_fp32_ref((uint8_t) sc[s]) * 0.5f;
    const float v0 = (float) kvalues_fp4[pairs[2*p]], v1 = (float) kvalues_fp4[pairs[2*p + 1]];
    const float a = d * v0, b = d * v1;
    if (mmb_pack2(a, b) != mmb_pack2_exact(a, b)) { int k = atomicAdd(nbad, 1); if (k < 32) bad[k] = ((uint32_t)s << 16) | (uint32_t)p; }
}
// whole 34-byte MXFP4 row (2 x 17-byte blocks of 32 values): table+rounding vs LUT+exact
__global__ void t_block(const uint8_t * rows, int nrows, uint32_t * bad, int * nbad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrows) return;
    const uint8_t * base = rows + (size_t) i * 34;
    uint32_t a[32], b[32];
    mmb_dq_row_mxfp4(base, a);
    mmb_dq_row_mxfp4_perm(base, b);
    for (int k = 0; k < 32; ++k) if (a[k] != b[k]) { int q = atomicAdd(nbad, 1); if (q < 32) bad[q] = ((uint32_t) i << 16) | (uint32_t) k; break; }
}

int main() {
    int fails = 0;
    auto report = [&](const char * what, int nbad) {
        printf("%-58s %s (%d bad)\n", what, nbad ? "FAIL" : "ok  ", nbad);
        if (nbad) fails++;
    };

    // 1. LUT vs kvalues_mxfp4, every 4-byte combination (16^4)
    {
        const int n = 65536;
        std::vector<uint32_t> idx(n), out(n);
        for (int i = 0; i < n; ++i)
            idx[i] = (uint32_t)((i >> 12) & 15) | (uint32_t)(((i >> 8) & 15) << 8) |
                     (uint32_t)(((i >> 4) & 15) << 16) | (uint32_t)((i & 15) << 24);
        int8_t * d_tab; hipMalloc(&d_tab, 16); t_dump_table<<<1, 1>>>(d_tab);
        int8_t tab[16]; hipMemcpy(tab, d_tab, 16, hipMemcpyDeviceToHost); hipFree(d_tab);
        uint32_t *d_idx, *d_out;
        hipMalloc(&d_idx, n * 4); hipMalloc(&d_out, n * 4);
        hipMemcpy(d_idx, idx.data(), n * 4, hipMemcpyHostToDevice);
        t_lut<<<(n + 255) / 256, 256>>>(d_idx, d_out, n);
        hipMemcpy(out.data(), d_out, n * 4, hipMemcpyDeviceToHost);
        int nbad = 0;
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 4; ++k) {
                const int e = (int) tab[(idx[i] >> (8 * k)) & 0xFF];
                const int g = (int) (int8_t) ((out[i] >> (8 * k)) & 0xFF);
                if (e != g && nbad++ < 8) printf("   lut bad: index %d -> %d, expected %d\n", (int)((idx[i] >> (8*k)) & 0xFF), g, e);
            }
        report("E2M1 lookup (all 16^4 nibble combos) vs kvalues_mxfp4", nbad);
        hipFree(d_idx); hipFree(d_out);
    }

    // 2. mmb_pack2_exact vs mmb_pack2 for every E8M0 scale code x every value pair
    {
        const int nsc = 256, npairs = 256;
        std::vector<uint32_t> sc(nsc);
        std::vector<uint8_t> pairs(npairs * 2);
        for (int i = 0; i < nsc; ++i) sc[i] = (uint32_t) i;
        for (int i = 0; i < npairs; ++i) { pairs[2*i] = (uint8_t)(i & 15); pairs[2*i + 1] = (uint8_t)(i >> 4); }
        uint32_t *d_sc; uint8_t *d_pairs; uint32_t *d_bad; int *d_n;
        const int n = nsc * npairs;
        hipMalloc(&d_sc, nsc * 4); hipMalloc(&d_pairs, npairs * 2); hipMalloc(&d_bad, 64 * 4); hipMalloc(&d_n, 4);
        hipMemcpy(d_sc, sc.data(), nsc * 4, hipMemcpyHostToDevice);
        hipMemcpy(d_pairs, pairs.data(), npairs * 2, hipMemcpyHostToDevice);
        hipMemset(d_n, 0, 4);
        t_pack<<<(n + 255) / 256, 256>>>(d_sc, nsc, d_pairs, npairs, d_bad, d_n);
        int nbad = 0; hipMemcpy(&nbad, d_n, 4, hipMemcpyDeviceToHost);
        if (nbad) { std::vector<uint32_t> bad(nbad < 32 ? nbad : 32); hipMemcpy(bad.data(), d_bad, bad.size() * 4, hipMemcpyDeviceToHost);
            for (size_t i = 0; i < bad.size() && i < 8; ++i) printf("   pack bad: e8m0 0x%02X pair %u\n", bad[i] >> 16, bad[i] & 0xFFFF); }
        report("pack2_exact == pack2 (256 E8M0 codes x 256 pairs)", nbad);
        hipFree(d_sc); hipFree(d_pairs); hipFree(d_bad); hipFree(d_n);
    }

    // 3. whole 34-byte MXFP4 row: LUT+exact vs stock table+rounding (random + every edge scale)
    {
        const int n = 1 << 20;
        std::vector<uint8_t> rows((size_t) n * 34);
        srand(20261202);
        const uint8_t edge[16] = { 0x00, 0x01, 0x02, 0x7E, 0x7F, 0x80, 0x81, 0xFD, 0xFE, 0xFF, 0x60, 0x61, 0x62, 0x63, 0x64, 0x65 };
        for (int i = 0; i < n; ++i) {
            for (int b = 0; b < 34; ++b) rows[i * 34 + b] = (uint8_t) (rand() & 0xFF);
            const int m = i & 15;
            rows[i * 34 +  0] = edge[m];                 // block 0 scale: walk every edge code
            rows[i * 34 + 17] = edge[(m + 5) & 15];      // block 1 scale, offset so pairs cross
            // and a value word that walks every nibble index
            for (int w = 0; w < 4; ++w) { rows[i * 34 + 1 + w] = (uint8_t) ((i >> (w & 3)) & 0xFF); rows[i * 34 + 18 + w] = (uint8_t) ((i >> ((w + 2) & 3)) & 0xFF); }
        }
        uint8_t *d_b; uint32_t *d_bad; int *d_n;
        hipMalloc(&d_b, (size_t) n * 34); hipMalloc(&d_bad, 64 * 4); hipMalloc(&d_n, 4);
        hipMemcpy(d_b, rows.data(), (size_t) n * 34, hipMemcpyHostToDevice); hipMemset(d_n, 0, 4);
        t_block<<<(n + 255) / 256, 256>>>(d_b, n, d_bad, d_n);
        int nbad = 0; hipMemcpy(&nbad, d_n, 4, hipMemcpyDeviceToHost);
        if (nbad) { std::vector<uint32_t> bad(nbad < 32 ? nbad : 32); hipMemcpy(bad.data(), d_bad, bad.size() * 4, hipMemcpyDeviceToHost);
            for (size_t i = 0; i < bad.size() && i < 8; ++i) printf("   row bad: row %u word %u\n", bad[i] >> 16, bad[i] & 0xFFFF); }
        report("full MXFP4 row: LUT+exact vs table+rounding (1M)", nbad);
        hipFree(d_b); hipFree(d_bad); hipFree(d_n);
    }

    printf("\n%s\n", fails ? "MICROTEST: FAIL" : "MICROTEST: all claims hold");
    return fails ? 1 : 0;
}
