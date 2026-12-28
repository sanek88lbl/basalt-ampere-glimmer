// src/prefill/i8_gemm_ada.cuh - Ada (sm_89) segmented INT8 m16n8k32 GEMM fallback for prefill/i8_gemm.cu.
#pragma once

namespace basalt::prefill::i8 {
namespace {

// A block takes 128 rows by kBt tokens: 128 where the launch fills the card for several waves (a stage's bytes a product
// fall with the tile's sides, and smaller tiles keep the tensor cores waiting for the L2 cache), 64 below that (more
// blocks for the SMs) and for bit planes, whose stages are twice as wide.  The tokens go in groups of kAdaGroup, all the
// rows of a group before the next group, so a group's activations stay in the L2 cache.
constexpr int kAdaGroup = 1024;
constexpr int kAdaBr = 128, kAdaBk = 64, kAdaSt = 2;
constexpr int kAdaWt = 2, kAdaWr = 4, kAdaNt = kAdaWt * kAdaWr * 32;
constexpr int kAdaWrow = kAdaBr / kAdaWr, kAdaMr = kAdaWrow / 8;

struct AdaSeg {
    const int8_t* w;
    const float* scale;
    void* dst;
    int64_t ld;
    int rows, tile0;
};
struct AdaArgs {
    const int8_t* act;
    const float* a_scale;
    AdaSeg seg[kMaxSegments];
    int nseg, ntok, k_cols, tok_tiles, row_tiles, group_tiles, epi;
};

__device__ __forceinline__ unsigned ada_su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ada_ldsm2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ada_cp16z(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(ada_su(dst)), "l"(src), "r"(n) : "memory");
}
template <bool Planes>
__device__ __forceinline__ int ada_sw(int row, int byte) {
    if constexpr (Planes) return row * 128 + (byte ^ ((row & 7) << 4));
    else return row * kAdaBk + (byte ^ ((row & 3) << 4));
}

template <bool Planes, int kBt>
__global__ void __launch_bounds__(kAdaNt) gemm_ada_kernel(const __grid_constant__ AdaArgs p) {
    constexpr int kBk = Planes ? 128 : kAdaBk;
    constexpr int kWtok = kBt / kAdaWt, kMt = kWtok / 16;
    constexpr int kActBytes = kAdaSt * kBt * kBk;
    constexpr int kWBytes = kAdaSt * kAdaBr * kBk;
    __shared__ __align__(128) unsigned char smem[kActBytes + kWBytes];
    unsigned char* const act_s = smem;
    unsigned char* const w_s = smem + kActBytes;

    const int b = (int) blockIdx.x;
    const int kGt = p.group_tiles;   // a group's token tiles (sized for the device's L2 cache)
    const int grp = b / (kGt * p.row_tiles), in = b - grp * kGt * p.row_tiles, wide = min(kGt, p.tok_tiles - grp * kGt);
    const int tt = grp * kGt + in % wide, rt = in / wide;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i)
        if (rt >= p.seg[i].tile0) si = i;
    const AdaSeg& s = p.seg[si];
    const int row0 = (rt - s.tile0) * kAdaBr, tok0 = tt * kBt;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, wtk = warp / kAdaWr, wrw = warp % kAdaWr;
    const int k_tiles = p.k_cols / kBk;

    auto issue_stage = [&](int kt, int st) {
        unsigned char* const as = act_s + st * kBt * kBk;
        unsigned char* const ws = w_s + st * kAdaBr * kBk;
        const int k0 = kt * kBk;
        constexpr int ROW_CHUNKS = kBk / 16;
        constexpr int A_CHUNKS = (kBt * kBk) / 16;
        for (int idx = tid; idx < A_CHUNKS; idx += kAdaNt) {
            const int r = idx / ROW_CHUNKS, c = (idx % ROW_CHUNKS) * 16;
            const int tk = tok0 + r;
            const bool ok = tk < p.ntok;
            ada_cp16z(as + ada_sw<Planes>(r, c), ok ? (p.act + (int64_t) tk * p.k_cols + k0 + c) : p.act, ok ? 16 : 0);
        }
        constexpr int W_CHUNKS = (kAdaBr * kBk) / 16;
        for (int idx = tid; idx < W_CHUNKS; idx += kAdaNt) {
            const int r = idx / ROW_CHUNKS, c = (idx % ROW_CHUNKS) * 16;
            const int wr = row0 + r;
            ada_cp16z(ws + ada_sw<Planes>(r, c), s.w + (int64_t) wr * p.k_cols + k0 + c, 16);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    int acc[kMt][kAdaMr][4] = {};
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;

    if (k_tiles > 0) issue_stage(0, 0);
    for (int kt = 0; kt < k_tiles; ++kt) {
        if (kt + 1 < k_tiles) {
            issue_stage(kt + 1, (kt + 1) & 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const int st = kt & 1;
        const unsigned char* const as = act_s + st * kBt * kBk;
        unsigned char* const ws = w_s + st * kAdaBr * kBk;
        if constexpr (Planes) {
            for (int it = tid; it < kAdaBr * 4; it += kAdaNt) {
                const int row = it >> 2, j = it & 3;
                basalt::kernels::i8p::Block blk;
                blk.nib = *reinterpret_cast<const uint4*>(ws + ada_sw<true>(row, 16 * j));
                blk.top = *reinterpret_cast<const uint2*>(ws + ada_sw<true>(row, 64 + 8 * j));
                blk.low = *reinterpret_cast<const uint2*>(ws + ada_sw<true>(row, 96 + 8 * j));
                uint32_t q[8];
                basalt::kernels::i8p::codes(blk, q);
                __syncwarp();
                *reinterpret_cast<uint4*>(ws + ada_sw<true>(row, 32 * j)) = make_uint4(q[0], q[1], q[2], q[3]);
                *reinterpret_cast<uint4*>(ws + ada_sw<true>(row, 32 * j + 16)) = make_uint4(q[4], q[5], q[6], q[7]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int ks = 0; ks < kBk / 32; ++ks) {
            unsigned a[kMt][4], b_frag[kAdaMr][2];
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                      ada_su(as + ada_sw<Planes>(wtk * kWtok + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < kAdaMr; ++mr)
                ada_ldsm2(b_frag[mr][0], b_frag[mr][1],
                          ada_su(ws + ada_sw<Planes>(wrw * kAdaWrow + mr * 8 + b_row, ks * 32 + b_col)));
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
                for (int mr = 0; mr < kAdaMr; ++mr)
                    mma_s8(acc[mt][mr], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b_frag[mr][0], b_frag[mr][1]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + wtk * kWtok + mt * 16 + (lane >> 2) + h * 8;
            if (tk >= p.ntok) continue;
            const float sa = __ldg(p.a_scale + tk);
#pragma unroll
            for (int mr = 0; mr < kAdaMr; ++mr) {
                const int r = row0 + wrw * kAdaWrow + mr * 8 + 2 * (lane & 3);
                const float2 sw2 = __ldg(reinterpret_cast<const float2*>(s.scale + r));
                const float2 v = make_float2(i8_value(acc[mt][mr][2 * h], sa, sw2.x),
                                             i8_value(acc[mt][mr][2 * h + 1], sa, sw2.y));
                i8_store2(s.dst, s.ld, tk, r, v, p.epi);
            }
        }
}

}  // namespace

// the token tile of a launch over `tiles` row tiles
static int tile_tokens(bool planes, int64_t tokens, int64_t tiles) {
    static std::atomic<int> sms_cache[64];
    int dev = 0;
    cudaGetDevice(&dev);
    const int d = (dev >= 0 && dev < 64) ? dev : 0;
    int sms = sms_cache[d].load(std::memory_order_relaxed);
    if (sms == 0) {
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 1;
        sms_cache[d].store(sms, std::memory_order_relaxed);
    }
    return !planes && (tokens + 63) / 64 * tiles > 4 * (int64_t) sms ? 128 : 64;
}

// Keep a raster group's activation working set inside the device's L2 cache (e.g. 3 MiB on RTX 3060 sm_86),
// while preserving the 1024-token group on larger-L2 GPUs (sm_89+ >= 16 MiB).
static int ada_group_tiles(int64_t k_cols, int bt) {
    static std::atomic<int> l2_cache[64];
    int dev = 0;
    cudaGetDevice(&dev);
    const int d = (dev >= 0 && dev < 64) ? dev : 0;
    int l2 = l2_cache[d].load(std::memory_order_relaxed);
    if (l2 == 0) {
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
        if (l2 <= 0) l2 = 2 << 20;
        l2_cache[d].store(l2, std::memory_order_relaxed);
    }
    const int max_tiles = kAdaGroup / bt;
    if (l2 >= (16 << 20)) return max_tiles;
    const int64_t budget = (int64_t) l2 * 2 / 3;
    const int64_t max_tok = k_cols > 0 ? budget / k_cols : kAdaGroup;
    const int tiles = (int) (max_tok / bt);
    return tiles < 1 ? 1 : (tiles > max_tiles ? max_tiles : tiles);
}

Route route(const Segment* seg, int nseg, int64_t w_cols, int64_t tokens, Epilogue, size_t) {
    if (tokens <= kGemvMaxT) return {};
    int64_t rows = 0;
    check(seg, nseg, w_cols, tokens, rows);
    return {tile_tokens(seg[0].planes, tokens, rows / kAdaBr), kAdaBr, 1, 0, false, 0};
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream,
                    void*, size_t, const float* act_scales) {
    if (tokens <= 0 || nseg < 1) return;
    if (tokens <= kGemvMaxT) return gemv_segmented(seg, nseg, w_cols, act, tokens, epi, stream, act_scales);
    const bool planes = seg[0].planes;
    for (int i = 1; i < nseg; ++i)
        if (seg[i].planes != planes) {
            basalt::log::error("basalt", "i8 gemm: mixed bit-plane and dense segments are unsupported on Ada");
            std::exit(1);
        }
    if (planes && w_cols % 128 != 0) {
        basalt::log::error("basalt", "i8 gemm: bit-plane columns (%lld) must be a multiple of 128", (long long) w_cols);
        std::exit(1);
    }
    int64_t rows = 0;
    check(seg, nseg, w_cols, tokens, rows);
    AdaArgs p{};
    p.act = static_cast<const int8_t*>(act);
    p.a_scale = act_scales ? act_scales : plane_scales(const_cast<void*>(act), tokens, w_cols);
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        p.seg[i] = {static_cast<const int8_t*>(s.w),
                    s.scales ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols),
                    s.dst, s.ld_dst, (int) s.rows, tiles};
        tiles += (int) (s.rows / kAdaBr);
    }
    p.nseg = nseg;
    p.ntok = (int) tokens;
    p.k_cols = (int) w_cols;
    const int bt = tile_tokens(planes, tokens, tiles);
    p.tok_tiles = (int) ((tokens + bt - 1) / bt);
    p.row_tiles = tiles;
    p.group_tiles = ada_group_tiles(w_cols, bt);
    p.epi = (int) epi;
    const unsigned blocks = (unsigned) (p.tok_tiles * tiles);
    const cudaStream_t st = (cudaStream_t) stream;
    if (planes) gemm_ada_kernel<true, 64><<<blocks, kAdaNt, 0, st>>>(p);
    else if (bt == 128) gemm_ada_kernel<false, 128><<<blocks, kAdaNt, 0, st>>>(p);
    else gemm_ada_kernel<false, 64><<<blocks, kAdaNt, 0, st>>>(p);
    ck("gemm");
}

namespace {

template <class T> __device__ __forceinline__ float2 load2(const T* p);
template <> __device__ __forceinline__ float2 load2<float>(const float* p) { return *reinterpret_cast<const float2*>(p); }
template <> __device__ __forceinline__ float2 load2<__half>(const __half* p) {
    const unsigned u = *reinterpret_cast<const unsigned*>(p);
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
}
template <> __device__ __forceinline__ float2 load2<__nv_bfloat16>(const __nv_bfloat16* p) {
    const unsigned u = *reinterpret_cast<const unsigned*>(p);
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}
template <class T> __device__ __forceinline__ float load1(const T* p);
template <> __device__ __forceinline__ float load1<float>(const float* p) { return *p; }
template <> __device__ __forceinline__ float load1<__half>(const __half* p) { return __half2float(*p); }
template <> __device__ __forceinline__ float load1<__nv_bfloat16>(const __nv_bfloat16* p) { return __bfloat162float(*p); }

template <class T, int kGrp>
__global__ void __launch_bounds__(128) quantize_group_kernel(const T* __restrict__ x, int64_t rows, int64_t cols,
                                                             int64_t ld, int8_t* __restrict__ codes,
                                                             float* __restrict__ scales) {
    static_assert(kGrp == 32 || kGrp == 64 || kGrp == 128);
    constexpr int kPerLane = kGrp / 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t n_grp = cols / kGrp;
    const int64_t g_idx = (int64_t) blockIdx.x * 4 + warp;
    if (g_idx >= rows * n_grp) return;
    const int64_t r = g_idx / n_grp;
    const int64_t g = g_idx - r * n_grp;
    const T* src = x + r * ld + g * kGrp;
    int8_t* dst = codes + r * cols + g * kGrp;
    float v[kPerLane];
    float amax = 0.0f;
    if constexpr (kPerLane == 4) {
        const float4 q = load4<T>(src + lane * 4);
        v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
        amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    } else if constexpr (kPerLane == 2) {
        const float2 q = load2<T>(src + lane * 2);
        v[0] = q.x; v[1] = q.y;
        amax = fmaxf(fabsf(v[0]), fabsf(v[1]));
    } else {
        v[0] = load1<T>(src + lane);
        amax = fabsf(v[0]);
    }
    amax = warp_amax(amax);
    if (lane == 0) scales[g * rows + r] = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if constexpr (kPerLane == 4) {
        codes4(dst + lane * 4, v[0], v[1], v[2], v[3], inv);
    } else if constexpr (kPerLane == 2) {
        *reinterpret_cast<char2*>(dst + lane * 2) = char2{code(v[0], inv), code(v[1], inv)};
    } else {
        dst[lane] = code(v[0], inv);
    }
}

struct AdaGrpArgs {
    const int8_t* act;
    const float* a_scale;
    const int8_t* w;
    const float* w_scale;
    float* dst;
    int64_t ld;
    int rows, ntok, k_cols, tok_tiles, row_tiles, group_tiles;
};

// 64 tokens x 128 weight rows per CTA, double-buffered cp.async.cg stages of 64 K elements.
// Each thread holds 32 int32 + 32 float accumulators so per-group FP32 rescaling stays well within register budget.
template <int kGrp>
__global__ void __launch_bounds__(kAdaNt) gemm_ada_group_kernel(const __grid_constant__ AdaGrpArgs p) {
    static_assert(kGrp == 32 || kGrp == 64 || kGrp == 128);
    constexpr int kBt = 64;
    constexpr int kWtok = kBt / kAdaWt, kMt = kWtok / 16;   // 2
    constexpr int kActBytes = kAdaSt * kBt * kAdaBk;
    constexpr int kWBytes = kAdaSt * kAdaBr * kAdaBk;
    __shared__ __align__(128) unsigned char smem[kActBytes + kWBytes];
    unsigned char* const act_s = smem;
    unsigned char* const w_s = smem + kActBytes;

    const int b = (int) blockIdx.x;
    const int kGt = p.group_tiles;
    const int grp = b / (kGt * p.row_tiles), in = b - grp * kGt * p.row_tiles, wide = min(kGt, p.tok_tiles - grp * kGt);
    const int tt = grp * kGt + in % wide, rt = in / wide;
    const int row0 = rt * kAdaBr, tok0 = tt * kBt;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, wtk = warp / kAdaWr, wrw = warp % kAdaWr;
    const int k_tiles = p.k_cols / kAdaBk;

    auto issue_stage = [&](int kt, int st) {
        unsigned char* const as = act_s + st * kBt * kAdaBk;
        unsigned char* const ws = w_s + st * kAdaBr * kAdaBk;
        const int k0 = kt * kAdaBk;
        constexpr int ROW_CHUNKS = kAdaBk / 16;
        constexpr int A_CHUNKS = (kBt * kAdaBk) / 16;
        for (int idx = tid; idx < A_CHUNKS; idx += kAdaNt) {
            const int r = idx / ROW_CHUNKS, c = (idx % ROW_CHUNKS) * 16;
            const int tk = tok0 + r;
            const bool ok = tk < p.ntok;
            ada_cp16z(as + ada_sw<false>(r, c), ok ? (p.act + (int64_t) tk * p.k_cols + k0 + c) : p.act, ok ? 16 : 0);
        }
        constexpr int W_CHUNKS = (kAdaBr * kAdaBk) / 16;
        for (int idx = tid; idx < W_CHUNKS; idx += kAdaNt) {
            const int r = idx / ROW_CHUNKS, c = (idx % ROW_CHUNKS) * 16;
            const int wr = row0 + r;
            ada_cp16z(ws + ada_sw<false>(r, c), p.w + (int64_t) wr * p.k_cols + k0 + c, 16);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    int iacc[kMt][kAdaMr][4] = {};
    float facc[kMt][kAdaMr][4] = {};
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;

    auto flush_group = [&](int g_col) {
        const float* a_g = p.a_scale + (int64_t) g_col * p.ntok;
        const float* w_g = p.w_scale + (int64_t) g_col * p.rows;
        float2 sw2[kAdaMr];
#pragma unroll
        for (int mr = 0; mr < kAdaMr; ++mr)
            sw2[mr] = __ldg(reinterpret_cast<const float2*>(w_g + row0 + wrw * kAdaWrow + mr * 8 + 2 * (lane & 3)));
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = tok0 + wtk * kWtok + mt * 16 + (lane >> 2) + h * 8;
                const float sa = (tk < p.ntok) ? __ldg(a_g + tk) : 0.0f;
#pragma unroll
                for (int mr = 0; mr < kAdaMr; ++mr) {
                    facc[mt][mr][2 * h] += ((float) iacc[mt][mr][2 * h] * sa) * sw2[mr].x;
                    facc[mt][mr][2 * h + 1] += ((float) iacc[mt][mr][2 * h + 1] * sa) * sw2[mr].y;
                    iacc[mt][mr][2 * h] = 0;
                    iacc[mt][mr][2 * h + 1] = 0;
                }
            }
    };

    if (k_tiles > 0) issue_stage(0, 0);
    for (int kt = 0; kt < k_tiles; ++kt) {
        if (kt + 1 < k_tiles) {
            issue_stage(kt + 1, (kt + 1) & 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const int st = kt & 1;
        const unsigned char* const as = act_s + st * kBt * kAdaBk;
        const unsigned char* const ws = w_s + st * kAdaBr * kAdaBk;
#pragma unroll
        for (int ks = 0; ks < kAdaBk / 32; ++ks) {
            unsigned a[kMt][4], b_frag[kAdaMr][2];
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                      ada_su(as + ada_sw<false>(wtk * kWtok + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < kAdaMr; ++mr)
                ada_ldsm2(b_frag[mr][0], b_frag[mr][1],
                          ada_su(ws + ada_sw<false>(wrw * kAdaWrow + mr * 8 + b_row, ks * 32 + b_col)));
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
                for (int mr = 0; mr < kAdaMr; ++mr)
                    mma_s8(iacc[mt][mr], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b_frag[mr][0], b_frag[mr][1]);
            if constexpr (kGrp == 32) flush_group(kt * 2 + ks);
        }
        if constexpr (kGrp == 64) flush_group(kt);
        else if constexpr (kGrp == 128) {
            if ((kt & 1) == 1 || kt + 1 == k_tiles) flush_group(kt >> 1);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + wtk * kWtok + mt * 16 + (lane >> 2) + h * 8;
            if (tk >= p.ntok) continue;
#pragma unroll
            for (int mr = 0; mr < kAdaMr; ++mr) {
                const int r = row0 + wrw * kAdaWrow + mr * 8 + 2 * (lane & 3);
                *reinterpret_cast<float2*>(p.dst + (int64_t) tk * p.ld + r) =
                    make_float2(facc[mt][mr][2 * h], facc[mt][mr][2 * h + 1]);
            }
        }
}

template <int T, int kGrp>
__global__ void __launch_bounds__(GV_WARPS * 32) gemv_group_kernel(const int8_t* __restrict__ w,
                                                                   const float* __restrict__ ws,
                                                                   const int8_t* __restrict__ act,
                                                                   const float* __restrict__ as,
                                                                   int64_t rows, int64_t K, int ntok,
                                                                   float* __restrict__ dst, int64_t ld) {
    const int lane = threadIdx.x & 31;
    const int64_t row = (int64_t) blockIdx.x * GV_WARPS + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int64_t n_grp = K / kGrp;
    const int8_t* wr = w + row * K;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int64_t g = 0; g < n_grp; ++g) {
        const float sw = __ldg(ws + g * rows + row);
        int sum[T];
#pragma unroll
        for (int t = 0; t < T; ++t) sum[t] = 0;
        const int64_t base = g * kGrp;
        if constexpr (kGrp == 128) {
            const int64_t off = base + (lane & 7) * 16;
            const int4 wv = (lane < 8) ? __ldg(reinterpret_cast<const int4*>(wr + off)) : make_int4(0, 0, 0, 0);
            if (lane < 8) {
#pragma unroll
                for (int t = 0; t < T; ++t)
                    if (t < ntok) {
                        const int4 av = __ldg(reinterpret_cast<const int4*>(act + (int64_t) t * K + off));
                        sum[t] = __dp4a(wv.x, av.x, sum[t]);
                        sum[t] = __dp4a(wv.y, av.y, sum[t]);
                        sum[t] = __dp4a(wv.z, av.z, sum[t]);
                        sum[t] = __dp4a(wv.w, av.w, sum[t]);
                    }
            }
        } else if constexpr (kGrp == 64) {
            const int64_t off = base + (lane & 3) * 16;
            const int4 wv = (lane < 4) ? __ldg(reinterpret_cast<const int4*>(wr + off)) : make_int4(0, 0, 0, 0);
            if (lane < 4) {
#pragma unroll
                for (int t = 0; t < T; ++t)
                    if (t < ntok) {
                        const int4 av = __ldg(reinterpret_cast<const int4*>(act + (int64_t) t * K + off));
                        sum[t] = __dp4a(wv.x, av.x, sum[t]);
                        sum[t] = __dp4a(wv.y, av.y, sum[t]);
                        sum[t] = __dp4a(wv.z, av.z, sum[t]);
                        sum[t] = __dp4a(wv.w, av.w, sum[t]);
                    }
            }
        } else {
            const int64_t off = base + (lane & 1) * 16;
            const int4 wv = (lane < 2) ? __ldg(reinterpret_cast<const int4*>(wr + off)) : make_int4(0, 0, 0, 0);
            if (lane < 2) {
#pragma unroll
                for (int t = 0; t < T; ++t)
                    if (t < ntok) {
                        const int4 av = __ldg(reinterpret_cast<const int4*>(act + (int64_t) t * K + off));
                        sum[t] = __dp4a(wv.x, av.x, sum[t]);
                        sum[t] = __dp4a(wv.y, av.y, sum[t]);
                        sum[t] = __dp4a(wv.z, av.z, sum[t]);
                        sum[t] = __dp4a(wv.w, av.w, sum[t]);
                    }
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], o);
            if (t < ntok) acc[t] += ((float) sum[t] * __ldg(as + g * ntok + t)) * sw;
        }
    }
    if (lane < T && lane < ntok) {
        float v = acc[0];
#pragma unroll
        for (int t = 1; t < T; ++t)
            if (lane == t) v = acc[t];
        dst[(int64_t) lane * ld + row] = v;
    }
}

template <int kGrp>
void launch_gemv_group(const int8_t* w, const float* ws, int64_t rows, int64_t K, const int8_t* act, const float* as,
                       int64_t tokens, float* dst, int64_t ld, cudaStream_t st) {
    const unsigned grid = (unsigned) ((rows + GV_WARPS - 1) / GV_WARPS);
    switch (tokens) {
    case 1: gemv_group_kernel<1, kGrp><<<grid, GV_WARPS * 32, 0, st>>>(w, ws, act, as, rows, K, (int) tokens, dst, ld); break;
    case 2: gemv_group_kernel<2, kGrp><<<grid, GV_WARPS * 32, 0, st>>>(w, ws, act, as, rows, K, (int) tokens, dst, ld); break;
    case 3: case 4: gemv_group_kernel<4, kGrp><<<grid, GV_WARPS * 32, 0, st>>>(w, ws, act, as, rows, K, (int) tokens, dst, ld); break;
    default: gemv_group_kernel<8, kGrp><<<grid, GV_WARPS * 32, 0, st>>>(w, ws, act, as, rows, K, (int) tokens, dst, ld); break;
    }
}

}  // namespace

void quantize_group(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, int group_size, int8_t* codes,
                    float* scales, void* stream) {
    if (rows <= 0) return;
    if ((group_size != 32 && group_size != 64 && group_size != 128) || cols <= 0 || cols % group_size != 0 ||
        ld % 4 != 0) {
        basalt::log::error("basalt", "i8 quantize_group: bad shape %lldx%lld group=%d", (long long) rows,
                           (long long) cols, group_size);
        std::exit(1);
    }
    const int64_t total_g = rows * (cols / group_size);
    const unsigned grid = (unsigned) ((total_g + 3) / 4);
    const cudaStream_t s = (cudaStream_t) stream;
    if (in == In::F32) {
        if (group_size == 32) quantize_group_kernel<float, 32><<<grid, 128, 0, s>>>(static_cast<const float*>(x), rows, cols, ld, codes, scales);
        else if (group_size == 64) quantize_group_kernel<float, 64><<<grid, 128, 0, s>>>(static_cast<const float*>(x), rows, cols, ld, codes, scales);
        else quantize_group_kernel<float, 128><<<grid, 128, 0, s>>>(static_cast<const float*>(x), rows, cols, ld, codes, scales);
    } else if (in == In::F16) {
        if (group_size == 32) quantize_group_kernel<__half, 32><<<grid, 128, 0, s>>>(static_cast<const __half*>(x), rows, cols, ld, codes, scales);
        else if (group_size == 64) quantize_group_kernel<__half, 64><<<grid, 128, 0, s>>>(static_cast<const __half*>(x), rows, cols, ld, codes, scales);
        else quantize_group_kernel<__half, 128><<<grid, 128, 0, s>>>(static_cast<const __half*>(x), rows, cols, ld, codes, scales);
    } else {
        if (group_size == 32) quantize_group_kernel<__nv_bfloat16, 32><<<grid, 128, 0, s>>>(static_cast<const __nv_bfloat16*>(x), rows, cols, ld, codes, scales);
        else if (group_size == 64) quantize_group_kernel<__nv_bfloat16, 64><<<grid, 128, 0, s>>>(static_cast<const __nv_bfloat16*>(x), rows, cols, ld, codes, scales);
        else quantize_group_kernel<__nv_bfloat16, 128><<<grid, 128, 0, s>>>(static_cast<const __nv_bfloat16*>(x), rows, cols, ld, codes, scales);
    }
    ck("quantize_group");
}

void gemm_group(const int8_t* w, const float* w_scales, int64_t w_rows, int64_t w_cols, const int8_t* act,
                const float* act_scales, int64_t tokens, int group_size, float* dst, int64_t ld_dst, void* stream) {
    if (tokens <= 0 || w_rows <= 0) return;
    if ((group_size != 32 && group_size != 64 && group_size != 128) || w_cols <= 0 || w_cols % group_size != 0) {
        basalt::log::error("basalt", "i8 gemm_group: bad shape %lldx%lldx%lld group=%d", (long long) w_rows,
                           (long long) tokens, (long long) w_cols, group_size);
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (tokens <= kGemvMaxT) {
        if (group_size == 32) launch_gemv_group<32>(w, w_scales, w_rows, w_cols, act, act_scales, tokens, dst, ld_dst, st);
        else if (group_size == 64) launch_gemv_group<64>(w, w_scales, w_rows, w_cols, act, act_scales, tokens, dst, ld_dst, st);
        else launch_gemv_group<128>(w, w_scales, w_rows, w_cols, act, act_scales, tokens, dst, ld_dst, st);
        ck("gemv_group");
        return;
    }
    if (w_rows % kAdaBr != 0 || w_cols % kAdaBk != 0 || ((uintptr_t) w & 15) != 0 || ((uintptr_t) act & 15) != 0 ||
        ((uintptr_t) dst & 7) != 0 || ld_dst % 2 != 0 || ld_dst < w_rows) {
        basalt::log::error("basalt", "i8 gemm_group: misaligned shape %lldx%lldx%lld ld=%lld", (long long) w_rows,
                           (long long) tokens, (long long) w_cols, (long long) ld_dst);
        std::exit(1);
    }
    AdaGrpArgs p{};
    p.act = act;
    p.a_scale = act_scales;
    p.w = w;
    p.w_scale = w_scales;
    p.dst = dst;
    p.ld = ld_dst;
    p.rows = (int) w_rows;
    p.ntok = (int) tokens;
    p.k_cols = (int) w_cols;
    p.tok_tiles = (int) ((tokens + 63) / 64);
    p.row_tiles = (int) (w_rows / kAdaBr);
    p.group_tiles = ada_group_tiles(w_cols, 64);
    const unsigned blocks = (unsigned) (p.tok_tiles * p.row_tiles);
    if (group_size == 32) gemm_ada_group_kernel<32><<<blocks, kAdaNt, 0, st>>>(p);
    else if (group_size == 64) gemm_ada_group_kernel<64><<<blocks, kAdaNt, 0, st>>>(p);
    else gemm_ada_group_kernel<128><<<blocks, kAdaNt, 0, st>>>(p);
    ck("gemm_group");
}

}  // namespace basalt::prefill::i8
